#!/usr/bin/env python3
"""IGPR no servidor Linux: instala tudo e roda os experimentos com um comando.

Depois de `git pull`, na raiz do repositório:

    python3 server/igpr_server.py resources    # núcleos/memória livres e quem está usando o servidor
    python3 server/igpr_server.py run --parallel 8   # instala (se preciso) e inicia a bateria final em 2º plano
    python3 server/igpr_server.py status       # progresso (runs prontas, tempo restante, falhas)
    python3 server/igpr_server.py log          # acompanha o log ao vivo (Ctrl+C só sai do log)
    python3 server/igpr_server.py stop         # interrompe a bateria
    python3 server/igpr_server.py resume       # retoma a última bateria (runs prontas são puladas)
    python3 server/igpr_server.py resume --parallel 4   # retoma mudando o nº de runs simultâneas

Outros comandos:

    python3 server/igpr_server.py setup        # só instala/verifica o ambiente (idempotente)
    python3 server/igpr_server.py smoke        # teste rápido: 1 run curta de cada algoritmo (~5-10 min)
    python3 server/igpr_server.py shell        # imprime os exports para usar o ambiente manualmente

`run` aceita as mesmas opções de run_igpr_final.py, por exemplo:

    python3 server/igpr_server.py run --parallel 20 --nice 0
    python3 server/igpr_server.py run --run-id final_900k_srv --algos ia2c maa2c --seeds 0 1 2 3
    python3 server/igpr_server.py run --script run_igpr_validation.py --steps 300000

O que o setup faz (só na 1ª vez; depois só confere):
  1. Ambiente Python 3.8: usa o conda do servidor (ou instala o Miniconda em ~/miniconda3)
     e cria o env "marllib". Com --python /caminho/python3.8, cria um venv em .venv-igpr/.
  2. Instala as versões fixas de server/requirements.txt (Ray 1.8, PyTorch 1.9, gym 0.20...).
  3. Baixa o MARLlib no commit usado nos experimentos (80e9973) em third_party/MARLlib
     e aplica os patches dele no Ray, como no README do projeto.
  4. Confere os imports e os dados do ambiente (grafo, tabelas e rotas sorteadas por seed).

Só usa a biblioteca padrão; roda com qualquer python3 >= 3.6 do servidor.
"""

import argparse
import glob
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
HERE = os.path.join(ROOT, "server")
STATE = os.path.join(HERE, ".state.json")
REQS = os.path.join(HERE, "requirements.txt")
LOGS = os.path.join(ROOT, "logs", "servidor")

MARLLIB_URL = "https://github.com/Replicable-MARL/MARLlib.git"
MARLLIB_COMMIT = "80e9973a430271a93c781d7422133acb1198f84b"
MARLLIB_DIR = os.path.join(ROOT, "third_party", "MARLlib")
# Tudo que é pesado (conda, env, caches, temporários do Ray) fica na pasta de trabalho que contém
# o repositório (ex.: /mnt/ssd1/<usuario>), nunca no /home.  Mude com IGPR_WORKDIR=/outro/lugar.
WORK = os.environ.get("IGPR_WORKDIR") or os.path.dirname(ROOT)
MINICONDA_URL = "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
SETUP_VERSION = 1          # sobe quando a receita de instalação muda -> setup refeito


# ----------------------------------------------------------------- utilidades
def say(msg):
    print(f"[igpr-server] {msg}", flush=True)


def die(msg, code=1):
    print(f"\n[igpr-server] ERRO: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def sh(cmd, cwd=None, env=None, check=True, quiet=False):
    if not quiet:
        say("$ " + " ".join(shlex.quote(str(c)) for c in cmd))
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env)
    if check and r.returncode != 0:
        die(f"comando falhou (código {r.returncode}): {' '.join(map(str, cmd))}")
    return r.returncode


def out(cmd, cwd=None, env=None):
    return subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, universal_newlines=True).stdout.strip()


def load_state():
    try:
        with open(STATE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state(st):
    os.makedirs(HERE, exist_ok=True)
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=2)
    os.replace(tmp, STATE)


def heavy_dirs_env():
    """Caches e temporários fora do /home e do /tmp compartilhado."""
    d = {"PIP_CACHE_DIR": os.path.join(WORK, ".cache", "pip"),
         "CONDA_PKGS_DIRS": os.path.join(WORK, ".cache", "conda-pkgs"),
         "RAY_TMPDIR": os.path.join(WORK, ".tmp", "ray"),
         "TMPDIR": os.path.join(WORK, ".tmp")}
    for v in d.values():
        os.makedirs(v, exist_ok=True)
    return d


def run_env(py=None):
    """Variáveis de ambiente para rodar o código do IGPR com o MARLlib do third_party."""
    env = dict(os.environ)
    env.update(heavy_dirs_env())
    paths = [SRC, MARLLIB_DIR] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("RAY_DISABLE_IMPORT_WARNING", "1")
    env["PYTHONUNBUFFERED"] = "1"
    if py:
        env["PATH"] = os.path.dirname(py) + os.pathsep + env.get("PATH", "")
    return env


def alive(pid):
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    try:   # processo zumbi conta como morto
        with open(f"/proc/{int(pid)}/stat") as f:
            return f.read().split()[2] != "Z"
    except OSError:
        return True


# ------------------------------------------------------------ ambiente Python
def find_conda():
    cands = [os.environ.get("CONDA_EXE"), shutil.which("conda"), os.path.join(WORK, "miniconda3", "bin", "conda"),
             os.path.expanduser("~/miniconda3/bin/conda"), os.path.expanduser("~/anaconda3/bin/conda"),
             os.path.expanduser("~/miniforge3/bin/conda"), "/opt/conda/bin/conda"]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def install_miniconda():
    prefix = os.path.join(WORK, "miniconda3")
    inst = os.path.join(WORK, ".tmp", f"miniconda_{os.getpid()}.sh")
    say(f"conda não encontrado; instalando Miniconda em {prefix}")
    try:
        urllib.request.urlretrieve(MINICONDA_URL, inst)
    except Exception as e:
        die(f"não consegui baixar o Miniconda ({e}).\n"
            "  Instale um Python 3.8 por outro meio e rode: python3 server/igpr_server.py setup --python /caminho/python3.8")
    sh(["bash", inst, "-b", "-p", prefix])
    os.remove(inst)
    return os.path.join(prefix, "bin", "conda")


def env_prefix(a):
    return os.path.join(WORK, "envs", a.env_name)


def ensure_python(a, st):
    if a.python:                                              # venv a partir de um python3.8 dado
        venv = os.path.join(WORK, "envs", "venv-igpr")
        py = os.path.join(venv, "bin", "python")
        if not os.path.exists(py):
            sh([a.python, "-m", "venv", venv])
        return py
    if st.get("python") and os.path.exists(st["python"]) and not a.force:
        return st["python"]
    prefix = env_prefix(a)
    py = os.path.join(prefix, "bin", "python")
    if not os.path.exists(py):
        conda = find_conda() or install_miniconda()
        say(f"criando o env conda em {prefix} (Python 3.8)")
        # -p: o env fica na pasta de trabalho, não em ~/.conda; conda-forge evita o aceite de
        # termos de uso dos canais padrão nas versões novas do conda
        env = dict(os.environ, **heavy_dirs_env())
        sh([conda, "create", "-y", "-p", prefix, "-c", "conda-forge", "--override-channels", "python=3.8"], env=env)
        if not os.path.exists(py):
            die(f"o env não foi criado em {prefix}")
    return py


def check_py38(py):
    v = out([py, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"])
    if v != "3.8":
        die(f"{py} é Python {v or '?'}; o MARLlib/Ray 1.8 exigem Python 3.8.\n"
            f"  Use outro --env-name ou --python /caminho/python3.8")


# --------------------------------------------------------------------- setup
def pip(py, *args):
    sh([py, "-m", "pip", "install", "--no-input", "--progress-bar", "off", *args],
       env=dict(os.environ, **heavy_dirs_env()))


def install_packages(py, a):
    pip(py, "pip==21.0", "setuptools==65.5.0", "wheel==0.38.0")
    pip(py, "gym==0.20.0")              # precisa do setuptools antigo; instalado antes do resto
    extra = []
    if a.torch_cpu:
        extra = ["--extra-index-url", "https://download.pytorch.org/whl/cpu",
                 "-f", "https://download.pytorch.org/whl/torch_stable.html"]
        reqs = os.path.join(HERE, ".requirements_cpu.txt")
        with open(REQS) as f, open(reqs, "w") as g:
            g.write(re.sub(r"^torch==1\.9\.0\s*$", "torch==1.9.0+cpu", f.read(), flags=re.M))
    else:
        reqs = REQS
    pip(py, "-r", reqs, *extra)


def ensure_marllib(py):
    git_dir = os.path.join(MARLLIB_DIR, ".git")
    if not os.path.isdir(git_dir):
        os.makedirs(os.path.dirname(MARLLIB_DIR), exist_ok=True)
        if os.path.isdir(MARLLIB_DIR):
            shutil.rmtree(MARLLIB_DIR)
        sh(["git", "clone", "--quiet", MARLLIB_URL, MARLLIB_DIR])
    head = out(["git", "rev-parse", "HEAD"], cwd=MARLLIB_DIR)
    if head != MARLLIB_COMMIT:
        sh(["git", "checkout", "--quiet", MARLLIB_COMMIT], cwd=MARLLIB_DIR)
    # patches do MARLlib nos arquivos do Ray/RLlib (passo 7 do README do projeto)
    sh([py, "add_patch.py", "-y"], cwd=os.path.join(MARLLIB_DIR, "marllib", "patch"), env=run_env(py))


def ensure_data():
    obs = os.path.join(SRC, "training_observation")
    need = ["avg_travel_time_AB.pkl", "future_demand_at_B.pkl", "occupancy_rate.pkl", "uptime_normalized.pkl"]
    miss = [n for n in need if not os.path.exists(os.path.join(obs, n))]
    if not os.path.exists(os.path.join(SRC, "viz", "graph_gtfs_fev_2024.gpickle")):
        miss.append("src/viz/graph_gtfs_fev_2024.gpickle")
    if miss:
        die("arquivos de dados ausentes no repositório: " + ", ".join(miss))
    rr = os.path.join(obs, "real_routes.pkl")
    zp = os.path.join(obs, "real_routes.zip")
    if not os.path.exists(rr) and os.path.exists(zp):   # só é usado para sortear rotas de seeds novas
        say("descompactando real_routes.zip")
        with zipfile.ZipFile(zp) as z:
            for m in z.namelist():
                if m.endswith("real_routes.pkl"):
                    with z.open(m) as s, open(rr, "wb") as d:
                        shutil.copyfileobj(s, d)


def verify(py):
    code = ("import ray, torch, gym, numpy, pandas, marllib; "
            "from marllib import marl; "
            "from igpr import busenv_adapter as b; b.load_static(); "
            "from igpr.policies import build_trainers; build_trainers(); "
            "print('ray', ray.__version__, '| torch', torch.__version__, '| gym', gym.__version__, "
            "'| numpy', numpy.__version__, '| pandas', pandas.__version__)")
    r = subprocess.run([py, "-c", code], cwd=ROOT, env=run_env(py), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    if r.returncode != 0:
        print("\n".join(lines[-30:]))
        die("a verificação dos imports falhou (saída acima)")
    say("ok: " + lines[-1])


def cmd_setup(a, quiet_if_done=False):
    st = load_state()
    if (st.get("setup_version") == SETUP_VERSION and st.get("python") and os.path.exists(st["python"])
            and os.path.isdir(os.path.join(MARLLIB_DIR, "marllib")) and not a.force):
        if not quiet_if_done:
            say(f"ambiente já instalado ({st['python']}); conferindo")
            verify(st["python"])
        return st["python"]
    t0 = time.time()
    py = ensure_python(a, st)
    check_py38(py)
    say(f"Python do experimento: {py}")
    install_packages(py, a)
    ensure_marllib(py)
    ensure_data()
    verify(py)
    st.update(python=py, setup_version=SETUP_VERSION, setup_at=time.strftime("%Y-%m-%d %H:%M"))
    save_state(st)
    say(f"setup concluído em {(time.time() - t0) / 60:.1f} min")
    return py


# ------------------------------------------------------------------ execução
def running(st):
    return st.get("pid") and alive(st["pid"])


def run_dir(st):
    return os.path.join(st.get("out", os.path.join(ROOT, "exp_results", "igpr")), st.get("run_id", ""))


def opt(args, name, default=None):
    if name in args:
        i = args.index(name)
        if i + 1 < len(args):
            return args[i + 1]
    return default


def default_parallel():
    """Teto pelos recursos LIVRES agora: núcleos ociosos (núcleos - carga média) e RAM disponível,
    com ~1 núcleo e até ~1,5 GB por run (IDQN com replay cheio)."""
    cpus = max(1, int((os.cpu_count() or 2) - os.getloadavg()[0]) - 1)
    try:
        with open("/proc/meminfo") as f:
            kb = int(re.search(r"MemAvailable:\s+(\d+)", f.read()).group(1))
        by_mem = max(1, int((kb / 1024 ** 2 - 2) / 1.5))
    except (OSError, AttributeError, ValueError):
        by_mem = cpus
    return max(1, min(cpus, by_mem))


def meminfo():
    try:
        with open("/proc/meminfo") as f:
            t = f.read()
        g = lambda k: int(re.search(k + r":\s+(\d+)", t).group(1)) / 1024 ** 2
        return g("MemTotal"), g("MemAvailable")
    except (OSError, AttributeError):
        return None, None


def cmd_resources(a):
    """Retrato do servidor agora: núcleos, carga, memória, disco e quem está usando CPU."""
    n = os.cpu_count() or 0
    l1, l5, l15 = os.getloadavg()
    tot, avail = meminfo()
    du = shutil.disk_usage(WORK)
    print(f"\nnúcleos: {n}   carga média (1/5/15 min): {l1:.1f} / {l5:.1f} / {l15:.1f}"
          f"   -> ~{max(0, n - l1):.0f} núcleos ociosos agora")
    if tot:
        print(f"memória: {avail:.0f} GB disponíveis de {tot:.0f} GB")
    print(f"disco em {WORK}: {du.free / 1024 ** 3:.0f} GB livres de {du.total / 1024 ** 3:.0f} GB")
    top = out(["ps", "-eo", "user:20,pcpu,pmem", "--no-headers"])
    use = {}
    for line in top.splitlines():
        parts = line.split()
        if len(parts) == 3:
            u, c, m = parts[0], float(parts[1]), float(parts[2])
            cu, mu = use.get(u, (0.0, 0.0))
            use[u] = (cu + c, mu + m)
    busy = sorted(use.items(), key=lambda kv: -kv[1][0])[:6]
    print("uso por usuário (CPU em núcleos, memória em %):")
    for u, (c, m) in busy:
        if c >= 5 or m >= 1:
            print(f"   {u:20s} {c / 100:6.1f} núcleos   {m:5.1f}% RAM")
    me = out(["whoami"])
    mine = out(["pgrep", "-u", me, "-fc", "train_igpr.py"]) or "0"
    print(f"suas runs do IGPR em execução agora: {mine}\n")


def cmd_run(a, extra):
    st = load_state()
    if running(st):
        die(f"já há uma bateria rodando (pid {st['pid']}, run-id {st.get('run_id')}). "
            "Use `status`, `log` ou `stop`.")
    extra = list(extra)
    if "--parallel" not in extra:
        cmd_resources(a)
        die("informe quantas runs simultâneas quer com --parallel N (cada run usa ~1 núcleo e até ~1,5 GB).\n"
            f"  Pelos recursos livres agora, o máximo seria {default_parallel()}; num servidor compartilhado, "
            "use bem menos que isso.")
    py = cmd_setup(a, quiet_if_done=True)
    script = a.script
    if not os.path.isabs(script):
        script = os.path.join(ROOT, script)
    if not os.path.exists(script):
        die(f"script não encontrado: {script}")
    extra = list(extra)
    # run-id padrão estável: rodar `run` de novo retoma a mesma bateria
    default_id = {"run_igpr_final.py": "final_900k_servidor"}.get(os.path.basename(script), "servidor")
    run_id = opt(extra, "--run-id") or default_id
    if "--run-id" not in extra:
        extra += ["--run-id", run_id]
    outdir = opt(extra, "--out", os.path.join(ROOT, "exp_results", "igpr"))
    os.makedirs(LOGS, exist_ok=True)
    log = os.path.join(LOGS, f"{run_id}.log")
    cmd = [py, script, "--python", py] + extra
    with open(log, "a") as f:
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(map(shlex.quote, cmd))}\n")
        f.flush()
        p = subprocess.Popen(cmd, cwd=ROOT, env=run_env(py), stdout=f, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True,
                             preexec_fn=(lambda: os.nice(a.nice)) if a.nice else None)
    st.update(pid=p.pid, run_id=run_id, out=outdir, log=log, script=os.path.relpath(script, ROOT),
              args=extra, started=time.strftime("%Y-%m-%d %H:%M:%S"), cmd=cmd)
    save_state(st)
    time.sleep(3)
    if not alive(p.pid):
        print(tail(log, 30))
        die("o processo terminou logo após iniciar (log acima)")
    say(f"bateria iniciada em 2º plano (pid {p.pid}); pode fechar o SSH.")
    say(f"run-id: {run_id}   resultados: {os.path.join(outdir, run_id)}")
    say(f"log: {log}")
    print("\n  acompanhar:  python3 server/igpr_server.py status   |   python3 server/igpr_server.py log"
          "\n  parar:       python3 server/igpr_server.py stop     (depois `resume` continua de onde parou)\n")


def cmd_resume(a, extra):
    st = load_state()
    if not st.get("args"):
        die("nenhuma bateria anterior para retomar. Use `run`.")
    a.script = st.get("script", "run_igpr_final.py")
    args = list(st["args"])
    new_par = opt(extra, "--parallel")
    if new_par:                                   # resume --parallel N muda só o paralelismo
        i = args.index("--parallel")
        args[i + 1] = new_par
    say(f"retomando {st['run_id']} com as opções: {' '.join(args)}")
    cmd_run(a, args)


def tail(path, n):
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


def cmd_status(a):
    st = load_state()
    if not st.get("run_id"):
        say("nenhuma bateria iniciada por este script ainda. Use `run`.")
        return
    base = run_dir(st)
    done = sorted(glob.glob(os.path.join(base, "*", "seed_*", "DONE")))
    started = [d for d in glob.glob(os.path.join(base, "*", "seed_*")) if os.path.isdir(d)]
    log = st.get("log", "")
    lines = tail(log, 3000).splitlines()
    starts = [k for k, l in enumerate(lines) if l.startswith("===== ")]
    cur = lines[starts[-1]:] if starts else lines            # só a execução atual (após o último run/resume)
    m = re.findall(r"^(\d+) runs \((\d+) já prontas\)", "\n".join(cur), flags=re.M)
    total = int(m[-1][0]) if m else None
    state = "RODANDO" if running(st) else "parada"
    print(f"\nbateria: {st['run_id']}  [{state}]  (iniciada {st.get('started')}, pid {st.get('pid')})")
    print(f"pasta:   {base}")
    print(f"runs prontas: {len(done)}" + (f" de {total}" if total else "") +
          f"   (em andamento ou interrompidas: {max(0, len(started) - len(done))})")
    # progresso lido das etapas salvas em disco (vale mesmo depois de quedas e retomadas)
    steps_total = int(opt(st.get("args", []), "--steps", "6000000"))
    per = {}
    for d in started:
        algo = os.path.basename(os.path.dirname(d)).split("_")[0]
        try:
            with open(os.path.join(d, "checkpoint", "meta.json")) as f:
                n = min(steps_total, int(json.load(f)["timesteps_total"]))
        except (OSError, ValueError, KeyError):
            n = steps_total if os.path.exists(os.path.join(d, "DONE")) else 0
        per.setdefault(algo, []).append(n)
    args = st.get("args", [])

    def opt_list(name, default):
        if name not in args:
            return default
        k, vals = args.index(name) + 1, []
        while k < len(args) and not args[k].startswith("--"):
            vals.append(args[k])
            k += 1
        return vals

    algos = opt_list("--algos", ["ia2c", "maa2c", "ippo", "idqn"])
    variants = set(opt_list("--variants", ["baseline", "context", "reg", "full"])) | {"baseline"}
    runs_per_algo = len(variants) * len(opt_list("--seeds", [str(k) for k in range(8)]))
    if per:
        parts = [f"{k} {100 * sum(per.get(k, [])) / (runs_per_algo * steps_total):.0f}%" for k in algos]
        print("progresso por algoritmo (etapas salvas): " + " | ".join(parts))
    etapas = [l.strip() for l in cur if l.strip().startswith("etapa ok")]
    if etapas:
        print(f"etapas salvas desde {st.get('started', '')[11:16]}: {len(etapas)}   última: "
              + etapas[-1][len("etapa ok"):].strip())
    elif state == "RODANDO":
        print(f"nenhuma etapa concluída desde {st.get('started', '')[11:16]} ainda "
              "(uma etapa leva de ~40 min a ~2,5 h)")
    recent = [l.strip() for l in cur[-6:] if l.strip()]
    if recent and "esperando " in recent[-1]:
        print("aguardando: " + recent[-1])
    prog = [l for l in cur if re.match(r"^\[\d+/\d+\]", l)]
    if prog:
        print("última run concluída: " + prog[-1].strip())
    fails = [l.split()[2] for l in prog if "FALHOU" in l]
    if fails:
        print(f"falhas ({len(fails)}): " + ", ".join(fails[-10:]) +
              f"\n  logs por run: {os.path.join(base, 'logs')}")
    if not running(st):
        if os.path.exists(os.path.join(base, "analysis", "summary.md")):
            print(f"análise pronta: {os.path.join(base, 'analysis', 'summary.md')}")
        print("\núltimas linhas do log:\n" + tail(log, 8))
    print()


def cmd_log(a):
    st = load_state()
    if not st.get("log"):
        die("nenhum log ainda. Use `run`.")
    try:
        os.execvp("tail", ["tail", "-n", "40", "-f", st["log"]])
    except OSError:
        print(tail(st["log"], 40))


def cmd_stop(a):
    st = load_state()
    if not running(st):
        say("nada rodando.")
        return
    pid = int(st["pid"])
    say(f"interrompendo a bateria (pid {pid}) e as runs em andamento…")
    try:
        os.kill(pid, signal.SIGTERM)        # o orquestrador mata as runs filhas
    except OSError:
        pass
    for _ in range(30):
        if not alive(pid):
            break
        time.sleep(1)
    if alive(pid):
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
    # garante que nenhuma run órfã continue (cada run tem seu próprio grupo de processos)
    me = os.getuid()
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            with open(p, "rb") as f:
                cl = f.read().replace(b"\0", b" ").decode(errors="replace")
            if "train_igpr.py" in cl and f"--run-id {st['run_id']}" in cl and os.stat(p).st_uid == me:
                os.killpg(int(p.split("/")[2]), signal.SIGTERM)
        except (OSError, ValueError):
            pass
    say("parado. Para retomar (runs prontas são puladas): python3 server/igpr_server.py resume")


def cmd_smoke(a):
    py = cmd_setup(a, quiet_if_done=True)
    run_id = "smoke_" + time.strftime("%Y%m%d_%H%M%S")
    jobs = [("ia2c", "full"), ("maa2c", "full"), ("ippo", "full"), ("idqn", "full")]
    say(f"teste rápido: {len(jobs)} runs de 6.000 passos com troca a cada 2.000 (run-id {run_id})")
    ok = True
    for algo, v in jobs:
        t0 = time.time()
        cmd = [py, os.path.join(SRC, "pipelines", "train_igpr.py"), "--algo", algo, "--variant", v,
               "--seed", "0", "--stop-timesteps", "6000", "--switch-every-steps", "2000",
               "--local-mode", "--run-id", run_id]
        log = os.path.join(LOGS, f"{run_id}_{algo}.log")
        os.makedirs(LOGS, exist_ok=True)
        with open(log, "w") as f:
            rc = subprocess.run(cmd, cwd=ROOT, env=run_env(py), stdout=f, stderr=subprocess.STDOUT).returncode
        eps = glob.glob(os.path.join(ROOT, "exp_results", "igpr", run_id, f"{algo}_{v}", "seed_0",
                                     "env_episodes", "*.csv"))
        good = rc == 0 and eps
        ok &= bool(good)
        say(f"{algo:6s} {'ok' if good else 'FALHOU'} ({time.time() - t0:.0f}s)" +
            ("" if good else f" — veja {log}"))
        if not good:
            print(tail(log, 25))
    if ok:
        say("tudo certo. Veja os recursos livres (resources) e inicie com: python3 server/igpr_server.py run --parallel N")
    else:
        die("o teste rápido falhou")


def cmd_shell(a):
    st = load_state()
    py = st.get("python") or die("rode `setup` primeiro")
    print(f'export PATH="{os.path.dirname(py)}:$PATH"')
    print(f'export PYTHONPATH="{SRC}:{MARLLIB_DIR}:$PYTHONPATH"')
    print("export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1")
    print(f"# uso: eval \"$(python3 server/igpr_server.py shell)\"  e depois  python run_igpr_final.py ...",
          file=sys.stderr)


# ---------------------------------------------------------------------- main
def main():
    cmds = ["setup", "run", "resume", "status", "log", "stop", "smoke", "shell", "resources"]
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__)
        sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2)
    cmd = sys.argv[1]
    p = argparse.ArgumentParser(prog=f"igpr_server.py {cmd}")
    p.add_argument("--env-name", default="marllib", help="nome do env conda (padrão: marllib)")
    p.add_argument("--python", default=None, help="python3.8 existente para criar um venv (em vez de conda)")
    p.add_argument("--torch-cpu", action="store_true", help="instala o PyTorch só-CPU (download menor)")
    p.add_argument("--force", action="store_true", help="refaz o setup mesmo se já estiver instalado")
    if cmd in ("run", "resume"):
        p.add_argument("--script", default="run_igpr_final.py",
                       help="orquestrador a usar (padrão: run_igpr_final.py)")
        p.add_argument("--nice", type=int, default=10,
                       help="prioridade baixa para não disputar CPU com os outros usuários (0 = normal; padrão 10)")
        a, extra = p.parse_known_args(sys.argv[2:])
    else:
        a, extra = p.parse_args(sys.argv[2:]), []
    os.chdir(ROOT)
    {"setup": lambda: cmd_setup(a), "run": lambda: cmd_run(a, extra), "resume": lambda: cmd_resume(a, extra),
     "status": lambda: cmd_status(a),
     "log": lambda: cmd_log(a), "stop": lambda: cmd_stop(a), "smoke": lambda: cmd_smoke(a),
     "shell": lambda: cmd_shell(a), "resources": lambda: cmd_resources(a)}[cmd]()


if __name__ == "__main__":
    main()
