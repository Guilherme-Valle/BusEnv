#!/usr/bin/env python
"""Validação reduzida do IGPR: as variantes vencem o baseline?

Roda os 4 algoritmos (IA2C, IPPO, MAA2C, IDQN) × as variantes
baseline / context / reg / full em algumas seeds, com orçamento menor que o
da bateria do artigo, e no fim imprime um veredito por algoritmo.

    python run_igpr_validation.py                  # padrão: 3 seeds, 600k passos
    python run_igpr_validation.py --parallel 6
    python run_igpr_validation.py --algos ia2c ippo --seeds 0 1
    python run_igpr_validation.py --run-id validacao   # retoma: runs terminadas são puladas

Padrão: 600k passos por run, troca de regime a cada 50k (12 blocos = 4 ciclos
Normal/Peak/Adverse; a análise descarta o 1º ciclo e usa os outros 3).
Todas as runs têm o mesmo orçamento e veem os mesmos regimes nos mesmos passos.
Cada run usa 1 núcleo.  O ambiente (src/envs/sunt_env.py) não é alterado.

Rode a partir da raiz do repositório, com o env Python do MARLlib ativado.
"""

import argparse
import datetime as dt
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")

# custo relativo medido por passo (usado só para começar pelas runs mais longas e estimar o tempo)
COST = {"idqn": 2.6, "maa2c": 1.15, "ippo": 1.15, "ia2c": 1.0}
NAMES = {"baseline": "Baseline", "context": "Context only", "reg": "Regularization only",
         "full": "IGPR (full)", "reg_fixed": "Reg. λ fixo", "full_fixed": "Full λ fixo"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algos", nargs="+", default=["ia2c", "ippo", "maa2c", "idqn"])
    p.add_argument("--variants", nargs="+", default=["baseline", "context", "reg", "full"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=600_000, help="passos do ambiente por run")
    p.add_argument("--switch", type=int, default=50_000, help="passos entre trocas de regime")
    p.add_argument("--parallel", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="runs simultâneas (1 núcleo cada); padrão: nº de núcleos - 1")
    p.add_argument("--run-id", default="validacao_" + dt.datetime.now().strftime("%Y-%m-%d_%H-%M"))
    p.add_argument("--out", default=os.path.join(ROOT, "exp_results", "igpr"))
    p.add_argument("--python", default=sys.executable, help="interpretador (padrão: o atual)")
    p.add_argument("--extra", default="", help="flags extras para train_igpr.py, ex.: \"--lambda-max 0.5\"")
    p.add_argument("--segment-steps", type=int, default=0,
                   help="treina cada run em etapas deste tamanho, salvando o progresso (0 = sem etapas)")
    p.add_argument("--min-free-mem", type=float, default=0.0,
                   help="só inicia uma etapa com pelo menos esta fração da RAM livre (ex.: 0.2)")
    p.add_argument("--min-free-disk-gb", type=float, default=0.0,
                   help="só inicia uma etapa com pelo menos este espaço livre no disco dos resultados (GB)")
    return p.parse_args()


def make_env():
    env = dict(os.environ)
    paths = [SRC]
    for d in (os.path.join(ROOT, "MARLlib"), os.path.join(ROOT, "BusEnv", "MARLlib")):
        if os.path.isdir(os.path.join(d, "marllib")):
            paths.append(d)
            break
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.setdefault("OMP_NUM_THREADS", "1")       # 1 núcleo por run
    env.setdefault("MKL_NUM_THREADS", "1")
    return env


def fmt(sec):
    sec = int(max(0, sec))
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"


def run_dir_of(base, algo, v, s, tag=""):
    return os.path.join(base, f"{algo}_{v}" + (f"@{tag}" if tag else ""), f"seed_{s}")


def read_meta(run_dir):
    """Checkpoint of a run trained in segments (see train_igpr.py --segment-steps)."""
    try:
        with open(os.path.join(run_dir, "checkpoint", "meta.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def mem_fraction_free():
    try:
        with open("/proc/meminfo") as f:
            t = f.read()
        total = int(t.split("MemTotal:")[1].split()[0])
        avail = int(t.split("MemAvailable:")[1].split()[0])
        return avail / total
    except (OSError, IndexError, ValueError):
        return None          # macOS etc.: no check


def archive_partial(base, d, label):
    """Never delete results: a run directory that cannot be continued is moved aside."""
    if os.path.isdir(d) and os.listdir(d):
        dst = os.path.join(base, "_parciais", f"{label}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(d, dst)
        print(f"   {label}: resultados parciais anteriores guardados em {dst}", flush=True)


def run_jobs(jobs, a, env, base):
    """jobs: [(algo, variant, seed, tag, [extra train_igpr flags])].  Needs a.python/out/run_id/
    steps/switch/parallel; optional a.segment_steps (0 = one process per run) and a.min_free_mem.

    With segments, every run is trained in pieces of a.segment_steps env steps, each one a new
    process that continues from the checkpoint saved by the previous one; an interrupted run
    continues from its last checkpoint.  Finished runs (DONE) are skipped, results are never
    deleted (a run that cannot be continued is moved to <run>/_parciais/), the shortest runs go
    first, and a segment only starts when at least a.min_free_mem of the RAM is available."""
    seg = int(getattr(a, "segment_steps", 0) or 0)
    min_free = float(getattr(a, "min_free_mem", 0.0) or 0.0)
    logs = os.path.join(base, "logs")
    os.makedirs(logs, exist_ok=True)
    jobs = sorted(jobs, key=lambda j: COST.get(j[0], 1.0))
    todo = [j for j in jobs if not os.path.exists(os.path.join(run_dir_of(base, *j[:4]), "DONE"))]
    print(f"\nRUN_ID = {a.run_id}\n{len(jobs)} runs ({len(jobs) - len(todo)} já prontas), "
          f"{a.parallel} em paralelo, {a.steps:,} passos, troca a cada {a.switch:,}\n"
          + (f"em etapas de {seg:,} passos (cada etapa salva o progresso), " if seg else "")
          + (f"memória livre mínima para iniciar: {min_free:.0%}\n" if min_free else "")
          + f"saída: {base}\n", flush=True)

    procs, lock, stop = set(), threading.Lock(), threading.Event()
    t0 = time.time()

    def steps_done(job):
        m = read_meta(run_dir_of(base, *job[:4])) if seg else None
        return int(m["timesteps_total"]) if m else 0

    acc = {"done": 0.0, "total": sum(COST.get(j[0], 1.0) * max(0, a.steps - steps_done(j)) for j in todo)}

    def name(job):
        algo, v, s, tag, _ = job
        return f"{algo}_{v}" + (f"@{tag}" if tag else "") + f"_s{s}"

    def eta_txt():
        el = time.time() - t0
        if acc["done"] <= 0:
            return f"decorrido {fmt(el)}"
        return f"decorrido {fmt(el)}, faltam ~{fmt(el / acc['done'] * max(0.0, acc['total'] - acc['done']))}"

    min_disk = float(getattr(a, "min_free_disk_gb", 0.0) or 0.0)

    def wait_resources(label):
        """Before each segment: enough free RAM and free disk where results are written."""
        warned = set()
        while not stop.is_set():
            free = mem_fraction_free() if min_free > 0 else None
            disk = shutil.disk_usage(base).free / 1024 ** 3 if min_disk > 0 else None
            if free is not None and free < min_free:
                if "mem" not in warned:
                    print(f"   {label}: esperando memória livre ({free:.0%} disponível, mínimo {min_free:.0%})",
                          flush=True)
                    warned.add("mem")
            elif disk is not None and disk < min_disk:
                if "disk" not in warned:
                    print(f"   {label}: esperando espaço em disco ({disk:.1f} GB livres, mínimo {min_disk:.0f} GB)",
                          flush=True)
                    warned.add("disk")
            else:
                return
            time.sleep(60)

    launches = {"n": 0}

    def run(job):
        algo, v, s, tag, extra = job
        with lock:                                    # the first wave starts 5 s apart: many runs
            k = launches["n"]                         # opening their libraries at the same instant
            launches["n"] += 1                        # can hang at start-up
        if k < a.parallel:
            time.sleep(5 * k)
        d = run_dir_of(base, algo, v, s, tag)
        wait_resources(name(job))
        if not (seg and read_meta(d)):                # nothing to continue from: keep what is there
            archive_partial(base, d, name(job))
        cmd = [a.python, os.path.join(SRC, "pipelines", "train_igpr.py"), "--algo", algo, "--variant", v,
               "--seed", str(s), "--stop-timesteps", str(a.steps), "--switch-every-steps", str(a.switch),
               "--local-mode", "--out", a.out, "--run-id", a.run_id, *(["--tag", tag] if tag else []),
               *(["--segment-steps", str(seg)] if seg else []), *extra]
        start, fails = time.time(), 0
        while not stop.is_set():
            before = steps_done(job)
            if seg and before >= a.steps:
                break
            wait_resources(name(job))
            if stop.is_set():
                break
            seg_start = time.time()
            with open(os.path.join(logs, name(job) + ".log"), "a") as log:
                p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
                with lock:
                    procs.add(p)
                rc = p.wait()
                with lock:
                    procs.discard(p)
            if stop.is_set():
                break
            after = steps_done(job)
            if rc != 0 or (seg and after <= before):
                fails += 1
                print(f"   {name(job)}: etapa falhou (código {rc}), tentativa {fails}/3 — veja logs/{name(job)}.log",
                      flush=True)
                if fails >= 3:
                    break
                continue
            fails = 0
            with lock:
                acc["done"] += COST.get(algo, 1.0) * ((after - before) if seg else a.steps)
            if not seg:
                break
            print(f"   etapa ok  {name(job):28s} {after:>10,}/{a.steps:,} passos "
                  f"({fmt(time.time() - seg_start)})   {eta_txt()}", flush=True)
        ok = (not stop.is_set()) and fails < 3 and (steps_done(job) >= a.steps if seg else rc == 0)
        if ok:
            open(os.path.join(d, "DONE"), "w").close()
        return job, ok, time.time() - start

    def kill_all(*_):
        stop.set()
        with lock:
            for p in procs:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except OSError:
                    pass
        print("\ninterrompido — rode de novo com o mesmo --run-id para retomar"
              + (" (cada run continua da última etapa salva)" if seg else ""), flush=True)
        os._exit(130)

    signal.signal(signal.SIGINT, kill_all)
    signal.signal(signal.SIGTERM, kill_all)

    def safe_run(job):
        """An unexpected error in one run (e.g. disk full) must not stop the others."""
        t = time.time()
        try:
            return run(job)
        except Exception as e:
            print(f"   {name(job)}: erro no orquestrador: {e!r} — a run continua da última etapa salva "
                  f"na próxima execução", flush=True)
            return job, False, time.time() - t

    failed = []
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = [ex.submit(safe_run, j) for j in todo]
        for i, f in enumerate(as_completed(futs), 1):
            job, ok, sec = f.result()
            print(f"[{i}/{len(todo)}] {'ok  ' if ok else 'FALHOU'} {name(job):28s} ({fmt(sec)})   {eta_txt()}",
                  flush=True)
            if not ok:
                failed.append(name(job))
    if failed:
        print("\nruns com falha (veja os logs em", logs + "):", ", ".join(failed))
    return failed


def main():
    a = parse_args()
    env = make_env()
    base = os.path.join(a.out, a.run_id)
    os.makedirs(base, exist_ok=True)
    if "baseline" not in a.variants:
        a.variants = ["baseline"] + a.variants

    # rotas: sorteadas uma vez por seed (só carrega o real_routes.pkl se a seed for nova)
    subprocess.run([a.python, "-m", "igpr.busenv_adapter", "--draw-routes", *map(str, a.seeds)],
                   cwd=ROOT, env=env, check=True)

    jobs = [(algo, v, s, "", a.extra.split()) for s in a.seeds for algo in a.algos for v in a.variants]
    run_jobs(jobs, a, env, base)

    # análise completa (tabelas e figuras em <run>/analysis/)
    subprocess.run([a.python, os.path.join(ROOT, "analysis", "analyze_igpr.py"), base],
                   cwd=ROOT, env=env)
    verdict(base, a)


def verdict(base, a):
    """Resumo: cada variante vence o baseline da mesma seed?"""
    try:
        import pandas as pd
    except ImportError:
        return
    path = os.path.join(base, "analysis", "per_seed_metrics.csv")
    if not os.path.exists(path):
        print("sem per_seed_metrics.csv — a análise não rodou")
        return
    df = pd.read_csv(path)
    if "post" not in df.columns:
        print("runs curtas demais para as métricas de adaptação (veredito pulado)")
        return
    pdl = os.path.join(base, "analysis", "paired_deltas.csv")
    pdl = pd.read_csv(pdl) if os.path.exists(pdl) else None
    print("\n" + "=" * 92)
    print("VEREDITO — escore normalizado após o 1º ciclo (0 = aleatória, 1 = melhor regra simples)")
    print("Δ = variante − baseline da mesma seed; 'vitórias' = seeds em que a variante foi melhor")
    print("=" * 92)
    for algo in a.algos:
        d = df[df.algo == algo]
        b = d[d.variant == "baseline"].set_index("seed")
        if b.empty:
            continue
        tb = f", episódios presos = {100 * b['trap_rate'].mean():.1f}%" if "trap_rate" in b else ""
        print(f"\n{algo.upper()}   baseline: post = {b['post'].mean():.3f}, mediana = "
              f"{b.get('post_median', b['post']).mean():.3f}{tb}")
        print(f"  {'variante':22s} {'post':>7s} {'Δ post':>8s} {'IC 95%':>18s} {'p':>6s} {'vitórias':>9s}"
              f" {'Δ queda':>8s} {'Δ recup.':>9s} {'Δ esquec.':>10s} {'Δ mediana':>10s} {'presos':>7s}")
        for v in a.variants:
            if v == "baseline":
                continue
            x = d[d.variant == v].set_index("seed")
            seeds = sorted(set(x.index) & set(b.index))
            if not seeds:
                continue
            diff = x.loc[seeds, "post"] - b.loc[seeds, "post"]
            wins = int((diff > 0).sum())
            ci, p = "", ""
            if pdl is not None:
                r = pdl[(pdl.algo == algo) & (pdl.variant == v) & (pdl.metric == "post")]
                if len(r):
                    r = r.iloc[0]
                    ci, p = f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]", f"{r.p:.3f}"
            ddrop = (x.loc[seeds, "drop"] - b.loc[seeds, "drop"]).mean()
            drec = (x.loc[seeds, "recovery"] - b.loc[seeds, "recovery"]).mean()
            dmed = (x.loc[seeds, "post_median"] - b.loc[seeds, "post_median"]).mean() if "post_median" in x else float("nan")
            trap = 100 * x.loc[seeds, "trap_rate"].mean() if "trap_rate" in x else float("nan")
            dforg = (x.loc[seeds, "forgetting"] - b.loc[seeds, "forgetting"]).mean() if "forgetting" in x else float("nan")
            print(f"  {NAMES.get(v, v):22s} {x.loc[seeds, 'post'].mean():7.3f} {diff.mean():+8.3f} {ci:>18s} "
                  f"{p:>6s} {wins:>4d}/{len(seeds):<4d} {ddrop:+8.3f} {drec:+9.0f} {dforg:+10.3f} {dmed:+10.3f} {trap:6.1f}%")
    print("\nLeitura: a variante vence o baseline quando Δ post > 0 com o IC 95% acima de zero e vence")
    print("na maioria das seeds. Δ queda > 0 = cai menos após a troca; Δ recup. < 0 = recupera em menos passos;")
    print("Δ esquec. < 0 = esquece menos (chega melhor a um regime que já tinha visto).")
    print("'presos' = episódios em que o relógio parou (SERVICE sem combustível repetido); a mediana")
    print("não é dominada por eles. Uma variante com mais episódios presos que o baseline não 'venceu'.")
    print("Com poucas seeds o p não fica abaixo de 0,05 (com 3 seeds o menor p possível é 0,25):")
    print("aqui o sinal mais útil é vencer em todas as seeds com folga. IC que inclui 0 = inconclusivo.")
    print(f"\nTabelas completas: {os.path.join(base, 'analysis', 'summary.md')}")


if __name__ == "__main__":
    main()
