#!/usr/bin/env python
"""Avaliação final do IGPR — resultado para o artigo.

    nohup caffeinate -i python run_igpr_final.py --parallel 6 > final.log 2>&1 &
    python run_igpr_final.py --run-id avaliacao_final     # retoma: runs terminadas são puladas

Cada run é treinada em etapas de 500 mil passos (--segment-steps): ao fim de cada
etapa o estado completo do treino é salvo e a etapa seguinte é um processo novo
que continua dali.  Se tudo for interrompido (queda do servidor, stop), rodar de
novo continua cada run da última etapa salva.  Nada é apagado.

IA2C, MAA2C, IPPO e IDQN × variantes × 8 seeds NUNCA usadas para escolher
hiperparâmetros (0..7), 900 mil passos por run, troca de regime a cada 50 mil
(18 blocos = 6 ciclos Normal/Peak/Adverse).  Orçamento idêntico para todos.

Configuração de cada algoritmo, fixada antes desta avaliação:
    IA2C   lr 5e-4, λ_max 4,   M 20   (escolhidos na calibração, seeds 100-102)
    MAA2C  igual ao IA2C (mesma regra de atualização A2C; sem calibração própria)
    IPPO   lr 3e-4, λ_max 1,   M 10   (padrão; entropia 0,03)
    IDQN   lr 5e-4, λ_max 0,1, M 20   (escolhidos na calibração)

Variantes (padrão, a ablação do artigo): baseline, context (só contexto),
reg (só regularização), full (IGPR).  Controles opcionais com λ constante:
--variants ... full_fixed reg_fixed.

No fim: análise completa em <run>/analysis/summary.md (tabelas com IC 95% e
p-valor pareado por seed), curvas de aprendizado (média das seeds com faixa de
IC 95%) em <run>/analysis/figures/ e o veredito por algoritmo no log.
"""

import argparse
import os
import subprocess
import sys

import run_igpr_validation as rv

FINAL_CFG = {
    "ia2c": ["--lambda-max", "4", "--anchor-every", "20", "--set", "lr=0.0005"],
    "maa2c": ["--lambda-max", "4", "--anchor-every", "20", "--set", "lr=0.0005"],
    "ippo": ["--lambda-max", "1", "--anchor-every", "10"],
    "idqn": ["--lambda-max", "0.1", "--anchor-every", "20", "--set", "lr=0.0005"],
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algos", nargs="+", default=["ia2c", "maa2c", "ippo", "idqn"], choices=list(FINAL_CFG))
    p.add_argument("--variants", nargs="+", default=["baseline", "context", "reg", "full"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(8)))
    p.add_argument("--steps", type=int, default=900_000)
    p.add_argument("--switch", type=int, default=50_000)
    p.add_argument("--parallel", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--run-id", default="avaliacao_final")
    p.add_argument("--out", default=os.path.join(rv.ROOT, "exp_results", "igpr"))
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--segment-steps", type=int, default=500_000,
                   help="cada run é treinada em etapas deste tamanho; cada etapa salva o progresso e é um "
                        "processo novo (0 = run inteira num processo só, como antes)")
    p.add_argument("--min-free-mem", type=float, default=0.2,
                   help="só inicia uma etapa com pelo menos esta fração da RAM do servidor livre")
    p.add_argument("--min-free-disk-gb", type=float, default=5.0,
                   help="só inicia uma etapa com pelo menos este espaço livre no disco dos resultados (GB)")
    a = p.parse_args()
    if "baseline" not in a.variants:
        a.variants = ["baseline"] + a.variants
    if any(s >= 100 for s in a.seeds):
        print("aviso: seeds >= 100 foram usadas na calibração")
    a.extra = ""
    return a


def main():
    a = parse_args()
    env = rv.make_env()
    base = os.path.join(a.out, a.run_id)
    os.makedirs(base, exist_ok=True)
    subprocess.run([a.python, "-m", "igpr.busenv_adapter", "--draw-routes", *map(str, a.seeds)],
                   cwd=rv.ROOT, env=env, check=True)
    jobs = [(algo, v, s, "", FINAL_CFG[algo]) for s in a.seeds for algo in a.algos for v in a.variants]
    rv.run_jobs(jobs, a, env, base)
    subprocess.run([a.python, os.path.join(rv.ROOT, "analysis", "analyze_igpr.py"), base,
                    "--variants", *a.variants], cwd=rv.ROOT, env=env)
    plot = os.path.join(rv.ROOT, "analysis", "plot_igpr_curves.py")
    for extra in (["--metric", "return"], ["--metric", "score"],
                  ["--metric", "score", "--variants", *a.variants]):
        subprocess.run([a.python, plot, base, "--algos", *a.algos, *extra], cwd=rv.ROOT, env=env)
    rv.verdict(base, a)


if __name__ == "__main__":
    main()
