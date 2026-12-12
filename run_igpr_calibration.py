#!/usr/bin/env python
"""Calibração de hiperparâmetros com o MESMO orçamento para baseline e IGPR,
em seeds SEPARADAS das de avaliação.

    python run_igpr_calibration.py                       # IA2C + IDQN, seeds 100 101 102
    python run_igpr_calibration.py --algos ia2c --parallel 6
    python run_igpr_calibration.py --run-id calibracao   # retoma: runs terminadas são puladas

Duas etapas, com o critério de escolha fixado antes de olhar os resultados:

  Etapa A — algoritmo base (vale para o baseline e para todas as variantes)
      o baseline roda com cada taxa de aprendizado da grade BASE;
      escolhe-se a de maior escore pós-1º ciclo ("post").

  Etapa B — parâmetros próprios do IGPR
      com a taxa de aprendizado escolhida na etapa A, a variante IGPR (full)
      roda com cada λ_max da grade IGPR; escolhe-se a de maior post
      (empate < 0,005: menor esquecimento).

Mesmo orçamento: o baseline testa 3 configurações dos seus hiperparâmetros e o
IGPR testa 3 configurações dos dele.  As variantes herdam a base escolhida para
o baseline (nenhum ajuste da base é feito a favor do IGPR).

As seeds de avaliação (0..7) nunca são usadas aqui.  A escolha sai em
<run>/calibration_choice.json, com o comando da avaliação final, e a tabela de
sensibilidade (todas as configurações, não só a escolhida) em
<run>/sensitivity.csv — é ela que mostra se o resultado depende de ajuste fino.

Grades (M = anchor_every fixo em 20 observações do detector ≈ 20 mil passos):
    IA2C  base lr ∈ {2.5e-4, 5e-4, 1e-3}   IGPR λ_max ∈ {0.25, 1, 4}
    IDQN  base lr ∈ {2.5e-4, 5e-4, 1e-3}   IGPR λ_max ∈ {0.1, 0.25, 1}
    IPPO  base lr ∈ {1.5e-4, 3e-4, 6e-4}   IGPR λ_max ∈ {0.25, 1, 4}   (opcional)
    MAA2C base lr ∈ {2.5e-4, 5e-4, 1e-3}   IGPR λ_max ∈ {0.25, 1, 4}   (opcional)
"""

import argparse
import json
import os
import subprocess
import sys

import run_igpr_validation as rv

BASE_GRID = {
    "ia2c": [2.5e-4, 5e-4, 1e-3],
    "idqn": [2.5e-4, 5e-4, 1e-3],
    "ippo": [1.5e-4, 3e-4, 6e-4],
    "maa2c": [2.5e-4, 5e-4, 1e-3],
}
IGPR_GRID = {
    "ia2c": [0.25, 1.0, 4.0],
    "idqn": [0.1, 0.25, 1.0],
    "ippo": [0.25, 1.0, 4.0],
    "maa2c": [0.25, 1.0, 4.0],
}
ANCHOR_EVERY = 20
TIE = 0.005


def base_tag(lr):
    return f"lr{lr:g}"


def igpr_tag(lr, lam):
    return f"lr{lr:g}_lam{lam:g}"


def base_flags(lr):
    return ["--set", f"lr={lr}"]


def igpr_flags(lr, lam):
    return ["--lambda-max", str(lam), "--anchor-every", str(ANCHOR_EVERY), "--set", f"lr={lr}"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algos", nargs="+", default=["ia2c", "idqn"], choices=list(BASE_GRID))
    p.add_argument("--seeds", nargs="+", type=int, default=[100, 101, 102])
    p.add_argument("--steps", type=int, default=450_000)
    p.add_argument("--switch", type=int, default=50_000)
    p.add_argument("--parallel", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--run-id", default="calibracao")
    p.add_argument("--out", default=os.path.join(rv.ROOT, "exp_results", "igpr"))
    p.add_argument("--python", default=sys.executable)
    a = p.parse_args()
    a.extra = ""
    if any(s < 100 for s in a.seeds):
        print("aviso: seeds < 100 são as de avaliação; calibrar nelas enviesa a avaliação final")
    return a


def analyze(a, env, base):
    subprocess.run([a.python, os.path.join(rv.ROOT, "analysis", "analyze_igpr.py"), base],
                   cwd=rv.ROOT, env=env, stdout=subprocess.DEVNULL)
    import pandas as pd
    path = os.path.join(base, "analysis", "per_seed_metrics.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


def summarize(df, algo, variant, seeds):
    x = df[(df.algo == algo) & (df.variant == variant)].set_index("seed")
    s = sorted(set(x.index) & set(seeds))
    if not s:
        return None
    x = x.loc[s]
    return dict(n=len(s), post=x["post"].mean(), post_sd=x["post"].std(ddof=0),
                forgetting=x["forgetting"].mean(), drop=x["drop"].mean(),
                trap=x["trap_rate"].mean() if "trap_rate" in x else 0.0, per_seed=x["post"].round(3).tolist())


def pick(rows):
    best = max(rows, key=lambda r: r["post"])
    near = [r for r in rows if best["post"] - r["post"] < TIE]
    return min(near, key=lambda r: r["forgetting"])


def main():
    import pandas as pd
    a = parse_args()
    env = rv.make_env()
    base = os.path.join(a.out, a.run_id)
    os.makedirs(base, exist_ok=True)
    subprocess.run([a.python, "-m", "igpr.busenv_adapter", "--draw-routes", *map(str, a.seeds)],
                   cwd=rv.ROOT, env=env, check=True)
    with open(os.path.join(base, "grid.json"), "w") as f:
        json.dump({k: dict(base_lr=BASE_GRID[k], igpr_lambda_max=IGPR_GRID[k], anchor_every=ANCHOR_EVERY)
                   for k in a.algos}, f, indent=2)

    # ---------------- etapa A: algoritmo base (baseline) ----------------
    print("\n### ETAPA A — hiperparâmetros do algoritmo base (baseline)")
    jobs = [(algo, "baseline", s, base_tag(lr), base_flags(lr))
            for s in a.seeds for algo in a.algos for lr in BASE_GRID[algo]]
    rv.run_jobs(jobs, a, env, base)
    df = analyze(a, env, base)
    if df is None:
        print("análise da etapa A falhou"); return
    sens, chosen_lr = [], {}
    for algo in a.algos:
        rows = []
        for lr in BASE_GRID[algo]:
            r = summarize(df, algo, f"baseline@{base_tag(lr)}", a.seeds)
            if r:
                rows.append(dict(r, algo=algo, stage="A", method="baseline", lr=lr, lambda_max=None))
        if rows:
            chosen_lr[algo] = pick(rows)["lr"]
            sens += rows

    # ---------------- etapa B: parâmetros do IGPR ----------------
    print("\n### ETAPA B — parâmetros do IGPR, com a taxa de aprendizado escolhida para o baseline")
    for algo, lr in chosen_lr.items():
        print(f"  {algo}: lr = {lr:g}")
    jobs = [(algo, "full", s, igpr_tag(chosen_lr[algo], lam), igpr_flags(chosen_lr[algo], lam))
            for s in a.seeds for algo in chosen_lr for lam in IGPR_GRID[algo]]
    rv.run_jobs(jobs, a, env, base)
    df = analyze(a, env, base)
    choice = {}
    print("\n" + "=" * 96)
    print("CALIBRAÇÃO (seeds " + " ".join(map(str, a.seeds)) + ") — post = escore médio após o 1º ciclo "
          "(0 = aleatória, 1 = melhor regra)")
    print("=" * 96)
    for algo, lr in chosen_lr.items():
        b = summarize(df, algo, f"baseline@{base_tag(lr)}", a.seeds)
        rows = []
        for lam in IGPR_GRID[algo]:
            r = summarize(df, algo, f"full@{igpr_tag(lr, lam)}", a.seeds)
            if r:
                rows.append(dict(r, algo=algo, stage="B", method="IGPR", lr=lr, lambda_max=lam))
        sens += rows
        print(f"\n{algo.upper()}")
        print(f"  {'método':9s} {'lr':>8s} {'λ_max':>6s} {'post':>7s} {'Δ vs base':>10s} {'esquec.':>8s} "
              f"{'queda':>7s} {'presos':>7s}  por seed")
        best_b = None
        for r in [x for x in sens if x["algo"] == algo and x["stage"] == "A"]:
            mark = "  <- base escolhida" if r["lr"] == lr else ""
            print(f"  {'baseline':9s} {r['lr']:8g} {'—':>6s} {r['post']:7.3f} {'':>10s} {r['forgetting']:+8.3f} "
                  f"{r['drop']:+7.3f} {100 * r['trap']:6.1f}%  {r['per_seed']}{mark}")
        if rows and b:
            best_b = pick(rows)
            for r in rows:
                mark = "  <- IGPR escolhido" if r is best_b else ""
                print(f"  {'IGPR':9s} {r['lr']:8g} {r['lambda_max']:6g} {r['post']:7.3f} {r['post'] - b['post']:+10.3f} "
                      f"{r['forgetting']:+8.3f} {r['drop']:+7.3f} {100 * r['trap']:6.1f}%  {r['per_seed']}{mark}")
            better = sum(r["post"] > b["post"] for r in rows)
            less_forget = sum(r["forgetting"] < b["forgetting"] for r in rows)
            print(f"  sensibilidade: IGPR supera o baseline escolhido em {better}/{len(rows)} valores de λ_max "
                  f"e esquece menos em {less_forget}/{len(rows)}")
            choice[algo] = dict(lr=lr, lambda_max=best_b["lambda_max"], anchor_every=ANCHOR_EVERY,
                                baseline_post=round(b["post"], 4), igpr_post=round(best_b["post"], 4))
    pd.DataFrame([{k: v for k, v in r.items() if k != "per_seed"} for r in sens]).to_csv(
        os.path.join(base, "sensitivity.csv"), index=False)
    with open(os.path.join(base, "calibration_choice.json"), "w") as f:
        json.dump(choice, f, indent=2)
    print("\nEscolha:", os.path.join(base, "calibration_choice.json"))
    print("Sensibilidade (todas as configurações):", os.path.join(base, "sensitivity.csv"))
    print("\nAvaliação final (seeds 0..7, nunca vistas aqui) — baseline e variantes com a MESMA base:")
    for algo, c in choice.items():
        print(f"  caffeinate -i python run_igpr_validation.py --algos {algo} --variants baseline full reg_fixed "
              f"--seeds 0 1 2 3 4 5 6 7 --steps {a.steps} --switch {a.switch} "
              f"--extra \"--lambda-max {c['lambda_max']:g} --anchor-every {c['anchor_every']} --set lr={c['lr']:g}\" "
              f"--run-id avaliacao_{algo}")
    print("esquec. menor = esquece menos; queda maior (menos negativa) = cai menos após a troca.")


if __name__ == "__main__":
    main()
