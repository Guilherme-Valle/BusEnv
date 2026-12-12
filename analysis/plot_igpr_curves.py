"""Curvas de aprendizado por algoritmo (média entre seeds com faixa sombreada).

    python analysis/plot_igpr_curves.py exp_results/igpr/avaliacao_final
    python analysis/plot_igpr_curves.py exp_results/igpr/avaliacao_final --variants baseline full full_fixed
    python analysis/plot_igpr_curves.py exp_results/igpr/avaliacao_final --metric score --band se

Uma figura com um painel por algoritmo (IA2C, MAA2C, IPPO, IDQN), no estilo
usual de artigos de RL:

* eixo x: passos de treino; linhas tracejadas e rótulos nas trocas de regime
  (Normal / Peak / Adverse);
* linha: média entre as seeds; faixa sombreada: intervalo de confiança de 95%
  da média (t de Student, n = nº de seeds) -- ``--band se`` usa ±1 erro-padrão,
  ``--band std`` ±1 desvio-padrão (diga no texto qual foi usado);
* em cada seed, os episódios são agrupados em janelas de ``--bin`` passos e
  suavizados com média móvel de ``--smooth`` janelas DENTRO de cada bloco de
  regime (a suavização nunca atravessa uma troca, para não esconder a queda);
* ``--metric return`` (padrão): retorno do episódio (soma das recompensas da
  frota em um dia de operação); ``--metric score``: escore normalizado
  (0 = política aleatória, 1 = melhor regra simples do regime, ver
  compute_reference_levels.py), que torna os regimes comparáveis entre si.

Episódios "presos" (o relógio para quando o SERVICE falha por falta de
combustível) entram na média por padrão; ``--exclude-stuck`` os remove e o
número removido é impresso.  Saída: <run>/analysis/figures/curves_<metric>.png e .pdf
"""

import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALGO_ORDER = ["ia2c", "maa2c", "ippo", "idqn"]
ALGO_TITLE = {"ia2c": "IA2C", "maa2c": "MAA2C", "ippo": "IPPO", "idqn": "IDQN"}
LABEL = {"baseline": "Baseline", "context": "Context only", "reg": "Regularization only",
         "full": "IGPR", "full_fixed": "IGPR (fixed λ)", "reg_fixed": "Reg. (fixed λ)"}
COLOR = {"baseline": "#2b6cb0", "full": "#ed8936", "reg": "#38a169", "context": "#805ad5",
         "full_fixed": "#a0aec0", "reg_fixed": "#718096"}
REGIME = {0: "Normal", 1: "Peak", 2: "Adverse"}
REGIME_TINT = {0: "#ffffff", 1: "#fdf3dc", 2: "#fbe3e1"}   # background of Normal / Peak / Adverse blocks
# two-sided 95% Student-t quantiles for df = 1..30 (avoids a scipy dependency)
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
       2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
       2.052, 2.048, 2.045, 2.042]


def t95(n):
    return T95[n - 2] if 2 <= n <= 31 else 1.96


def load_runs(run_root, variants, metric, exclude_stuck, trap_len):
    refs = None
    if metric == "score":
        with open(os.path.join(ROOT, "analysis", "reference_levels.json")) as f:
            refs = json.load(f)
    runs, removed = {}, 0
    for cfg_path in glob.glob(os.path.join(run_root, "*", "seed_*", "config.json")):
        with open(cfg_path) as f:
            cfg = json.load(f)
        variant = cfg["variant"] + ("@" + cfg["tag"] if cfg.get("tag") else "")
        if variant not in variants:
            continue
        seed_dir = os.path.dirname(cfg_path)
        files = glob.glob(os.path.join(seed_dir, "env_episodes", "episodes_w*.csv"))
        if not files or not os.path.exists(os.path.join(seed_dir, "DONE")):
            continue
        ep = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).sort_values("step_start")
        if exclude_stuck:
            stuck = (ep["ep_len"] > trap_len) | (ep.get("capped", 0) > 0)
            removed += int(stuck.sum())
            ep = ep[~stuck]
        y = ep["return"].astype(float).values
        if metric == "score":
            r = refs[str(cfg.get("route_seed", cfg["seed"]))]["return"]
            lo = np.array([r[str(g)]["random"] for g in ep["regime_id"]])
            hi = np.array([r[str(g)]["oracle"] for g in ep["regime_id"]])
            y = (y - lo) / (hi - lo)
        runs.setdefault(cfg["algo"], {}).setdefault(variant, []).append(
            dict(seed=cfg["seed"], step=ep["step_start"].values, y=y,
                 switch=cfg["switch_every_steps"], total=cfg["stop_timesteps"]))
    return runs, removed


def seed_curve(run, bin_steps, smooth):
    """Mean of the episodes in each bin; moving average within each regime block only."""
    nb = int(math.ceil(run["total"] / bin_steps))
    idx = np.minimum((run["step"] // bin_steps).astype(int), nb - 1)
    sums, cnt = np.bincount(idx, run["y"], nb), np.bincount(idx, minlength=nb)
    curve = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan)
    curve = pd.Series(curve).ffill().values          # bins without an episode ending inside
    per_block = max(1, run["switch"] // bin_steps)
    out = np.empty_like(curve)
    for b0 in range(0, nb, per_block):
        seg = pd.Series(curve[b0:b0 + per_block])
        out[b0:b0 + per_block] = seg.rolling(smooth, min_periods=1).mean().values
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_root")
    ap.add_argument("--variants", nargs="+", default=["baseline", "full"])
    ap.add_argument("--algos", nargs="+", default=ALGO_ORDER)
    ap.add_argument("--metric", choices=["return", "score"], default="return")
    ap.add_argument("--band", choices=["ci95", "se", "std"], default="ci95")
    ap.add_argument("--bin", type=int, default=2000, help="passos por janela")
    ap.add_argument("--smooth", type=int, default=3, help="janelas na média móvel (dentro do bloco)")
    ap.add_argument("--exclude-stuck", action="store_true")
    ap.add_argument("--trap-len", type=int, default=1500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--per-algo", action="store_true", help="also save one figure per algorithm")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs, removed = load_runs(args.run_root, args.variants, args.metric, args.exclude_stuck, args.trap_len)
    algos = [a for a in args.algos if a in runs]
    if not algos:
        raise SystemExit("nenhuma run concluída encontrada em " + args.run_root)
    if args.exclude_stuck:
        print(f"episódios presos removidos: {removed}")

    ncol = 2 if len(algos) > 1 else 1
    nrow = int(math.ceil(len(algos) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 3.6 * nrow), sharex=True, squeeze=False)
    band_txt = {"ci95": "95% CI", "se": "±1 s.e.", "std": "±1 s.d."}[args.band]
    for k, algo in enumerate(algos):
        ax = axes[k // ncol][k % ncol]
        total = switch = None
        for v in args.variants:
            seeds = runs[algo].get(v, [])
            if not seeds:
                continue
            total, switch = seeds[0]["total"], seeds[0]["switch"]
            curves = np.vstack([seed_curve(r, args.bin, args.smooth) for r in seeds])
            n = curves.shape[0]
            mean = np.nanmean(curves, axis=0)
            sd = np.nanstd(curves, axis=0, ddof=1) if n > 1 else np.zeros_like(mean)
            half = {"ci95": t95(n) * sd / math.sqrt(n), "se": sd / math.sqrt(n), "std": sd}[args.band]
            x = (np.arange(len(mean)) + 0.5) * args.bin / 1000.0
            c = COLOR.get(v.split("@")[0], None)
            ax.plot(x, mean, color=c, lw=1.6, label=f"{LABEL.get(v, v)} (n={n})")
            ax.fill_between(x, mean - half, mean + half, color=c, alpha=0.22, lw=0)
        if total is None:
            continue
        ymin, ymax = ax.get_ylim()
        nblocks = int(math.ceil(total / switch))
        if nblocks <= 6:                               # few blocks: text labels on top
            ymax = ymax + 0.12 * (ymax - ymin)
        for b, s0 in enumerate(range(0, total, switch)):
            if s0 > 0:
                ax.axvline(s0 / 1000.0, color="#4a90b8", ls="--", lw=0.6, alpha=0.6)
            if nblocks <= 6:
                ax.text((s0 + switch / 2) / 1000.0, ymax - 0.03 * (ymax - ymin), REGIME[b % 3],
                        ha="center", va="top", fontsize=8)
            else:                                      # many blocks: tinted background per regime
                ax.axvspan(s0 / 1000.0, min(total, s0 + switch) / 1000.0, color=REGIME_TINT[b % 3],
                           alpha=1.0, lw=0, zorder=0)
        ax.set_ylim(ymin, ymax)
        ax.set_xlim(0, total / 1000.0)
        ax.set_title(ALGO_TITLE.get(algo, algo.upper()), fontsize=12)
        ax.grid(alpha=0.25, lw=0.5)
        if k % ncol == 0:
            ax.set_ylabel("Mean episode reward" if args.metric == "return" else "Normalized score")
        if k // ncol == nrow - 1:
            ax.set_xlabel("Training steps (×10³)")
    for k in range(len(algos), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    axes[0][0].legend(loc="lower right", fontsize=8, frameon=False)
    if any(int(math.ceil(r[0]["total"] / r[0]["switch"])) > 6 for a in algos for r in runs[a].values() if r):
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(facecolor=REGIME_TINT[g], edgecolor="#bbbbbb", label=REGIME[g]) for g in (0, 1, 2)],
                   loc="upper center", ncol=3, fontsize=9, frameon=False, title="Regime (background)",
                   title_fontsize=8, bbox_to_anchor=(0.5, 1.0))
        fig.subplots_adjust(top=0.9)
    fig.text(0.995, 0.005, f"line: mean over seeds; shaded: {band_txt}", ha="right", va="bottom",
             fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = args.out or os.path.join(args.run_root, "analysis", "figures")
    os.makedirs(out, exist_ok=True)
    name = f"curves_{args.metric}" + ("_" + "_".join(args.variants) if args.variants != ["baseline", "full"] else "")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=args.dpi)
    print("figura:", os.path.join(out, name + ".png"))
    if args.per_algo:                      # one panel per file, same style
        for k, algo in enumerate(algos):
            src = axes[k // ncol][k % ncol]
            f1, ax1 = plt.subplots(figsize=(6.2, 3.6))
            for line in src.get_lines():
                xd = np.asarray(line.get_xdata(), float)
                if line.get_label().startswith("_") and len(xd) == 2 and xd[0] == xd[1]:
                    ax1.axvline(xd[0], color=line.get_color(), ls="--", lw=0.6, alpha=0.6)
                    continue
                ax1.plot(line.get_xdata(), line.get_ydata(), color=line.get_color(), lw=1.6,
                         ls=line.get_linestyle(), label=line.get_label(), alpha=line.get_alpha())
            for coll in src.collections:
                for path in coll.get_paths():
                    v = path.vertices
                    ax1.fill(v[:, 0], v[:, 1], color=coll.get_facecolor()[0], lw=0,
                             zorder=coll.get_zorder())
            for patch in src.patches:            # regime background bands
                x0, w = patch.get_x(), patch.get_width()
                ax1.axvspan(x0, x0 + w, color=patch.get_facecolor(), lw=0, zorder=0)
            for t in src.texts:
                ax1.text(*t.get_position(), t.get_text(), ha="center", va="top", fontsize=8)
            ax1.set_xlim(src.get_xlim()); ax1.set_ylim(src.get_ylim())
            ax1.set_title(src.get_title(), fontsize=12)
            ax1.set_xlabel("Training steps (×10³)")
            ax1.set_ylabel(src.get_ylabel() or ("Mean episode reward" if args.metric == "return" else "Normalized score"))
            ax1.grid(alpha=0.25, lw=0.5)
            handles = [h for h in ax1.get_lines() if not h.get_label().startswith("_")]
            ax1.legend(handles=handles, loc="lower right", fontsize=8, frameon=False)
            f1.tight_layout()
            for ext in ("png", "pdf"):
                f1.savefig(os.path.join(out, f"{name}_{algo}.{ext}"), dpi=args.dpi)
            plt.close(f1)
            print("figura:", os.path.join(out, f"{name}_{algo}.png"))


if __name__ == "__main__":
    main()
