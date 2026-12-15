"""Figuras e tabela para slides, no estilo dos slides de continual learning do grupo.

    python analysis/plot_slides.py exp_results/igpr/final_900k
    python analysis/plot_slides.py exp_results/igpr/final_900k --metric score   # -> slides/score/

Gera em <run>/analysis/slides/:
    curve_<algo>.png              baseline × IGPR, recompensa média por episódio
    curve_ablation_<algo>.png     baseline, context only, regularization only, IGPR
    pair_ia2c_maa2c.png, pair_ippo_idqn.png   (dois painéis lado a lado, um por slide)
    table_post_shift.png / .csv   escore normalizado pós-troca (média ± desvio-padrão, 8 seeds)
    table_forgetting.png / .csv   esquecimento (média ± desvio-padrão)

Curvas: média entre seeds, faixa = IC 95% da média, suavização dentro de cada
bloco de regime; episódios presos (relógio parado) excluídos.
"""

import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALGOS = ["ia2c", "maa2c", "ippo", "idqn"]
TITLE = {"ia2c": "IA2C", "maa2c": "MAA2C", "ippo": "IPPO", "idqn": "IDQN"}
LABEL = {"baseline": "Baseline", "context": "Context only", "reg": "Reg. only", "full": "IGPR"}
COLOR = {"baseline": "#F0A030", "context": "#33C3E0", "reg": "#3AA655", "full": "#E0303A"}
TINT = {0: "#FFFFFF", 1: "#FBF1DC", 2: "#F9E1E0"}
REGIME = {0: "Normal", 1: "Peak", 2: "Adverse"}
METRIC = "return"
REF = json.load(open(os.path.join(ROOT, "analysis", "reference_levels.json")))
YLABEL = {"return": "Average Reward", "score": "Normalized Score"}
T95 = {8: 2.365, 7: 2.447, 6: 2.571, 5: 2.776, 4: 3.182, 3: 4.303}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10,
                         "axes.titleweight": "bold", "axes.titlesize": 12, "axes.linewidth": 0.8})
    return plt


def load(run, algo, variant, trap_len=1500):
    out = []
    for d in sorted(glob.glob(os.path.join(run, f"{algo}_{variant}", "seed_*"))):
        if not os.path.exists(os.path.join(d, "DONE")):
            continue
        cfg = json.load(open(os.path.join(d, "config.json")))
        ep = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(d, "env_episodes", "*.csv"))])
        ep = ep[~((ep["ep_len"] > trap_len) | (ep["capped"] > 0))].sort_values("step_start")
        y = ep["return"].values.astype(float)
        if METRIC == "score":
            ref = REF[str(cfg.get("route_seed", cfg["seed"]))]["return"]
            lo = ep["regime_id"].map(lambda g: ref[str(int(g))]["random"]).values
            hi = ep["regime_id"].map(lambda g: ref[str(int(g))]["oracle"]).values
            y = (y - lo) / (hi - lo)
        out.append(dict(step=ep["step_start"].values, y=y,
                        switch=cfg["switch_every_steps"], total=cfg["stop_timesteps"]))
    return out


def curve(r, bin_steps=2000, smooth=3):
    nb = int(math.ceil(r["total"] / bin_steps))
    idx = np.minimum((r["step"] // bin_steps).astype(int), nb - 1)
    s, c = np.bincount(idx, r["y"], nb), np.bincount(idx, minlength=nb)
    y = pd.Series(np.where(c > 0, s / np.maximum(c, 1), np.nan)).ffill().values
    pb = r["switch"] // bin_steps
    out = np.empty_like(y)
    for b in range(0, nb, pb):
        out[b:b + pb] = pd.Series(y[b:b + pb]).rolling(smooth, min_periods=1).mean().values
    return out


def panel(ax, run, algo, variants, bin_steps=2000):
    total = switch = None
    for v in variants:
        rs = load(run, algo, v)
        if not rs:
            continue
        total, switch = rs[0]["total"], rs[0]["switch"]
        cs = np.vstack([curve(r, bin_steps) for r in rs])
        n = len(rs)
        m = np.nanmean(cs, 0)
        h = T95.get(n, 1.96) * np.nanstd(cs, 0, ddof=1) / math.sqrt(n)
        x = (np.arange(len(m)) + 0.5) * bin_steps
        ax.plot(x, m, color=COLOR[v], lw=1.4, label=LABEL[v], zorder=3)
        ax.fill_between(x, m - h, m + h, color=COLOR[v], alpha=0.25, lw=0, zorder=2)
    for b, s0 in enumerate(range(0, total, switch)):
        ax.axvspan(s0, s0 + switch, color=TINT[b % 3], lw=0, zorder=0)
        if s0 > 0:
            ax.axvline(s0, color="#999999", lw=0.5 if b % 3 else 0.9, ls=":" if b % 3 else "--", zorder=1)
    ymin, ymax = ax.get_ylim()
    if METRIC == "score":  # faixas de IC muito largas (poucos episódios presos) não devem esmagar o eixo
        ymin, ymax = max(ymin, -0.05), min(ymax, 1.12)
    cyc = 3 * switch
    for k, c0 in enumerate(range(0, total, cyc)):
        ax.text((c0 + cyc / 2) / total, 1.01, f"Cycle {k + 1}", ha="center", va="bottom", fontsize=7,
                transform=ax.transAxes)
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(0, total)
    ticks = list(range(0, total + 1, switch if total // switch <= 8 else cyc))   # blocos longos: 1 tick por regime
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0"] + [f"{t / 1e6:g}M" if t % 1_000_000 == 0 else f"{t // 1000}K" for t in ticks[1:]],
                       fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", alpha=0.3, lw=0.5)
    ax.set_xlabel("Environment Steps", fontweight="bold", fontsize=9)
    ax.set_ylabel(YLABEL[METRIC], fontweight="bold", fontsize=9)
    ax.set_title(f"{TITLE[algo]} - Continual Learning Curve", pad=40)


def legend(ax, variants):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLOR[v], lw=1.6, label=LABEL[v]) for v in variants]
    h += [Patch(facecolor=TINT[g], edgecolor="#bbbbbb", lw=0.5, label=REGIME[g]) for g in (0, 1, 2)]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=len(h), fontsize=7.5,
              frameon=True, fancybox=False, edgecolor="#cccccc", handlelength=1.6, columnspacing=1.0)


def table(run, metric, fname, title, higher_better=True):
    plt = style()
    d = pd.read_csv(os.path.join(run, "analysis", "sem_presos", "per_seed_metrics.csv"))
    if metric not in d.columns:
        print(f"tabela {fname}: métrica '{metric}' ausente (runs curtas demais?); pulando")
        return
    cols = [v for v in ["baseline", "context", "reg", "full"] if (d.variant == v).any()]
    rows, cells, best = [], [], []
    for a in [al for al in ALGOS if (d.algo == al).any()]:
        stats = {v: d[(d.algo == a) & (d.variant == v)][metric] for v in cols}
        means = {v: stats[v].mean() for v in cols}
        bv = max(means, key=means.get) if higher_better else min(means, key=means.get)
        rows.append(dict(Architecture=TITLE[a], **{LABEL[v]: f"{means[v]:.3f} ± {stats[v].std(ddof=1):.3f}" for v in cols}))
        cells.append([TITLE[a]] + [f"{means[v]:.3f} ± {stats[v].std(ddof=1):.3f}" for v in cols])
        best.append(cols.index(bv) + 1)
    pd.DataFrame(rows).to_csv(os.path.join(run, "analysis", "slides", fname + ".csv"), index=False)
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    ax.axis("off")
    header = ["Architecture"] + [LABEL[v] for v in cols]
    xs = [0.02, 0.24, 0.43, 0.62, 0.81]
    y0, dy = 0.80, 0.15
    for x, h in zip(xs, header):
        ax.text(x, y0, h, fontweight="bold", fontsize=11, ha="left", va="center", transform=ax.transAxes)
    for k, (r, b) in enumerate(zip(cells, best)):
        y = y0 - (k + 1) * dy - 0.03
        for j, (x, c) in enumerate(zip(xs, r)):
            ax.text(x, y, c, fontsize=10.5, ha="left", va="center", transform=ax.transAxes,
                    fontweight="bold" if j == b else "normal")
    for yy, lw in ((y0 + 0.09, 1.4), (y0 - 0.09, 0.8), (y0 - (len(cells) + 0.5) * dy - 0.05, 1.4)):
        ax.plot([0.01, 0.99], [yy, yy], color="black", lw=lw, transform=ax.transAxes, clip_on=False)
    ax.set_title(title, fontsize=10, pad=2)
    fig.savefig(os.path.join(run, "analysis", "slides", fname + ".png"), dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--metric", choices=["return", "score"], default="return",
                    help="return = recompensa bruta; score = escore normalizado por regime (0 = aleatório, 1 = melhor regra)")
    a = ap.parse_args()
    global METRIC
    METRIC = a.metric
    out = os.path.join(a.run, "analysis", "slides") + ("" if METRIC == "return" else "/score")
    os.makedirs(out, exist_ok=True)
    plt = style()
    algos = [al for al in ALGOS if glob.glob(os.path.join(a.run, f"{al}_baseline", "seed_*", "DONE"))]
    for algo in algos:
        for name, vs in (("curve", ["baseline", "full"]), ("curve_ablation", ["baseline", "context", "reg", "full"])):
            fig, ax = plt.subplots(figsize=(6.4, 3.4))
            panel(ax, a.run, algo, vs)
            legend(ax, vs)
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"{name}_{algo}.png"), dpi=250)
            plt.close(fig)
    for pair in (("ia2c", "maa2c"), ("ippo", "idqn")):
        if not all(al in algos for al in pair):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.6))
        for ax, algo in zip(axes, pair):
            panel(ax, a.run, algo, ["baseline", "full"])
            legend(ax, ["baseline", "full"])
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"pair_{pair[0]}_{pair[1]}.png"), dpi=250)
        plt.close(fig)
    if METRIC != "return":
        print("ok:", out)
        return
    table(a.run, "post", "table_post_shift",
          "Post-shift normalized score (mean ± std, 8 seeds; 0 = random, 1 = best simple rule)")
    table(a.run, "forgetting", "table_forgetting",
          "Forgetting of previously visited regimes (mean ± std, 8 seeds; lower is better)", higher_better=False)
    print("ok:", out)


if __name__ == "__main__":
    main()
