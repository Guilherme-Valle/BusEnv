"""Analysis of an IGPR ablation run (Tables 3/4 + figures).

    python analysis/analyze_igpr.py exp_results/igpr/<RUN_ID> [--bin 5000] [--refs analysis/reference_levels.json]

Inputs (written by src/pipelines/train_igpr.py):
    <run>/<algo>_<variant>/seed_<k>/config.json
    <run>/<algo>_<variant>/seed_<k>/env_episodes/episodes_w*.csv   (one row per episode, see igpr/busenv_adapter.py)
    <run>/<algo>_<variant>/seed_<k>/**/progress.csv                 (IGPR lambda etc.)

What is measured (all on the *normalised* score, see compute_reference_levels.py;
raw reward per step is used if no reference file is available):

    mean score        average over the whole run (online / anytime performance)
    reward drop       score(first W bins of a block) - score(last W bins of the previous block)
    recovery time     env steps after a switch until the score first reaches the block's
                      post-shift level minus 0.05 (censored at the block length)
    post-shift score  mean score over the second half of the block
    forgetting        score at the end of the previous visit to the same regime (3 blocks earlier)
                      minus score at the start of the current visit: how much of what was
                      learned for this regime was lost while training on the other two
                      (positive = forgot; lower is better).  forgetting_<Regime> per regime.
    trap_rate         share of episodes (after the 1st cycle) that got stuck: a service day
                      takes at most ~1100 env steps, so an episode longer than --trap-len
                      (or cut by the adapter's cap) is one where the clock stopped -- in
                      sunt_env a SERVICE without enough fuel returns -1 without advancing
                      time, and a near-deterministic policy repeats it
    trap_steps        share of env steps (after the 1st cycle) spent in stuck episodes
    post_median       median episode score after the 1st cycle (robust to stuck episodes)
    post_clean        mean episode score after the 1st cycle, stuck episodes excluded

Blocks of the first Normal/Peak/Adverse cycle are excluded from the adaptation
metrics (that is initial learning, not adaptation).  Every variant is compared
with the baseline *of the same seed* (paired), reporting the mean difference,
a 95% bootstrap CI and a sign-flip permutation p-value.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ORDER = ["baseline", "context", "reg", "full", "reg_fixed", "full_fixed"]
LABEL = {"baseline": "Baseline", "context": "Context only", "reg": "Regularization only",
         "full": "IGPR (full)", "reg_fixed": "Fixed-λ reg.", "full_fixed": "Context + fixed-λ"}
REGIME_NAMES = {0: "Normal", 1: "Peak", 2: "Adverse"}


def load_run(seed_dir, exclude_stuck=False, trap_len=1500):
    cfg = json.load(open(os.path.join(seed_dir, "config.json")))
    files = glob.glob(os.path.join(seed_dir, "env_episodes", "episodes_w*.csv"))
    if not files:
        return cfg, None, None
    ep = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if exclude_stuck:     # episodes whose clock stopped (see trap_rate) are left out
        ep = ep[~((ep["ep_len"] > trap_len) | (ep.get("capped", 0) > 0))]
    # one row per episode (whole fleet).  The regime is fixed at reset, so the
    # episode is placed at the step where it *started*.
    team = pd.DataFrame(dict(step=ep["step_start"], regime=ep["regime_id"], ret=ep["return"],
                             n=ep["agent_steps"], bd=ep["n_service"] / ep["agent_steps"].clip(lower=1),
                             ep_len=ep["ep_len"], capped=ep.get("capped", 0)))
    team["rps"] = team["ret"] / team["n"].clip(lower=1)
    prog = None
    pf = glob.glob(os.path.join(seed_dir, "**", "progress.csv"), recursive=True)
    if pf:
        prog = pd.read_csv(pf[0])
    return cfg, team.sort_values("step"), prog


def normalise(team, refs, route_seed, metric):
    team = team.copy()
    raw = team["ret"] if metric == "return" else team["rps"]
    r = refs.get(str(route_seed), {}).get(metric) if refs else None
    if r is None:
        team["score"] = raw
        return team, False
    lo = team["regime"].map(lambda g: r[str(g)]["random"])
    hi = team["regime"].map(lambda g: r[str(g)]["oracle"])
    team["score"] = (raw - lo) / (hi - lo)
    return team, True


def binned(team, bin_size, total, switch):
    edges = np.arange(0, total + bin_size, bin_size)
    team = team[team["step"] <= total]
    idx = np.clip(np.digitize(team["step"], edges) - 1, 0, len(edges) - 2)
    s = team.groupby(idx)["score"].mean()
    out = pd.Series(np.nan, index=np.arange(len(edges) - 1))
    out.loc[s.index] = s.values
    out = out.interpolate(limit_area="inside")     # no extrapolation past the last episode
    centers = edges[:-1] + bin_size / 2
    regime = ((centers // switch) % 3).astype(int)
    return centers, out.values, regime


def adaptation_metrics(centers, score, switch, bin_size, w_bins=2, tol=0.05):
    per_block = int(round(switch / bin_size))
    n_blocks = len(score) // per_block
    rows = []
    for b in range(3, n_blocks):          # skip the first cycle (initial learning)
        cur = score[b * per_block:(b + 1) * per_block]
        prev = score[(b - 1) * per_block:b * per_block]
        if len(cur) < per_block or np.isnan(cur).all():
            continue
        drop = np.nanmean(cur[:w_bins]) - np.nanmean(prev[-w_bins:])
        post = np.nanmean(cur[per_block // 2:])
        smooth = pd.Series(cur).rolling(2, min_periods=1).mean().values
        hit = np.where(smooth >= post - tol)[0]
        rec = (hit[0] + 1) * bin_size if len(hit) else per_block * bin_size
        same = score[(b - 3) * per_block:(b - 2) * per_block]     # previous visit to this regime
        forget = np.nanmean(same[-w_bins:]) - np.nanmean(cur[:w_bins]) if len(same) == per_block else np.nan
        rows.append(dict(block=b, regime=b % 3, drop=drop, recovery=rec, post=post, forgetting=forget))
    return pd.DataFrame(rows)


def paired_stats(diff, n_boot=10000, rng=np.random.default_rng(0)):
    diff = np.asarray(diff, float)
    diff = diff[~np.isnan(diff)]
    if len(diff) == 0:
        return np.nan, (np.nan, np.nan), np.nan
    boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    ci = (np.percentile(boots, 2.5), np.percentile(boots, 97.5))
    signs = rng.choice([-1, 1], size=(n_boot, len(diff)))
    perm = np.abs((signs * diff).mean(axis=1))
    p = (np.sum(perm >= abs(diff.mean())) + 1) / (n_boot + 1)
    return diff.mean(), ci, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--bin", type=int, default=None, help="bin size in env steps (default min(switch/10, 5000))")
    ap.add_argument("--metric", default="return", choices=["return", "per_step"],
                    help="fleet return per episode (one service day, default) or reward per agent-step")
    ap.add_argument("--trap-len", type=int, default=1500, help="episode length (env steps) counted as stuck")
    ap.add_argument("--include-partial", action="store_true", help="also use runs without a DONE marker")
    ap.add_argument("--exclude-stuck", action="store_true",
                    help="leave out stuck episodes (clock stopped) before computing the metrics")
    ap.add_argument("--out", default=None, help="output folder (default <run>/analysis)")
    ap.add_argument("--variants", nargs="+", default=None,
                    help="only these variants (default: all found), e.g. baseline context reg full")
    ap.add_argument("--refs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "reference_levels.json"))
    args = ap.parse_args()
    refs = json.load(open(args.refs)) if os.path.exists(args.refs) else None
    out_dir = args.out or os.path.join(args.run_dir, "analysis" if args.metric == "return" else "analysis_per_step")
    os.makedirs(out_dir, exist_ok=True)

    per_seed, curves, lambdas = [], {}, {}
    for d in sorted(glob.glob(os.path.join(args.run_dir, "*_*", "seed_*"))):
        if not args.include_partial and not os.path.exists(os.path.join(d, "DONE")):
            continue
        cfg, team, prog = load_run(d, args.exclude_stuck, args.trap_len)
        if team is None or team.empty:
            continue
        algo, seed = cfg["algo"], cfg["seed"]
        variant = cfg["variant"] + (f"@{cfg['tag']}" if cfg.get("tag") else "")
        if args.variants and variant not in args.variants:
            continue
        switch, total = cfg["switch_every_steps"], cfg["stop_timesteps"]
        if cfg.get("schedule", "steps") != "steps":
            print("skip (episode-clock run, blocks are not aligned in steps):", d)
            continue
        bin_size = args.bin or max(1000, min(5000, switch // 10))   # 5k passos (mesma resolução p/ blocos longos)
        team, normed = normalise(team, refs, cfg.get("route_seed", seed), args.metric)
        centers, score, regime = binned(team, bin_size, total, switch)
        curves.setdefault((algo, variant), []).append((centers, score, regime, switch))
        m = adaptation_metrics(centers, score, switch, bin_size)
        row = dict(algo=algo, variant=variant, seed=seed, mean_score=float(np.nanmean(score)),
                   late_score=float(np.nanmean(score[len(score) // 2:])),
                   service_share=float(team["bd"].mean()), normalised=normed)
        after = team[team["step"] >= 3 * switch]
        if len(after):
            stuck = (after["ep_len"] > args.trap_len) | (after["capped"] > 0)
            row.update(trap_rate=float(stuck.mean()),
                       trap_steps=float(after["ep_len"][stuck].sum() / max(1, after["ep_len"].sum())),
                       post_median=float(after["score"].median()),
                       post_clean=float(after["score"][~stuck].mean()) if (~stuck).any() else np.nan)
        if not m.empty:
            row.update(drop=m["drop"].mean(), recovery=m["recovery"].mean(), post=m["post"].mean(),
                       forgetting=m["forgetting"].mean())
            for g in (0, 1, 2):
                mg = m[m.regime == g]
                row[f"post_{REGIME_NAMES[g]}"] = mg["post"].mean() if len(mg) else np.nan
                row[f"forgetting_{REGIME_NAMES[g]}"] = mg["forgetting"].mean() if len(mg) else np.nan
        per_seed.append(row)
        if prog is not None:
            col = [c for c in prog.columns if c.endswith("policy_0/learner_stats/igpr_lambda")]
            if col:
                lambdas.setdefault((algo, variant), []).append(
                    (prog["timesteps_total"].values, prog[col[0]].values, switch))

    if not per_seed:
        print("no runs with episode logs found under", args.run_dir)
        return
    df = pd.DataFrame(per_seed)
    df.to_csv(os.path.join(out_dir, "per_seed_metrics.csv"), index=False)
    metrics = [c for c in ["mean_score", "late_score", "drop", "recovery", "post",
                           "post_Normal", "post_Peak", "post_Adverse", "forgetting", "forgetting_Normal",
                           "forgetting_Peak", "forgetting_Adverse", "post_median", "post_clean",
                           "trap_rate", "trap_steps", "service_share"] if c in df]

    lines = [f"# IGPR ablation — {os.path.basename(os.path.normpath(args.run_dir))}", "",
             f"Scores are {'normalised per regime (0 = random, 1 = best simple rule of that regime)' if df.normalised.all() else 'raw values'} (metric: {args.metric}); "
             "adaptation metrics exclude the first regime cycle. Δ = variant − baseline of the same seed "
             "(95% bootstrap CI, sign-flip permutation p).", ""]
    summary_rows = []
    for algo in sorted(df.algo.unique()):
        lines += [f"## {algo.upper()}", "", "| Variant | n | " + " | ".join(metrics) + " |",
                  "|---|---|" + "---|" * len(metrics)]
        base = df[(df.algo == algo) & (df.variant == "baseline")].set_index("seed")
        present = set(df[df.algo == algo].variant)
        for v in [x for x in ORDER if x in present] + sorted(present - set(ORDER)):
            sub = df[(df.algo == algo) & (df.variant == v)].set_index("seed")
            cells = []
            for mtr in metrics:
                mu, sd = sub[mtr].mean(), sub[mtr].std(ddof=1) if len(sub) > 1 else 0.0
                cell = f"{mu:.3f} ± {sd:.3f}" if mtr != "recovery" else f"{mu:,.0f} ± {sd:,.0f}"
                if v != "baseline" and len(base):
                    common = sub.index.intersection(base.index)
                    dmu, ci, p = paired_stats(sub.loc[common, mtr] - base.loc[common, mtr])
                    if not np.isnan(dmu):
                        fmt = "{:+.3f}" if mtr != "recovery" else "{:+,.0f}"
                        cell += f"<br>Δ {fmt.format(dmu)} [{fmt.format(ci[0])}, {fmt.format(ci[1])}] p={p:.3f}"
                        summary_rows.append(dict(algo=algo, variant=v, metric=mtr, delta=dmu,
                                                 ci_lo=ci[0], ci_hi=ci[1], p=p, n=len(common)))
                cells.append(cell)
            lines.append(f"| {LABEL.get(v, v)} | {len(sub)} | " + " | ".join(cells) + " |")
        lines.append("")
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    pd.DataFrame(summary_rows).to_csv(os.path.join(out_dir, "paired_deltas.csv"), index=False)
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:          # no / broken matplotlib: tables only
        print("figures skipped:", exc)
        return
    colors = {"baseline": "#2a6fdb", "context": "#e0a100", "reg": "#1f9e5a", "full": "#d9480f",
              "reg_fixed": "#7b4fd6", "full_fixed": "#868e96"}
    algos = sorted(df.algo.unique())
    fig, axes = plt.subplots(len(algos), 1, figsize=(12, 3.6 * len(algos)), squeeze=False)
    for ax, algo in zip(axes[:, 0], algos):
        sw, xmax = None, 0.0
        for v in ORDER:
            runs = curves.get((algo, v))
            if not runs:
                continue
            n = min(len(r[1]) for r in runs)
            if n == 0:
                continue
            x = runs[0][0][:n]
            y = np.vstack([r[1][:n] for r in runs])
            sw = runs[0][3]
            xmax = max(xmax, float(x[~np.isnan(np.nanmean(y, 0))].max(initial=0)) + x[0])
            mu, sd = np.nanmean(y, 0), np.nanstd(y, 0)
            ax.plot(x, mu, color=colors[v], label=f"{LABEL[v]} (n={len(runs)})", lw=1.6)
            ax.fill_between(x, mu - sd, mu + sd, color=colors[v], alpha=0.12, lw=0)
        if sw:
            ax.set_xlim(0, xmax)
            for b, s in enumerate(np.arange(0, xmax, sw)):
                ax.axvspan(s, s + sw, color=["#ffffff", "#f1f3f5", "#e9ecef"][b % 3], zorder=-1)
                ax.text(s + sw / 2, 1.0, REGIME_NAMES[b % 3], transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=8)
        ax.set_title(algo.upper(), pad=14)
        ax.set_ylabel("normalised score" if df.normalised.all() else "reward / agent-step")
        ax.legend(fontsize=8, ncol=3, loc="lower right")
    axes[-1, 0].set_xlabel("environment steps")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "curves.png"), dpi=160)

    if lambdas:
        fig, axes = plt.subplots(len(algos), 1, figsize=(12, 2.6 * len(algos)), squeeze=False)
        for ax, algo in zip(axes[:, 0], algos):
            for v in ORDER:
                for i, (t, lam, sw) in enumerate(lambdas.get((algo, v), [])):
                    if np.nanmax(lam) <= 0:
                        continue
                    ax.plot(t, lam, color=colors[v], alpha=0.6, lw=1, label=LABEL[v] if i == 0 else None)
                    for s in np.arange(sw, t.max(), sw):
                        ax.axvline(s, color="#adb5bd", lw=0.6, ls="--")
            ax.set_title(f"{algo.upper()} — λ_t (policy_0)")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "lambda.png"), dpi=140)
    print("figures + tables in", out_dir)


if __name__ == "__main__":
    main()
