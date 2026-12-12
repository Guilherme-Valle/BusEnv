"""Reference levels for the normalised score (0 = random policy, 1 = best simple rule).

    python analysis/compute_reference_levels.py --seeds 0 1 2 3 4

For every route seed and every regime it runs, on the *same* BusEnvAdapter the
agents are trained on:

    random          uniform over {WAIT, MOVE, SERVICE}  (mean of --random-episodes)
    always_wait / always_move
    move_service_u  MOVE, SERVICE when uptime < u (u in a grid)
    move_wait_k     MOVE, but WAIT every k-th step

The environment is deterministic, so one episode per deterministic rule is enough.
Output (analysis/reference_levels.json):

    {route_seed: {metric: {regime: {"random": x, "oracle": best rule of that regime,
                                    "oracle_rule": name, "best_fixed": value of the single
                                    rule that is best on average over the regimes}}}}
    plus a "_room" entry: how far the best single rule is from each regime's best rule
    (the head-room a regime-adaptive policy has over a fixed one).
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from igpr.busenv_adapter import BusEnvAdapter, REGIME_NAMES  # noqa: E402

UPTIME_IDX = 4


def rules():
    out = {"always_wait": lambda o, t, rng: 0, "always_move": lambda o, t, rng: 1}
    for u in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98):
        out[f"move_service_u{u}"] = (lambda u: lambda o, t, rng: 2 if o[UPTIME_IDX] < u else 1)(u)
    for k in (2, 3, 5, 10):
        out[f"move_wait_{k}"] = (lambda k: lambda o, t, rng: 0 if t % k == k - 1 else 1)(k)
    return out


def run_episode(env, regime, policy, rng):
    env.schedule = "fixed"
    env.regime_for_next_episode = lambda: regime
    obs = env.reset()
    ret, n, t = 0.0, 0, 0
    while True:
        acts = {a: policy(o["obs"], t, rng) for a, o in obs.items()}
        obs, r, d, _ = env.step(acts)
        ret += sum(r.values())
        n += len(r)
        t += 1
        if d["__all__"]:
            return ret, ret / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--num-buses", type=int, default=5)
    ap.add_argument("--random-episodes", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "analysis", "reference_levels.json"))
    args = ap.parse_args()
    table = {}
    R = rules()
    for seed in args.seeds:
        env = BusEnvAdapter(dict(seed=seed, num_buses=args.num_buses))
        rng = np.random.default_rng(seed)
        res = {m: {} for m in ("return", "per_step")}       # metric -> regime -> rule -> value
        for g in REGIME_NAMES:
            vals = [run_episode(env, g, lambda o, t, rng: int(rng.integers(3)), rng)
                    for _ in range(args.random_episodes)]
            for i, m in enumerate(("return", "per_step")):
                res[m].setdefault(g, {})["random"] = float(np.mean([v[i] for v in vals]))
            for name, pol in R.items():
                v = run_episode(env, g, pol, rng)
                for i, m in enumerate(("return", "per_step")):
                    res[m][g][name] = float(v[i])
        table[str(seed)] = {}
        for m in res:
            norm = {name: [] for name in R}
            for g in REGIME_NAMES:
                best = max(R, key=lambda k: res[m][g][k])
                lo, hi = res[m][g]["random"], res[m][g][best]
                for name in R:
                    norm[name].append((res[m][g][name] - lo) / (hi - lo + 1e-12))
            fixed = max(R, key=lambda k: np.mean(norm[k]))
            table[str(seed)][m] = {
                str(g): {"random": res[m][g]["random"],
                         "oracle": max(res[m][g][k] for k in R),
                         "oracle_rule": max(R, key=lambda k: res[m][g][k]),
                         "best_fixed": res[m][g][fixed],
                         "rules": res[m][g]}
                for g in REGIME_NAMES}
            table[str(seed)][m]["_room"] = {"best_fixed_rule": fixed,
                                            "normalised_per_regime": [round(x, 4) for x in norm[fixed]]}
            print(f"seed {seed} [{m}] best single rule = {fixed}; normalised per regime "
                  f"(Normal, Peak, Adverse) = {np.round(norm[fixed], 3).tolist()}; per-regime best = "
                  + ", ".join(table[str(seed)][m][str(g)]["oracle_rule"] for g in REGIME_NAMES))
        env.close()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(table, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
