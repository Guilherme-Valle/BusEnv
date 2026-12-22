"""Training-side adapter around the group's BusEnv (``src/envs/sunt_env.py``).

The environment file is used exactly as committed (``fa64447``: regimes of
Table 1 + ESCP context channel).  Everything below happens *outside* it, on the
training side, and only uses the environment's public constructor/reset/step:

1. **Routes drawn once per seed.**  ``sunt_env`` picks each bus route with the
   global ``random`` module on the first reset, so every run (and every Ray
   worker) used different routes.  Here the routes are drawn once per seed
   from ``real_routes.pkl`` (uniformly, like the env does) and cached in
   ``src/igpr/route_draws/`` -- every variant of a seed sees the same routes,
   and the 245 MB pickle is not loaded in every worker.
2. **Regime clock in environment steps.**  ``reset(options={"regime_id": r})``
   (the env's own API) is called with ``r = (steps_so_far // S) % 3``, so all
   algorithms see the same regime at the same point of their training budget.
   ``regime_schedule="episodes"`` keeps the env's own 50-episode clock.
   The switch happens at the first episode boundary after the threshold
   (episodes are never cut in the middle).
3. **Observation scaling.**  Two channels are raw in the env: node indices
   (0..2870) and future demand (0..11250).  They are mapped to [0, 1]
   (index / (N-1) and log1p(d) / log1p(d_max)).  The other channels, including
   the context channel, are passed through unchanged.
4. **Absorbing finished buses (MAA2C only).**  The env drops a bus from the
   episode when its day ends; MARLlib's centralized critic needs every agent in
   every step, so with ``absorb_done=True`` a finished bus keeps its last
   observation with reward 0 until the whole episode ends.
5. **Per-episode log.**  One CSV row per episode (regime, return, steps,
   action counts, mean context) written by the env instance that samples.
   The env's own per-step ``env_metrics_w*.csv`` is redirected to /dev/null
   (``keep_env_csv=True`` restores it).

The context channel is always present (``use_context=True``) so that all
ablation variants have the same input width and therefore the same initial
network for a given seed; variants that must not see it zero it inside the
model (``igpr.core.IGPRMixin.igpr_mask``).
"""

import contextlib
import csv
import json
import math
import os
import pickle
import random

import numpy as np
from gym.spaces import Box, Dict as GymDict

try:  # Ray is not needed for the helpers (reference levels, route draws)
    from ray.rllib.env.multi_agent_env import MultiAgentEnv
except ImportError:  # pragma: no cover
    MultiAgentEnv = object

import envs.sunt_env as sunt_env_module
from envs.sunt_env import parallel_env

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(sunt_env_module.__file__)))
OBS_DIR = os.path.join(SRC_DIR, "training_observation")
GRAPH_PATH = os.path.join(SRC_DIR, "viz", "graph_gtfs_fev_2024.gpickle")
ROUTE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "route_draws")
REGIME_NAMES = {0: "Normal", 1: "Peak", 2: "Adverse"}
NUM_REGIMES = 3
CONTEXT_DIM = 1

EPISODE_COLUMNS = ["worker_index", "episode", "step_start", "step_end", "ep_len", "agent_steps",
                   "regime_id", "return", "reward_per_agent_step", "n_wait", "n_move", "n_service",
                   "ctx_mean", "capped"]

_STATIC = None


def _load_pickle(name):
    with open(os.path.join(OBS_DIR, name), "rb") as f:
        return pickle.load(f)


def load_static():
    """Graph + per-node tables (everything except the routes), cached per process."""
    global _STATIC
    if _STATIC is None:
        with open(GRAPH_PATH, "rb") as f:
            graph = pickle.load(f)
        _STATIC = dict(
            network=graph,
            avg_travel_time_AB=_load_pickle("avg_travel_time_AB.pkl"),
            future_demand_at_B=_load_pickle("future_demand_at_B.pkl"),
            occupancy_rate=_load_pickle("occupancy_rate.pkl"),
            uptime_normalized=_load_pickle("uptime_normalized.pkl"),
        )
    return _STATIC


def route_file(route_seed, num_buses):
    return os.path.join(ROUTE_DIR, f"seed_{int(route_seed)}_buses_{int(num_buses)}.json")


def draw_routes(route_seed, num_buses=5, real_routes=None):
    """Return [[trip_id, [node, ...]], ...] for ``num_buses`` buses (cached on disk).

    Uniform draw over all trips of ``real_routes.pkl`` -- the same distribution
    ``sunt_env.reset`` uses (``random.choice(list(real_routes.items()))``), but
    with a private RNG so the draw depends on the seed only.
    """
    path = route_file(route_seed, num_buses)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    if real_routes is None:
        print(f"[busenv_adapter] drawing routes for seed {route_seed} (loads real_routes.pkl once)")
        real_routes = _load_pickle("real_routes.pkl")
    keys = sorted(k for k, p in real_routes.items() if len(p) >= 2)
    rng = random.Random(int(route_seed))
    out = []
    for _ in range(int(num_buses)):
        k = rng.choice(keys)
        out.append([str(k), [str(n) for n in real_routes[k]]])
    os.makedirs(ROUTE_DIR, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, path)
    return out


class BusEnvAdapter(MultiAgentEnv):
    """RLlib/MARLlib multi-agent env around ``sunt_env.parallel_env`` (see module doc)."""

    def __init__(self, env_config=None):
        cfg = dict(env_config or {})
        self.worker_index = int(getattr(env_config, "worker_index", cfg.get("worker_index", 0)) or 0)
        self.num_buses = int(cfg.get("num_buses", 5))
        self.seed_value = int(cfg.get("seed", 0))
        route_seed = cfg.get("route_seed")
        route_seed = self.seed_value if route_seed is None else int(route_seed)
        self.schedule = str(cfg.get("regime_schedule", "steps"))
        self.switch_steps = int(cfg.get("switch_every_steps", 50_000))
        self.switch_episodes = int(cfg.get("switch_every_episodes", cfg.get("regime_switch_every", 50)))
        self.absorb_done = bool(cfg.get("absorb_done", False))
        self.normalize_obs = bool(cfg.get("normalize_obs", True))
        self.max_episode_steps = int(cfg.get("max_episode_steps", 5000))
        self.episode_log = cfg.get("episode_log") or ""
        self._null = open(os.devnull, "w")

        routes = cfg.get("routes") or draw_routes(route_seed, self.num_buses)
        static = load_static()
        real_routes = {tid: list(path) for tid, path in routes}

        # The env writes a CSV header into the cwd on construction; remove it
        # again if it was created only by us.
        csv_name = f"env_metrics_w{self.worker_index}.csv"
        existed = os.path.exists(csv_name)
        random.seed(self.seed_value)   # the env draws its service-center node with `random`
        with contextlib.redirect_stdout(self._null):
            self.env = parallel_env(
                actions_amount=3,
                max_steps=int(cfg.get("max_steps", 1_000_000)),
                num_agents=self.num_buses,
                real_routes=real_routes,
                worker_index=self.worker_index,
                num_workers=1,
                regime_switch_every=self.switch_episodes,
                use_context=True,
                **static,
            )
        if not cfg.get("keep_env_csv", False):
            self.env.metrics_file = os.devnull
            if not existed and os.path.exists(csv_name) and os.path.getsize(csv_name) < 512:
                try:
                    os.remove(csv_name)
                except OSError:
                    pass
        # fixed bus -> route assignment (the env keeps agent_routes across resets)
        self.env.agent_routes = {a: real_routes[tid] for a, (tid, _) in zip(self.env.possible_agents, routes)}
        self.routes = routes

        self.agents = list(self.env.possible_agents)
        self.num_agents = len(self.agents)
        n_nodes = max(2, len(self.env.node_to_idx))
        self._idx_scale = 1.0 / (n_nodes - 1)
        fd = [float(v) for v in static["future_demand_at_B"].values()] or [1.0]
        self._fd_scale = 1.0 / math.log1p(max(1.0, max(fd)))
        raw_space = self.env.observation_space(self.agents[0])
        dim = raw_space.shape[0]
        assert dim == 9, f"expected 8 channels + context, got {dim}"
        if self.normalize_obs:
            high = np.ones(dim, dtype=np.float32)
            high[-1] = raw_space.high[-1]
            box = Box(low=np.zeros(dim, dtype=np.float32), high=high, dtype=np.float32)
        else:
            box = raw_space
        self.observation_space = GymDict({"obs": box})
        self.action_space = self.env.action_space(self.agents[0])
        self.context_dim = CONTEXT_DIM

        # Training in segments (train_igpr.py --segment-steps): a new process continues
        # the regime clock and the episode numbering where the previous segment stopped.
        self.total_steps = int(cfg.get("start_steps", 0))
        self.episode_idx = int(cfg.get("start_episode", 0))
        self._writer = None
        self._log_f = None
        self._ep = None
        self._last_obs = {}
        self._finished = set()

    # ------------------------------------------------------------------ helpers
    def _scale(self, o):
        o = np.asarray(o, dtype=np.float32).copy()
        if self.normalize_obs:
            o[3] = math.log1p(max(0.0, float(o[3]))) * self._fd_scale
            o[6] *= self._idx_scale
            o[7] *= self._idx_scale
            o[:8] = np.clip(o[:8], 0.0, 1.0)
        return o

    def regime_for_next_episode(self):
        if self.schedule == "steps":
            return int((self.total_steps // self.switch_steps) % NUM_REGIMES)
        return None   # env's own episode clock

    def _log_episode(self, capped):
        if not self.episode_log or self._ep is None:
            return
        if self._writer is None:
            os.makedirs(self.episode_log, exist_ok=True)
            path = os.path.join(self.episode_log, f"episodes_w{self.worker_index}.csv")
            new = not os.path.exists(path)
            self._log_f = open(path, "a", newline="")
            self._writer = csv.writer(self._log_f)
            if new:
                self._writer.writerow(EPISODE_COLUMNS)
        e = self._ep
        n = max(1, e["agent_steps"])
        self._writer.writerow([self.worker_index, self.episode_idx, e["step_start"], self.total_steps,
                               e["ep_len"], e["agent_steps"], e["regime"], round(e["ret"], 6),
                               round(e["ret"] / n, 6), e["acts"][0], e["acts"][1], e["acts"][2],
                               round(e["ctx"] / n, 6), int(capped)])
        self._log_f.flush()

    # ------------------------------------------------------------------ API
    def seed(self, seed=None):
        return [seed]

    def reset(self):
        regime = self.regime_for_next_episode()
        opts = None if regime is None else {"regime_id": regime}
        with contextlib.redirect_stdout(self._null):
            obs = self.env.reset(options=opts)
        self.episode_idx += 1
        self._ep = dict(step_start=self.total_steps, ep_len=0, agent_steps=0, ret=0.0,
                        acts=[0, 0, 0], ctx=0.0, regime=int(self.env.current_regime))
        self._finished = set()
        out = {}
        for a, o in obs.items():
            so = self._scale(o)
            self._last_obs[a] = so
            out[a] = {"obs": so}
        return out

    def step(self, action_dict):
        acts = {a: int(action_dict[a]) for a in self.env.agents if a in action_dict}
        if not acts:      # nothing alive (should not happen): close the episode
            return self._close_all({}, {}, {}, capped=True)
        with contextlib.redirect_stdout(self._null):
            o, r, d, info = self.env.step(acts)
        self.total_steps += 1
        e = self._ep
        e["ep_len"] += 1
        for a, act in acts.items():
            e["acts"][act if 0 <= act < 3 else 0] += 1
        obs, rew, dones, infos = {}, {}, {}, {}
        for a, ob in o.items():
            so = self._scale(ob)
            self._last_obs[a] = so
            obs[a] = {"obs": so}
            rew[a] = float(r.get(a, 0.0))
            dones[a] = bool(d.get(a, False))
            infos[a] = dict(info.get(a, {}))
            infos[a]["regime_id"] = e["regime"]
            e["ret"] += rew[a]
            e["agent_steps"] += 1
            e["ctx"] += float(ob[-1])
        all_done = bool(d.get("__all__", False)) or not self.env.agents
        capped = (not all_done) and e["ep_len"] >= self.max_episode_steps
        if all_done or capped:
            return self._close_all(obs, rew, infos, capped=capped)
        if self.absorb_done:
            for a in list(dones):
                if dones[a]:
                    self._finished.add(a)
                    dones[a] = False
            for a in self._finished:
                if a not in obs:
                    obs[a] = {"obs": self._last_obs[a]}
                    rew[a] = 0.0
                    dones[a] = False
                    infos[a] = {"regime_id": e["regime"], "absorbing": True}
        dones["__all__"] = False
        return obs, rew, dones, infos

    def _close_all(self, obs, rew, infos, capped):
        e = self._ep
        for a in (self.agents if self.absorb_done else list(obs)):
            if a not in obs:
                obs[a] = {"obs": self._last_obs[a]}
                rew[a] = 0.0
                infos[a] = {"regime_id": e["regime"], "absorbing": True}
        dones = {a: True for a in obs}
        dones["__all__"] = True
        self._log_episode(capped)
        return obs, rew, dones, infos

    def close(self):
        if self._log_f is not None:
            self._log_f.close()
            self._log_f, self._writer = None, None

    def get_env_info(self):
        return {
            "space_obs": self.observation_space,
            "space_act": self.action_space,
            "num_agents": self.num_agents,
            "episode_limit": self.max_episode_steps,
            "agent_id": self.agents,
            "share_observation_space": self.observation_space,
            "policy_mapping_info": {
                "sunt_bus": {
                    "all_agents_one_policy": True,
                    "one_agent_one_policy": True,
                    "team_prefix": ("agent_",),
                },
            },
        }


def _main():
    import argparse
    p = argparse.ArgumentParser(description="Pre-draw the bus routes of the given seeds.")
    p.add_argument("--draw-routes", type=int, nargs="+", required=True)
    p.add_argument("--num-buses", type=int, default=5)
    a = p.parse_args()
    todo = [s for s in a.draw_routes if not os.path.exists(route_file(s, a.num_buses))]
    rr = _load_pickle("real_routes.pkl") if todo else None
    for s in a.draw_routes:
        routes = draw_routes(s, a.num_buses, real_routes=rr)
        print(f"seed {s}: " + ", ".join(f"{tid} ({len(p)} stops)" for tid, p in routes))


if __name__ == "__main__":
    _main()
