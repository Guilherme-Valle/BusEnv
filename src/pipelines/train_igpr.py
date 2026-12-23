"""Single entry point for the IGPR ablation on the group's BusEnv.

    python src/pipelines/train_igpr.py --algo ia2c --variant full --seed 0

The environment is ``src/envs/sunt_env.py`` exactly as committed; the
training-side adapter (route draw per seed, regime clock in env steps,
observation scaling, per-episode log) is ``src/igpr/busenv_adapter.py``.

Equal budget for every algorithm / variant / seed: training stops at
``--stop-timesteps`` environment steps and the regime changes every
``--switch-every-steps`` environment steps (Normal -> Peak -> Adverse -> ...),
so every run sees the same regimes at the same points of its budget.
``--schedule episodes`` restores the env's own clock (every 50 episodes).

Variants (the obs width is the same for all of them, so a seed gives the same
network initialisation in every variant):

    baseline    policy/critic do not see the context, no regulariser
    context     context visible, no regulariser                    ("Context only")
    reg         context hidden, IGPR adaptive regulariser           ("Regularization only")
    full        context visible + IGPR adaptive regulariser         ("IGPR")
    reg_fixed   context hidden, constant lambda = lambda_max        (control: is adaptivity needed?)
    full_fixed  context visible, constant lambda

All RLlib hyper-parameters are applied by intercepting ``tune.run`` so they
are guaranteed to reach the trainer (MARLlib silently ignores top-level keys
such as ``lr``/``entropy_coeff``/``clip_param`` passed to ``algo.fit`` and
reads them from its yaml instead).

Training in segments (``--segment-steps N``, used by run_igpr_final.py):
each call trains one segment of N environment steps and exits.  At the end of
the segment the complete training state is saved in ``<run>/checkpoint/``
(network weights and buffers -- IGPR anchor, detector window and EMA live in
the model buffers --, optimizer and exploration state, DQN target network and
replay buffer, RLlib step counters, IGPR per-policy accumulators, the env's
regime clock and episode counter, Python/NumPy/PyTorch RNG states).  The next
call loads it and continues; logs written after the last checkpoint (by a
segment that was interrupted) are truncated first, so nothing is counted twice.
The episode running at a segment boundary is cut (not logged); everything else
is the same training as in one process.
"""

import argparse
import csv
import json
import os
import pickle
import random
import sys
import time

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

ENV_YAML = os.path.join(SRC, "igpr", "sunt_bus_igpr.yaml")

VARIANTS = {
    "baseline": dict(ctx=False, reg=False, mode="adaptive"),
    "context": dict(ctx=True, reg=False, mode="adaptive"),
    "reg": dict(ctx=False, reg=True, mode="adaptive"),
    "full": dict(ctx=True, reg=True, mode="adaptive"),
    "reg_fixed": dict(ctx=False, reg=True, mode="fixed"),
    "full_fixed": dict(ctx=True, reg=True, mode="fixed"),
}

# Per-algorithm RLlib settings actually used (documented in the paper's Table 2).
ALGO_DEFAULTS = {
    "ia2c": dict(lr=5e-4, entropy_coeff=0.01, vf_loss_coeff=0.5, gamma=0.99, lambda_=0.95,
                 train_batch_size=1000, rollout_fragment_length=100, grad_clip=40.0),
    # IPPO: entropy_coeff 0.03 (was 0.01).  With 0.01 the policy became deterministic (entropy ~0)
    # and got stuck repeating a SERVICE that fails without enough fuel (sunt_env returns -1 and
    # does not advance the clock); 0.03 keeps it stochastic (validated on ippo/context/seed 1).
    "ippo": dict(lr=3e-4, entropy_coeff=0.03, vf_loss_coeff=0.5, gamma=0.99, lambda_=0.95,
                 train_batch_size=2000, rollout_fragment_length=200, sgd_minibatch_size=256,
                 num_sgd_iter=5, clip_param=0.2, vf_clip_param=10.0, kl_coeff=0.0, grad_clip=0.5),
    # MAA2C: same A2C update and settings as IA2C, with a centralized critic (MARLlib)
    "maa2c": dict(lr=5e-4, entropy_coeff=0.01, vf_loss_coeff=0.5, gamma=0.99, lambda_=0.95,
                  train_batch_size=1000, rollout_fragment_length=100, grad_clip=40.0),
    "idqn": dict(lr=5e-4, gamma=0.99, train_batch_size=64, rollout_fragment_length=4,
                 buffer_size=20_000, learning_starts=2_000, target_network_update_freq=1_000,
                 epsilon_timesteps=50_000, final_epsilon=0.05, timesteps_per_iteration=1_000),
}

IGPR_ALGO_DEFAULTS = {   # lambda_max is per sample (see policies.SUM_REDUCED)
    "ia2c": dict(lambda_max=1.0, anchor_every=20),
    "ippo": dict(lambda_max=1.0, anchor_every=10),
    "maa2c": dict(lambda_max=1.0, anchor_every=20),
    # IDQN: one detector observation per 250 replay batches (= 1000 env steps, like IA2C),
    # context from freshly sampled transitions; anchor_every counts observations.
    "idqn": dict(lambda_max=1.0, anchor_every=20, observe_every=250),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", required=True, choices=list(ALGO_DEFAULTS))
    p.add_argument("--variant", required=True, choices=list(VARIANTS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--route-seed", type=int, default=None, help="default: same as --seed")
    p.add_argument("--stop-timesteps", type=int, default=900_000)
    p.add_argument("--schedule", default="steps", choices=["steps", "episodes"])
    p.add_argument("--switch-every-steps", type=int, default=50_000)
    p.add_argument("--switch-every-episodes", type=int, default=50)
    p.add_argument("--num-buses", type=int, default=5)
    p.add_argument("--out", default="exp_results/igpr")
    p.add_argument("--run-id", default="default")
    p.add_argument("--tag", default="", help="suffix for the run directory / variant label (calibration sweeps)")
    p.add_argument("--local-mode", action="store_true")
    p.add_argument("--checkpoint-freq", type=int, default=0)
    p.add_argument("--keep-env-csv", action="store_true", help="keep the env's per-step env_metrics_w*.csv")
    # IGPR knobs
    p.add_argument("--lambda-max", type=float, default=None)
    p.add_argument("--lambda-min", type=float, default=0.0)
    p.add_argument("--k", type=float, default=3.0)
    p.add_argument("--omega-c", type=float, default=1.0)
    p.add_argument("--anchor-every", type=int, default=None)
    p.add_argument("--observe-every", type=int, default=None)
    p.add_argument("--tau-c", type=float, default=0.1)
    p.add_argument("--ctx-scale", type=float, default=0.25)
    p.add_argument("--penalty", default="l2", choices=["l2", "kl"],
                   help="l2: weights (paper); kl: behaviour (policy KL / relative Q change)")
    p.add_argument("--penalty-scale", default=None, choices=["absolute", "relative"],
                   help="default: absolute for l2, relative for kl")
    p.add_argument("--anchor-mode", default="snapshot", choices=["snapshot", "ema"])
    p.add_argument("--anchor-beta", type=float, default=0.05)
    p.add_argument("--learner-signal", default="cv", choices=["cv", "var"])
    p.add_argument("--env-signal", default="delta", choices=["delta", "level"])
    p.add_argument("--set", nargs="*", default=[], help="extra RLlib overrides key=value (json values)")
    p.add_argument("--segment-steps", type=int, default=0,
                   help="train one segment of this many env steps, save the full state and exit "
                        "(0 = whole run in one process, as before)")
    return p.parse_args()


# ----------------------------------------------------------------------------- segments
CKPT_STATE, CKPT_META = "state.pkl", "meta.json"


def read_checkpoint_meta(run_dir):
    try:
        with open(os.path.join(run_dir, "checkpoint", CKPT_META)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _rewrite_csv(path, keep):
    """Keep only the rows for which keep(row_dict) is True (atomic rewrite)."""
    if not os.path.exists(path):
        return 0
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        fields, rows = r.fieldnames, list(r)
    kept = [row for row in rows if keep(row)]
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(kept)
    os.replace(tmp, path)
    return len(rows) - len(kept)


def truncate_after_checkpoint(run_dir, name, meta):
    """Drop log rows written after the checkpoint by a segment that did not finish."""
    env_steps, steps = int(meta["env_steps"]), int(meta["timesteps_total"])
    dropped = 0
    for f in os.listdir(os.path.join(run_dir, "env_episodes")) if os.path.isdir(os.path.join(run_dir, "env_episodes")) else []:
        if f.endswith(".csv"):
            dropped += _rewrite_csv(os.path.join(run_dir, "env_episodes", f),
                                    lambda row: int(float(row["step_end"])) <= env_steps)
    dropped_p = _rewrite_csv(os.path.join(run_dir, name, "progress.csv"),
                             lambda row: int(float(row.get("timesteps_total") or 0)) <= steps)
    if dropped or dropped_p:
        print(f"[train_igpr] descartados {dropped} episódios e {dropped_p} relatórios posteriores ao checkpoint")


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "/"))
        elif isinstance(v, (bool, int, float, str)) or v is None:
            out[key] = v
        else:
            try:
                import numpy as np
                if isinstance(v, np.generic):
                    out[key] = v.item()
            except Exception:
                pass
    return out


class ProgressCSV:
    """progress.csv with the scalar results of every iteration (all segments in one file)."""

    def __init__(self, path):
        self.path, self.fields = path, None
        if os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path, newline="") as f:
                self.fields = next(csv.reader(f), None)

    def write(self, result):
        row = _flatten({k: v for k, v in result.items() if k != "config"})
        new = self.fields is None
        if new:
            self.fields = list(row)
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


def _policies(trainer):
    return dict(trainer.workers.local_worker().foreach_policy(lambda p, pid: (pid, p)))


def _env_counters(trainer):
    """(total_steps, episode_idx) of the env that samples and logs episodes."""
    def probe(w):
        return w.foreach_env(lambda e: (getattr(e, "total_steps", None), getattr(e, "episode_idx", None),
                                        bool(getattr(e, "episode_log", ""))))
    found = [x for lst in trainer.workers.foreach_worker(probe) for x in lst if x[0] is not None]
    logging = [x for x in found if x[2]] or found
    if not logging:
        raise RuntimeError("no BusEnvAdapter found in the rollout workers")
    best = max(logging, key=lambda x: x[0])
    return int(best[0]), int(best[1])


POLICY_ATTRS = ("_igpr_err_acc", "_igpr_fresh_ctx", "_igpr_loss_scale")


def state_fingerprint(trainer):
    """Small numeric summary of the training state, saved with the checkpoint and
    compared after loading it (integrity check of the restore)."""
    import torch
    fp = {}
    for pid, p in sorted(_policies(trainer).items()):
        sd = p.model.state_dict()
        fp[f"{pid}/model"] = round(float(sum(v.double().abs().sum() for v in sd.values() if v.is_floating_point())), 6)
        fp[f"{pid}/igpr"] = round(float(sum(v.double().abs().sum() for k, v in sd.items()
                                            if k.startswith("igpr") and v.is_floating_point())), 6)
        fp[f"{pid}/target"] = round(float(sum(v.double().abs().sum() for t in getattr(p, "target_models", {}).values()
                                              for v in t.state_dict().values() if v.is_floating_point())), 6)
        opt = 0.0
        for o in p._optimizers:
            for s in o.state_dict()["state"].values():
                for v in s.values():
                    opt += float(v.double().abs().sum()) if torch.is_tensor(v) else float(v)
        fp[f"{pid}/optim"] = round(opt, 6)
        fp[f"{pid}/global_timestep"] = int(p.global_timestep)
        fp[f"{pid}/attrs"] = repr({k: p.__dict__.get(k) for k in POLICY_ATTRS})
    buf = getattr(trainer, "local_replay_buffer", None)
    if buf is not None:
        fp["replay_added"] = int(buf.num_added)
        for pid, b in sorted(buf.replay_buffers.items()):
            fp[f"replay/{pid}"] = [len(b._storage), int(b._next_idx),
                                   round(float(sum(float(s["rewards"].sum()) for s in b._storage)), 4)]
    counters = trainer.train_exec_impl.shared_metrics.get().counters
    fp["counters"] = {k: int(v) for k, v in sorted(counters.items())}
    return fp


def save_checkpoint(trainer, run_dir, steps, total):
    import numpy as np
    import torch
    env_steps, env_episode = _env_counters(trainer)
    pol = _policies(trainer)
    state = {
        "trainer": trainer.__getstate__(),
        "targets": {pid: [t.state_dict() for t in getattr(p, "target_models", {}).values()]
                    for pid, p in pol.items()},
        "policy_attrs": {pid: {k: p.__dict__[k] for k in POLICY_ATTRS if k in p.__dict__}
                         for pid, p in pol.items()},
        "trainable": dict(iteration=trainer._iteration, timesteps_total=trainer._timesteps_total,
                          time_total=trainer._time_total, episodes_total=trainer._episodes_total),
        "rng": dict(random=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state()),
    }
    d = os.path.join(run_dir, "checkpoint")
    os.makedirs(d, exist_ok=True)
    # state_<steps>.pkl is written first and meta.json (which names it) last, so an
    # interruption at any moment leaves meta.json pointing to a complete state file.
    state_file = f"state_{int(steps)}.pkl"
    tmp = os.path.join(d, state_file + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, os.path.join(d, state_file))
    meta = dict(timesteps_total=int(steps), env_steps=env_steps, env_episode=env_episode, state_file=state_file,
                total=int(total), complete=bool(steps >= total), saved_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                fingerprint=state_fingerprint(trainer))
    tmp = os.path.join(d, CKPT_META + ".tmp")
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp, os.path.join(d, CKPT_META))       # meta last: it marks the state as valid
    for f in os.listdir(d):                          # older states are no longer referenced
        if f.startswith("state_") and f != state_file:
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass
    return meta


def load_checkpoint(trainer, run_dir, meta):
    import numpy as np
    import torch
    with open(os.path.join(run_dir, "checkpoint", meta.get("state_file", CKPT_STATE)), "rb") as f:
        state = pickle.load(f)
    trainer.__setstate__(state["trainer"])          # weights + IGPR buffers, optimizer, exploration,
    pol = _policies(trainer)                        # replay buffer, step counters
    for pid, sds in state["targets"].items():       # set_weights() re-synced the DQN target with the
        for t, sd in zip(getattr(pol[pid], "target_models", {}).values(), sds):   # online net:
            t.load_state_dict(sd)                   # restore the saved (older) target instead
    for pid, attrs in state["policy_attrs"].items():
        pol[pid].__dict__.update(attrs)
    t = state["trainable"]
    trainer._iteration, trainer._timesteps_total = t["iteration"], t["timesteps_total"]
    trainer._time_total, trainer._episodes_total = t["time_total"], t["episodes_total"]
    rng = state["rng"]                              # last, after everything that seeds at construction
    random.setstate(rng["random"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])


def run_segment(trainer_cls, config, name, run_dir, args, resume):
    """Train until the end of the current segment, save the full state, exit."""
    from ray.tune.logger import NoopLogger
    logdir = os.path.join(run_dir, name)
    os.makedirs(logdir, exist_ok=True)
    trainer = trainer_cls(config=config, logger_creator=lambda cfg: NoopLogger(cfg, logdir))
    steps = 0
    if resume:
        load_checkpoint(trainer, run_dir, resume)
        steps = int(resume["timesteps_total"])
        fp, saved = state_fingerprint(trainer), resume.get("fingerprint") or {}
        bad = [k for k in saved if k != "counters" and fp.get(k) != saved[k]]
        bad += [f"counters/{k}" for k, v in saved.get("counters", {}).items() if fp["counters"].get(k) != v]
        env_steps, env_episode = _env_counters(trainer)
        if (env_steps, env_episode) != (int(resume["env_steps"]), int(resume["env_episode"])):
            bad.append("env_clock")
        if bad:
            raise RuntimeError("estado restaurado difere do salvo: " + ", ".join(bad))
        print(f"[train_igpr] checkpoint carregado e conferido ({len(saved)} itens, ambiente no passo {env_steps:,})")
    seg, total = int(args.segment_steps), int(args.stop_timesteps)
    target = min(total, (steps // seg + 1) * seg)
    print(f"[train_igpr] segmento: {steps:,} -> {target:,} de {total:,} passos", flush=True)
    prog = ProgressCSV(os.path.join(logdir, "progress.csv"))
    t0 = time.time()
    while steps < target:
        res = trainer.train()
        steps = int(res["timesteps_total"])
        prog.write(res)
    meta = save_checkpoint(trainer, run_dir, steps, total)
    print(f"[train_igpr] segmento salvo: {steps:,}/{total:,} passos (ambiente: passo {meta['env_steps']:,}, "
          f"episódio {meta['env_episode']}) em {(time.time() - t0) / 60:.1f} min", flush=True)
    trainer.stop()
    # each segment opens its own session of the training library, whose logs (in RAY_TMPDIR)
    # are never read: remove them so hundreds of segments do not fill the disk
    try:
        import shutil
        import ray
        sess = ray.worker._global_node.get_session_dir_path()
        ray.shutdown()
        shutil.rmtree(sess, ignore_errors=True)
    except Exception:
        pass


def main():
    args = parse_args()
    route_seed = args.seed if args.route_seed is None else args.route_seed
    v = VARIANTS[args.variant]
    hp = dict(ALGO_DEFAULTS[args.algo])
    for kv in args.set:
        k, val = kv.split("=", 1)
        hp[k] = json.loads(val)

    run_dir = os.path.abspath(os.path.join(args.out, args.run_id, f"{args.algo}_{args.variant}" + (f"@{args.tag}" if args.tag else ""),
                                           f"seed_{args.seed}"))
    os.makedirs(run_dir, exist_ok=True)

    resume = read_checkpoint_meta(run_dir) if args.segment_steps else None
    if resume:
        if int(resume["timesteps_total"]) >= args.stop_timesteps:
            print(f"[train_igpr] já concluída ({resume['timesteps_total']:,} passos)")
            return
        truncate_after_checkpoint(run_dir, args.algo, resume)

    from igpr.busenv_adapter import CONTEXT_DIM, BusEnvAdapter, draw_routes
    routes = draw_routes(route_seed, args.num_buses)      # cached in src/igpr/route_draws/

    # One sampling environment per run: the regime clock counts the steps of
    # that env, which are then exactly RLlib's timesteps_total.
    num_workers = 0 if args.algo == "idqn" else 1
    env_args = dict(
        num_buses=args.num_buses, seed=args.seed, route_seed=route_seed, routes=routes,
        regime_schedule=args.schedule, switch_every_steps=args.switch_every_steps,
        switch_every_episodes=args.switch_every_episodes,
        absorb_done=(args.algo == "maa2c"), keep_env_csv=args.keep_env_csv,
        episode_log=os.path.join(run_dir, "env_episodes"),
        start_steps=int(resume["env_steps"]) if resume else 0,
        start_episode=int(resume["env_episode"]) if resume else 0,
    )
    igpr_cfg = dict(
        enabled=v["reg"], lambda_mode=v["mode"], policy_uses_context=v["ctx"], context_dim=CONTEXT_DIM,
        lambda_min=args.lambda_min, k=args.k, omega_c=args.omega_c, tau_c=args.tau_c,
        ctx_scale=args.ctx_scale, learner_signal=args.learner_signal, env_signal=args.env_signal,
        penalty=args.penalty, anchor_mode=args.anchor_mode, anchor_beta=args.anchor_beta,
        penalty_scale=args.penalty_scale or ("relative" if args.penalty == "kl" else "absolute"),
        **IGPR_ALGO_DEFAULTS[args.algo],
    )
    if args.lambda_max is not None:
        igpr_cfg["lambda_max"] = args.lambda_max
    if args.anchor_every is not None:
        igpr_cfg["anchor_every"] = args.anchor_every
    if args.observe_every is not None:
        igpr_cfg["observe_every"] = args.observe_every

    meta = dict(vars(args), route_seed=route_seed, num_workers=num_workers, rllib=hp, igpr=igpr_cfg,
                env={k: val for k, val in env_args.items() if k != "routes"},
                routes=[[tid, len(p)] for tid, p in routes])
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print("[train_igpr]", json.dumps(meta, default=str))

    from ray.tune.registry import register_env
    from igpr.callbacks import RegimeMetricsCallbacks
    from igpr.policies import build_trainers

    trainers = build_trainers()
    trainer_cls, _ = trainers[args.algo]

    def env_creator(ctx):
        cfg = dict(env_args)
        cfg["worker_index"] = getattr(ctx, "worker_index", 0)
        return BusEnvAdapter(cfg)

    def apply_overrides(config):
        h = dict(hp)
        if "lambda_" in h:
            h["lambda"] = h.pop("lambda_")
        if args.algo == "idqn":
            eps_t = h.pop("epsilon_timesteps")
            eps_f = h.pop("final_epsilon")
            config["exploration_config"] = {"type": "EpsilonGreedy", "initial_epsilon": 1.0,
                                            "final_epsilon": eps_f, "epsilon_timesteps": eps_t}
        config.update(h)
        config["callbacks"] = RegimeMetricsCallbacks
        config["metrics_smoothing_episodes"] = 1      # no 100-episode smoothing across regime switches
        config["evaluation_interval"] = None
        config["num_gpus"] = 0
        config["num_workers"] = num_workers
        config["num_envs_per_worker"] = 1
        config["seed"] = args.seed
        config["batch_mode"] = "truncate_episodes"
        return config

    stop = {"timesteps_total": args.stop_timesteps}

    if args.algo == "idqn":
        import ray
        from ray import tune
        from ray.rllib.models import ModelCatalog
        from igpr.dqn_model import IGPRDQNModel

        register_env("sunt_bus_igpr", env_creator)
        ModelCatalog.register_custom_model("igpr_dqn", IGPRDQNModel)
        probe = BusEnvAdapter(dict(env_args, episode_log=""))
        agents = probe.agents
        policies = {f"policy_{i}": (None, probe.observation_space, probe.action_space, {})
                    for i in range(len(agents))}
        probe.close()
        config = {
            "env": "sunt_bus_igpr",
            "framework": "torch",
            "multiagent": {"policies": policies,
                           "policy_mapping_fn": lambda aid, *a, **k: f"policy_{agents.index(aid)}"},
            "model": {"custom_model": "igpr_dqn", "fcnet_hiddens": [128, 128],
                      "custom_model_config": {"igpr": igpr_cfg}},
            "hiddens": [128], "dueling": False, "double_q": True, "n_step": 1,
            "prioritized_replay": False,
        }
        config = apply_overrides(config)
        ray.init(local_mode=args.local_mode, include_dashboard=False)
        if args.segment_steps:
            config["store_buffer_in_checkpoints"] = True      # the replay buffer goes into the checkpoint
            run_segment(trainer_cls, config, "idqn", run_dir, args, resume)
            return
        tune.run(trainer_cls, name="idqn", config=config, stop=stop, local_dir=run_dir,
                 checkpoint_freq=args.checkpoint_freq, checkpoint_at_end=False, verbose=1)
        return

    # ---------------- MARLlib path: ia2c / ippo / maa2c ----------------
    from marllib import marl
    from marllib.envs.base_env import ENV_REGISTRY
    from marllib.marl.algos.scripts import ia2c as ia2c_script, ippo as ippo_script, maa2c as maa2c_script
    from igpr.core import make_igpr_model

    ENV_REGISTRY["sunt_bus"] = BusEnvAdapter

    script = {"ia2c": ia2c_script, "ippo": ippo_script, "maa2c": maa2c_script}[args.algo]
    attr = {"ia2c": "IA2CTrainer", "ippo": "IPPOTrainer", "maa2c": "MAA2CTrainer"}[args.algo]
    setattr(script, attr, trainer_cls)

    orig_run = script.tune.run

    def patched_run(trainable, *a, **kw):
        kw["config"] = apply_overrides(kw["config"])
        kw["local_dir"] = run_dir
        kw["name"] = args.algo
        kw["checkpoint_freq"] = args.checkpoint_freq
        kw["checkpoint_at_end"] = False
        register_env(kw["config"]["env"], env_creator)   # worker-aware creator
        if args.segment_steps:
            return run_segment(trainable, kw["config"], args.algo, run_dir, args, resume)
        return orig_run(trainable, *a, **kw)

    script.tune.run = patched_run

    probe_args = dict(env_args, episode_log="")
    env = marl.make_env(environment_name="sunt_bus", map_name="sunt_bus", abs_path=ENV_YAML, **probe_args)
    register_env("sunt_bus_sunt_bus", env_creator)
    algo = getattr(marl.algos, args.algo)(hyperparam_source="common")
    base_cls, model_cfg = marl.build_model(env, algo, {"core_arch": "mlp", "encode_layer": "128-128"})
    model_cls = make_igpr_model(base_cls)
    algo.fit(env, (model_cls, model_cfg), stop=stop,
             local_mode=args.local_mode, num_gpus=0, num_workers=num_workers,
             share_policy="individual", seed=args.seed, checkpoint_freq=args.checkpoint_freq,
             checkpoint_end=False, evaluation_interval=0, igpr=igpr_cfg,
             stop_timesteps=args.stop_timesteps)


if __name__ == "__main__":
    main()
