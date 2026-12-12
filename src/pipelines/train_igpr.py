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
"""

import argparse
import json
import os
import sys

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
    return p.parse_args()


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
