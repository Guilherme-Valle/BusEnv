"""IGPR policy / trainer builders for IA2C, IPPO, MAA2C (MARLlib) and IDQN (RLlib).

The original update rule of every algorithm is untouched: IGPR wraps the
algorithm's own loss function and adds ``lambda_t * ||theta - theta_ref||^2``
over the actor parameters (all Q-network parameters for IDQN), or -- with
``penalty="kl"`` -- a penalty on the change of *behaviour* w.r.t. the anchor:
KL(pi_ref || pi_theta) of the policies for IA2C/IPPO/MAA2C and of the Boltzmann
policies softmax(Q / tau) for IDQN, see ``igpr.core``.

Bugs fixed with respect to ``src/models/custom_*_torch_policy.py``:
* COMA (replaced by MAA2C here): the TRAC term was never applied (the model had
  no TRAC methods -> ``trac_lambda == 0`` in every COMA log).
* IDQN: the trainer was swapped into MARLlib's *PPO* script and the epsilon
  schedule decayed over the whole run (150k steps), so the "training reward"
  was mostly random exploration.  IDQN now runs on RLlib's DQN directly.
* the critic-error window was updated on every loss call (PPO: 10 epochs x
  minibatches per batch) -> now once per fresh batch.  IDQN aggregates
  ``observe_every`` replay batches (= 1000 env steps) into one observation and
  takes the context from freshly sampled transitions, not from the replay batch.
* sum-reduced losses (A2C, MAA2C) vs mean-reduced (PPO, DQN): the penalty is
  scaled by the batch size for sum-reduced losses, so lambda has the same
  per-sample meaning for every algorithm.
"""

import numpy as np
import torch
from ray.rllib.agents.a3c.a2c import A2C_DEFAULT_CONFIG, A2CTrainer
from ray.rllib.agents.a3c.a3c_torch_policy import (A3CTorchPolicy, actor_critic_loss,
                                                   loss_and_entropy_stats)
from ray.rllib.agents.dqn.dqn import DEFAULT_CONFIG as DQN_CONFIG, DQNTrainer
from ray.rllib.agents.dqn.dqn_torch_policy import DQNTorchPolicy, build_q_losses, build_q_stats
from ray.rllib.agents.ppo.ppo import DEFAULT_CONFIG as PPO_CONFIG, PPOTrainer
from ray.rllib.agents.ppo.ppo_torch_policy import (PPOTorchPolicy, kl_and_loss_stats,
                                                   ppo_surrogate_loss)
from ray.rllib.policy.sample_batch import SampleBatch

SUM_REDUCED = {"ia2c", "maa2c"}


class IGPRPolicyMixin:
    """Marks the next loss call as the first one on a fresh training batch.

    Also keeps the mean context of the *freshly sampled* transitions
    (``postprocess_trajectory`` runs on new experience only).  Off-policy
    learners (IDQN) train on replay batches that mix old regimes, so their
    detector uses this fresh context instead of the replay batch's.
    """

    def postprocess_trajectory(self, sample_batch, other_agent_batches=None, episode=None):
        try:
            k = int(self.model.igpr_cfg["context_dim"])
            obs = sample_batch[SampleBatch.OBS]
            if isinstance(obs, dict):
                obs = obs["obs"]
            obs = np.asarray(obs, dtype=np.float32)
            if k > 0 and obs.ndim >= 2 and len(obs):
                acc = self.__dict__.setdefault("_igpr_fresh_ctx", [0.0, 0])
                acc[0] += float(obs[..., -k:].mean()) * len(obs)
                acc[1] += len(obs)
        except Exception:
            pass
        return super().postprocess_trajectory(sample_batch, other_agent_batches, episode)

    def learn_on_batch(self, postprocessed_batch):
        self._igpr_fresh = True
        return super().learn_on_batch(postprocessed_batch)

    def load_batch_into_buffer(self, batch, buffer_index=0):
        self._igpr_fresh = True
        return super().load_batch_into_buffer(batch, buffer_index)


def _critic_error(model, algo, n):
    ts = model.tower_stats
    if algo in ("ia2c", "maa2c"):
        v = ts.get("value_err", 0.0)
        v = float(v.detach().item()) if torch.is_tensor(v) else float(v)
        return v / max(1, n)                       # 0.5*sum(err^2) -> per-sample
    if algo == "ippo":
        return float(ts["mean_vf_loss"].detach().item())
    if algo == "idqn":
        return float(ts["td_error"].detach().abs().mean().item())
    raise ValueError(algo)


def _batch_context(model, train_batch):
    k = int(model.igpr_cfg["context_dim"])
    if k <= 0:
        return 0.0
    obs = train_batch[SampleBatch.OBS]
    if isinstance(obs, dict):
        obs = obs["obs"]
    if not torch.is_tensor(obs) or obs.dim() < 2:
        return 0.0
    return float(obs[..., -k:].detach().float().mean().item())


def _behaviour_penalty(model, algo, train_batch):
    """Mean change of behaviour between the current weights and the anchor on this batch."""
    if algo == "idqn":
        def q_values(m):
            out, _ = m({"obs": train_batch[SampleBatch.OBS], "is_training": True}, [], None)
            return m.get_q_value_distributions(out)[0]
        q = q_values(model)
        q_ref = model.igpr_ref_forward(q_values)
        # behaviour of a Q-learner = its preference over actions: Boltzmann policies
        # softmax(Q / tau) compared with KL, as in policy distillation of DQNs
        # (Rusu et al., 2016).  tau = mean spread of the Q-values over the actions
        # (average of anchor and current, no gradient), so the measure does not
        # depend on the reward scale.
        tau = (0.5 * (q_ref.std(dim=-1) + q.detach().std(dim=-1))).mean().clamp(min=1e-3)
        logits, ref_logits = q / tau, q_ref / tau
    else:
        logits, _ = model.from_batch(train_batch, is_training=True)
        ref_logits, _ = model.igpr_ref_forward(lambda m: m.from_batch(train_batch, is_training=True))
    logp = torch.log_softmax(logits, dim=-1)
    logp_ref = torch.log_softmax(ref_logits, dim=-1)
    return (logp_ref.exp() * (logp_ref - logp)).sum(-1).mean()      # KL(pi_ref || pi_theta)


def make_igpr_loss(orig_loss, algo):
    def igpr_loss(policy, model, dist_class, train_batch):
        total = orig_loss(policy, model, dist_class, train_batch)
        if not hasattr(model, "igpr_cfg"):
            return total
        n = int(train_batch.count) if hasattr(train_batch, "count") else len(train_batch)
        if getattr(policy, "_igpr_fresh", False):
            policy._igpr_fresh = False
            every = int(model.igpr_cfg.get("observe_every", 1))
            if every <= 1:
                model.igpr_observe(_critic_error(model, algo, n), _batch_context(model, train_batch))
            else:
                acc = policy.__dict__.setdefault("_igpr_err_acc", [0.0, 0])
                acc[0] += _critic_error(model, algo, n)
                acc[1] += 1
                if acc[1] >= every:
                    fresh = policy.__dict__.get("_igpr_fresh_ctx")
                    ctx = fresh[0] / fresh[1] if fresh and fresh[1] > 0 else _batch_context(model, train_batch)
                    model.igpr_observe(acc[0] / acc[1], ctx)
                    policy._igpr_err_acc = [0.0, 0]
                    policy._igpr_fresh_ctx = [0.0, 0]
        lam = model.igpr_lambda()
        cfg = model.igpr_cfg
        per_sample = float(total.detach().abs().item()) / (max(1, n) if algo in SUM_REDUCED else 1)
        if cfg["penalty_scale"] == "relative":
            ema = policy.__dict__.get("_igpr_loss_scale")
            b = float(cfg["scale_ema"])
            policy._igpr_loss_scale = per_sample if ema is None else (1 - b) * ema + b * per_sample
            s_t = policy._igpr_loss_scale
        else:
            s_t = 1.0
        if cfg["penalty"] == "kl":
            pen = _behaviour_penalty(model, algo, train_batch) if lam > 0.0 else total.new_zeros(())
        else:
            pen = model.igpr_penalty()
        if lam > 0.0:
            scale = float(n) if algo in SUM_REDUCED else 1.0
            total = total + lam * s_t * scale * pen
        model.tower_stats["igpr_penalty"] = pen.detach()
        model.tower_stats["igpr_loss_scale"] = torch.tensor(float(s_t))
        for k, v in model.igpr_stats().items():
            model.tower_stats[k] = v
        return total
    return igpr_loss


def make_igpr_stats(orig_stats):
    def stats(policy, train_batch):
        out = dict(orig_stats(policy, train_batch))
        for key in ("igpr_lambda", "igpr_v_hat", "igpr_c_hat", "igpr_shift", "igpr_A", "igpr_penalty",
                    "igpr_loss_scale"):
            try:
                out[key] = torch.mean(torch.stack([torch.as_tensor(x, dtype=torch.float32)
                                                   for x in policy.get_tower_stats(key)]))
            except Exception:
                pass
        return out
    return stats


def _with_mixin(policy_cls, name):
    return type(name, (IGPRPolicyMixin, policy_cls), {})


def build_trainers():
    """Return {algo: (TrainerClass, PolicyClass)}."""
    from marllib.marl.algos.core.CC.maa2c import MAA2CTorchPolicy, central_critic_a2c_loss

    ia2c_pol = _with_mixin(A3CTorchPolicy.with_updates(
        name="IGPR_IA2C_Policy", get_default_config=lambda: A2C_DEFAULT_CONFIG,
        loss_fn=make_igpr_loss(actor_critic_loss, "ia2c"),
        stats_fn=make_igpr_stats(loss_and_entropy_stats)), "IGPR_IA2C_Policy")
    ippo_pol = _with_mixin(PPOTorchPolicy.with_updates(
        name="IGPR_IPPO_Policy", get_default_config=lambda: PPO_CONFIG,
        loss_fn=make_igpr_loss(ppo_surrogate_loss, "ippo"),
        stats_fn=make_igpr_stats(kl_and_loss_stats)), "IGPR_IPPO_Policy")
    maa2c_pol = _with_mixin(MAA2CTorchPolicy.with_updates(
        name="IGPR_MAA2C_Policy",
        loss_fn=make_igpr_loss(central_critic_a2c_loss, "maa2c"),
        stats_fn=make_igpr_stats(loss_and_entropy_stats)), "IGPR_MAA2C_Policy")
    idqn_pol = _with_mixin(DQNTorchPolicy.with_updates(
        name="IGPR_IDQN_Policy", get_default_config=lambda: DQN_CONFIG,
        loss_fn=make_igpr_loss(build_q_losses, "idqn"),
        stats_fn=make_igpr_stats(build_q_stats)), "IGPR_IDQN_Policy")

    return {
        "ia2c": (A2CTrainer.with_updates(name="IGPR_IA2C", default_policy=None,
                                         get_policy_class=lambda c: ia2c_pol), ia2c_pol),
        "ippo": (PPOTrainer.with_updates(name="IGPR_IPPO", default_policy=None,
                                         get_policy_class=lambda c: ippo_pol), ippo_pol),
        "maa2c": (A2CTrainer.with_updates(name="IGPR_MAA2C", default_policy=None,
                                          get_policy_class=lambda c: maa2c_pol), maa2c_pol),
        "idqn": (DQNTrainer.with_updates(name="IGPR_IDQN", default_policy=idqn_pol,
                                         get_policy_class=lambda c: idqn_pol), idqn_pol),
    }
