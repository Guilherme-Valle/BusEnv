"""IGPR -- Instability-Guided Policy Regularisation (model-side state).

Everything the method needs lives in a mixin that is added to an RLlib /
MARLlib TorchModelV2:

* a learner-side window E_t of the last H_e critic errors        (Eq. 8)
* a spike detector  e_t > mu + kappa * sigma                      (Sec. 3.4)
* a scale-free learner instability  v_t                           (Eq. 9-10)
* an environment-side instability   c_t  from the context channel (Eq. 6/12)
* lambda_t = lambda_min + (lambda_max - lambda_min) * exp(-k A_t) (Eq. 13)
* a dynamic anchor theta_ref refreshed every M learner updates
  when the world looks calm                                       (Eq. 16)

Two forms of the penalty (``penalty``):
* ``"l2"``  (paper): lambda_t * ||theta - theta_ref||^2 over the actor weights.
* ``"kl"``  (behaviour): lambda_t * s_t * mean_s KL(pi_ref(.|s) || pi_theta(.|s)) for
  policy-gradient learners; for IDQN the policies are the Boltzmann policies
  softmax(Q / tau) with tau = mean spread of Q over the actions (anchor and current)
  (policy distillation of DQNs, Rusu et al. 2016).  pi_ref is the policy produced by
  the anchor weights; s_t is a running mean of the algorithm's own per-sample
  loss magnitude, so lambda is a fraction of the loss scale and the same value
  can be used for every algorithm (``penalty_scale="relative"``).
Two ways of keeping the anchor (``anchor_mode``):
* ``"snapshot"`` (paper): copy theta every M calm observations.
* ``"ema"``: theta_ref <- (1 - beta) theta_ref + beta theta at every calm observation
  (frozen while the detector reports a shift or c_hat > tau_c); 1/beta is the
  memory length in detector observations.

Corrections with respect to the previous implementation (src/models/base_mlp.py + custom_*_torch_policy.py):

1. ``v_t = tanh(Var(E))`` saturated at 1 because critic errors are O(10-1000);
   lambda was therefore a constant (0.1*e^-2 for IA2C, e^-2 for IDQN in every
   logged run).  Default is now the coefficient of variation of the window
   (scale free): ``v_t = tanh(std(E)/mean(E) / cv_scale)``.  ``"var"`` keeps
   the original definition for reference.
2. The environment term used the *level* of the context.  In a stable but
   adverse regime the level stays high for the whole block, so lambda stayed
   at its minimum and the anchor was never refreshed (c > tau_c).  Default is
   now the *change* of the batch context w.r.t. its EMA ("delta"); "level"
   keeps the paper's definition.
3. The detector/anchor counters advance once per *learner update on a fresh
   batch* (the policy mixin sets a flag), not once per loss call.  For PPO
   the loss is called num_sgd_iter x n_minibatches times per batch, which
   filled the window with near-duplicate values of the same batch.
4. The context channel is excluded from the input when the policy is not
   allowed to see it (ablations keep identical obs width -> identical init).
"""

import math

import torch
import torch.nn as nn

DEFAULT_IGPR = {
    "enabled": False,          # add the anchoring penalty at all
    "lambda_mode": "adaptive",  # adaptive | fixed  (fixed = constant lambda_max, a control)
    "lambda_min": 0.0,
    "lambda_max": 1.0,
    "k": 3.0,
    "omega_c": 1.0,
    "window": 10,              # H_e
    "kappa": 3.0,
    "learner_signal": "cv",    # cv | var (paper, saturates)
    "cv_scale": 0.5,
    "env_signal": "delta",     # delta | level (paper)
    "ctx_scale": 0.25,         # a context jump of this size -> c_hat = 1
    "ctx_ema": 0.3,
    "anchor_every": 20,        # M, in detector observations (one per fresh batch / per observe_every batches)
    "observe_every": 1,        # fresh training batches aggregated into one detector observation
                               # (IDQN: 250 replay batches = 1000 env steps, the cadence of IA2C)
    "tau_c": 0.1,
    "penalty": "l2",           # l2 (weights, paper) | kl (behaviour: policy KL / relative Q change)
    "penalty_scale": "absolute",  # absolute | relative (lambda as a fraction of the loss magnitude)
    "scale_ema": 0.05,         # smoothing of the loss magnitude used by penalty_scale=relative
    "anchor_mode": "snapshot",  # snapshot (every M calm observations) | ema
    "anchor_beta": 0.05,       # ema step per calm observation (memory ~ 1/beta observations)
    "context_dim": 1,
    "policy_uses_context": True,
}


class IGPRMixin:
    """Mixin for a TorchModelV2 (+ nn.Module).  Call ``igpr_setup`` at the end of __init__."""

    def igpr_setup(self, cfg, actor_modules):
        c = dict(DEFAULT_IGPR)
        c.update(cfg or {})
        self.igpr_cfg = c
        h = int(c["window"])
        self.register_buffer("igpr_err_win", torch.zeros(h))
        self.register_buffer("igpr_err_n", torch.zeros(1, dtype=torch.long))
        self.register_buffer("igpr_err_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("igpr_ctx_ema", torch.full((1,), -1.0))
        self.register_buffer("igpr_updates", torch.zeros(1, dtype=torch.long))
        self.register_buffer("igpr_state", torch.zeros(5))  # lambda, v_hat, c_hat, shift, A
        self.igpr_state[0] = self._igpr_lambda_from(0.0)
        self._igpr_pairs = []
        seen = set()
        for mod in actor_modules:
            for name, p in mod.named_parameters():
                if id(p) in seen:
                    continue
                seen.add(id(p))
                buf = "igpr_ref_%d" % len(self._igpr_pairs)
                self.register_buffer(buf, p.detach().clone())
                self._igpr_pairs.append((p, buf))

    # -- inputs -----------------------------------------------------------
    def igpr_mask(self, x):
        """Zero the context columns when the policy may not see them."""
        if self.igpr_cfg["policy_uses_context"] or self.igpr_cfg["context_dim"] <= 0:
            return x
        k = int(self.igpr_cfg["context_dim"])
        x = x.clone()
        x[..., -k:] = 0.0
        return x

    # -- signals ----------------------------------------------------------
    def _igpr_lambda_from(self, a):
        c = self.igpr_cfg
        if not c["enabled"]:
            return 0.0
        if c["lambda_mode"] == "fixed":
            return float(c["lambda_max"])
        return float(c["lambda_min"] + (c["lambda_max"] - c["lambda_min"]) * math.exp(-c["k"] * a))

    @torch.no_grad()
    def igpr_observe(self, err, ctx_mean):
        """Update detector / signals with the statistics of one fresh batch."""
        c = self.igpr_cfg
        h = self.igpr_err_win.numel()
        n = int(self.igpr_err_n.item())
        win = self.igpr_err_win[:n] if n < h else self.igpr_err_win
        shift = False
        if n >= 3:
            mu, sd = float(win.mean()), float(win.std(unbiased=False))
            shift = sd > 1e-12 and err > mu + c["kappa"] * sd
        p = int(self.igpr_err_ptr.item())
        self.igpr_err_win[p] = float(err)
        self.igpr_err_ptr.fill_((p + 1) % h)
        self.igpr_err_n.fill_(min(h, n + 1))
        n = int(self.igpr_err_n.item())
        win = self.igpr_err_win[:n] if n < h else self.igpr_err_win
        if n > 1:
            if c["learner_signal"] == "var":
                v_hat = math.tanh(float(win.var(unbiased=False)))
            else:
                cv = float(win.std(unbiased=False)) / (abs(float(win.mean())) + 1e-8)
                v_hat = math.tanh(cv / c["cv_scale"])
        else:
            v_hat = 0.0

        ctx_mean = float(ctx_mean)
        ema = float(self.igpr_ctx_ema.item())
        if c["env_signal"] == "level":
            c_hat = ctx_mean
        else:
            c_hat = 0.0 if ema < 0 else min(1.0, abs(ctx_mean - ema) / c["ctx_scale"])
        self.igpr_ctx_ema.fill_(ctx_mean if ema < 0 else (1 - c["ctx_ema"]) * ema + c["ctx_ema"] * ctx_mean)

        a = v_hat + c["omega_c"] * c_hat
        lam = self._igpr_lambda_from(a)
        self.igpr_state.copy_(torch.tensor([lam, v_hat, c_hat, float(shift), a]))

        self.igpr_updates.add_(1)
        calm = (not shift) and c_hat <= c["tau_c"]
        if c["anchor_mode"] == "ema":
            if calm:
                self.igpr_ema_anchor(float(c["anchor_beta"]))
        elif calm and int(self.igpr_updates.item()) % max(1, int(c["anchor_every"])) == 0:
            self.igpr_refresh_anchor()
        return shift

    @torch.no_grad()
    def igpr_refresh_anchor(self):
        for p, buf in self._igpr_pairs:
            getattr(self, buf).copy_(p.detach())

    @torch.no_grad()
    def igpr_ema_anchor(self, beta):
        for p, buf in self._igpr_pairs:
            getattr(self, buf).mul_(1.0 - beta).add_(p.detach(), alpha=beta)

    def igpr_ref_forward(self, fn):
        """Return ``fn(anchor_model)`` without gradient.

        ``anchor_model`` is a private copy of this model whose anchored weights are
        loaded from the anchor buffers.  (Swapping the weights of the live model in
        place would invalidate the autograd graph of the regular forward pass.)
        """
        ref = self.__dict__.get("_igpr_ref_model")
        if ref is None:
            import copy
            memo = {}                       # skip activations cached from the last forward pass
            seen = set()
            def skip(v, depth=0):           # e.g. tower_stats, DQN's QLoss object, cached features
                if id(v) in seen or depth > 5 or isinstance(v, nn.Module):
                    return
                seen.add(id(v))
                if torch.is_tensor(v):
                    if not v.is_leaf:
                        memo[id(v)] = None
                elif isinstance(v, dict):
                    for x in v.values():
                        skip(x, depth + 1)
                elif isinstance(v, (list, tuple, set)):
                    for x in v:
                        skip(x, depth + 1)
                elif hasattr(v, "__dict__") and not isinstance(v, type):
                    for x in vars(v).values():
                        skip(x, depth + 1)
            for mod in self.modules():
                for v in mod.__dict__.values():
                    skip(v)
            ref = copy.deepcopy(self, memo)
            for q in ref.parameters():
                q.requires_grad_(False)
            object.__setattr__(self, "_igpr_ref_model", ref)    # not a registered sub-module
        with torch.no_grad():
            for (q, _), (_, buf) in zip(ref._igpr_pairs, self._igpr_pairs):
                q.copy_(getattr(self, buf))
            return fn(ref)

    def igpr_lambda(self):
        return float(self.igpr_state[0].item())

    def igpr_penalty(self):
        tot = None
        for p, buf in self._igpr_pairs:
            t = (p - getattr(self, buf)).pow(2).sum()
            tot = t if tot is None else tot + t
        if tot is None:
            return self.igpr_err_win.new_zeros(())
        return tot

    def igpr_stats(self):
        s = self.igpr_state.detach()
        return {"igpr_lambda": s[0], "igpr_v_hat": s[1], "igpr_c_hat": s[2],
                "igpr_shift": s[3], "igpr_A": s[4]}


def make_igpr_model(base_cls):
    """Return a subclass of a MARLlib model (BaseMLP, CentralizedCriticMLP, ...) with IGPR."""

    class IGPRModel(IGPRMixin, base_cls):
        def __init__(self, obs_space, action_space, num_outputs, model_config, name, **kwargs):
            base_cls.__init__(self, obs_space, action_space, num_outputs, model_config, name, **kwargs)
            cfg = (model_config.get("custom_model_config") or {}).get("igpr", {})
            actors = getattr(self, "actors", None) or [self]
            self.igpr_setup(cfg, actors)

        def forward(self, input_dict, state, seq_lens):
            obs = input_dict["obs"]
            if isinstance(obs, dict) and "obs" in obs:
                new_obs = dict(obs)
                new_obs["obs"] = self.igpr_mask(obs["obs"])
                d = {k: input_dict[k] for k in ("obs_flat", "is_training") if k in input_dict}
                d["obs"] = new_obs
            else:
                d = {"obs": self.igpr_mask(obs)}
            return base_cls.forward(self, d, state, seq_lens)

        if hasattr(base_cls, "central_value_function"):
            def central_value_function(self, state, opponent_actions=None):
                k = int(self.igpr_cfg["context_dim"])
                if not self.igpr_cfg["policy_uses_context"] and k > 0:
                    state = state.clone()
                    if state.dim() == 3:          # [B, n_agents, obs_dim]
                        state[..., -k:] = 0.0
                    else:                         # flattened [B, n_agents*obs_dim]
                        B = state.shape[0]
                        s = state.reshape(B, self.n_agents, -1)
                        s[..., -k:] = 0.0
                        state = s.reshape(B, -1)
                return base_cls.central_value_function(self, state, opponent_actions)

    IGPRModel.__name__ = "IGPR" + base_cls.__name__
    return IGPRModel
