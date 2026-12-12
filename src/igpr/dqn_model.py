"""Q-network for IDQN with IGPR state (all Q parameters are anchored)."""

import torch.nn as nn
from ray.rllib.agents.dqn.dqn_torch_model import DQNTorchModel
from ray.rllib.models.torch.misc import SlimFC, normc_initializer

from igpr.core import IGPRMixin


class IGPRDQNModel(IGPRMixin, DQNTorchModel):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name, **kwargs):
        DQNTorchModel.__init__(self, obs_space, action_space, num_outputs, model_config, name, **kwargs)
        in_dim = int(obs_space.shape[0])
        hid = list(model_config.get("fcnet_hiddens") or [128, 128])
        layers, d = [], in_dim
        for h in hid:
            layers.append(SlimFC(d, h, initializer=normc_initializer(1.0), activation_fn=nn.ReLU))
            d = h
        self.encoder = nn.Sequential(*layers)
        assert d == num_outputs, (d, num_outputs)
        actors = [self.encoder, self.advantage_module]
        if getattr(self, "value_module", None) is not None:
            actors.append(self.value_module)
        cfg = (model_config.get("custom_model_config") or {}).get("igpr", {})
        self.igpr_setup(cfg, actors)

    def forward(self, input_dict, state, seq_lens):
        x = self.igpr_mask(input_dict["obs_flat"].float())
        return self.encoder(x), state
