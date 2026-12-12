"""Per-regime episode metrics (written to progress.csv / TensorBoard as custom_metrics/*).

The full per-episode log used by the analysis is written by the env adapter
(``<run>/env_episodes/episodes_w*.csv``); these metrics are for monitoring.
"""

from ray.rllib.agents.callbacks import DefaultCallbacks


class RegimeMetricsCallbacks(DefaultCallbacks):
    def on_episode_end(self, *, worker, base_env, policies, episode, env_index=None, **kwargs):
        regime = None
        for (agent_id, _pid) in episode.agent_rewards.keys():
            info = episode.last_info_for(agent_id) or {}
            if "regime_id" in info:
                regime = int(info["regime_id"])
        if regime is None:
            return
        total = float(episode.total_reward)
        cm = episode.custom_metrics
        cm["regime_id"] = regime
        cm[f"return_r{regime}"] = total
        cm[f"episode_len_r{regime}"] = float(episode.length)
