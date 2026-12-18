"""RMA Asymmetric Actor-Critic Policy for anyAGV (40D Current + 12x6 History -> 16D Latent z_t; 136D Privileged Critic)."""

from typing import Tuple, Type

import torch
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy

from anyagv.envs.universal_env import (
    ACTOR_CURRENT_DIM,
    ACTOR_DIM,
    HISTORY_FEAT_DIM,
    HISTORY_STEPS,
)


class TemporalHistoryEncoder(nn.Module):
    """Lightweight 1D Temporal CNN compressing K=12 x 6 history steps into latent context z_t."""

    def __init__(
        self,
        hist_steps: int = HISTORY_STEPS,
        feat_dim: int = HISTORY_FEAT_DIM,
        latent_dim: int = 16,
    ) -> None:
        super().__init__()
        self.hist_steps = int(hist_steps)
        self.feat_dim = int(feat_dim)
        self.latent_dim = int(latent_dim)
        self.conv = nn.Sequential(
            nn.Conv1d(self.feat_dim, 24, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.Conv1d(24, 24, kernel_size=3, padding=1),
            nn.Tanh(),
        )
        self.proj = nn.Sequential(
            nn.Linear(24 * 2, self.latent_dim),
            nn.Tanh(),
        )

    def forward(self, flat_hist: torch.Tensor) -> torch.Tensor:
        # flat_hist: [B, K * F] -> [B, F, K]
        b = flat_hist.shape[0]
        seq = flat_hist.view(b, self.hist_steps, self.feat_dim).transpose(1, 2)
        feat = self.conv(seq)
        # Concatenate mean-pooled and latest temporal features (ONNX-friendly ops)
        mean_feat = feat.mean(dim=2)
        last_feat = feat[:, :, -1]
        return self.proj(torch.cat([mean_feat, last_feat], dim=1))


class RMAAsymmetricMlpExtractor(nn.Module):
    """Actor sees dimensionless current + encoded temporal history z_t; Critic sees full privileged obs."""

    def __init__(
        self,
        feature_dim: int,
        current_dim: int = ACTOR_CURRENT_DIM,
        hist_steps: int = HISTORY_STEPS,
        hist_feat_dim: int = HISTORY_FEAT_DIM,
        latent_dim: int = 16,
        hidden_dim: int = 256,
        activation_fn: Type[nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()
        self.current_dim = int(current_dim)
        self.actor_dim = int(current_dim + hist_steps * hist_feat_dim)
        self.critic_dim = int(feature_dim)
        self.latent_dim_pi = int(hidden_dim)
        self.latent_dim_vf = int(hidden_dim)

        self.history_encoder = TemporalHistoryEncoder(
            hist_steps=hist_steps,
            feat_dim=hist_feat_dim,
            latent_dim=latent_dim,
        )
        self.policy_net = nn.Sequential(
            nn.Linear(self.current_dim + latent_dim, hidden_dim),
            activation_fn(),
            nn.Linear(hidden_dim, hidden_dim),
            activation_fn(),
        )
        self.value_net = nn.Sequential(
            nn.Linear(self.critic_dim, hidden_dim),
            activation_fn(),
            nn.Linear(hidden_dim, hidden_dim),
            activation_fn(),
        )

    def encode_actor_input(self, actor_obs: torch.Tensor) -> torch.Tensor:
        cur = actor_obs[:, : self.current_dim]
        hist = actor_obs[:, self.current_dim : self.actor_dim]
        z_t = self.history_encoder(hist)
        return torch.cat([cur, z_t], dim=1)

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(self.encode_actor_input(features[:, : self.actor_dim]))

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features[:, : self.critic_dim])


class RMAAsymmetricActorCriticPolicy(ActorCriticPolicy):
    """SB3-compatible RMA Asymmetric PPO Policy (112D Actor / 136D Privileged Critic)."""

    def __init__(
        self,
        *args,
        current_dim: int = ACTOR_CURRENT_DIM,
        hist_steps: int = HISTORY_STEPS,
        hist_feat_dim: int = HISTORY_FEAT_DIM,
        latent_dim: int = 16,
        **kwargs,
    ) -> None:
        self.current_dim = int(current_dim)
        self.hist_steps = int(hist_steps)
        self.hist_feat_dim = int(hist_feat_dim)
        self.latent_dim = int(latent_dim)
        self.actor_dim = int(current_dim + hist_steps * hist_feat_dim)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        hidden_dim = 256
        if isinstance(self.net_arch, dict) and "pi" in self.net_arch and len(self.net_arch["pi"]) > 0:
            hidden_dim = int(self.net_arch["pi"][0])
        self.mlp_extractor = RMAAsymmetricMlpExtractor(
            feature_dim=self.features_dim,
            current_dim=self.current_dim,
            hist_steps=self.hist_steps,
            hist_feat_dim=self.hist_feat_dim,
            latent_dim=self.latent_dim,
            hidden_dim=hidden_dim,
            activation_fn=self.activation_fn,
        ).to(self.device)
