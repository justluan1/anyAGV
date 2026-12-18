"""Export fused VecNormalize + RMA HistoryEncoder + Actor to stateless ONNX (116D -> 2D) with parity check."""

from pathlib import Path
import time
from typing import Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from anyagv.envs.universal_env import ACTOR_DIM


class FusedRMAActorONNX(nn.Module):
    """Stateless deployment actor: raw_obs [B, 116] -> VecNormalize -> HistoryEncoder -> MLP -> residual [B, 2]."""

    def __init__(self, model: PPO, vec_norm: VecNormalize) -> None:
        super().__init__()
        self.actor_dim = int(getattr(model.policy, "actor_dim", ACTOR_DIM))
        obs_rms = vec_norm.obs_rms
        mean = torch.as_tensor(obs_rms.mean[: self.actor_dim], dtype=torch.float32)
        std = torch.as_tensor(np.sqrt(obs_rms.var[: self.actor_dim] + vec_norm.epsilon), dtype=torch.float32)
        self.register_buffer("obs_mean", mean)
        self.register_buffer("obs_std", std)
        self.clip_obs = float(vec_norm.clip_obs)

        self.mlp_extractor = model.policy.mlp_extractor
        self.action_net = model.policy.action_net

    def forward(self, raw_obs: torch.Tensor) -> torch.Tensor:
        norm_obs = torch.clamp((raw_obs - self.obs_mean) / self.obs_std, -self.clip_obs, self.clip_obs)
        latent_pi = self.mlp_extractor.forward_actor(norm_obs)
        return torch.clamp(self.action_net(latent_pi), -1.0, 1.0)


def export_rma_actor_onnx(
    model: PPO,
    vec_norm: VecNormalize,
    out_path: str | Path,
    n_parity_samples: int = 32,
    n_bench_iters: int = 500,
) -> Tuple[float, float]:
    """Export fused deterministic RMA actor to ONNX and return (max_abs_diff, latency_ms_per_step)."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    orig_device = model.device
    model.policy.set_training_mode(False)
    fused = FusedRMAActorONNX(model, vec_norm).cpu().eval()
    actor_dim = fused.actor_dim

    dummy = torch.zeros((1, actor_dim), dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            fused,
            dummy,
            str(out_p),
            input_names=["raw_obs"],
            output_names=["residual_action"],
            dynamic_axes={"raw_obs": {0: "batch"}, "residual_action": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )

    model.policy.to(orig_device)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(out_p), sess_options=opts, providers=["CPUExecutionProvider"])

    # Deterministic parity verification against SB3 PPO.predict
    rng = np.random.default_rng(77)
    full_dim = int(model.observation_space.shape[0])
    raw_full = rng.normal(0.0, 0.5, size=(n_parity_samples, full_dim)).astype(np.float32)
    norm_full = vec_norm.normalize_obs(raw_full)

    sb3_acts, _ = model.predict(norm_full, deterministic=True)
    ort_acts = sess.run(["residual_action"], {"raw_obs": raw_full[:, :actor_dim]})[0]
    max_diff = float(np.max(np.abs(sb3_acts - ort_acts)))

    single = raw_full[:1, :actor_dim]
    for _ in range(20):
        sess.run(["residual_action"], {"raw_obs": single})
    t0 = time.perf_counter()
    for _ in range(n_bench_iters):
        sess.run(["residual_action"], {"raw_obs": single})
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_bench_iters
    return max_diff, dt_ms
