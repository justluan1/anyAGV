"""Train real PPO ablation baselines for anyAGV Gap-1 validation:
  1. pure_buckingham_no_rma: Dimensionless Buckingham-Pi obs with 72D RMA temporal history zeroed out.
  2. raw_units_no_buckingham: RMA 1D-CNN history enabled, but Actor obs converted to unnormalized raw physical units (m, m/s, rad/s, 1/m).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import functools
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import gymnasium as gym
import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from anyagv.envs import AnyAGVEnv, DomainRandConfig
from anyagv.envs.universal_env import ACTOR_CURRENT_DIM, ACTOR_DIM, HISTORY_FEAT_DIM, HISTORY_STEPS
from anyagv.training.eval_stage1 import build_stage_dr
from anyagv.training.rma_policy import RMAAsymmetricActorCriticPolicy


def convert_actor_obs_to_raw_units(obs: np.ndarray, env: AnyAGVEnv) -> np.ndarray:
    """Convert Actor's 116D Buckingham-Pi obs back to unnormalized raw physical units (m, m/s, rad/s, 1/m).

    Leaves Critic's privileged block obs[116:144] untouched so only the deployed Actor loses scale invariance.
    """
    out = obs.copy()
    spec = env.spec_robot
    L = float(spec.char_length_m)
    V = float(spec.char_speed_ms)
    T_c = float(spec.char_time_s)
    Omega = float(spec.char_omega_rads)

    # Current 44D physical un-scaling (clamped to observation_space [-10, 10])
    out[0] *= L                    # ex [m]
    out[1] *= L                    # ey [m]
    out[4] *= L * T_c              # integral_ey [m*s]
    out[5] *= V                    # v_obs [m/s]
    out[6] *= Omega                # w_obs [rad/s]
    out[7] *= V                    # prev_v [m/s]
    out[8] *= Omega                # prev_w [rad/s]
    out[9] /= max(L, 1e-3)         # kappa [1/m]
    out[10] /= max(L, 1e-3)        # kappa_max [1/m]
    out[11:17] *= 1.5 * L          # lookahead [m]
    out[17] *= V                   # v_base [m/s]
    out[18] *= Omega               # w_base [rad/s]
    out[19:25] *= V                # wheel_prof [m/s]
    out[29] *= V                   # v_gov [m/s]
    out[30] *= V                   # v_err [m/s]
    out[31] *= Omega               # w_err [rad/s]
    out[32] *= Omega               # d_hat_w [rad/s]
    out[34] *= T_c                 # time_since_cam [s]
    out[35] *= V                   # dv_auth [m/s]
    out[36] *= Omega               # dw_auth [rad/s]
    out[38] *= L                   # |ey| [m]

    # 72D temporal history (12 x 6): [v_cmd, w_cmd, v_obs, w_obs, ey, e_th]
    h = out[ACTOR_CURRENT_DIM:ACTOR_DIM].reshape(HISTORY_STEPS, HISTORY_FEAT_DIM)
    h[:, 0] *= V
    h[:, 1] *= Omega
    h[:, 2] *= V
    h[:, 3] *= Omega
    h[:, 4] *= L
    out[ACTOR_CURRENT_DIM:ACTOR_DIM] = h.ravel()

    out[:ACTOR_DIM] = np.clip(out[:ACTOR_DIM], -10.0, 10.0)
    return out


class AblationObsWrapper(gym.Wrapper):
    """Wrap AnyAGVEnv for clean ablation training & evaluation."""

    def __init__(self, env: AnyAGVEnv, mode: str) -> None:
        super().__init__(env)
        assert mode in ("no_rma", "no_buckingham"), f"Unknown ablation mode: {mode}"
        self.mode = mode

    def _transform(self, obs: np.ndarray) -> np.ndarray:
        if self.mode == "no_rma":
            out = obs.copy()
            out[ACTOR_CURRENT_DIM:ACTOR_DIM] = 0.0
            return out
        return convert_actor_obs_to_raw_units(obs, self.env)  # type: ignore[arg-type]

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._transform(obs), info

    def step(self, action):
        obs, rew, term, trunc, info = self.env.step(action)
        return self._transform(obs), rew, term, trunc, info


def _make_ablation_env(seed: int, dr_dict: Dict[str, Any], mode: str, reward_kwargs: Dict[str, float]) -> gym.Env:
    dr = DomainRandConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in dr_dict.items()})
    base = AnyAGVEnv(dr_config=dr, seed=seed, **reward_kwargs)
    return AblationObsWrapper(base, mode=mode)


def train_ablation(
    mode: str,
    cfg_path: str | Path,
    out_dir: str | Path,
    stage1_steps: int = 400_000,
    stage2_steps: int = 800_000,
    n_envs: int = 16,
    w_act_l2: float = 0.010,
    w_progress: float = 1.25,
) -> Path:
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    ppo_cfg = cfg["ppo"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reward_kwargs = {"w_smooth": 0.08, "w_jerk": 0.06, "w_progress": float(w_progress), "w_act_l2": float(w_act_l2)}

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Phase 1: Stage-1 nominal warmup (400k steps) for clean base convergence
    dr1 = asdict(build_stage_dr(cfg["stages"]["stage1_nominal_multiscale"]))
    env1_fns = [functools.partial(_make_ablation_env, 500 + i, dr1, mode, reward_kwargs) for i in range(n_envs)]
    base1 = SubprocVecEnv(env1_fns) if n_envs > 1 else DummyVecEnv(env1_fns)
    vec1 = VecNormalize(base1, training=True, norm_obs=True, norm_reward=True, clip_obs=10.0)

    n_steps = int(ppo_cfg["n_steps"])
    model = PPO(
        policy=RMAAsymmetricActorCriticPolicy,
        env=vec1,
        learning_rate=lambda p: 7.5e-5 + p * (3.0e-4 - 7.5e-5),
        n_steps=n_steps,
        batch_size=min(int(ppo_cfg["batch_size"]), n_steps * n_envs),
        n_epochs=int(ppo_cfg["n_epochs"]),
        gamma=float(ppo_cfg["gamma"]),
        gae_lambda=float(ppo_cfg["gae_lambda"]),
        clip_range=float(ppo_cfg["clip_range"]),
        ent_coef=float(ppo_cfg["ent_coef"]),
        max_grad_norm=float(ppo_cfg["max_grad_norm"]),
        policy_kwargs={
            "net_arch": {"pi": [int(ppo_cfg["hidden_dim"])], "vf": [int(ppo_cfg["hidden_dim"])]},
            "latent_dim": int(ppo_cfg["latent_dim"]),
        },
        device=device,
        verbose=0,
    )
    print(f"[Ablation:{mode}] Stage-1 ({stage1_steps:,} steps) on {device}...", flush=True)
    model.learn(total_timesteps=stage1_steps)
    tmp_s1 = out_p / "tmp_s1"
    tmp_s1.mkdir(exist_ok=True)
    model.save(str(tmp_s1 / "model.zip"))
    vec1.save(str(tmp_s1 / "vecnorm.pkl"))
    vec1.close()

    # Phase 2: Stage-2 payload+slip stress (800k steps)
    dr2 = asdict(build_stage_dr(cfg["stages"]["stage2_payload_slip_stress"]))
    env2_fns = [functools.partial(_make_ablation_env, 700 + i, dr2, mode, reward_kwargs) for i in range(n_envs)]
    base2 = SubprocVecEnv(env2_fns) if n_envs > 1 else DummyVecEnv(env2_fns)
    vec2 = VecNormalize.load(str(tmp_s1 / "vecnorm.pkl"), base2)
    vec2.training = True
    vec2.norm_reward = True

    model2 = PPO.load(
        str(tmp_s1 / "model.zip"),
        env=vec2,
        device=device,
        custom_objects={"learning_rate": lambda p: 3.0e-5 + p * (1.2e-4 - 3.0e-5)},
    )
    print(f"[Ablation:{mode}] Stage-2 ({stage2_steps:,} steps) on {device}...", flush=True)
    model2.learn(total_timesteps=stage2_steps, reset_num_timesteps=False)

    model2.save(str(out_p / "model.zip"))
    vec2.save(str(out_p / "vecnorm.pkl"))
    vec2.close()
    meta = {
        "mode": mode,
        "stage1_steps": stage1_steps,
        "stage2_steps": stage2_steps,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_p / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Ablation:{mode}] Saved -> {out_p} ({meta['elapsed_s']}s)", flush=True)
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser(description="Train real PPO ablation baselines.")
    parser.add_argument("--mode", choices=["no_rma", "no_buckingham", "both"], default="both")
    parser.add_argument("--config", type=str, default="configs/train_universal.yaml")
    parser.add_argument("--out-root", type=str, default="outputs/ablations")
    parser.add_argument("--stage1-steps", type=int, default=400_000)
    parser.add_argument("--stage2-steps", type=int, default=800_000)
    parser.add_argument("--n-envs", type=int, default=16)
    args = parser.parse_args()

    modes = ["no_rma", "no_buckingham"] if args.mode == "both" else [args.mode]
    for m in modes:
        train_ablation(
            mode=m,
            cfg_path=args.config,
            out_dir=Path(args.out_root) / m,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
            n_envs=args.n_envs,
        )


if __name__ == "__main__":
    main()
