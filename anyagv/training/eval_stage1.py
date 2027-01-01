"""Deterministic 4-Size Stage-1 Evaluation Suite (17cm, 40cm, 70cm, 1.0m) for anyAGV."""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from anyagv.envs import AnyAGVEnv, DomainRandConfig
from anyagv.robot_spec import RobotSpec
from anyagv.trajectories import ANALYTICAL_TRAJECTORY_TYPES, PROCEDURAL_TRAJECTORY_TYPES


EVAL_TRAJECTORIES: Tuple[str, ...] = (
    "circle",
    "eight",
    "butterfly",
    "rounded_rect",
    "open_point_to_point",
)

ALL_13_TRAJECTORIES: Tuple[str, ...] = tuple(ANALYTICAL_TRAJECTORY_TYPES) + tuple(PROCEDURAL_TRAJECTORY_TYPES)
UNSEEN_ZERO_SHOT_TRAJECTORIES: Tuple[str, ...] = ("rose3", "lissajous_2_3", "star_petal")


def get_eval_robot_specs() -> List[Tuple[str, RobotSpec]]:
    """Return the fixed 4-size evaluation fleet (17 cm, 40 cm, 70 cm, 1.0 m)."""
    heavy_1m = RobotSpec(
        name="industrial_100cm",
        wheel_radius_m=0.16,
        axle_track_m=1.00,
        body_radius_m=0.62,
        v_max_ms=1.60,
        v_min_ms=-0.35,
        w_max_rads=1.80,
        a_lat_max_ms2=0.80,
        a_brake_max_ms2=1.80,
        j_max_ms3=10.0,
        j_w_max_rads3=40.0,
        workspace_half_m=4.00,
        nominal_mass_kg=160.0,
        nominal_yaw_inertia_kgm2=20.0,
        nominal_motor_lag_s=0.18,
    )
    return [
        ("17cm", RobotSpec.mini_robot_17cm()),
        ("40cm", RobotSpec.agv_40cm()),
        ("70cm", RobotSpec.heavy_70cm()),
        ("1.0m", heavy_1m),
    ]


def build_stage_dr(stage_cfg: Dict[str, Any]) -> DomainRandConfig:
    """Construct DomainRandConfig from a YAML stage block."""
    tuple_keys = {
        "axle_track_range_m",
        "v_max_per_l_range",
        "mass_scale_range",
        "inertia_scale_range",
        "tau_over_tc_range",
        "deadzone_rel_v_range",
        "lat_slip_range",
        "com_x_range",
        "com_y_range",
        "slope_rad_range",
        "torque_accel_rel_range",
        "cam_delay_steps_range",
        "cmd_delay_steps_range",
        "cam_noise_rel_l_range",
        "ang_noise_rad_range",
        "odom_slip_blend_range",
        "burst_blackout_steps_range",
    }
    scalar_keys = {
        "latency_jitter_prob",
        "odom_v_noise_rel",
        "odom_w_noise_rel",
        "cam_drop_prob",
        "burst_blackout_prob",
        "ang_spike_prob",
        "payload_jump_prob",
        "floor_patch_prob",
    }
    kwargs: Dict[str, Any] = {}
    for k in tuple_keys:
        if k in stage_cfg:
            kwargs[k] = tuple(stage_cfg[k])
    for k in scalar_keys:
        if k in stage_cfg:
            kwargs[k] = float(stage_cfg[k])
    return DomainRandConfig(**kwargs)


def evaluate_policy_4sizes(
    model: Optional[PPO],
    vec_norm: Optional[VecNormalize],
    dr_config: DomainRandConfig,
    max_episode_steps: int = 300,
    base_seed: int = 2026,
    reward_kwargs: Optional[Dict[str, float]] = None,
    trajectories: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Any]:
    """Evaluate Zero-Residual Baseline (model=None) or PPO policy on all 4 AGV sizes deterministically."""
    r_kw = reward_kwargs or {}
    traj_list = EVAL_TRAJECTORIES if trajectories is None else tuple(trajectories)
    per_size: Dict[str, Dict[str, Any]] = {}

    all_rewards: List[float] = []
    all_cte_sq: List[float] = []
    all_head_sq: List[float] = []
    all_speed_ratios: List[float] = []
    all_jerks: List[float] = []
    all_oobs: List[float] = []
    all_docks: List[float] = []
    all_sat_hits = 0
    all_sat_total = 0

    for size_idx, (size_label, spec) in enumerate(get_eval_robot_specs()):
        s_rewards: List[float] = []
        s_cte_sq: List[float] = []
        s_head_sq: List[float] = []
        s_speed_ratios: List[float] = []
        s_jerks: List[float] = []
        s_oobs: List[float] = []
        s_docks: List[float] = []
        s_sat_hits = 0
        s_sat_total = 0
        per_traj: Dict[str, Dict[str, float]] = {}

        for traj_idx, traj_type in enumerate(traj_list):
            ep_seed = base_seed + size_idx * 100 + traj_idx * 11
            env = AnyAGVEnv(
                fixed_robot=spec,
                fixed_traj_type=traj_type,
                dr_config=dr_config,
                max_episode_steps=max_episode_steps,
                enable_cbf=True,
                enable_enhancer=False,
                seed=ep_seed,
                **r_kw,
            )
            obs, _ = env.reset(seed=ep_seed)

            ep_rew = 0.0
            ep_cte_sq: List[float] = []
            ep_head_sq: List[float] = []
            ep_sr: List[float] = []
            ep_jk: List[float] = []
            ep_oob = False
            ep_dock_ok = False

            for _ in range(max_episode_steps):
                if model is None:
                    act = np.zeros(2, dtype=np.float32)
                else:
                    obs_in = vec_norm.normalize_obs(obs[None, :]) if vec_norm is not None else obs[None, :]
                    act_pred, _ = model.predict(obs_in, deterministic=True)
                    act = np.asarray(act_pred[0], dtype=np.float32)
                    act_clip = np.clip(act, -1.0, 1.0)
                    s_sat_hits += int(np.sum(np.abs(act_clip) > 0.9))
                    s_sat_total += 2

                obs, rew, term, trunc, info = env.step(act)
                ep_rew += float(rew)
                c_rel = float(info["cte_rel_l"])
                h_err = float(info["heading_err_rad"])
                ep_cte_sq.append(c_rel * c_rel)
                ep_head_sq.append(h_err * h_err)
                ep_jk.append(float(info["jerk_norm"]))

                v_gov = float(info["v_gov_ms"])
                if traj_type != "open_point_to_point" or float(info["dist_to_goal_rel_l"]) > 0.25:
                    if v_gov > 0.05 * spec.v_max_ms:
                        ep_sr.append(float(info["v_true_ms"]) / v_gov)

                if bool(info["out_of_bounds"]):
                    ep_oob = True

                if traj_type == "open_point_to_point":
                    assert env.traj is not None
                    d_goal = env.traj.distance_to_goal(env.plant.x, env.plant.y)
                    if bool(info["dock_latched"]) or (
                        d_goal < 0.25 * spec.axle_track_m and abs(float(info["v_true_ms"])) < 0.12 * spec.v_max_ms
                    ):
                        ep_dock_ok = True

                if term or trunc:
                    break

            env.close()
            s_rewards.append(ep_rew)
            s_cte_sq.extend(ep_cte_sq)
            s_head_sq.extend(ep_head_sq)
            s_speed_ratios.extend(ep_sr)
            s_jerks.extend(ep_jk)
            s_oobs.append(1.0 if ep_oob else 0.0)
            if traj_type == "open_point_to_point":
                s_docks.append(1.0 if ep_dock_ok else 0.0)

            per_traj[traj_type] = {
                "reward": float(ep_rew),
                "cross_track_rmse_rel_l": float(math.sqrt(np.mean(ep_cte_sq))),
                "heading_rmse_rad": float(math.sqrt(np.mean(ep_head_sq))),
                "oob": 1.0 if ep_oob else 0.0,
            }

        per_size[size_label] = {
            "axle_track_m": spec.axle_track_m,
            "mean_reward": float(np.mean(s_rewards)),
            "cross_track_rmse_rel_l": float(math.sqrt(np.mean(s_cte_sq))),
            "heading_rmse_rad": float(math.sqrt(np.mean(s_head_sq))),
            "mean_speed_ratio": float(np.mean(s_speed_ratios)) if s_speed_ratios else 1.0,
            "mean_jerk": float(np.mean(s_jerks)),
            "oob_rate": float(np.mean(s_oobs)),
            "docking_success_rate": float(np.mean(s_docks)) if s_docks else 0.0,
            "action_sat_rate": float(s_sat_hits / max(1, s_sat_total)),
            "per_traj": per_traj,
        }

        all_rewards.extend(s_rewards)
        all_cte_sq.extend(s_cte_sq)
        all_head_sq.extend(s_head_sq)
        all_speed_ratios.extend(s_speed_ratios)
        all_jerks.extend(s_jerks)
        all_oobs.extend(s_oobs)
        all_docks.extend(s_docks)
        all_sat_hits += s_sat_hits
        all_sat_total += s_sat_total

    overall = {
        "mean_reward": float(np.mean(all_rewards)),
        "cross_track_rmse_rel_l": float(math.sqrt(np.mean(all_cte_sq))),
        "heading_rmse_rad": float(math.sqrt(np.mean(all_head_sq))),
        "mean_speed_ratio": float(np.mean(all_speed_ratios)) if all_speed_ratios else 1.0,
        "mean_jerk": float(np.mean(all_jerks)),
        "oob_rate": float(np.mean(all_oobs)),
        "docking_success_rate": float(np.mean(all_docks)) if all_docks else 0.0,
        "action_sat_rate": float(all_sat_hits / max(1, all_sat_total)),
    }
    return {"overall": overall, "per_size": per_size}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic 4-size Stage-1 evaluation.")
    parser.add_argument("--config", type=str, default="configs/train_universal.yaml")
    parser.add_argument("--stage", type=str, default="stage1_nominal_multiscale")
    parser.add_argument("--baseline", action="store_true", help="Evaluate Zero-Residual Baseline (act=[0,0])")
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--out", type=str, default="outputs/stage1_gated/baseline_metrics.json")
    parser.add_argument("--w-smooth", type=float, default=0.08)
    parser.add_argument("--w-jerk", type=float, default=0.06)
    parser.add_argument("--w-progress", type=float, default=0.0)
    parser.add_argument("--w-act-l2", type=float, default=0.0)
    parser.add_argument("--all-trajs", action="store_true", help="Evaluate all 13 trajectory families (10 seen + 3 unseen)")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dr = build_stage_dr(cfg["stages"][args.stage])
    reward_kwargs = {
        "w_smooth": float(args.w_smooth),
        "w_jerk": float(args.w_jerk),
        "w_progress": float(args.w_progress),
        "w_act_l2": float(args.w_act_l2),
    }

    model: Optional[PPO] = None
    vec_norm: Optional[VecNormalize] = None
    if not args.baseline and args.checkpoint_dir is not None:
        from stable_baselines3.common.vec_env import DummyVecEnv

        ckpt_dir = Path(args.checkpoint_dir)
        dummy = DummyVecEnv([lambda: AnyAGVEnv(dr_config=dr, seed=0, **reward_kwargs)])
        vec_norm = VecNormalize.load(str(ckpt_dir / "vecnorm.pkl"), dummy)
        vec_norm.training = False
        vec_norm.norm_reward = False
        model = PPO.load(str(ckpt_dir / "model.zip"), device="cpu")

    traj_sel = ALL_13_TRAJECTORIES if args.all_trajs else EVAL_TRAJECTORIES
    report = evaluate_policy_4sizes(
        model=model, vec_norm=vec_norm, dr_config=dr, reward_kwargs=reward_kwargs, trajectories=traj_sel
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    ov = report["overall"]
    print(
        f"[Eval] overall | rew={ov['mean_reward']:.2f} | cte/L={ov['cross_track_rmse_rel_l']:.4f} | "
        f"head={ov['heading_rmse_rad']:.4f} | spd={ov['mean_speed_ratio']:.3f} | "
        f"jerk={ov['mean_jerk']:.4f} | oob={ov['oob_rate']*100:.1f}% | dock={ov['docking_success_rate']*100:.0f}% | "
        f"sat={ov['action_sat_rate']*100:.1f}%"
    )
    for sz, m in report["per_size"].items():
        print(
            f"  [{sz:4s}] rew={m['mean_reward']:.2f} | cte/L={m['cross_track_rmse_rel_l']:.4f} | "
            f"head={m['heading_rmse_rad']:.4f} | spd={m['mean_speed_ratio']:.3f} | "
            f"jerk={m['mean_jerk']:.4f} | oob={m['oob_rate']*100:.1f}% | dock={m['docking_success_rate']*100:.0f}%"
        )


if __name__ == "__main__":
    main()
