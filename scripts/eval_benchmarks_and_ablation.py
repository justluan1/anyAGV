"""Comprehensive 13-Trajectory × 4-Size Classical Benchmark & Scientific Ablation Suite for anyAGV v0.2.0.

Evaluates under identical Stage-2 Heavy Stress DR seeds & AegisSafetyShield:
  1. Classical baselines: Kanayama, Backstepping, Adaptive SMC, NMPC (H=8), Physics Base Law
  2. Proposed anyAGV v0.2.0 ONNX (raw & +4-Layer Parallel Enhancer)
  3. Real trained Gap-1 ablations: Pure Buckingham-Pi (w/o RMA) & Pure RMA (Raw Physical Units)
  4. Modular 4-Layer Parallel Enhancer ablation (+ILC, +GainCal, +EMA, +AntiStic, Full +4L)

Saves structured JSON metrics + publication-grade MATLAB/Simulink white-background figures.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import yaml

from anyagv.control.classical_baselines import (
    AdaptiveSMCController,
    BacksteppingController,
    KanayamaController,
    NMPCController,
)
from anyagv.control.parallel_enhancer import ParallelControlEnhancer, ParallelEnhancerConfig
from anyagv.envs import AnyAGVEnv, DomainRandConfig
from anyagv.envs.universal_env import ACTOR_CURRENT_DIM, ACTOR_DIM
from anyagv.robot_spec import RobotSpec
from anyagv.training.eval_stage1 import (
    ALL_13_TRAJECTORIES,
    UNSEEN_ZERO_SHOT_TRAJECTORIES,
    build_stage_dr,
    get_eval_robot_specs,
)
from scripts.train_ablation_baselines import convert_actor_obs_to_raw_units

# MATLAB / Simulink / IEEE publication palette
_MATLAB_BLUE = "#0072bd"
_MATLAB_ORANGE = "#d95319"
_MATLAB_GOLD = "#edb120"
_MATLAB_PURPLE = "#7e2f8e"
_MATLAB_GREEN = "#77ac30"
_MATLAB_CRIMSON = "#a2142f"
_GRID_GRAY = "#d9d9d9"


def _apply_matlab_style(ax: plt.Axes) -> None:
    ax.set_facecolor("#ffffff")
    ax.set_axisbelow(True)
    ax.grid(True, color=_GRID_GRAY, linestyle="-", linewidth=0.6)
    ax.tick_params(direction="in", top=True, right=True, colors="#000000", labelsize=8.5, length=4.0, width=0.8)
    for sp in ax.spines.values():
        sp.set_color("#000000")
        sp.set_linewidth(0.9)


def _eval_classical_controller(
    name: str,
    ctor: Callable[[RobotSpec], Any],
    dr: DomainRandConfig,
    trajs: Tuple[str, ...] = ALL_13_TRAJECTORIES,
    max_steps: int = 300,
    base_seed: int = 3000,
) -> Dict[str, Any]:
    """Run a classical controller inside identical AnyAGVEnv dynamics, sensor noise/blackouts, and Aegis CBF."""
    specs = get_eval_robot_specs()
    unseen_set = set(UNSEEN_ZERO_SHOT_TRAJECTORIES)
    per_traj_sq: Dict[str, List[float]] = {t: [] for t in trajs}
    per_traj_max: Dict[str, float] = {t: 0.0 for t in trajs}
    per_size_sq: Dict[str, List[float]] = {sz: [] for sz, _ in specs}
    seen_sq: List[float] = []
    unseen_sq: List[float] = []
    all_sq: List[float] = []
    all_head_sq: List[float] = []
    all_spd: List[float] = []
    oob_cnt = 0
    total_eps = 0
    lat_ms_list: List[float] = []

    for si, (sz, spec) in enumerate(specs):
        for ti, tt in enumerate(trajs):
            seed = base_seed + si * 100 + ti * 7
            env = AnyAGVEnv(
                fixed_robot=spec,
                fixed_traj_type=tt,
                dr_config=dr,
                max_episode_steps=max_steps,
                enable_cbf=True,
                enable_enhancer=False,
                seed=seed,
            )
            env.reset(seed=seed)
            assert env.traj is not None
            ctrl = ctor(spec)
            ctrl.reset()

            ep_oob = False
            for _ in range(max_steps):
                s_star = float(env._cached_base[0])
                x_o, y_o, th_o = env._obs_pose
                v_o, w_o = env._obs_vw
                t0 = time.perf_counter()
                v_cand, w_cand = ctrl.compute(env.traj, s_star, x_o, y_o, th_o, v_o, w_o)
                lat_ms_list.append((time.perf_counter() - t0) * 1000.0)

                # Apply identical Aegis CBF + 2nd-order jerk limiter + plant/sensor step
                v_cmd, w_cmd = env.core.apply_cbf_safety_shield(v_cand, w_cand, x_o, y_o, th_o)
                env.core.record_command(v_cmd, w_cmd)
                env.core.advance_time_ref(env.traj, s_star, dt=spec.dt_outer_s)

                env._cmd_queue.append((v_cmd, w_cmd))
                cmd_idx = max(0, len(env._cmd_queue) - 1 - env._cmd_delay_steps)
                v_act, w_act = env._cmd_queue[cmd_idx]

                env._step_idx += 1
                env._t_sec += spec.dt_outer_s
                env._apply_mid_episode_events()
                x_t, y_t, th_t, v_t, w_t = env.plant.step(v_act, w_act, dt=spec.dt_outer_s, substeps=5)
                env._cam_queue.append((x_t, y_t, th_t, v_t, w_t, env.plant.v_kin, env.plant.w_kin))

                # Update noisy/delayed/blackout sensor pose identically to AnyAGVEnv.step()
                L, V, Omega = spec.char_length_m, spec.char_speed_ms, spec.char_omega_rads
                dt = spec.dt_outer_s
                cam_stale = bool(env._in_burst_blackout(env._step_idx) or (env._rng.random() < env.dr.cam_drop_prob))
                if cam_stale:
                    env._time_since_cam += dt
                    v_dr = env.plant.v_kin + float(env._rng.normal(0.0, env.dr.odom_v_noise_rel * V))
                    w_dr = (env.plant.w_kin - env.core.d_hat_w) + float(env._rng.normal(0.0, env.dr.odom_w_noise_rel * Omega))
                    th_m = th_o + 0.5 * w_dr * dt
                    env._obs_pose = (x_o + v_dr * math.cos(th_m) * dt, y_o + v_dr * math.sin(th_m) * dt, th_o + w_dr * dt)
                    env._obs_vw = (v_dr, w_dr)
                else:
                    env._time_since_cam = 0.0
                    jitter = int(env._rng.choice([-1, 1])) if (float(env._rng.random()) < env.dr.latency_jitter_prob) else 0
                    eff_delay = max(0, min(len(env._cam_queue) - 1, env._cam_delay_steps + jitter))
                    qd = env._cam_queue[len(env._cam_queue) - 1 - eff_delay]
                    nx = float(env._rng.normal(0.0, env._ep_cam_noise_rel_l * L))
                    ny = float(env._rng.normal(0.0, env._ep_cam_noise_rel_l * L))
                    nth = float(env._rng.normal(0.0, env._ep_ang_noise_rad))
                    if float(env._rng.random()) < env.dr.ang_spike_prob:
                        nth += float(env._rng.choice([-1.0, 1.0])) * math.radians(float(env._rng.uniform(30.0, 50.0)))
                    b_s = env._ep_odom_slip_blend
                    v_m = b_s * qd[5] + (1.0 - b_s) * qd[3] + float(env._rng.normal(0.0, env.dr.odom_v_noise_rel * V))
                    w_m = b_s * qd[6] + (1.0 - b_s) * qd[4] + float(env._rng.normal(0.0, env.dr.odom_w_noise_rel * Omega))
                    phi_c = env.core.clean_phi_rad(math.degrees(qd[2] + nth), w_m, dt=dt)
                    env._obs_pose = (qd[0] + nx, qd[1] + ny, phi_c)
                    env._obs_vw = (v_m, w_m)

                _, _, xr, yr, thr, _, _, _ = env.traj.project_spatial(x_t, y_t, s_prev=s_star)
                ec = abs(-math.sin(thr) * (x_t - xr) + math.cos(thr) * (y_t - yr)) / L
                eth = abs(((thr - th_t + math.pi) % (2.0 * math.pi)) - math.pi)
                bound = spec.workspace_half_m - 0.15 * spec.body_radius_m
                oob = bool(abs(x_t) > bound or abs(y_t) > bound)

                per_traj_sq[tt].append(ec * ec)
                per_traj_max[tt] = max(per_traj_max[tt], ec)
                per_size_sq[sz].append(ec * ec)
                all_sq.append(ec * ec)
                all_head_sq.append(eth * eth)
                (unseen_sq if tt in unseen_set else seen_sq).append(ec * ec)
                v_gov = env.core.last_v_ref_safe if env.core.last_v_ref_safe > 0.0 else env.traj.spec.v_nom
                if v_gov > 0.05 * V:
                    all_spd.append(float(env.plant.v_long) / float(v_gov))
                if oob:
                    ep_oob = True
                    break

                # Refresh spatial projection cache for next step
                env._build_full_obs(cam_stale=cam_stale)

            total_eps += 1
            if ep_oob:
                oob_cnt += 1
            env.close()

    res = {
        "name": name,
        "overall_cte_rel_l": float(math.sqrt(np.mean(all_sq))),
        "seen_cte_rel_l": float(math.sqrt(np.mean(seen_sq))),
        "unseen_cte_rel_l": float(math.sqrt(np.mean(unseen_sq))),
        "heading_rmse_rad": float(math.sqrt(np.mean(all_head_sq))),
        "mean_speed_ratio": float(np.mean(all_spd)) if all_spd else 0.0,
        "oob_rate": float(oob_cnt / max(1, total_eps)),
        "oob_count": f"{oob_cnt}/{total_eps}",
        "latency_ms": float(np.mean(lat_ms_list)),
        "per_size_cte": {sz: float(math.sqrt(np.mean(v))) for sz, v in per_size_sq.items()},
        "per_traj": {
            t: {"rmse_rel_l": float(math.sqrt(np.mean(per_traj_sq[t]))), "max_rel_l": float(per_traj_max[t])}
            for t in trajs
        },
    }
    print(
        f"[{name:24s}] All={res['overall_cte_rel_l']:.4f}L | Seen={res['seen_cte_rel_l']:.4f}L | "
        f"Unseen={res['unseen_cte_rel_l']:.4f}L | Head={res['heading_rmse_rad']:.3f} | Spd={res['mean_speed_ratio']:.3f} | "
        f"OOB={res['oob_count']} | Lat={res['latency_ms']:.4f} ms",
        flush=True,
    )
    return res


def _eval_rl_or_base(
    name: str,
    dr: DomainRandConfig,
    onnx_sess: Optional[ort.InferenceSession] = None,
    sb3_model: Optional[PPO] = None,
    sb3_vecnorm: Optional[VecNormalize] = None,
    ablation_mode: Optional[str] = None,
    enhancer_cfg: Optional[ParallelEnhancerConfig] = None,
    trajs: Tuple[str, ...] = ALL_13_TRAJECTORIES,
    max_steps: int = 300,
    base_seed: int = 3000,
) -> Dict[str, Any]:
    """Evaluate Base Law, ONNX policy (w/ optional 4-layer enhancer), or SB3 ablation model across all 13 trajs x 4 sizes."""
    specs = get_eval_robot_specs()
    unseen_set = set(UNSEEN_ZERO_SHOT_TRAJECTORIES)
    per_traj_sq: Dict[str, List[float]] = {t: [] for t in trajs}
    per_traj_max: Dict[str, float] = {t: 0.0 for t in trajs}
    per_size_sq: Dict[str, List[float]] = {sz: [] for sz, _ in specs}
    seen_sq: List[float] = []
    unseen_sq: List[float] = []
    all_sq: List[float] = []
    all_head_sq: List[float] = []
    all_spd: List[float] = []
    sat_hits, sat_tot = 0, 0
    oob_cnt, total_eps = 0, 0
    lat_ms_list: List[float] = []

    for si, (sz, spec) in enumerate(specs):
        for ti, tt in enumerate(trajs):
            seed = base_seed + si * 100 + ti * 7
            env = AnyAGVEnv(
                fixed_robot=spec,
                fixed_traj_type=tt,
                dr_config=dr,
                max_episode_steps=max_steps,
                enable_cbf=True,
                enable_enhancer=(enhancer_cfg is not None),
                seed=seed,
            )
            obs, _ = env.reset(seed=seed)
            if enhancer_cfg is not None:
                env.enhancer = ParallelControlEnhancer(spec, enhancer_cfg)

            ep_oob = False
            for _ in range(max_steps):
                t0 = time.perf_counter()
                if onnx_sess is not None:
                    act = np.asarray(
                        onnx_sess.run(["residual_action"], {"raw_obs": obs[:ACTOR_DIM][None, :].astype(np.float32)})[0][0],
                        dtype=np.float32,
                    )
                    sat_hits += int(np.sum(np.abs(np.clip(act, -1.0, 1.0)) > 0.9))
                    sat_tot += 2
                elif sb3_model is not None:
                    obs_t = obs.copy()
                    if ablation_mode == "no_rma":
                        obs_t[ACTOR_CURRENT_DIM:ACTOR_DIM] = 0.0
                    elif ablation_mode == "no_buckingham":
                        obs_t = convert_actor_obs_to_raw_units(obs_t, env)
                    obs_in = sb3_vecnorm.normalize_obs(obs_t[None, :]) if sb3_vecnorm is not None else obs_t[None, :]
                    act_p, _ = sb3_model.predict(obs_in, deterministic=True)
                    act = np.asarray(act_p[0], dtype=np.float32)
                    sat_hits += int(np.sum(np.abs(np.clip(act, -1.0, 1.0)) > 0.9))
                    sat_tot += 2
                else:
                    act = np.zeros(2, dtype=np.float32)
                lat_ms_list.append((time.perf_counter() - t0) * 1000.0)

                obs, _, term, trunc, info = env.step(act)
                ec = float(info["cte_rel_l"])
                eth = float(info["heading_err_rad"])
                per_traj_sq[tt].append(ec * ec)
                per_traj_max[tt] = max(per_traj_max[tt], ec)
                per_size_sq[sz].append(ec * ec)
                all_sq.append(ec * ec)
                all_head_sq.append(eth * eth)
                (unseen_sq if tt in unseen_set else seen_sq).append(ec * ec)
                if float(info["v_gov_ms"]) > 0.05 * spec.v_max_ms:
                    all_spd.append(float(info["v_true_ms"]) / float(info["v_gov_ms"]))
                if bool(info["out_of_bounds"]):
                    ep_oob = True
                if term or trunc:
                    break

            total_eps += 1
            if ep_oob:
                oob_cnt += 1
            env.close()

    res = {
        "name": name,
        "overall_cte_rel_l": float(math.sqrt(np.mean(all_sq))),
        "seen_cte_rel_l": float(math.sqrt(np.mean(seen_sq))),
        "unseen_cte_rel_l": float(math.sqrt(np.mean(unseen_sq))),
        "heading_rmse_rad": float(math.sqrt(np.mean(all_head_sq))),
        "mean_speed_ratio": float(np.mean(all_spd)) if all_spd else 0.0,
        "action_sat_rate": float(sat_hits / max(1, sat_tot)),
        "oob_rate": float(oob_cnt / max(1, total_eps)),
        "oob_count": f"{oob_cnt}/{total_eps}",
        "latency_ms": float(np.mean(lat_ms_list)),
        "per_size_cte": {sz: float(math.sqrt(np.mean(v))) for sz, v in per_size_sq.items()},
        "per_traj": {
            t: {"rmse_rel_l": float(math.sqrt(np.mean(per_traj_sq[t]))), "max_rel_l": float(per_traj_max[t])}
            for t in trajs
        },
    }
    print(
        f"[{name:24s}] All={res['overall_cte_rel_l']:.4f}L | Seen={res['seen_cte_rel_l']:.4f}L | "
        f"Unseen={res['unseen_cte_rel_l']:.4f}L | Head={res['heading_rmse_rad']:.3f} | Spd={res['mean_speed_ratio']:.3f} | "
        f"Sat={res['action_sat_rate']*100:.1f}% | OOB={res['oob_count']} | Lat={res['latency_ms']:.4f} ms",
        flush=True,
    )
    return res


def _render_classical_chart(classical: Dict[str, Dict[str, Any]], out_png: Path) -> None:
    """Render MATLAB/IEEE 2-panel classical benchmark figure: (a) Overall/Seen/Unseen RMSE, (b) Pareto Accuracy vs Latency."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=150, facecolor="#ffffff")
    fig.subplots_adjust(left=0.065, right=0.975, top=0.86, bottom=0.19, wspace=0.26)
    fig.suptitle(
        "Classical Controllers vs anyAGV v0.2.0 — 13 Trajectories × 4 Scales (52 Stage-2 Stress Episodes)",
        color="#000000",
        fontsize=12.0,
        fontweight="bold",
        y=0.955,
    )

    order = ["Kanayama", "Backstepping", "Adaptive SMC", "NMPC (H=8)", "Base Law", "anyAGV v0.2.0", "anyAGV + 4L"]
    names = [k for k in order if k in classical]
    x = np.arange(len(names))
    w = 0.26

    seen_vals = [classical[k]["seen_cte_rel_l"] * 100.0 for k in names]
    unseen_vals = [classical[k]["unseen_cte_rel_l"] * 100.0 for k in names]
    all_vals = [classical[k]["overall_cte_rel_l"] * 100.0 for k in names]

    _apply_matlab_style(ax1)
    ax1.bar(x - w, seen_vals, width=w, color=_MATLAB_BLUE, edgecolor="#000000", linewidth=0.6, label="Seen (10 trajs)")
    ax1.bar(x, unseen_vals, width=w, color=_MATLAB_ORANGE, edgecolor="#000000", linewidth=0.6, label="Unseen Zero-Shot (3 trajs)")
    ax1.bar(x + w, all_vals, width=w, color=_MATLAB_GREEN, edgecolor="#000000", linewidth=0.6, label="All 13 Trajectories")
    for i, v in enumerate(all_vals):
        ax1.text(x[i] + w, v + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#000000", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=22, ha="right", fontsize=8.3, color="#000000")
    ax1.set_ylabel("Cross-Track RMSE [% of L]", color="#000000", fontsize=9.2)
    ax1.set_title("(a) Tracking Accuracy Across 13 Trajectory Families", color="#000000", fontsize=10.0, fontweight="bold")
    y_lo, y_hi = ax1.get_ylim()
    ax1.set_ylim(0.0, y_hi * 1.18)
    leg1 = ax1.legend(loc="upper right", fontsize=8.0, facecolor="#ffffff", edgecolor="#000000", framealpha=0.95, fancybox=False)
    leg1.get_frame().set_linewidth(0.8)

    # Panel (b): Accuracy vs Compute Latency (log x-axis)
    _apply_matlab_style(ax2)
    palette = {
        "Kanayama": (_MATLAB_PURPLE, "s"),
        "Backstepping": (_MATLAB_GOLD, "^"),
        "Adaptive SMC": (_MATLAB_CRIMSON, "D"),
        "NMPC (H=8)": (_MATLAB_ORANGE, "v"),
        "Base Law": ("#555555", "o"),
        "anyAGV v0.2.0": (_MATLAB_BLUE, "*"),
        "anyAGV + 4L": (_MATLAB_GREEN, "P"),
    }
    offsets = {
        "Kanayama": (1.28, 1.05, "left"),
        "Backstepping": (1.28, -1.65, "left"),
        "Adaptive SMC": (1.28, -0.35, "left"),
        "NMPC (H=8)": (0.85, 1.55, "center"),
        "Base Law": (1.25, 0.90, "left"),
        "anyAGV v0.2.0": (1.35, -1.45, "left"),
        "anyAGV + 4L": (1.35, 1.35, "left"),
    }
    for k in names:
        lat = max(classical[k]["latency_ms"], 0.005)
        err = classical[k]["overall_cte_rel_l"] * 100.0
        col, mk = palette.get(k, (_MATLAB_BLUE, "o"))
        ms = 12 if "anyAGV" in k else 8
        ax2.scatter([lat], [err], s=ms * ms, color=col, marker=mk, edgecolor="#000000", linewidth=0.8, zorder=5, label=k)
        dx_mult, dy_off, ha_align = offsets.get(k, (1.2, 0.5, "left"))
        ax2.annotate(
            f"{k}\n({lat:.3f} ms, {err:.2f}%L)",
            xy=(lat, err),
            xytext=(lat * dx_mult, err + dy_off),
            ha=ha_align,
            fontsize=7.3,
            color="#000000",
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6) if abs(dy_off) > 1.1 else None,
        )
    ax2.set_xscale("log")
    ax2.set_xlabel("Compute Latency [ms/step] (log scale, 1 CPU thread)", color="#000000", fontsize=9.2)
    ax2.set_ylabel("All-13 Cross-Track RMSE [% of L]", color="#000000", fontsize=9.2)
    ax2.set_title("(b) Accuracy vs Real-Time Compute Cost (Lower-Left is Better)", color="#000000", fontsize=10.0, fontweight="bold")
    ax2.set_ylim(0.0, max(all_vals) * 1.28)
    ax2.set_xlim(0.003, max(classical[k]["latency_ms"] for k in names) * 5.0)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor="#ffffff")
    plt.close(fig)
    print(f"[Chart] Saved {out_png}")


def _render_ablation_chart(
    gap1: Dict[str, Dict[str, Any]],
    enhancer_abl: Dict[str, Dict[str, Any]],
    out_png: Path,
) -> None:
    """Render MATLAB/IEEE 2-panel ablation chart: (a) Gap-1 Cross-Size 17cm->1.0m Zero-Shot, (b) Modular 4-Layer Enhancer."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=150, facecolor="#ffffff")
    fig.subplots_adjust(left=0.065, right=0.975, top=0.86, bottom=0.17, wspace=0.25)
    fig.suptitle(
        "Scientific Ablation Study — Buckingham-Pi + RMA Synergy & 4-Layer Parallel Enhancer (Stage-2 Stress)",
        color="#000000",
        fontsize=11.8,
        fontweight="bold",
        y=0.955,
    )

    # Panel (a): Gap-1 Cross-Size generalization (17cm -> 1.0m zero-shot)
    _apply_matlab_style(ax1)
    sizes = ["17cm", "40cm", "70cm", "1.0m"]
    x_sz = np.arange(len(sizes))
    styles = [
        ("Base Law", _MATLAB_ORANGE, "--", "s"),
        ("No-Buckingham (Raw RMA)", _MATLAB_CRIMSON, "-.", "^"),
        ("No-RMA (Pure Buck-Pi)", _MATLAB_PURPLE, ":", "D"),
        ("anyAGV v0.2.0 Full", _MATLAB_BLUE, "-", "o"),
    ]
    for lbl, col, ls, mk in styles:
        if lbl not in gap1:
            continue
        ys = [gap1[lbl]["per_size_cte"][sz] * 100.0 for sz in sizes]
        ax1.plot(x_sz, ys, color=col, linestyle=ls, marker=mk, markersize=6.5, linewidth=2.0, label=lbl)
    ax1.axvspan(2.5, 3.3, color="#fef3c7", alpha=0.55, zorder=0)
    ax1.text(2.9, ax1.get_ylim()[1] * 0.92, "Zero-Shot\n1.0m (160kg)", ha="center", va="top", fontsize=7.5, color="#92400e", fontweight="bold")
    ax1.set_xticks(x_sz)
    ax1.set_xticklabels(["17 cm\n(1 kg)", "40 cm\n(18 kg)", "70 cm\n(75 kg)", "1.0 m [0-shot]\n(160 kg)"], fontsize=8.3, color="#000000")
    ax1.set_ylabel("All-13 Cross-Track RMSE [% of L]", color="#000000", fontsize=9.2)
    ax1.set_title("(a) Gap-1 Ablation: Cross-Scale Generalization (17 cm -> 1.0 m)", color="#000000", fontsize=9.8, fontweight="bold")
    y_lo, y_hi = ax1.get_ylim()
    ax1.set_ylim(0.0, y_hi * 1.24)
    leg1 = ax1.legend(loc="upper left", fontsize=7.6, facecolor="#ffffff", edgecolor="#000000", framealpha=0.95, fancybox=False)
    leg1.get_frame().set_linewidth(0.8)

    # Panel (b): Modular 4-Layer Parallel Enhancer Ablation
    _apply_matlab_style(ax2)
    e_order = ["v0.2.0 Base+ONNX", "+SpatialILC", "+GainCal", "+AdaptiveEMA", "+AntiStiction", "Full +4L Enhancer"]
    e_names = [k for k in e_order if k in enhancer_abl]
    xe = np.arange(len(e_names))
    w = 0.34
    e_seen = [enhancer_abl[k]["seen_cte_rel_l"] * 100.0 for k in e_names]
    e_unseen = [enhancer_abl[k]["unseen_cte_rel_l"] * 100.0 for k in e_names]
    ax2.bar(xe - w / 2, e_seen, width=w, color=_MATLAB_BLUE, edgecolor="#000000", linewidth=0.6, label="Seen (10 trajs)")
    ax2.bar(xe + w / 2, e_unseen, width=w, color=_MATLAB_GREEN, edgecolor="#000000", linewidth=0.6, label="Unseen Zero-Shot (3 trajs)")
    for i, (vs, vu) in enumerate(zip(e_seen, e_unseen)):
        ax2.text(xe[i] - w / 2, vs + 0.08, f"{vs:.2f}", ha="center", va="bottom", fontsize=7.0, color="#000000")
        ax2.text(xe[i] + w / 2, vu + 0.08, f"{vu:.2f}", ha="center", va="bottom", fontsize=7.0, color="#000000")
    ax2.set_xticks(xe)
    ax2.set_xticklabels(e_names, rotation=20, ha="right", fontsize=8.0, color="#000000")
    ax2.set_ylabel("Cross-Track RMSE [% of L]", color="#000000", fontsize=9.2)
    ax2.set_title("(b) Modular 4-Layer Parallel Enhancer Ablation", color="#000000", fontsize=9.8, fontweight="bold")
    y2_lo, y2_hi = ax2.get_ylim()
    ax2.set_ylim(0.0, y2_hi * 1.24)
    leg2 = ax2.legend(loc="upper right", fontsize=8.0, facecolor="#ffffff", edgecolor="#000000", framealpha=0.95, fancybox=False)
    leg2.get_frame().set_linewidth(0.8)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor="#ffffff")
    plt.close(fig)
    print(f"[Chart] Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 13-trajectory classical + ablation benchmarks.")
    parser.add_argument("--config", type=str, default="configs/train_universal.yaml")
    parser.add_argument("--stage", type=str, default="stage2_payload_slip_stress")
    parser.add_argument("--onnx", type=str, default="models/anyagv_stage2_3m.onnx")
    parser.add_argument("--ablation-root", type=str, default="outputs/ablations")
    parser.add_argument("--out-json", type=str, default="outputs/benchmarks/v020_full_benchmark.json")
    parser.add_argument("--assets-dir", type=str, default="assets")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dr = build_stage_dr(cfg["stages"][args.stage])

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, sess_options=opts, providers=["CPUExecutionProvider"])

    print("\n=== 1. CLASSICAL CONTROLLERS vs anyAGV v0.2.0 (13 Trajs x 4 Sizes = 52 Stress Episodes) ===")
    classical: Dict[str, Dict[str, Any]] = {}
    classical["Kanayama"] = _eval_classical_controller("Kanayama", KanayamaController, dr)
    classical["Backstepping"] = _eval_classical_controller("Backstepping", BacksteppingController, dr)
    classical["Adaptive SMC"] = _eval_classical_controller("Adaptive SMC", AdaptiveSMCController, dr)
    classical["NMPC (H=8)"] = _eval_classical_controller("NMPC (H=8)", NMPCController, dr)
    classical["Base Law"] = _eval_rl_or_base("Base Law", dr)
    classical["anyAGV v0.2.0"] = _eval_rl_or_base("anyAGV v0.2.0", dr, onnx_sess=sess)
    classical["anyAGV + 4L"] = _eval_rl_or_base("anyAGV + 4L", dr, onnx_sess=sess, enhancer_cfg=ParallelEnhancerConfig())

    print("\n=== 2. GAP-1 SCIENTIFIC ABLATION (Buckingham-Pi vs RMA Synergy, Real Trained Models) ===")
    gap1: Dict[str, Dict[str, Any]] = {
        "Base Law": classical["Base Law"],
        "anyAGV v0.2.0 Full": classical["anyAGV v0.2.0"],
    }
    abl_root = Path(args.ablation_root)
    for key_lbl, sub, mode in (
        ("No-RMA (Pure Buck-Pi)", "no_rma", "no_rma"),
        ("No-Buckingham (Raw RMA)", "no_buckingham", "no_buckingham"),
    ):
        ckpt = abl_root / sub
        if (ckpt / "model.zip").exists() and (ckpt / "vecnorm.pkl").exists():
            dummy = DummyVecEnv([lambda: AnyAGVEnv(dr_config=dr, seed=0)])
            vn = VecNormalize.load(str(ckpt / "vecnorm.pkl"), dummy)
            vn.training = False
            vn.norm_reward = False
            mdl = PPO.load(str(ckpt / "model.zip"), device="cpu")
            gap1[key_lbl] = _eval_rl_or_base(key_lbl, dr, sb3_model=mdl, sb3_vecnorm=vn, ablation_mode=mode)
            dummy.close()
        else:
            print(f"[Warn] Ablation checkpoint not found: {ckpt}")

    print("\n=== 3. MODULAR 4-LAYER PARALLEL ENHANCER ABLATION ===")
    enhancer_abl: Dict[str, Dict[str, Any]] = {
        "v0.2.0 Base+ONNX": classical["anyAGV v0.2.0"],
        "+SpatialILC": _eval_rl_or_base(
            "+SpatialILC",
            dr,
            onnx_sess=sess,
            enhancer_cfg=ParallelEnhancerConfig(enable_ilc=True, enable_gain_cal=False, enable_adaptive_ema=False, enable_anti_stiction=False),
        ),
        "+GainCal": _eval_rl_or_base(
            "+GainCal",
            dr,
            onnx_sess=sess,
            enhancer_cfg=ParallelEnhancerConfig(enable_ilc=False, enable_gain_cal=True, enable_adaptive_ema=False, enable_anti_stiction=False),
        ),
        "+AdaptiveEMA": _eval_rl_or_base(
            "+AdaptiveEMA",
            dr,
            onnx_sess=sess,
            enhancer_cfg=ParallelEnhancerConfig(enable_ilc=False, enable_gain_cal=False, enable_adaptive_ema=True, enable_anti_stiction=False),
        ),
        "+AntiStiction": _eval_rl_or_base(
            "+AntiStiction",
            dr,
            onnx_sess=sess,
            enhancer_cfg=ParallelEnhancerConfig(enable_ilc=False, enable_gain_cal=False, enable_adaptive_ema=False, enable_anti_stiction=True),
        ),
        "Full +4L Enhancer": classical["anyAGV + 4L"],
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"stage": args.stage, "onnx": args.onnx, "classical": classical, "gap1_ablation": gap1, "enhancer_ablation": enhancer_abl}
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Saved] {out_p}")

    assets_p = Path(args.assets_dir)
    _render_classical_chart(classical, assets_p / "benchmark_classical_vs_anyagv.png")
    _render_ablation_chart(gap1, enhancer_abl, assets_p / "ablation_study_summary.png")


if __name__ == "__main__":
    main()
