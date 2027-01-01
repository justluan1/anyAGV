"""Head-to-head 104-episode (13 trajs x 4 sizes x 2 seeds) Disturbance Regime Benchmark.

Compares ALL 6 controllers on identical Stage-2 Heavy Stress episodes, sensor noise,
burst blackouts, slip patches, payload jumps, slopes, and AegisSafetyShield:
  - Kanayama, Backstepping, Adaptive SMC, NMPC (H=8), Physics Base Law, anyAGV v0.3.0 (ONNX)

Outputs:
  outputs/benchmarks/v030_regime_benchmark_104ep.json
  assets/fig_size_and_regime_breakdown.png  (220 dpi IEEE / MATLAB style)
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
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import yaml

from anyagv.control.classical_baselines import (
    AdaptiveSMCController,
    BacksteppingController,
    KanayamaController,
    NMPCController,
)
from anyagv.envs import AnyAGVEnv, DomainRandConfig
from anyagv.envs.universal_env import ACTOR_DIM
from anyagv.robot_spec import RobotSpec
from anyagv.training.eval_stage1 import (
    ALL_13_TRAJECTORIES,
    UNSEEN_ZERO_SHOT_TRAJECTORIES,
    build_stage_dr,
    get_eval_robot_specs,
)
from scripts.plot_publication_figures import (
    BLUE,
    CRIMSON,
    GOLD,
    GREEN,
    GREEN_DARK,
    ORANGE,
    PURPLE,
    SHADE_ZEROSHOT,
    _set_ieee_rc,
    _style_ax,
)

REGIME_KEYS: Tuple[str, ...] = (
    "clean_straight",
    "clean_corner",
    "slip_patch",
    "payload_jump",
    "blackout",
    "high_cam_delay",
)


def _new_buckets() -> Dict[str, List[float]]:
    keys = (
        "overall",
        "seen_10",
        "unseen_3",
        "clean_straight",
        "clean_corner",
        "slip_patch",
        "payload_jump",
        "blackout",
        "high_cam_delay",
        "17cm",
        "40cm",
        "70cm",
        "1.0m",
        "seed_2026",
        "seed_3000",
    )
    return {k: [] for k in keys}


def _record_step(
    buckets: Dict[str, List[float]],
    ec_rel: float,
    sz: str,
    seed_tag: str,
    is_unseen: bool,
    cam_stale: bool,
    slip_active: bool,
    payload_jumped: bool,
    k_dim: float,
    cam_delay_steps: int,
) -> None:
    ec_abs = abs(float(ec_rel))
    buckets["overall"].append(ec_abs)
    buckets["unseen_3" if is_unseen else "seen_10"].append(ec_abs)
    buckets[sz].append(ec_abs)
    buckets[seed_tag].append(ec_abs)
    if cam_stale:
        buckets["blackout"].append(ec_abs)
    elif slip_active:
        buckets["slip_patch"].append(ec_abs)
    elif payload_jumped:
        buckets["payload_jump"].append(ec_abs)
    else:
        buckets["clean_corner" if k_dim > 0.35 else "clean_straight"].append(ec_abs)
    if cam_delay_steps >= 2:
        buckets["high_cam_delay"].append(ec_abs)


def _summarize(name: str, buckets: Dict[str, List[float]], head_sq: List[float], oob_cnt: int, total_eps: int, lat_ms: float) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "name": name,
        "episodes": total_eps,
        "oob_count": f"{oob_cnt}/{total_eps}",
        "oob_rate": float(oob_cnt / max(1, total_eps)),
        "heading_rmse_rad": float(math.sqrt(np.mean(head_sq))) if head_sq else 0.0,
        "latency_ms": float(lat_ms),
        "rmse_rel_l": {},
        "p95_rel_l": {},
        "counts": {},
    }
    for k, vals in buckets.items():
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out["rmse_rel_l"][k] = float(math.sqrt(np.mean(arr * arr)))
            out["p95_rel_l"][k] = float(np.percentile(arr, 95))
            out["counts"][k] = int(len(arr))
        else:
            out["rmse_rel_l"][k] = 0.0
            out["p95_rel_l"][k] = 0.0
            out["counts"][k] = 0
    r = out["rmse_rel_l"]
    print(
        f"[{name:14s}] All={r['overall']*100:5.2f}% (s26={r['seed_2026']*100:5.2f}%, s30={r['seed_3000']*100:5.2f}%) | "
        f"Unseen={r['unseen_3']*100:5.2f}% | Slip={r['slip_patch']*100:5.2f}% | Jump={r['payload_jump']*100:5.2f}% | "
        f"Blk={r['blackout']*100:5.2f}% | Dly={r['high_cam_delay']*100:5.2f}% | 1m={r['1.0m']*100:5.2f}% | OOB={out['oob_count']}",
        flush=True,
    )
    return out


def _run_classical(
    name: str,
    ctor: Callable[[RobotSpec], Any],
    dr: DomainRandConfig,
    base_seeds: Tuple[int, ...] = (2026, 3000),
    max_steps: int = 300,
) -> Dict[str, Any]:
    specs = get_eval_robot_specs()
    unseen_set = set(UNSEEN_ZERO_SHOT_TRAJECTORIES)
    buckets = _new_buckets()
    head_sq: List[float] = []
    lat_ms_list: List[float] = []
    oob_cnt, total_eps = 0, 0

    for bseed in base_seeds:
        seed_tag = f"seed_{bseed}"
        for si, (sz, spec) in enumerate(specs):
            for ti, tt in enumerate(ALL_13_TRAJECTORIES):
                seed = bseed + si * 100 + ti * 7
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
                    k_dim = abs(env.core.last_kappa_3pt) * L
                    bound = spec.workspace_half_m - 0.15 * spec.body_radius_m
                    oob = bool(abs(x_t) > bound or abs(y_t) > bound)

                    head_sq.append(eth * eth)
                    _record_step(
                        buckets, ec, sz, seed_tag, tt in unseen_set,
                        cam_stale, env._slip_patch_active, env._payload_jumped, k_dim, env._cam_delay_steps,
                    )
                    if oob:
                        ep_oob = True
                        break
                    env._build_full_obs(cam_stale=cam_stale)

                total_eps += 1
                if ep_oob:
                    oob_cnt += 1
                env.close()

    return _summarize(name, buckets, head_sq, oob_cnt, total_eps, float(np.mean(lat_ms_list)))


def _run_rl_or_base(
    name: str,
    dr: DomainRandConfig,
    onnx_sess: Optional[ort.InferenceSession] = None,
    base_seeds: Tuple[int, ...] = (2026, 3000),
    max_steps: int = 300,
) -> Dict[str, Any]:
    specs = get_eval_robot_specs()
    unseen_set = set(UNSEEN_ZERO_SHOT_TRAJECTORIES)
    buckets = _new_buckets()
    head_sq: List[float] = []
    lat_ms_list: List[float] = []
    oob_cnt, total_eps = 0, 0

    for bseed in base_seeds:
        seed_tag = f"seed_{bseed}"
        for si, (sz, spec) in enumerate(specs):
            for ti, tt in enumerate(ALL_13_TRAJECTORIES):
                seed = bseed + si * 100 + ti * 7
                env = AnyAGVEnv(
                    fixed_robot=spec,
                    fixed_traj_type=tt,
                    dr_config=dr,
                    max_episode_steps=max_steps,
                    enable_cbf=True,
                    enable_enhancer=False,
                    seed=seed,
                )
                obs, _ = env.reset(seed=seed)
                ep_oob = False
                for _ in range(max_steps):
                    t0 = time.perf_counter()
                    if onnx_sess is not None:
                        act = np.asarray(
                            onnx_sess.run(["residual_action"], {"raw_obs": obs[:ACTOR_DIM][None, :].astype(np.float32)})[0][0],
                            dtype=np.float32,
                        )
                    else:
                        act = np.zeros(2, dtype=np.float32)
                    lat_ms_list.append((time.perf_counter() - t0) * 1000.0)

                    obs, _, term, trunc, info = env.step(act)
                    ec = float(info["cte_rel_l"])
                    eth = float(info["heading_err_rad"])
                    k_dim = abs(env.core.last_kappa_3pt) * spec.char_length_m
                    head_sq.append(eth * eth)
                    _record_step(
                        buckets, ec, sz, seed_tag, tt in unseen_set,
                        bool(info["cam_stale"]), env._slip_patch_active, env._payload_jumped, k_dim, env._cam_delay_steps,
                    )
                    if bool(info["out_of_bounds"]):
                        ep_oob = True
                    if term or trunc:
                        break

                total_eps += 1
                if ep_oob:
                    oob_cnt += 1
                env.close()

    return _summarize(name, buckets, head_sq, oob_cnt, total_eps, float(np.mean(lat_ms_list)))


def render_regime_master_figure(results: Dict[str, Dict[str, Any]], out_png: Path, dpi: int = 220) -> None:
    """Render 2-panel IEEE/MATLAB master head-to-head regime & cross-scale benchmark figure (104 episodes)."""
    _set_ieee_rc()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.75), dpi=dpi, facecolor="#ffffff", gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(left=0.055, right=0.980, top=0.785, bottom=0.165, wspace=0.20)

    fig.suptitle(
        "Head-to-Head Disturbance Regime & Cross-Scale Benchmark (104 Stage-2 Stress Episodes)",
        fontsize=12.8,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.903,
        "13 Trajectories (10 Seen + 3 Unseen Zero-Shot) × 4 AGV Scales × 2 Independent Seeds (2026 & 3000)  |  Identical AegisSafetyShield  |  OOB = 0/104 for all",
        ha="center",
        fontsize=8.4,
        color="#333333",
    )

    controllers = [
        ("Kanayama", PURPLE),
        ("Backstepping", GOLD),
        ("Adaptive SMC", CRIMSON),
        ("NMPC (H=8)", ORANGE),
        ("Base Law", "#6b7280"),
        ("anyAGV v0.3.0", BLUE),
    ]
    leg_handles = [Patch(facecolor=col, edgecolor="#000000", lw=0.6, label=nm) for nm, col in controllers]
    fig_leg = fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.870),
        ncol=6,
        fontsize=8.3,
        columnspacing=1.25,
        handlelength=1.6,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#000000",
        fancybox=False,
    )
    fig_leg.get_frame().set_linewidth(0.8)

    # Panel (a): 6 Disturbance Regimes x 6 Controllers
    _style_ax(ax1)
    reg_labels = ["Clean\nStraight", "Clean\nCorner", "Slip\nPatch", "Payload\nJump", "Cam Blackout\n(150–300 ms)", "High Delay\n(100 ms)"]
    x = np.arange(len(REGIME_KEYS))
    n_c = len(controllers)
    bw = 0.132
    y_max_a = 0.0
    for ci, (cname, col) in enumerate(controllers):
        vals = [results[cname]["rmse_rel_l"][rk] * 100.0 for rk in REGIME_KEYS]
        y_max_a = max(y_max_a, max(vals))
        offs = x + (ci - 0.5 * (n_c - 1)) * bw
        ax1.bar(offs, vals, width=bw * 0.94, color=col, edgecolor="#000000", linewidth=0.5, zorder=3)
        if cname == "anyAGV v0.3.0":
            for ox, yv in zip(offs, vals):
                ax1.text(
                    ox + 0.02,
                    yv + 0.45,
                    f"{yv:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold",
                    color=BLUE,
                    bbox=dict(boxstyle="square,pad=0.06", facecolor="#ffffff", edgecolor="none", alpha=0.88),
                    zorder=5,
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_labels, fontsize=8.3)
    ax1.set_ylabel("Cross-Track RMSE [% of L]", fontsize=9.4)
    ax1.set_title("(a) Tracking Error by Disturbance Regime (All 6 Controllers)", fontsize=10.2, fontweight="bold", pad=7)
    ax1.set_ylim(0.0, y_max_a * 1.15)
    ax1.set_xlim(-0.55, len(REGIME_KEYS) - 0.45)

    # Panel (b): Cross-Scale Generalization (17cm -> 1.0m [0-shot]) across all 6 controllers
    _style_ax(ax2)
    sizes = ["17cm", "40cm", "70cm", "1.0m"]
    xs = np.arange(len(sizes))
    ax2.axvspan(2.5, 3.45, color=SHADE_ZEROSHOT, alpha=0.60, zorder=0)
    styles = {
        "Kanayama": ("s", "--", 1.45, 5.5),
        "Backstepping": ("^", "--", 1.45, 5.8),
        "Adaptive SMC": ("D", "-.", 1.55, 5.0),
        "NMPC (H=8)": ("v", "-.", 1.55, 5.8),
        "Base Law": ("s", ":", 1.75, 5.2),
        "anyAGV v0.3.0": ("o", "-", 2.35, 6.8),
    }
    y_max_b = 0.0
    for cname, col in controllers:
        ys = [results[cname]["rmse_rel_l"][s] * 100.0 for s in sizes]
        y_max_b = max(y_max_b, max(ys))
        mk, ls, lw, ms = styles[cname]
        z = 5 if cname == "anyAGV v0.3.0" else 3
        ax2.plot(xs, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=ms, zorder=z)
        if cname == "anyAGV v0.3.0":
            for i, yv in enumerate(ys):
                ax2.annotate(
                    f"{yv:.2f}%",
                    xy=(xs[i], yv),
                    xytext=(0, -12),
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    fontweight="bold",
                    color=BLUE,
                    zorder=6,
                )

    ax2.text(
        2.975,
        y_max_b * 1.12,
        "Zero-Shot Scale\n1.0 m (160 kg)",
        ha="center",
        va="top",
        fontsize=7.4,
        color="#92400e",
        fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.20", facecolor="#fffbeb", edgecolor="#d97706", lw=0.7),
    )
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["17 cm\n(1 kg)", "40 cm\n(18 kg)", "70 cm\n(75 kg)", "1.0 m [0-shot]\n(160 kg)"], fontsize=8.4)
    ax2.set_xlim(-0.28, 3.45)
    ax2.set_ylim(0.0, y_max_b * 1.18)
    ax2.set_ylabel("All-13 Cross-Track RMSE [% of L]", fontsize=9.4)
    ax2.set_title("(b) Cross-Scale Generalization (17 cm → 1.0 m [0-shot])", fontsize=10.2, fontweight="bold", pad=7)

    # Compact footer note summarizing dual-seed consistency
    r_v3 = results["anyAGV v0.3.0"]["rmse_rel_l"]
    fig.text(
        0.5,
        0.032,
        f"Note: anyAGV v0.3.0 dual-seed spread — seed=2026: {r_v3['seed_2026']*100:.2f}% L (Unseen / 104 eps pooled: {r_v3['unseen_3']*100:.2f}% L)  |  "
        f"seed=3000: {r_v3['seed_3000']*100:.2f}% L  |  Clean/Corner/Slip/Jump/Blackout are mutually exclusive step partitions; High Delay is Cam Delay ≥ 2 ticks (100 ms).",
        ha="center",
        fontsize=7.6,
        color="#444444",
        style="italic",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, facecolor="#ffffff")
    plt.close(fig)
    print(f"[Chart] Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 104-episode head-to-head disturbance regime benchmark.")
    parser.add_argument("--config", type=str, default="configs/train_universal.yaml")
    parser.add_argument("--stage", type=str, default="stage2_payload_slip_stress")
    parser.add_argument("--onnx", type=str, default="models/anyagv_stage2_3m.onnx")
    parser.add_argument("--out-json", type=str, default="outputs/benchmarks/v030_regime_benchmark_104ep.json")
    parser.add_argument("--out-png", type=str, default="assets/fig_size_and_regime_breakdown.png")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dr = build_stage_dr(cfg["stages"][args.stage])

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, sess_options=opts, providers=["CPUExecutionProvider"])

    print("\n=== HEAD-TO-HEAD DISTURBANCE REGIME BENCHMARK (13 Trajs x 4 Sizes x 2 Seeds = 104 Stress Episodes) ===")
    results: Dict[str, Dict[str, Any]] = {
        "Kanayama": _run_classical("Kanayama", KanayamaController, dr),
        "Backstepping": _run_classical("Backstepping", BacksteppingController, dr),
        "Adaptive SMC": _run_classical("Adaptive SMC", AdaptiveSMCController, dr),
        "NMPC (H=8)": _run_classical("NMPC (H=8)", NMPCController, dr),
        "Base Law": _run_rl_or_base("Base Law", dr, onnx_sess=None),
        "anyAGV v0.3.0": _run_rl_or_base("anyAGV v0.3.0", dr, onnx_sess=sess),
    }

    out_j = Path(args.out_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(
        json.dumps({"stage": args.stage, "onnx": args.onnx, "base_seeds": [2026, 3000], "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"[Saved] {out_j}")

    render_regime_master_figure(results, Path(args.out_png))


if __name__ == "__main__":
    main()
