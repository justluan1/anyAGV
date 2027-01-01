"""Zero-Shot Cross-Engine Sim-to-Sim Evaluation: anyAGV v0.3.0 in Isaac Lab 3.1.0 (Newton / MuJoCo-Warp).

Evaluates the EXACT same 339 KB ONNX policy (`models/anyagv_stage2_3m.onnx`)—without retraining—on
four articulated 3D differential-drive AGVs simulated with real wheel-ground rolling contact friction
inside NVIDIA Isaac Lab 3.1.0's Newton 1.9.0 backend (`SolverMuJoCo` / `mujoco_warp` on CUDA).

Run from your Isaac Lab 3.1.0 environment:
    cd <path/to/IsaacLab>
    uv run --no-sync python <path/to/anyAGV>/scripts/eval_isaaclab_newton.py

Outputs:
    outputs/benchmarks/isaaclab_newton_sim2sim.json
    assets/fig_isaaclab_newton_sim2sim.png
    assets/anyagv_isaaclab_sim2sim.gif
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import newton
import numpy as np
from PIL import Image
import warp as wp

from anyagv.control.onnx_controller import AnyAGVOnnxController
from anyagv.robot_spec import RobotSpec
from anyagv.trajectories import ReferenceTrajectory, TrajectorySpec

# Classic MATLAB / Simulink / IEEE publication palette
BLUE = "#0072bd"
ORANGE = "#d95319"
CRIMSON = "#a2142f"
GRID_GRAY = "#d9d9d9"


def _set_ieee_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.facecolor": "#ffffff",
            "figure.facecolor": "#ffffff",
            "axes.edgecolor": "#000000",
            "axes.linewidth": 0.9,
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "grid.color": GRID_GRAY,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "axes.grid": True,
            "axes.axisbelow": True,
        }
    )


def _quat_xyzw_to_yaw(q: np.ndarray) -> float:
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _yaw_to_quat_xyzw(yaw: float) -> wp.quat:
    return wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw))


def get_4_eval_specs() -> List[Tuple[str, RobotSpec]]:
    heavy_1m = RobotSpec.heavy_70cm().scaled(1.0 / 0.70)
    heavy_1m = RobotSpec(
        name="heavy_1m_0shot",
        wheel_radius_m=heavy_1m.wheel_radius_m,
        axle_track_m=1.00,
        body_radius_m=heavy_1m.body_radius_m,
        v_max_ms=heavy_1m.v_max_ms,
        v_min_ms=heavy_1m.v_min_ms,
        w_max_rads=heavy_1m.w_max_rads,
        a_lat_max_ms2=heavy_1m.a_lat_max_ms2,
        a_brake_max_ms2=heavy_1m.a_brake_max_ms2,
        j_max_ms3=heavy_1m.j_max_ms3,
        j_w_max_rads3=heavy_1m.j_w_max_rads3,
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


def build_newton_diff_drive(
    spec: RobotSpec,
    x0: float,
    y0: float,
    th0: float,
    mu_tire: float = 1.15,
    device: str = "cuda:0",
) -> Tuple[newton.Model, newton.solvers.SolverMuJoCo]:
    """Build a 3D articulated differential-drive AGV with driven wheels & low-friction casters."""
    L = spec.char_length_m
    r = spec.wheel_radius_m
    m = spec.nominal_mass_kg
    I_yaw = spec.nominal_yaw_inertia_kgm2

    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=mu_tire))

    chassis = builder.add_link(
        mass=0.84 * m,
        inertia=wp.mat33(0.45 * I_yaw, 0.0, 0.0, 0.0, 0.65 * I_yaw, 0.0, 0.0, 0.0, I_yaw),
        label="chassis",
    )
    # Raised chassis box so it never rubs the floor
    builder.add_shape_box(
        body=chassis,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.85 * r), wp.quat_identity()),
        hx=0.46 * L,
        hy=0.34 * L,
        hz=0.55 * r,
        cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.2),
        color=wp.vec3(0.0, 0.45, 0.74),
    )
    # Low-friction front & rear balance caster spheres
    cr = 0.35 * r
    for cx in (0.42 * L, -0.42 * L):
        builder.add_shape_sphere(
            body=chassis,
            xform=wp.transform(wp.vec3(cx, 0.0, -(r - cr)), wp.quat_identity()),
            radius=cr,
            cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.004),
            color=wp.vec3(0.25, 0.25, 0.25),
        )

    j_root = builder.add_joint_free(
        parent=-1,
        child=chassis,
        parent_xform=wp.transform(wp.vec3(x0, y0, r), _yaw_to_quat_xyzw(th0)),
        label="root",
    )

    # Scale wheel servo gain, armature & torque limit physically from mass, radius & inertia
    wheel_mass = 0.08 * m
    I_w_spin = max(0.5 * wheel_mass * r * r, 5e-5)
    I_w_perp = max(0.3 * wheel_mass * r * r, 5e-5)
    kd_servo = float(max(0.5, 40.0 * m * r * r))
    armature = float(max(0.002, 20.0 * I_w_spin))
    effort_lim = float(max(5.0, 2.5 * m * 9.81 * r))

    wheel_rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * math.pi)
    half_w = max(0.32 * r, 0.010)
    for side, sy in (("left", 0.5 * L), ("right", -0.5 * L)):
        wl = builder.add_link(
            mass=wheel_mass,
            inertia=wp.mat33(I_w_perp, 0.0, 0.0, 0.0, I_w_spin, 0.0, 0.0, 0.0, I_w_perp),
            label=f"wheel_{side}",
        )
        builder.add_shape_cylinder(
            body=wl,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wheel_rot),
            radius=r,
            half_height=half_w,
            cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=mu_tire),
            color=wp.vec3(0.12, 0.12, 0.12),
        )
        builder.add_joint_revolute(
            parent=chassis,
            child=wl,
            parent_xform=wp.transform(wp.vec3(0.0, sy, 0.0), wp.quat_identity()),
            axis=wp.vec3(0.0, 1.0, 0.0),
            target_kd=kd_servo,
            damping=0.0,
            armature=armature,
            actuator_mode=newton.JointTargetMode.VELOCITY,
            effort_limit=effort_lim,
            label=f"joint_{side}",
        )

    builder.add_articulation([j_root, j_root + 1, j_root + 2], label="agv")
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=(device == "cpu"))
    # Crucial MuJoCo fix: default contact friction uses max(mu_a, mu_b), which would make
    # low-friction casters inherit ground mu=1.0+ and act as locked brakes. Setting
    # geom_priority=1 on caster spheres lets their mu=0.004 override the ground plane.
    for gi in range(solver.mj_model.ngeom):
        if float(solver.mj_model.geom_friction[gi, 0]) < 0.01:
            solver.mj_model.geom_priority[gi] = 1
    return model, solver


def run_episode(
    spec: RobotSpec,
    traj_type: str,
    onnx_path: Path | None,
    episode_sec: float = 16.0,
    substeps: int = 10,
    mu_tire: float = 1.15,
    device: str = "cuda:0",
    rel_scale: float = 0.55,
    rel_speed: float = 0.62,
) -> Dict[str, Any]:
    """Run one 20 Hz closed-loop control episode inside Newton 1.9.0 rigid-body physics."""
    traj = ReferenceTrajectory(
        TrajectorySpec.from_robot(spec, traj_type=traj_type, rel_scale=rel_scale, rel_speed=rel_speed)
    )
    x0, y0, th0, _, _ = traj.query(0.0)

    model, solver = build_newton_diff_drive(spec, x0, y0, th0, mu_tire=mu_tire, device=device)
    state0, state1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state0)

    ctrl = AnyAGVOnnxController(spec, onnx_path=onnx_path, enhancer_config=None)
    ctrl.reset()

    L = spec.char_length_m
    r = spec.wheel_radius_m
    dt_outer = spec.dt_outer_s
    dt_sub = dt_outer / float(substeps)
    steps = int(round(episode_sec / dt_outer))
    bound = spec.workspace_half_m - 0.15 * spec.body_radius_m

    tqd = np.zeros(model.joint_dof_count, dtype=np.float32)
    xs, ys, ths, xrs, yrs, ctes, ts = [], [], [], [], [], [], []
    head_sq = []
    oob = False
    s_star = 0.0
    t_wall0 = time.perf_counter()

    # Pre-sample full reference for faint context overlay
    s_grid = np.linspace(0.0, traj.total_length, 400)
    ref_full = np.array([traj.query_at_s(float(s))[:2] for s in s_grid], dtype=np.float64)

    for k in range(steps):
        bq = state0.body_q.numpy()[0]
        bqd = state0.body_qd.numpy()[0]
        x, y, th = float(bq[0]), float(bq[1]), _quat_xyzw_to_yaw(bq[3:])
        # World linear velocity projected to body forward axis + world yaw rate
        vx_w, vy_w, wz = float(bqd[0]), float(bqd[1]), float(bqd[5])
        v_long = vx_w * math.cos(th) + vy_w * math.sin(th)
        w_body = wz

        v_cmd, w_cmd = ctrl.step(x, y, th, v_long, w_body, traj, cam_stale=False)
        w_left = (v_cmd - 0.5 * L * w_cmd) / r
        w_right = (v_cmd + 0.5 * L * w_cmd) / r
        tqd[6] = float(w_left)
        tqd[7] = float(w_right)
        control.joint_target_qd.assign(tqd)

        for _ in range(substeps):
            solver.step(state0, state1, control, None, dt_sub)
            state0, state1 = state1, state0

        bq_n = state0.body_q.numpy()[0]
        xn, yn, thn = float(bq_n[0]), float(bq_n[1]), _quat_xyzw_to_yaw(bq_n[3:])
        s_star, _, xr, yr, thr, _, _, _ = traj.project_spatial(
            xn,
            yn,
            t_hint=ctrl.core.t_ref,
            s_prev=s_star,
            allow_global_fallback=False,
            s_window_back=0.35 * L,
            s_window_fwd=0.65 * L,
        )
        ec_rel = abs(-math.sin(thr) * (xn - xr) + math.cos(thr) * (yn - yr)) / L
        eth = abs(((thr - thn + math.pi) % (2.0 * math.pi)) - math.pi)

        xs.append(xn)
        ys.append(yn)
        ths.append(thn)
        xrs.append(float(xr))
        yrs.append(float(yr))
        ctes.append(ec_rel)
        ts.append((k + 1) * dt_outer)
        head_sq.append(eth * eth)
        if abs(xn) > bound or abs(yn) > bound:
            oob = True

    wall_s = time.perf_counter() - t_wall0
    arr = np.asarray(ctes, dtype=np.float64)
    return {
        "traj": traj_type,
        "mode": "anyAGV v0.3.0 (ONNX)" if onnx_path is not None else "Base Law (VisDOB)",
        "L_m": L,
        "mass_kg": spec.nominal_mass_kg,
        "steps": steps,
        "rmse_rel_l": float(math.sqrt(np.mean(arr * arr))),
        "p95_rel_l": float(np.percentile(arr, 95)),
        "max_rel_l": float(np.max(arr)),
        "heading_rmse_rad": float(math.sqrt(np.mean(head_sq))),
        "oob": bool(oob),
        "wall_sec": float(wall_s),
        "realtime_factor": float(episode_sec / max(wall_s, 1e-6)),
        "ref_full": ref_full.tolist(),
        "x": xs,
        "y": ys,
        "theta": ths,
        "xr": xrs,
        "yr": yrs,
        "cte_rel_l": ctes,
        "t": ts,
        "bound_m": float(spec.workspace_half_m),
    }


def render_summary_figure(
    results: Dict[str, Dict[str, Dict[str, Any]]],
    sizes: List[str],
    trajs: List[str],
    out_png: Path,
) -> None:
    _set_ieee_rc()
    fig, axes = plt.subplots(len(trajs), len(sizes), figsize=(13.6, 6.9), dpi=220)
    if len(trajs) == 1:
        axes = axes[None, :]

    for ri, tt in enumerate(trajs):
        tag_unseen = "*" if tt == "rose3" else ""
        for ci, sz in enumerate(sizes):
            ax = axes[ri, ci]
            r_base = results[tt]["base"][sz]
            r_rl = results[tt]["rl"][sz]
            ref_full = np.asarray(r_rl["ref_full"])

            ax.plot(ref_full[:, 0], ref_full[:, 1], color="#b0b0b0", lw=0.8, alpha=0.55, zorder=1)
            ax.plot(r_base["x"], r_base["y"], color=ORANGE, ls="--", lw=1.35, label="Base Law (VisDOB)", zorder=3)
            ax.plot(r_rl["x"], r_rl["y"], color=BLUE, ls="-", lw=1.85, label="anyAGV v0.3.0 (ONNX)", zorder=4)
            ax.plot(r_rl["xr"], r_rl["yr"], color="#000000", ls="--", lw=1.0, alpha=0.9, label="Ref", zorder=6)

            all_x = np.concatenate([ref_full[:, 0], r_rl["x"], r_base["x"]])
            all_y = np.concatenate([ref_full[:, 1], r_rl["y"], r_base["y"]])
            span = max(float(all_x.max() - all_x.min()), float(all_y.max() - all_y.min()), 0.2) * 0.62
            cx, cy = 0.5 * (all_x.max() + all_x.min()), 0.5 * (all_y.max() + all_y.min())
            ax.set_xlim(cx - span, cx + span)
            ax.set_ylim(cy - span, cy + span * 1.12)
            ax.set_aspect("equal", adjustable="box")

            sz_lbl = "1.0 m [0-shot]" if sz == "1.0m" else sz
            ax.set_title(
                f"{sz_lbl} ({int(r_rl['mass_kg'])} kg) | {tt}{tag_unseen}",
                fontsize=8.6,
                fontweight="bold",
                pad=4,
            )
            if ri == len(trajs) - 1:
                ax.set_xlabel("x [m]", fontsize=8.4)
            if ci == 0:
                ax.set_ylabel("y [m]", fontsize=8.4)

            txt = (
                f"RL: {r_rl['rmse_rel_l']*100:.2f}% L (max {r_rl['max_rel_l']*100:.1f}%)\n"
                f"Base: {r_base['rmse_rel_l']*100:.2f}% L | OOB: {int(r_rl['oob'])}"
            )
            ax.text(
                0.03,
                0.96,
                txt,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=6.9,
                bbox=dict(boxstyle="square,pad=0.25", facecolor="#ffffff", edgecolor="#000000", linewidth=0.75, alpha=0.94),
                zorder=8,
            )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=3,
        frameon=True,
        fancybox=False,
        edgecolor="#000000",
        facecolor="#ffffff",
        fontsize=8.6,
    )
    fig.suptitle(
        "Cross-Engine Zero-Shot Sim-to-Sim Transfer: anyAGV v0.3.0 in Isaac Lab 3.1.0 (Newton / SolverMuJoCo)",
        fontsize=11.4,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.015,
        "Single 339 KB ONNX policy (zero retraining) driving 4 articulated 3D diff-drive AGVs with wheel-ground rolling contact in Newton 1.9.0.  (* = unseen zero-shot trajectory)",
        ha="center",
        fontsize=7.8,
        style="italic",
        color="#444444",
    )
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.095, top=0.845, wspace=0.22, hspace=0.28)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, facecolor="#ffffff")
    plt.close(fig)
    print(f"[Chart] Saved {out_png}")


def _draw_agv_patch(ax: plt.Axes, x: float, y: float, th: float, L: float) -> None:
    """Clean technical schematic differential-drive AGV (chassis + 2 wheels + heading arrow)."""
    c, s = math.cos(th), math.sin(th)
    body_l, body_w = 0.86 * L, 0.68 * L
    corners = np.array(
        [
            [-0.5 * body_l, -0.5 * body_w],
            [0.5 * body_l, -0.5 * body_w],
            [0.5 * body_l, 0.5 * body_w],
            [-0.5 * body_l, 0.5 * body_w],
        ]
    )
    rot = np.array([[c, -s], [s, c]])
    world = corners @ rot.T + np.array([x, y])
    ax.add_patch(patches.Polygon(world, closed=True, facecolor="#dbeafe", edgecolor="#000000", linewidth=0.9, zorder=7))
    # Left & right wheels
    wl, ww = 0.36 * L, 0.14 * L
    for sy in (0.48 * L, -0.48 * L):
        wc = np.array([[-0.5 * wl, sy - 0.5 * ww], [0.5 * wl, sy - 0.5 * ww], [0.5 * wl, sy + 0.5 * ww], [-0.5 * wl, sy + 0.5 * ww]])
        wworld = wc @ rot.T + np.array([x, y])
        ax.add_patch(patches.Polygon(wworld, closed=True, facecolor="#1f2937", edgecolor="#000000", linewidth=0.5, zorder=8))
    ax.arrow(x, y, 0.58 * L * c, 0.58 * L * s, head_width=0.14 * L, head_length=0.16 * L, fc="#000000", ec="#000000", zorder=9)


def render_demo_gif(
    results_rl: Dict[str, Dict[str, Any]],
    sizes: List[str],
    traj_type: str,
    out_gif: Path,
    stride: int = 4,
) -> None:
    _set_ieee_rc()
    n_steps = min(len(results_rl[sz]["x"]) for sz in sizes)
    frames: List[Image.Image] = []

    for fi in range(0, n_steps, stride):
        fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.35), dpi=110)
        t_cur = results_rl[sizes[0]]["t"][fi]
        for ci, sz in enumerate(sizes):
            ax = axes[ci]
            r = results_rl[sz]
            ref_full = np.asarray(r["ref_full"])
            ax.plot(ref_full[:, 0], ref_full[:, 1], color="#cccccc", lw=0.9, zorder=1)
            ax.plot(r["x"][: fi + 1], r["y"][: fi + 1], color=BLUE, lw=1.9, zorder=4)
            ax.plot(r["xr"][: fi + 1], r["yr"][: fi + 1], color="#000000", ls="--", lw=1.0, zorder=6)
            _draw_agv_patch(ax, r["x"][fi], r["y"][fi], r["theta"][fi], r["L_m"])

            span = max(float(ref_full[:, 0].max() - ref_full[:, 0].min()), float(ref_full[:, 1].max() - ref_full[:, 1].min())) * 0.66
            cx, cy = 0.5 * (ref_full[:, 0].max() + ref_full[:, 0].min()), 0.5 * (ref_full[:, 1].max() + ref_full[:, 1].min())
            ax.set_xlim(cx - span, cx + span)
            ax.set_ylim(cy - span, cy + span)
            ax.set_aspect("equal", adjustable="box")
            sz_lbl = "1.0 m [0-shot]" if sz == "1.0m" else sz
            ax.set_title(f"{sz_lbl} ({int(r['mass_kg'])} kg)", fontsize=9.2, fontweight="bold", pad=4)
            ax.set_xlabel("x [m]", fontsize=8.0)
            if ci == 0:
                ax.set_ylabel("y [m]", fontsize=8.0)
            cte_cur = r["cte_rel_l"][fi] * 100.0
            ax.text(
                0.03,
                0.96,
                f"CTE: {cte_cur:.2f}% L\nRMSE: {r['rmse_rel_l']*100:.2f}% L",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=7.2,
                bbox=dict(boxstyle="square,pad=0.22", facecolor="#ffffff", edgecolor="#000000", linewidth=0.75, alpha=0.94),
                zorder=10,
            )
        fig.suptitle(
            f"anyAGV v0.3.0 × Isaac Lab 3.1.0 (Newton / MuJoCo-Warp) — {traj_type}  |  t = {t_cur:4.1f} s",
            fontsize=10.5,
            fontweight="bold",
            y=0.965,
        )
        fig.subplots_adjust(left=0.05, right=0.985, bottom=0.14, top=0.82, wspace=0.24)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(Image.fromarray(buf))
        plt.close(fig)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=True)
    print(f"[GIF] Saved {out_gif} ({len(frames)} frames, {out_gif.stat().st_size/1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-shot anyAGV Sim-to-Sim in Isaac Lab 3.1.0 (Newton).")
    parser.add_argument("--onnx", type=str, default=str(_REPO_ROOT / "models" / "anyagv_stage2_3m.onnx"))
    parser.add_argument("--trajs", nargs="+", default=["eight", "rose3"])
    parser.add_argument("--episode-sec", type=float, default=16.0)
    parser.add_argument("--device", type=str, default="cpu", help="cpu (fastest for 1 robot) or cuda:0")
    parser.add_argument("--mu-tire", type=float, default=1.15)
    parser.add_argument("--out-json", type=str, default=str(_REPO_ROOT / "outputs" / "benchmarks" / "isaaclab_newton_sim2sim.json"))
    parser.add_argument("--out-png", type=str, default=str(_REPO_ROOT / "assets" / "fig_isaaclab_newton_sim2sim.png"))
    parser.add_argument("--out-gif", type=str, default=str(_REPO_ROOT / "assets" / "anyagv_isaaclab_sim2sim.gif"))
    args = parser.parse_args()

    onnx_path = Path(args.onnx)
    specs = get_4_eval_specs()
    sizes = [s for s, _ in specs]

    print(f"\n=== anyAGV v0.3.0 × Isaac Lab 3.1.0 (Newton 1.9.0 / SolverMuJoCo on {args.device}) ===")
    results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    summary: Dict[str, Any] = {
        "engine": "Isaac Lab 3.1.0 / Newton 1.9.0 (SolverMuJoCo)",
        "device": args.device,
        "onnx": str(onnx_path.name),
        "mu_tire": args.mu_tire,
        "episode_sec": args.episode_sec,
        "metrics": {},
    }

    for tt in args.trajs:
        results[tt] = {"base": {}, "rl": {}}
        summary["metrics"][tt] = {"base": {}, "rl": {}}
        for mode_key, mp in (("base", None), ("rl", onnx_path)):
            for sz, spec in specs:
                res = run_episode(spec, tt, mp, episode_sec=args.episode_sec, mu_tire=args.mu_tire, device=args.device)
                results[tt][mode_key][sz] = res
                summary["metrics"][tt][mode_key][sz] = {
                    k: res[k] for k in ("L_m", "mass_kg", "rmse_rel_l", "p95_rel_l", "max_rel_l", "heading_rmse_rad", "oob", "wall_sec", "realtime_factor")
                }
                print(
                    f"[{tt:5s} | {mode_key:4s} | {sz:4s}] RMSE={res['rmse_rel_l']*100:5.2f}% L | "
                    f"Max={res['max_rel_l']*100:5.2f}% L | Head={res['heading_rmse_rad']:.3f} rad | "
                    f"OOB={int(res['oob'])} | RTF={res['realtime_factor']:.1f}x",
                    flush=True,
                )

    out_j = Path(args.out_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Saved] {out_j}")

    render_summary_figure(results, sizes, args.trajs, Path(args.out_png))
    render_demo_gif(results[args.trajs[0]]["rl"], sizes, args.trajs[0], Path(args.out_gif))


if __name__ == "__main__":
    main()
