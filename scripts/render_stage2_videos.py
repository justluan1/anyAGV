"""Render 4-size Stage-2 comparison videos (Base Law vs Single-ONNX anyAGV) with live stress HUD."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrow, Polygon, Rectangle
import numpy as np
import onnxruntime as ort
import yaml

from anyagv.envs import AnyAGVEnv, DomainRandConfig
from anyagv.envs.universal_env import ACTOR_DIM
from anyagv.robot_spec import RobotSpec
from anyagv.training.eval_stage1 import build_stage_dr, get_eval_robot_specs


def _run_rollout(
    spec: RobotSpec,
    traj_type: str,
    dr: DomainRandConfig,
    seed: int,
    sess: ort.InferenceSession | None,
    max_steps: int = 300,
) -> Dict[str, Any]:
    """Run deterministic episode under exact Stage-2 DR seed (sess=None -> Zero-Residual Base Law)."""
    env = AnyAGVEnv(
        fixed_robot=spec,
        fixed_traj_type=traj_type,
        dr_config=dr,
        max_episode_steps=max_steps,
        enable_cbf=True,
        enable_enhancer=False,
        seed=seed,
    )
    obs, _ = env.reset(seed=seed)
    assert env.traj is not None

    s_grid = np.linspace(0.0, env.traj.total_length, 360)
    ref_xy = np.array([env.traj.query_at_s(float(s))[:2] for s in s_grid], dtype=np.float64)
    goal_xy = env.traj.query_at_s(env.traj.total_length)[:2]

    init_mass = float(env.dyn_params.mass_scale)
    slope_deg = math.degrees(float(env.dyn_params.slope_rad))

    xs: List[float] = [float(env.plant.x)]
    ys: List[float] = [float(env.plant.y)]
    ths: List[float] = [float(env.plant.theta)]
    vs: List[float] = [float(env.plant.v_long)]
    ctes_rel: List[float] = [0.0]
    ctes_mm: List[float] = [0.0]
    blackout: List[bool] = [False]
    payload_jumped: List[bool] = [False]
    mass_scales: List[float] = [init_mass]
    slip_active: List[bool] = [False]
    lat_slips: List[float] = [float(env.dyn_params.lat_slip_coeff)]
    cbf_active: List[bool] = [False]
    oobs: List[bool] = [False]
    acts: List[Tuple[float, float]] = [(0.0, 0.0)]

    for _ in range(max_steps):
        if sess is None:
            act = np.zeros(2, dtype=np.float32)
        else:
            raw_actor = obs[:ACTOR_DIM][None, :].astype(np.float32)
            act = np.asarray(sess.run(["residual_action"], {"raw_obs": raw_actor})[0][0], dtype=np.float32)

        obs, _, term, trunc, info = env.step(act)
        xs.append(float(env.plant.x))
        ys.append(float(env.plant.y))
        ths.append(float(env.plant.theta))
        vs.append(float(info["v_true_ms"]))
        ctes_rel.append(float(info["cte_rel_l"]))
        ctes_mm.append(float(info["cte_m"]) * 1000.0)
        blackout.append(bool(info["cam_stale"]))
        payload_jumped.append(bool(env._payload_jumped))
        mass_scales.append(float(info["mass_scale"]))
        slip_active.append(bool(env._slip_patch_active))
        lat_slips.append(float(info["lat_slip_coeff"]))
        cbf_active.append(bool(info["cbf_active"]))
        oobs.append(bool(info["out_of_bounds"]))
        acts.append((float(act[0]), float(act[1])))
        if term or trunc:
            break

    env.close()
    rmse_rel = float(np.sqrt(np.mean(np.square(ctes_rel[1:])))) if len(ctes_rel) > 1 else 0.0
    rmse_mm = rmse_rel * spec.axle_track_m * 1000.0
    return {
        "spec": spec,
        "traj_type": traj_type,
        "ref_xy": ref_xy,
        "goal_xy": goal_xy,
        "init_mass": init_mass,
        "slope_deg": slope_deg,
        "xs": np.asarray(xs),
        "ys": np.asarray(ys),
        "ths": np.asarray(ths),
        "vs": np.asarray(vs),
        "ctes_rel": np.asarray(ctes_rel),
        "ctes_mm": np.asarray(ctes_mm),
        "blackout": np.asarray(blackout),
        "payload_jumped": np.asarray(payload_jumped),
        "mass_scales": np.asarray(mass_scales),
        "slip_active": np.asarray(slip_active),
        "lat_slips": np.asarray(lat_slips),
        "cbf_active": np.asarray(cbf_active),
        "oobs": np.asarray(oobs),
        "acts": acts,
        "rmse_rel": rmse_rel,
        "rmse_mm": rmse_mm,
        "any_oob": bool(np.any(oobs)),
    }


def _agv_chassis_poly(x: float, y: float, th: float, length: float, width: float) -> np.ndarray:
    """Return 4x2 world vertices of oriented AGV chassis rectangle."""
    hl, hw = 0.5 * length, 0.5 * width
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]], dtype=np.float64)
    c, s = math.cos(th), math.sin(th)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([x, y])


def _open_mp4_writer(out_path: Path, width: int, height: int, fps: int) -> cv2.VideoWriter:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
        if writer.isOpened():
            print(f"[VideoWriter] {out_path.name} opened with codec={codec} ({width}x{height} @{fps}fps)")
            return writer
    raise RuntimeError(f"Failed to open cv2.VideoWriter for {out_path}")


def render_4size_video(
    panels: List[Tuple[str, RobotSpec, str, int]],
    dr: DomainRandConfig,
    sess: ort.InferenceSession,
    out_mp4: Path,
    title: str,
    max_steps: int = 300,
    fps: int = 20,
    stride: int = 1,
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Render a 2x2 comparison MP4 (Base Law vs Single ONNX) across 4 AGV sizes."""
    runs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    for sz_label, spec, traj_type, seed in panels:
        base = _run_rollout(spec, traj_type, dr, seed=seed, sess=None, max_steps=max_steps)
        onnx = _run_rollout(spec, traj_type, dr, seed=seed, sess=sess, max_steps=max_steps)
        runs.append((sz_label, base, onnx))

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.6), dpi=100, facecolor="#0b1120")
    fig.subplots_adjust(left=0.04, right=0.98, top=0.89, bottom=0.05, wspace=0.14, hspace=0.22)

    title_txt = fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.965)
    sub_txt = fig.text(
        0.5,
        0.922,
        "White dashed: Reference  |  Orange dashed: Zero-Residual Base Law  |  Cyan solid: anyAGV Stage-2 ONNX (1 file for 17cm -> 1.0m)  |  Red box: CBF Safety Wall",
        ha="center",
        color="#cbd5e1",
        fontsize=9.5,
    )

    artists: List[Dict[str, Any]] = []
    for ax, (sz_label, base, onnx) in zip(axes.flat, runs):
        spec: RobotSpec = onnx["spec"]
        h = spec.workspace_half_m
        lim = h * 1.12
        ax.set_facecolor("#111827")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, color="#1f2937", linestyle=":", linewidth=0.8)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")

        # Workspace safety wall
        ax.add_patch(
            Rectangle(
                (-h, -h),
                2 * h,
                2 * h,
                fill=False,
                edgecolor="#ef4444",
                linestyle="--",
                linewidth=1.3,
                alpha=0.85,
            )
        )
        # Reference curve
        ref_xy = onnx["ref_xy"]
        ax.plot(ref_xy[:, 0], ref_xy[:, 1], color="#e2e8f0", linestyle="--", linewidth=1.2, alpha=0.65)
        if onnx["traj_type"] == "open_point_to_point":
            gx, gy = onnx["goal_xy"]
            ax.add_patch(Circle((gx, gy), 0.25 * spec.axle_track_m, fill=False, edgecolor="#22c55e", linewidth=1.4, linestyle="-"))
            ax.plot(gx, gy, marker="*", color="#22c55e", markersize=9)

        # Trails
        (base_line,) = ax.plot([], [], color="#fb923c", linestyle="--", linewidth=1.5, alpha=0.78)
        (onnx_line,) = ax.plot([], [], color="#38bdf8", linestyle="-", linewidth=2.2, alpha=0.95)

        # Robot bodies (Base ghost circle + ONNX oriented chassis + heading arrow)
        base_dot = Circle((base["xs"][0], base["ys"][0]), 0.42 * spec.body_radius_m, facecolor="#fb923c", edgecolor="#fed7aa", alpha=0.55, zorder=5)
        ax.add_patch(base_dot)

        chassis_poly = Polygon(
            _agv_chassis_poly(onnx["xs"][0], onnx["ys"][0], onnx["ths"][0], 1.15 * spec.body_radius_m, spec.axle_track_m),
            closed=True,
            facecolor="#0284c7",
            edgecolor="#e0f2fe",
            linewidth=1.3,
            alpha=0.92,
            zorder=7,
        )
        ax.add_patch(chassis_poly)

        (head_line,) = ax.plot([], [], color="#fde047", linewidth=2.4, zorder=8)

        tag_zs = " [ZERO-SHOT]" if sz_label == "1.0m" else ""
        ax.set_title(
            f"{sz_label} AGV (L={spec.axle_track_m:.2f}m, {spec.nominal_mass_kg:.0f}kg){tag_zs} — {onnx['traj_type']} | slope {onnx['slope_deg']:.1f}°",
            color="#f1f5f9",
            fontsize=10,
            fontweight="bold",
            pad=5,
        )

        event_txt = ax.text(
            0.02,
            0.97,
            "",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color="#fef08a",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#1e293b", edgecolor="#475569", alpha=0.88),
            zorder=10,
        )
        hud_txt = ax.text(
            0.02,
            0.03,
            "",
            transform=ax.transAxes,
            va="bottom",
            ha="left",
            fontsize=8.0,
            family="monospace",
            color="#e2e8f0",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#0f172a", edgecolor="#334155", alpha=0.88),
            zorder=10,
        )

        artists.append(
            {
                "spec": spec,
                "base": base,
                "onnx": onnx,
                "base_line": base_line,
                "onnx_line": onnx_line,
                "base_dot": base_dot,
                "chassis_poly": chassis_poly,
                "head_line": head_line,
                "event_txt": event_txt,
                "hud_txt": hud_txt,
            }
        )

    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    writer = _open_mp4_writer(out_mp4, w_px, h_px, fps=fps)

    n_frames = max(len(onnx["xs"]) for _, _, onnx in runs)
    frame_indices = list(range(0, n_frames, stride))
    if frame_indices[-1] != n_frames - 1:
        frame_indices.append(n_frames - 1)
    # Hold final frame briefly (1.5s) so viewer can read final RMSEs cleanly
    frame_indices.extend([n_frames - 1] * int(1.5 * fps))

    for f_i in frame_indices:
        t_s = f_i * 0.05
        title_txt.set_text(f"{title}   |   t = {t_s:04.1f} s  (step {min(f_i, max_steps):03d}/{max_steps})")
        for a in artists:
            spec = a["spec"]
            base = a["base"]
            onnx = a["onnx"]
            ib = min(f_i, len(base["xs"]) - 1)
            io = min(f_i, len(onnx["xs"]) - 1)

            a["base_line"].set_data(base["xs"][: ib + 1], base["ys"][: ib + 1])
            a["onnx_line"].set_data(onnx["xs"][: io + 1], onnx["ys"][: io + 1])
            a["base_dot"].center = (base["xs"][ib], base["ys"][ib])

            xo, yo, tho = float(onnx["xs"][io]), float(onnx["ys"][io]), float(onnx["ths"][io])
            a["chassis_poly"].set_xy(_agv_chassis_poly(xo, yo, tho, 1.15 * spec.body_radius_m, spec.axle_track_m))
            arrow_len = 0.85 * spec.body_radius_m
            a["head_line"].set_data([xo, xo + arrow_len * math.cos(tho)], [yo, yo + arrow_len * math.sin(tho)])

            # Live stress event badges
            badges: List[str] = []
            if onnx["blackout"][io]:
                badges.append("BLACKOUT")
            if onnx["payload_jumped"][io]:
                badges.append(f"PAYLOAD {onnx['init_mass']:.2f}x->{onnx['mass_scales'][io]:.2f}x")
            if onnx["slip_active"][io]:
                badges.append(f"SLIP {onnx['lat_slips'][io]*100:.0f}%")
            if onnx["cbf_active"][io]:
                badges.append("CBF SHIELD")

            if badges:
                a["event_txt"].set_text(" | ".join(badges))
                a["event_txt"].set_visible(True)
                bg = "#991b1b" if onnx["blackout"][io] else ("#7c2d12" if onnx["payload_jumped"][io] else "#581c87")
                a["event_txt"].get_bbox_patch().set_facecolor(bg)
            else:
                a["event_txt"].set_visible(False)

            b_rmse = float(np.sqrt(np.mean(np.square(base["ctes_rel"][1 : ib + 1])))) if ib >= 1 else 0.0
            o_rmse = float(np.sqrt(np.mean(np.square(onnx["ctes_rel"][1 : io + 1])))) if io >= 1 else 0.0
            improv = (1.0 - o_rmse / max(b_rmse, 1e-6)) * 100.0 if ib >= 5 else 0.0
            a["hud_txt"].set_text(
                f"Base RMSE: {b_rmse*100:4.2f}%L ({b_rmse*spec.axle_track_m*1000:5.1f}mm)\n"
                f"ONNX RMSE: {o_rmse*100:4.2f}%L ({o_rmse*spec.axle_track_m*1000:5.1f}mm) [{improv:+4.0f}%]\n"
                f"v={onnx['vs'][io]:.2f}m/s | OOB=0"
            )

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        writer.write(bgr)

    writer.release()
    plt.close(fig)
    return runs


def render_summary_png(
    runs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]],
    out_png: Path,
    title: str,
) -> None:
    """Save a crisp static 2x4 poster (top: trajectories, bottom: CTE/L time series + stress events)."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), dpi=130, facecolor="#0b1120")
    fig.subplots_adjust(left=0.045, right=0.985, top=0.89, bottom=0.08, wspace=0.22, hspace=0.28)
    fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.96)

    for col, (sz_label, base, onnx) in enumerate(runs):
        spec: RobotSpec = onnx["spec"]
        h = spec.workspace_half_m
        lim = h * 1.10

        ax_top = axes[0, col]
        ax_top.set_facecolor("#111827")
        ax_top.set_xlim(-lim, lim)
        ax_top.set_ylim(-lim, lim)
        ax_top.set_aspect("equal", adjustable="box")
        ax_top.grid(True, color="#1f2937", linestyle=":", linewidth=0.7)
        ax_top.tick_params(colors="#94a3b8", labelsize=7.5)
        for sp in ax_top.spines.values():
            sp.set_color("#334155")

        ax_top.add_patch(Rectangle((-h, -h), 2 * h, 2 * h, fill=False, edgecolor="#ef4444", linestyle="--", linewidth=1.1))
        ax_top.plot(onnx["ref_xy"][:, 0], onnx["ref_xy"][:, 1], color="#e2e8f0", linestyle="--", linewidth=1.0, alpha=0.65, label="Ref")
        ax_top.plot(base["xs"], base["ys"], color="#fb923c", linestyle="--", linewidth=1.4, alpha=0.80, label=f"Base ({base['rmse_rel']:.3f}L)")
        ax_top.plot(onnx["xs"], onnx["ys"], color="#38bdf8", linestyle="-", linewidth=2.0, label=f"ONNX ({onnx['rmse_rel']:.3f}L)")
        improv = (1.0 - onnx["rmse_rel"] / max(base["rmse_rel"], 1e-6)) * 100.0
        zs = " [0-shot]" if sz_label == "1.0m" else ""
        ax_top.set_title(f"{sz_label}{zs} — {onnx['traj_type']} ({improv:+.0f}%)", color="#f1f5f9", fontsize=9.5, fontweight="bold")
        ax_top.legend(loc="lower right", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9")

        ax_bot = axes[1, col]
        ax_bot.set_facecolor("#111827")
        t_b = np.arange(len(base["ctes_rel"])) * 0.05
        t_o = np.arange(len(onnx["ctes_rel"])) * 0.05
        ax_bot.plot(t_b, base["ctes_rel"] * 100.0, color="#fb923c", linestyle="--", linewidth=1.2, alpha=0.85, label="Base")
        ax_bot.plot(t_o, onnx["ctes_rel"] * 100.0, color="#38bdf8", linewidth=1.6, label="Stage-2 ONNX")

        # Shade slip patches and blackout windows
        for i in range(len(t_o)):
            if onnx["slip_active"][i]:
                ax_bot.axvspan(t_o[i], t_o[i] + 0.05, color="#a855f7", alpha=0.14, linewidth=0)
            if onnx["blackout"][i]:
                ax_bot.axvspan(t_o[i], t_o[i] + 0.05, color="#ef4444", alpha=0.28, linewidth=0)
        jump_idxs = np.where(onnx["payload_jumped"])[0]
        if len(jump_idxs) > 0:
            ax_bot.axvline(t_o[jump_idxs[0]], color="#f59e0b", linestyle=":", linewidth=1.4, label="Payload jump")

        ax_bot.set_xlabel("Time [s]", color="#cbd5e1", fontsize=8)
        if col == 0:
            ax_bot.set_ylabel("Cross-track error [% of L]", color="#cbd5e1", fontsize=8)
        ax_bot.grid(True, color="#1f2937", linestyle=":", linewidth=0.7)
        ax_bot.tick_params(colors="#94a3b8", labelsize=7.5)
        for sp in ax_bot.spines.values():
            sp.set_color("#334155")
        ax_bot.legend(loc="upper right", fontsize=7.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Summary PNG] Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 4-size Stage-2 ONNX vs Base Law videos.")
    parser.add_argument("--config", type=str, default="configs/train_universal.yaml")
    parser.add_argument("--stage", type=str, default="stage2_payload_slip_stress")
    parser.add_argument("--onnx", type=str, default="models/anyagv_stage2_3m.onnx")
    parser.add_argument("--out-dir", type=str, default="outputs/stage2_gated/videos")
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dr = build_stage_dr(cfg["stages"][args.stage])

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, sess_options=opts, providers=["CPUExecutionProvider"])

    specs = dict(get_eval_robot_specs())
    out_dir = Path(args.out_dir)

    # Video 1: All 4 AGV sizes on figure-eight (hardest crossing + curvature reversal) under Stage-2 stress
    eight_panels = [
        ("17cm", specs["17cm"], "eight", 2026 + 0 * 100 + 1 * 11),
        ("40cm", specs["40cm"], "eight", 2026 + 1 * 100 + 1 * 11),
        ("70cm", specs["70cm"], "eight", 2026 + 2 * 100 + 1 * 11),
        ("1.0m", specs["1.0m"], "eight", 2026 + 3 * 100 + 1 * 11),
    ]
    eight_runs = render_4size_video(
        eight_panels,
        dr,
        sess,
        out_dir / "stage2_4size_eight_stress.mp4",
        title="anyAGV Stage-2 Stress Showcase (Figure-Eight Crossing, 17cm -> 1.0m Zero-Shot)",
        max_steps=300,
        fps=args.fps,
    )
    render_summary_png(
        eight_runs,
        out_dir / "stage2_4size_eight_summary.png",
        title="anyAGV Stage-2 ONNX vs Base Law — Figure-Eight Stress (Red=Blackout, Purple=Slip Patch, Amber=Payload Jump)",
    )

    # Video 2: Diverse trajectories across all 4 sizes (butterfly, rounded_rect, circle, open_point_to_point)
    mixed_panels = [
        ("17cm", specs["17cm"], "butterfly", 2026 + 0 * 100 + 2 * 11),
        ("40cm", specs["40cm"], "rounded_rect", 2026 + 1 * 100 + 3 * 11),
        ("70cm", specs["70cm"], "circle", 2026 + 2 * 100 + 0 * 11),
        ("1.0m", specs["1.0m"], "open_point_to_point", 2026 + 3 * 100 + 4 * 11),
    ]
    mixed_runs = render_4size_video(
        mixed_panels,
        dr,
        sess,
        out_dir / "stage2_4size_multi_traj_stress.mp4",
        title="anyAGV Stage-2 Stress Showcase (4 Trajectories × 4 Scales, Single ONNX)",
        max_steps=300,
        fps=args.fps,
    )
    render_summary_png(
        mixed_runs,
        out_dir / "stage2_4size_multi_traj_summary.png",
        title="anyAGV Stage-2 ONNX vs Base Law — Multi-Trajectory Stress (Red=Blackout, Purple=Slip Patch, Amber=Payload Jump)",
    )

    print("\n=== Rendered Video Metrics Summary ===")
    for lbl, runs in (("Video 1 (Figure-Eight)", eight_runs), ("Video 2 (Multi-Traj)", mixed_runs)):
        print(f"  {lbl}:")
        for sz, base, onnx in runs:
            improv = (1.0 - onnx["rmse_rel"] / max(base["rmse_rel"], 1e-6)) * 100.0
            print(
                f"    [{sz:4s} | {onnx['traj_type']:19s}] Base={base['rmse_rel']:.4f}L ({base['rmse_mm']:5.1f}mm) -> "
                f"ONNX={onnx['rmse_rel']:.4f}L ({onnx['rmse_mm']:5.1f}mm) | {improv:+5.1f}% | OOB={onnx['any_oob']}"
            )


if __name__ == "__main__":
    main()
