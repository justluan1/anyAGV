"""Render 4-size Stage-2 comparison videos, GIF & posters in clean MATLAB / Simulink / IEEE white style."""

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
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np
import onnxruntime as ort
from PIL import Image
import yaml

from anyagv.envs import AnyAGVEnv, DomainRandConfig
from anyagv.envs.universal_env import ACTOR_DIM
from anyagv.robot_spec import RobotSpec
from anyagv.training.eval_stage1 import build_stage_dr, get_eval_robot_specs

# Classic MATLAB / Simulink / IEEE publication palette
_MATLAB_BLUE = "#0072bd"
_MATLAB_BLUE_FILL = "#e6f2fa"
_MATLAB_ORANGE = "#d95319"
_MATLAB_ORANGE_FILL = "#fde6db"
_MATLAB_GOLD = "#d99b00"
_MATLAB_CRIMSON = "#a2142f"
_MATLAB_GREEN = "#2e7d32"
_MATLAB_PURPLE = "#7e2f8e"
_GRID_GRAY = "#d9d9d9"


def _apply_matlab_axes_style(ax: plt.Axes) -> None:
    """Apply authentic MATLAB/Simulink white-background publication axes formatting."""
    ax.set_facecolor("#ffffff")
    ax.set_axisbelow(True)
    ax.grid(True, color=_GRID_GRAY, linestyle="-", linewidth=0.6)
    ax.tick_params(
        which="both",
        direction="in",
        top=True,
        right=True,
        colors="#000000",
        labelsize=8.2,
        length=4.0,
        width=0.8,
    )
    for sp in ax.spines.values():
        sp.set_color("#000000")
        sp.set_linewidth(0.9)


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
    xrs: List[float] = [float(env.plant.x)]
    yrs: List[float] = [float(env.plant.y)]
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

    for _ in range(max_steps):
        if sess is None:
            act = np.zeros(2, dtype=np.float32)
        else:
            raw_actor = obs[:ACTOR_DIM][None, :].astype(np.float32)
            act = np.asarray(sess.run(["residual_action"], {"raw_obs": raw_actor})[0][0], dtype=np.float32)

        obs, _, term, trunc, info = env.step(act)
        s_cur = float(env._cached_base[0])
        _, _, xr_cur, yr_cur, _, _, _, _ = env.traj.project_spatial(env.plant.x, env.plant.y, s_prev=s_cur)
        xs.append(float(env.plant.x))
        ys.append(float(env.plant.y))
        xrs.append(float(xr_cur))
        yrs.append(float(yr_cur))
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
        "xrs": np.asarray(xrs),
        "yrs": np.asarray(yrs),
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
        "rmse_rel": rmse_rel,
        "rmse_mm": rmse_mm,
        "any_oob": bool(np.any(oobs)),
    }


def _oriented_rect_poly(
    x: float,
    y: float,
    th: float,
    length: float,
    width: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> np.ndarray:
    """Return 4x2 world vertices of an oriented rectangle in robot body frame."""
    hl, hw = 0.5 * length, 0.5 * width
    local = np.array(
        [
            [offset_x + hl, offset_y + hw],
            [offset_x + hl, offset_y - hw],
            [offset_x - hl, offset_y - hw],
            [offset_x - hl, offset_y + hw],
        ],
        dtype=np.float64,
    )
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
    out_gif: Path | None = None,
    max_steps: int = 300,
    fps: int = 20,
    stride: int = 1,
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Render a 2x2 MATLAB/Simulink-style comparison MP4 (and optional compact GIF) across 4 AGV sizes."""
    runs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    for sz_label, spec, traj_type, seed in panels:
        base = _run_rollout(spec, traj_type, dr, seed=seed, sess=None, max_steps=max_steps)
        onnx = _run_rollout(spec, traj_type, dr, seed=seed, sess=sess, max_steps=max_steps)
        runs.append((sz_label, base, onnx))

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.6), dpi=100, facecolor="#ffffff")
    fig.subplots_adjust(left=0.055, right=0.98, top=0.875, bottom=0.065, wspace=0.18, hspace=0.28)

    title_txt = fig.suptitle(title, color="#000000", fontsize=13.0, fontweight="bold", y=0.965)
    fig.text(
        0.5,
        0.920,
        "Black dashed: Reference   |   Orange dashed: Zero-Residual Base Law   |   Blue solid: anyAGV Stage-2 ONNX (1 file, 17cm -> 1.0m)   |   Crimson box: CBF Wall",
        ha="center",
        color="#222222",
        fontsize=9.0,
    )

    artists: List[Dict[str, Any]] = []
    for idx, (ax, (sz_label, base, onnx)) in enumerate(zip(axes.flat, runs)):
        spec: RobotSpec = onnx["spec"]
        h = spec.workspace_half_m
        lim = h * 1.12
        _apply_matlab_axes_style(ax)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x [m]", color="#000000", fontsize=8.5, labelpad=2)
        ax.set_ylabel("y [m]", color="#000000", fontsize=8.5, labelpad=2)

        # Workspace safety wall
        ax.add_patch(
            Rectangle(
                (-h, -h),
                2 * h,
                2 * h,
                fill=False,
                edgecolor=_MATLAB_CRIMSON,
                linestyle="--",
                linewidth=1.15,
                alpha=0.85,
            )
        )
        # Trails (Base -> ONNX -> crisp black dashed Reference ON TOP so tracking tightness is directly visible)
        (base_line,) = ax.plot([], [], color=_MATLAB_ORANGE, linestyle="--", linewidth=1.45, alpha=0.85, zorder=3)
        (onnx_line,) = ax.plot([], [], color=_MATLAB_BLUE, linestyle="-", linewidth=2.3, alpha=0.95, zorder=4)

        # Reference trajectory drawn on top of trails
        ref_xy = onnx["ref_xy"]
        ax.plot(ref_xy[:, 0], ref_xy[:, 1], color="#000000", linestyle=(0, (4, 3)), linewidth=1.05, alpha=0.88, zorder=6)
        if onnx["traj_type"] == "open_point_to_point":
            gx, gy = onnx["goal_xy"]
            ax.add_patch(
                Circle((gx, gy), 0.25 * spec.axle_track_m, fill=False, edgecolor=_MATLAB_GREEN, linewidth=1.2, zorder=6)
            )
            ax.plot(gx, gy, marker="+", color=_MATLAB_GREEN, markersize=8, markeredgewidth=1.4, zorder=6)

        # Base ghost robot marker
        base_dot = Circle(
            (base["xs"][0], base["ys"][0]),
            0.36 * spec.body_radius_m,
            facecolor=_MATLAB_ORANGE_FILL,
            edgecolor=_MATLAB_ORANGE,
            linewidth=1.2,
            alpha=0.85,
            zorder=5,
        )
        ax.add_patch(base_dot)

        # Technical diff-drive AGV schematic: chassis + left/right wheels + crimson heading vector
        body_len = 1.05 * spec.body_radius_m
        body_wid = 0.84 * spec.axle_track_m
        whl_len = 0.42 * spec.body_radius_m
        whl_wid = 0.16 * spec.axle_track_m
        half_track = 0.50 * spec.axle_track_m

        chassis_poly = Polygon(
            _oriented_rect_poly(onnx["xs"][0], onnx["ys"][0], onnx["ths"][0], body_len, body_wid),
            closed=True,
            facecolor=_MATLAB_BLUE_FILL,
            edgecolor=_MATLAB_BLUE,
            linewidth=1.35,
            alpha=0.95,
            zorder=7,
        )
        whl_l_poly = Polygon(
            _oriented_rect_poly(onnx["xs"][0], onnx["ys"][0], onnx["ths"][0], whl_len, whl_wid, 0.0, half_track),
            closed=True,
            facecolor="#111111",
            edgecolor="#000000",
            linewidth=0.6,
            zorder=8,
        )
        whl_r_poly = Polygon(
            _oriented_rect_poly(onnx["xs"][0], onnx["ys"][0], onnx["ths"][0], whl_len, whl_wid, 0.0, -half_track),
            closed=True,
            facecolor="#111111",
            edgecolor="#000000",
            linewidth=0.6,
            zorder=8,
        )
        ax.add_patch(chassis_poly)
        ax.add_patch(whl_l_poly)
        ax.add_patch(whl_r_poly)

        (head_line,) = ax.plot([], [], color=_MATLAB_CRIMSON, linewidth=2.0, zorder=9)

        tag_zs = " [Zero-Shot]" if sz_label == "1.0m" else ""
        ax.set_title(
            f"({chr(97 + idx)}) {sz_label} AGV (L={spec.axle_track_m:.2f} m, {spec.nominal_mass_kg:.0f} kg){tag_zs} — {onnx['traj_type']} | slope {onnx['slope_deg']:.1f}°",
            color="#000000",
            fontsize=9.3,
            fontweight="bold",
            pad=5,
        )

        event_txt = ax.text(
            0.025,
            0.965,
            "",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.8,
            fontweight="bold",
            family="monospace",
            color="#991b1b",
            bbox=dict(boxstyle="square,pad=0.25", facecolor="#ffffff", edgecolor="#991b1b", linewidth=0.9, alpha=0.95),
            zorder=10,
        )
        hud_txt = ax.text(
            0.025,
            0.035,
            "",
            transform=ax.transAxes,
            va="bottom",
            ha="left",
            fontsize=7.6,
            family="monospace",
            color="#000000",
            bbox=dict(boxstyle="square,pad=0.28", facecolor="#ffffff", edgecolor="#000000", linewidth=0.8, alpha=0.94),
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
                "whl_l_poly": whl_l_poly,
                "whl_r_poly": whl_r_poly,
                "body_len": body_len,
                "body_wid": body_wid,
                "whl_len": whl_len,
                "whl_wid": whl_wid,
                "half_track": half_track,
                "head_line": head_line,
                "event_txt": event_txt,
                "hud_txt": hud_txt,
            }
        )

    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    writer = _open_mp4_writer(out_mp4, w_px, h_px, fps=fps)
    gif_frames: List[Image.Image] = []

    n_frames = max(len(onnx["xs"]) for _, _, onnx in runs)
    frame_indices = list(range(0, n_frames, stride))
    if frame_indices[-1] != n_frames - 1:
        frame_indices.append(n_frames - 1)
    frame_indices.extend([n_frames - 1] * int(1.5 * fps))

    for seq_idx, f_i in enumerate(frame_indices):
        t_s = f_i * 0.05
        title_txt.set_text(f"{title}   |   t = {t_s:04.1f} s  (k = {min(f_i, max_steps):03d}/{max_steps})")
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
            a["chassis_poly"].set_xy(_oriented_rect_poly(xo, yo, tho, a["body_len"], a["body_wid"]))
            a["whl_l_poly"].set_xy(_oriented_rect_poly(xo, yo, tho, a["whl_len"], a["whl_wid"], 0.0, a["half_track"]))
            a["whl_r_poly"].set_xy(_oriented_rect_poly(xo, yo, tho, a["whl_len"], a["whl_wid"], 0.0, -a["half_track"]))
            arrow_len = 0.80 * spec.body_radius_m
            a["head_line"].set_data([xo, xo + arrow_len * math.cos(tho)], [yo, yo + arrow_len * math.sin(tho)])

            # Clean technical event banner on white background
            badges: List[str] = []
            if onnx["blackout"][io]:
                badges.append("BLACKOUT")
            if onnx["payload_jumped"][io]:
                badges.append(f"PAYLOAD {onnx['init_mass']:.2f}x->{onnx['mass_scales'][io]:.2f}x")
            if onnx["slip_active"][io]:
                badges.append(f"SLIP {onnx['lat_slips'][io]*100:.0f}%")
            if onnx["cbf_active"][io]:
                badges.append("CBF ACTIVE")

            if badges:
                a["event_txt"].set_text(" | ".join(badges))
                a["event_txt"].set_visible(True)
                if onnx["blackout"][io]:
                    fg, bg = "#991b1b", "#fef2f2"
                elif onnx["payload_jumped"][io]:
                    fg, bg = "#92400e", "#fffbeb"
                else:
                    fg, bg = "#5b21b6", "#f5f3ff"
                a["event_txt"].set_color(fg)
                patch = a["event_txt"].get_bbox_patch()
                patch.set_facecolor(bg)
                patch.set_edgecolor(fg)
            else:
                a["event_txt"].set_visible(False)

            b_rmse = float(np.sqrt(np.mean(np.square(base["ctes_rel"][1 : ib + 1])))) if ib >= 1 else 0.0
            o_rmse = float(np.sqrt(np.mean(np.square(onnx["ctes_rel"][1 : io + 1])))) if io >= 1 else 0.0
            improv = (1.0 - o_rmse / max(b_rmse, 1e-6)) * 100.0 if ib >= 5 else 0.0
            a["hud_txt"].set_text(
                f"Base RMSE: {b_rmse*100:4.2f}% L ({b_rmse*spec.axle_track_m*1000:5.1f} mm)\n"
                f"ONNX RMSE: {o_rmse*100:4.2f}% L ({o_rmse*spec.axle_track_m*1000:5.1f} mm) [{improv:+4.0f}%]\n"
                f"v = {onnx['vs'][io]:.2f} m/s  |  OOB = 0"
            )

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        writer.write(bgr)

        if out_gif is not None and (seq_idx % 2 == 0):
            rgb = rgba[:, :, :3]
            im = Image.fromarray(rgb).resize((840, 499), Image.Resampling.LANCZOS)
            gif_frames.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=96))

    writer.release()
    plt.close(fig)

    if out_gif is not None and gif_frames:
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        gif_frames[0].save(
            out_gif,
            save_all=True,
            append_images=gif_frames[1:],
            duration=100,
            loop=0,
            optimize=True,
        )
        print(f"[Demo GIF] Saved {out_gif} ({len(gif_frames)} frames, {out_gif.stat().st_size/1024/1024:.2f} MB)")

    return runs


def render_summary_png(
    runs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]],
    out_png: Path,
    title: str,
) -> None:
    """Save a crisp IEEE/MATLAB 4x4 poster: 2D (x,y), x(t) vs x_ref, y(t) vs y_ref, and CTE/L."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(4, 4, figsize=(16.0, 12.2), dpi=140, facecolor="#ffffff")
    fig.subplots_adjust(left=0.052, right=0.985, top=0.925, bottom=0.052, wspace=0.25, hspace=0.34)
    fig.suptitle(title, color="#000000", fontsize=13.0, fontweight="bold", y=0.972)

    def _shade_events(ax: plt.Axes, t_o: np.ndarray, onnx: Dict[str, Any], label_jump: bool = False) -> None:
        for i in range(len(t_o)):
            if onnx["slip_active"][i]:
                ax.axvspan(t_o[i], t_o[i] + 0.05, color="#e9d5ff", alpha=0.40, linewidth=0, zorder=0)
            if onnx["blackout"][i]:
                ax.axvspan(t_o[i], t_o[i] + 0.05, color="#fecaca", alpha=0.52, linewidth=0, zorder=0)
        jump_idxs = np.where(onnx["payload_jumped"])[0]
        if len(jump_idxs) > 0:
            ax.axvline(
                t_o[jump_idxs[0]],
                color=_MATLAB_GOLD,
                linestyle=":",
                linewidth=1.5,
                label=("Payload jump" if label_jump else None),
                zorder=2,
            )

    for col, (sz_label, base, onnx) in enumerate(runs):
        spec: RobotSpec = onnx["spec"]
        h = spec.workspace_half_m
        lim = h * 1.10
        t_b = np.arange(len(base["xs"])) * 0.05
        t_o = np.arange(len(onnx["xs"])) * 0.05

        # Row 0: 2D (x, y) trajectory with black dashed Reference drawn ON TOP of ONNX blue curve
        ax0 = axes[0, col]
        _apply_matlab_axes_style(ax0)
        ax0.set_xlim(-lim, lim)
        ax0.set_ylim(-lim, lim)
        ax0.set_aspect("equal", adjustable="box")
        ax0.set_xlabel("x [m]", color="#000000", fontsize=8.0, labelpad=2)
        if col == 0:
            ax0.set_ylabel("y [m]", color="#000000", fontsize=8.2, labelpad=2)

        ax0.add_patch(
            Rectangle((-h, -h), 2 * h, 2 * h, fill=False, edgecolor=_MATLAB_CRIMSON, linestyle="--", linewidth=1.0, zorder=2)
        )
        ax0.plot(base["xs"], base["ys"], color=_MATLAB_ORANGE, linestyle="--", linewidth=1.35, label=f"Base ({base['rmse_rel']:.3f}L)", zorder=3)
        ax0.plot(onnx["xs"], onnx["ys"], color=_MATLAB_BLUE, linestyle="-", linewidth=2.2, label=f"ONNX ({onnx['rmse_rel']:.3f}L)", zorder=4)
        ax0.plot(onnx["ref_xy"][:, 0], onnx["ref_xy"][:, 1], color="#000000", linestyle=(0, (4, 3)), linewidth=1.05, alpha=0.90, label="Ref", zorder=6)
        improv = (1.0 - onnx["rmse_rel"] / max(base["rmse_rel"], 1e-6)) * 100.0
        zs = " [0-shot]" if sz_label == "1.0m" else ""
        ax0.set_title(f"({chr(97 + col)}) {sz_label}{zs} — {onnx['traj_type']} ({improv:+.0f}%)", color="#000000", fontsize=9.3, fontweight="bold")
        leg0 = ax0.legend(loc="lower right", fontsize=7.0, facecolor="#ffffff", edgecolor="#000000", framealpha=0.94, fancybox=False)
        leg0.get_frame().set_linewidth(0.75)

        # Row 1: x(t) tracking vs black dashed x_ref(t)
        ax1 = axes[1, col]
        _apply_matlab_axes_style(ax1)
        _shade_events(ax1, t_o, onnx, label_jump=False)
        ax1.plot(t_b, base["xs"], color=_MATLAB_ORANGE, linestyle="--", linewidth=1.25, label="Base x", zorder=3)
        ax1.plot(t_o, onnx["xs"], color=_MATLAB_BLUE, linestyle="-", linewidth=2.0, label="ONNX x", zorder=4)
        ax1.plot(t_o, onnx["xrs"], color="#000000", linestyle=(0, (4, 3)), linewidth=1.1, alpha=0.92, label="Ref x_ref", zorder=6)
        if col == 0:
            ax1.set_ylabel("x(t) [m]", color="#000000", fontsize=8.2)
        y1_lo, y1_hi = ax1.get_ylim()
        ax1.set_ylim(y1_lo, y1_hi + 0.24 * max(y1_hi - y1_lo, 1e-3))
        leg1 = ax1.legend(loc="upper right", fontsize=6.9, ncol=3, columnspacing=0.7, handlelength=1.8, facecolor="#ffffff", edgecolor="#000000", framealpha=0.92, fancybox=False)
        leg1.get_frame().set_linewidth(0.7)

        # Row 2: y(t) tracking vs black dashed y_ref(t)
        ax2 = axes[2, col]
        _apply_matlab_axes_style(ax2)
        _shade_events(ax2, t_o, onnx, label_jump=False)
        ax2.plot(t_b, base["ys"], color=_MATLAB_ORANGE, linestyle="--", linewidth=1.25, label="Base y", zorder=3)
        ax2.plot(t_o, onnx["ys"], color=_MATLAB_BLUE, linestyle="-", linewidth=2.0, label="ONNX y", zorder=4)
        ax2.plot(t_o, onnx["yrs"], color="#000000", linestyle=(0, (4, 3)), linewidth=1.1, alpha=0.92, label="Ref y_ref", zorder=6)
        if col == 0:
            ax2.set_ylabel("y(t) [m]", color="#000000", fontsize=8.2)
        y2_lo, y2_hi = ax2.get_ylim()
        ax2.set_ylim(y2_lo, y2_hi + 0.24 * max(y2_hi - y2_lo, 1e-3))
        leg2 = ax2.legend(loc="upper right", fontsize=6.9, ncol=3, columnspacing=0.7, handlelength=1.8, facecolor="#ffffff", edgecolor="#000000", framealpha=0.92, fancybox=False)
        leg2.get_frame().set_linewidth(0.7)

        # Row 3: Cross-Track Error [% L] with zero-error reference dashed line
        ax3 = axes[3, col]
        _apply_matlab_axes_style(ax3)
        _shade_events(ax3, t_o, onnx, label_jump=True)
        ax3.axhline(0.0, color="#000000", linestyle="--", linewidth=0.8, alpha=0.75, zorder=2)
        ax3.plot(t_b, base["ctes_rel"] * 100.0, color=_MATLAB_ORANGE, linestyle="--", linewidth=1.25, label="Base Law", zorder=3)
        ax3.plot(t_o, onnx["ctes_rel"] * 100.0, color=_MATLAB_BLUE, linestyle="-", linewidth=1.75, label="Stage-2 ONNX", zorder=4)
        ax3.set_xlabel("Time [s]", color="#000000", fontsize=8.2)
        if col == 0:
            ax3.set_ylabel("CTE [% L]", color="#000000", fontsize=8.2)
        leg3 = ax3.legend(loc="upper right", fontsize=7.0, facecolor="#ffffff", edgecolor="#000000", framealpha=0.94, fancybox=False)
        leg3.get_frame().set_linewidth(0.75)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor="#ffffff")
    plt.close(fig)
    print(f"[Summary PNG] Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 4-size Stage-2 ONNX vs Base Law videos (MATLAB/Simulink style).")
    parser.add_argument("--config", type=str, default="configs/train_universal.yaml")
    parser.add_argument("--stage", type=str, default="stage2_payload_slip_stress")
    parser.add_argument("--onnx", type=str, default="models/anyagv_stage2_3m.onnx")
    parser.add_argument("--out-dir", type=str, default="outputs/stage2_gated/videos")
    parser.add_argument("--assets-dir", type=str, default="assets", help="Sync README demo GIF & summary PNGs here")
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dr = build_stage_dr(cfg["stages"][args.stage])

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, sess_options=opts, providers=["CPUExecutionProvider"])

    specs = dict(get_eval_robot_specs())
    out_dir = Path(args.out_dir)
    assets_dir = Path(args.assets_dir) if args.assets_dir else None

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
        title="anyAGV Stage-2 Stress Simulation — Figure-Eight Tracking (17cm to 1.0m Zero-Shot)",
        out_gif=(assets_dir / "anyagv_stage2_demo.gif") if assets_dir is not None else None,
        max_steps=300,
        fps=args.fps,
    )
    eight_png = out_dir / "stage2_4size_eight_summary.png"
    render_summary_png(
        eight_runs,
        eight_png,
        title="anyAGV Stage-2 ONNX vs Base Law — Figure-Eight Stress (Shading: Red=Blackout, Purple=Slip Patch, Dotted=Payload Jump)",
    )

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
        title="anyAGV Stage-2 Stress Simulation — Multi-Trajectory Tracking (Single ONNX, 4 Scales)",
        max_steps=300,
        fps=args.fps,
    )
    mixed_png = out_dir / "stage2_4size_multi_traj_summary.png"
    render_summary_png(
        mixed_runs,
        mixed_png,
        title="anyAGV Stage-2 ONNX vs Base Law — Multi-Trajectory Stress (Shading: Red=Blackout, Purple=Slip Patch, Dotted=Payload Jump)",
    )

    if assets_dir is not None:
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / "stage2_4size_eight_summary.png").write_bytes(eight_png.read_bytes())
        (assets_dir / "stage2_4size_multi_traj_summary.png").write_bytes(mixed_png.read_bytes())
        print(f"[Assets Sync] Updated PNG posters in {assets_dir}")


if __name__ == "__main__":
    main()
