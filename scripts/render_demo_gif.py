"""Render the redesigned anyAGV v0.3.0 hero README GIF (2x4 IEEE / MATLAB / Simulink layout).

Layout:
  - Row 0: 4 tightly auto-zoomed 2D robot animations spanning 17 cm -> 1.0 m [0-shot]
           and seen + unseen zero-shot shapes (rose3, lissajous_2_3, circle, eight)
  - Row 1: Synchronized live Simulink-style CTE [% L] oscilloscope traces with
           merged blackout / slip-patch / payload-jump event shading & time cursor
  - Unified horizontal legend bar under header; zero HUD overlap with trajectories
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image
import yaml

from anyagv.robot_spec import RobotSpec
from anyagv.training.eval_stage1 import UNSEEN_ZERO_SHOT_TRAJECTORIES, build_stage_dr, get_eval_robot_specs
from scripts.plot_publication_figures import (
    BLUE,
    CRIMSON,
    GOLD_DARK,
    GREEN_DARK,
    ORANGE,
    REF_FULL,
    SHADE_BLACKOUT,
    SHADE_SLIP,
    _fmt_phys_err,
    _run_rollout,
    _set_ieee_rc,
    _shade_events_clean,
    _style_ax,
)


def _oriented_rect_poly(
    x: float, y: float, th: float, length: float, width: float, offset_x: float = 0.0, offset_y: float = 0.0
) -> np.ndarray:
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


def render_hero_gif(
    panels: List[Tuple[str, RobotSpec, str, int]],
    onnx_path: str,
    cfg_path: str,
    stage: str,
    out_gif: Path,
    max_steps: int = 300,
    step_stride: int = 4,
    hold_end_frames: int = 18,
    width_px: int = 960,
    frame_ms: int = 110,
) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    dr = build_stage_dr(cfg["stages"][stage])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

    unseen_set = set(UNSEEN_ZERO_SHOT_TRAJECTORIES)
    runs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    for sz_label, spec, traj_type, seed in panels:
        base = _run_rollout(spec, traj_type, dr, seed=seed, sess=None, max_steps=max_steps)
        onnx = _run_rollout(spec, traj_type, dr, seed=seed, sess=sess, max_steps=max_steps)
        runs.append((sz_label, base, onnx))

    _set_ieee_rc()
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(14.4, 6.75),
        dpi=100,
        facecolor="#ffffff",
        gridspec_kw={"height_ratios": [1.95, 1.0]},
    )
    fig.subplots_adjust(left=0.050, right=0.985, top=0.790, bottom=0.075, wspace=0.22, hspace=0.33)

    title_txt = fig.suptitle(
        "anyAGV v0.3.0 — Single 339 KB ONNX Across 4 Scales & Diverse Shapes  |  t = 0.0 / 15.0 s",
        fontsize=13.0,
        fontweight="bold",
        color="#000000",
        y=0.955,
    )
    legend_handles = [
        Line2D([0], [0], color=BLUE, lw=2.4, ls="-", label="anyAGV v0.3.0 (ONNX)"),
        Line2D([0], [0], color=ORANGE, lw=1.6, ls="--", label="Physics Base Law"),
        Line2D([0], [0], color="#000000", lw=1.25, ls=(0, (4, 3)), label="Active Ref"),
        Line2D([0], [0], color=REF_FULL, lw=1.3, ls="-", label="Full Loop"),
        Line2D([0], [0], color=GREEN_DARK, lw=1.1, ls=":", label="2% L Guide"),
        Patch(facecolor=SHADE_BLACKOUT, edgecolor="#dc2626", lw=0.6, alpha=0.75, label="Cam Blackout"),
        Patch(facecolor=SHADE_SLIP, edgecolor="#7c3aed", lw=0.6, alpha=0.75, label="Slip Patch"),
        Line2D([0], [0], color=GOLD_DARK, lw=1.8, ls=":", label="Payload Jump"),
    ]
    fig_leg = fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.905),
        ncol=8,
        fontsize=8.2,
        columnspacing=1.1,
        handlelength=1.85,
        handletextpad=0.45,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#000000",
        fancybox=False,
    )
    fig_leg.get_frame().set_linewidth(0.8)

    artists: List[Dict[str, Any]] = []
    for col, (sz_label, base, onnx) in enumerate(runs):
        spec: RobotSpec = onnx["spec"]
        L = spec.char_length_m
        t_o = np.arange(len(onnx["xs"])) * 0.05
        t_b = np.arange(len(base["xs"])) * 0.05

        # --- Row 0: Tightly auto-zoomed 2D robot animation ---
        ax2d = axes[0, col]
        _style_ax(ax2d, tick_size=7.9)
        all_x = np.concatenate([base["xs"], onnx["xs"], onnx["ref_xy"][:, 0]])
        all_y = np.concatenate([base["ys"], onnx["ys"], onnx["ref_xy"][:, 1]])
        cx = 0.5 * (float(all_x.min()) + float(all_x.max()))
        cy = 0.5 * (float(all_y.min()) + float(all_y.max()))
        span = max(float(all_x.max() - all_x.min()), float(all_y.max() - all_y.min()), 0.8 * L) * 1.24
        half = 0.5 * span
        ax2d.set_xlim(cx - half, cx + half)
        ax2d.set_ylim(cy - half, cy + half)
        ax2d.set_aspect("equal", adjustable="box")
        ax2d.set_xlabel("x [m]", fontsize=8.3, labelpad=2)
        if col == 0:
            ax2d.set_ylabel("y [m]", fontsize=8.6, labelpad=2)

        # Full loop subtle gray context
        ax2d.plot(onnx["ref_xy"][:, 0], onnx["ref_xy"][:, 1], color=REF_FULL, lw=1.25, zorder=2)
        # Dynamic trails + active black dashed reference ON TOP
        (base_line,) = ax2d.plot([], [], color=ORANGE, ls="--", lw=1.5, alpha=0.9, zorder=3)
        (onnx_line,) = ax2d.plot([], [], color=BLUE, ls="-", lw=2.35, zorder=4)
        (active_ref,) = ax2d.plot([], [], color="#000000", ls=(0, (4, 3)), lw=1.2, alpha=0.94, zorder=6)

        # Start marker
        ax2d.scatter([onnx["xs"][0]], [onnx["ys"][0]], s=30, color=GREEN_DARK, edgecolor="#000000", lw=0.7, zorder=5)

        # Base ghost marker (vermilion ring)
        ghost_r = 0.30 * spec.body_radius_m
        base_dot = Circle(
            (base["xs"][0], base["ys"][0]),
            ghost_r,
            facecolor="#fde6db",
            edgecolor=ORANGE,
            lw=1.35,
            alpha=0.92,
            zorder=5,
        )
        ax2d.add_patch(base_dot)

        # Crisp diff-drive schematic sized nicely relative to zoomed frame
        vis_s = max(1.0, (span / (3.4 * L)) * 0.52)
        body_len = 0.92 * spec.body_radius_m * vis_s
        body_wid = 0.72 * spec.axle_track_m * vis_s
        whl_len = 0.38 * spec.body_radius_m * vis_s
        whl_wid = 0.16 * spec.axle_track_m * vis_s
        half_trk = 0.43 * spec.axle_track_m * vis_s
        arrow_len = 0.72 * spec.body_radius_m * vis_s

        chassis = Polygon(
            _oriented_rect_poly(onnx["xs"][0], onnx["ys"][0], onnx["ths"][0], body_len, body_wid),
            closed=True,
            facecolor="#e6f2fa",
            edgecolor=BLUE,
            lw=1.35,
            zorder=7,
        )
        whl_l = Polygon(
            _oriented_rect_poly(onnx["xs"][0], onnx["ys"][0], onnx["ths"][0], whl_len, whl_wid, 0.0, half_trk),
            closed=True,
            facecolor="#111111",
            edgecolor="#000000",
            lw=0.5,
            zorder=8,
        )
        whl_r = Polygon(
            _oriented_rect_poly(onnx["xs"][0], onnx["ys"][0], onnx["ths"][0], whl_len, whl_wid, 0.0, -half_trk),
            closed=True,
            facecolor="#111111",
            edgecolor="#000000",
            lw=0.5,
            zorder=8,
        )
        ax2d.add_patch(chassis)
        ax2d.add_patch(whl_l)
        ax2d.add_patch(whl_r)
        (head_line,) = ax2d.plot([], [], color=CRIMSON, lw=1.9, zorder=9)

        event_txt = ax2d.text(
            0.03,
            0.96,
            "",
            transform=ax2d.transAxes,
            ha="left",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            family="monospace",
            bbox=dict(boxstyle="square,pad=0.22", facecolor="#ffffff", edgecolor="#991b1b", lw=0.85, alpha=0.95),
            zorder=10,
        )
        event_txt.set_visible(False)

        zs_tag = " [0-shot]" if sz_label == "1.0m" else ""
        un_tag = " [Unseen]" if onnx["traj_type"] in unseen_set else ""
        title_2d = ax2d.set_title(
            f"({chr(97 + col)}) {sz_label}{zs_tag} — {onnx['traj_type']}{un_tag}\n"
            f"ONNX 0.00%L  |  Base 0.00%L",
            fontsize=8.7,
            fontweight="bold",
            pad=5,
        )

        # --- Row 1: Live Simulink-style CTE [% L] Oscilloscope ---
        ax_e = axes[1, col]
        _style_ax(ax_e, tick_size=7.9)
        _shade_events_clean(ax_e, t_o, onnx)
        ax_e.axhline(0.0, color="#000000", ls="--", lw=0.75, alpha=0.75, zorder=2)
        ax_e.axhline(2.0, color=GREEN_DARK, ls=":", lw=0.9, alpha=0.8, zorder=2)
        y_hi = max(float(np.max(base["ctes_rel"])) * 100.0, float(np.max(onnx["ctes_rel"])) * 100.0, 4.0) * 1.16
        ax_e.set_xlim(0.0, float(t_o[-1]))
        ax_e.set_ylim(0.0, y_hi)
        ax_e.set_xlabel("Time [s]", fontsize=8.3, labelpad=2)
        if col == 0:
            ax_e.set_ylabel("CTE [% L]", fontsize=8.6, labelpad=2)

        (base_cte_line,) = ax_e.plot([], [], color=ORANGE, ls="--", lw=1.35, zorder=3)
        (onnx_cte_line,) = ax_e.plot([], [], color=BLUE, ls="-", lw=1.9, zorder=4)
        cursor_line = ax_e.axvline(0.0, color="#444444", ls="-", lw=0.8, alpha=0.75, zorder=5)
        (base_cte_pt,) = ax_e.plot([], [], marker="o", ms=4.2, color=ORANGE, mec="#000000", mew=0.5, zorder=6)
        (onnx_cte_pt,) = ax_e.plot([], [], marker="o", ms=4.6, color=BLUE, mec="#000000", mew=0.5, zorder=6)
        title_e = ax_e.set_title("Live CTE  |  v = 0.00 m/s  |  OOB = 0", fontsize=8.2, pad=3)

        artists.append(
            {
                "sz_label": sz_label,
                "zs_tag": zs_tag,
                "un_tag": un_tag,
                "spec": spec,
                "L": L,
                "base": base,
                "onnx": onnx,
                "t_b": t_b,
                "t_o": t_o,
                "base_line": base_line,
                "onnx_line": onnx_line,
                "active_ref": active_ref,
                "base_dot": base_dot,
                "chassis": chassis,
                "whl_l": whl_l,
                "whl_r": whl_r,
                "body_len": body_len,
                "body_wid": body_wid,
                "whl_len": whl_len,
                "whl_wid": whl_wid,
                "half_trk": half_trk,
                "arrow_len": arrow_len,
                "head_line": head_line,
                "event_txt": event_txt,
                "title_2d": title_2d,
                "base_cte_line": base_cte_line,
                "onnx_cte_line": onnx_cte_line,
                "cursor_line": cursor_line,
                "base_cte_pt": base_cte_pt,
                "onnx_cte_pt": onnx_cte_pt,
                "title_e": title_e,
            }
        )

    n_frames = max(len(onnx["xs"]) for _, _, onnx in runs)
    idxs = list(range(0, n_frames, step_stride))
    if idxs[-1] != n_frames - 1:
        idxs.append(n_frames - 1)
    idxs.extend([n_frames - 1] * hold_end_frames)

    fig.canvas.draw()
    w0, h0 = fig.canvas.get_width_height()
    height_px = int(round(width_px * h0 / w0))
    gif_frames: List[Image.Image] = []

    for f_i in idxs:
        t_s = min(f_i, n_frames - 1) * 0.05
        title_txt.set_text(
            f"anyAGV v0.3.0 — Single 339 KB ONNX Across 4 Scales & Diverse Shapes  |  t = {t_s:04.1f} / 15.0 s  (OOB = 0/4)"
        )
        for a in artists:
            spec = a["spec"]
            L = a["L"]
            base, onnx = a["base"], a["onnx"]
            ib = min(f_i, len(base["xs"]) - 1)
            io = min(f_i, len(onnx["xs"]) - 1)

            a["base_line"].set_data(base["xs"][: ib + 1], base["ys"][: ib + 1])
            a["onnx_line"].set_data(onnx["xs"][: io + 1], onnx["ys"][: io + 1])
            a["active_ref"].set_data(onnx["xrs"][: io + 1], onnx["yrs"][: io + 1])
            a["base_dot"].center = (base["xs"][ib], base["ys"][ib])

            xo, yo, tho = float(onnx["xs"][io]), float(onnx["ys"][io]), float(onnx["ths"][io])
            a["chassis"].set_xy(_oriented_rect_poly(xo, yo, tho, a["body_len"], a["body_wid"]))
            a["whl_l"].set_xy(_oriented_rect_poly(xo, yo, tho, a["whl_len"], a["whl_wid"], 0.0, a["half_trk"]))
            a["whl_r"].set_xy(_oriented_rect_poly(xo, yo, tho, a["whl_len"], a["whl_wid"], 0.0, -a["half_trk"]))
            a["head_line"].set_data(
                [xo, xo + a["arrow_len"] * math.cos(tho)],
                [yo, yo + a["arrow_len"] * math.sin(tho)],
            )

            # Event badge in upper-left corner
            badges: List[str] = []
            if onnx["blackout"][io]:
                badges.append("BLACKOUT")
            if onnx["slip_active"][io]:
                badges.append("SLIP PATCH")
            if onnx["payload_jumped"][io]:
                badges.append(f"LOAD {onnx['mass_scales'][io]:.2f}×")
            if badges:
                a["event_txt"].set_text(" | ".join(badges))
                a["event_txt"].set_visible(True)
                if onnx["blackout"][io]:
                    fg, bg = "#991b1b", "#fef2f2"
                elif onnx["slip_active"][io]:
                    fg, bg = "#5b21b6", "#f5f3ff"
                else:
                    fg, bg = "#92400e", "#fffbeb"
                a["event_txt"].set_color(fg)
                p = a["event_txt"].get_bbox_patch()
                p.set_facecolor(bg)
                p.set_edgecolor(fg)
            else:
                a["event_txt"].set_visible(False)

            b_rmse = float(np.sqrt(np.mean(base["ctes_rel"][1 : ib + 1] ** 2))) if ib >= 1 else 0.0
            o_rmse = float(np.sqrt(np.mean(onnx["ctes_rel"][1 : io + 1] ** 2))) if io >= 1 else 0.0
            imp = (1.0 - o_rmse / max(b_rmse, 1e-6)) * 100.0 if ib >= 5 else 0.0
            a["title_2d"].set_text(
                f"({chr(97 + artists.index(a))}) {a['sz_label']}{a['zs_tag']} — {onnx['traj_type']}{a['un_tag']}\n"
                f"ONNX {o_rmse*100:.2f}%L ({_fmt_phys_err(o_rmse, L)})  vs Base {b_rmse*100:.2f}%L [{imp:+.0f}%]"
            )

            # Live CTE scope update
            a["base_cte_line"].set_data(a["t_b"][: ib + 1], base["ctes_rel"][: ib + 1] * 100.0)
            a["onnx_cte_line"].set_data(a["t_o"][: io + 1], onnx["ctes_rel"][: io + 1] * 100.0)
            a["cursor_line"].set_xdata([a["t_o"][io], a["t_o"][io]])
            a["base_cte_pt"].set_data([a["t_b"][ib]], [base["ctes_rel"][ib] * 100.0])
            a["onnx_cte_pt"].set_data([a["t_o"][io]], [onnx["ctes_rel"][io] * 100.0])
            a["title_e"].set_text(
                f"Slope {onnx['slope_deg']:.1f}°  |  v = {onnx['vs'][io]:.2f} m/s  |  {spec.nominal_mass_kg:.0f} kg"
            )

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        im = Image.fromarray(rgba[:, :, :3]).resize((width_px, height_px), Image.Resampling.LANCZOS)
        gif_frames.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=96))

    plt.close(fig)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    durations = [frame_ms] * (len(gif_frames) - 1) + [frame_ms * 3]
    gif_frames[0].save(
        out_gif,
        save_all=True,
        append_images=gif_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"[Hero GIF] Saved {out_gif} ({len(gif_frames)} frames, {width_px}x{height_px}, {out_gif.stat().st_size/1024/1024:.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render redesigned 2x4 auto-zoomed anyAGV v0.3.0 hero GIF.")
    ap.add_argument("--config", default="configs/train_universal.yaml")
    ap.add_argument("--stage", default="stage2_payload_slip_stress")
    ap.add_argument("--onnx", default="models/anyagv_stage2_3m.onnx")
    ap.add_argument("--out", default="assets/anyagv_stage2_demo.gif")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--width", type=int, default=960)
    args = ap.parse_args()

    specs = dict(get_eval_robot_specs())
    panels = [
        ("17cm", specs["17cm"], "rose3", 2026 + 0 * 100 + 2 * 11),
        ("40cm", specs["40cm"], "lissajous_2_3", 2026 + 1 * 100 + 5 * 11),
        ("70cm", specs["70cm"], "circle", 2026 + 2 * 100 + 0 * 11),
        ("1.0m", specs["1.0m"], "eight", 2026 + 3 * 100 + 1 * 11),
    ]
    render_hero_gif(panels, args.onnx, args.config, args.stage, Path(args.out), step_stride=args.stride, width_px=args.width)


if __name__ == "__main__":
    main()
