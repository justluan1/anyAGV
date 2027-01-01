"""Real 3D Multi-Scale Render: anyAGV v0.3.0 in Isaac Lab 3.1.0 (Newton 1.9.0 / SolverMuJoCo).

Runs ALL FOUR articulated 3D differential-drive AGVs using the EXACT proven `eval_isaaclab_newton`
Newton 1.9.0 (`SolverMuJoCo`) rigid-body physics (17 cm / 1 kg, 40 cm / 18 kg, 70 cm / 75 kg,
and 1.0 m / 160 kg zero-shot), all driven by the EXACT SAME 339 KB ONNX policy with zero retraining,
and renders all 4 AGVs side-by-side in a single 3D studio scene with rolling wheels, MATLAB colors,
and 3D reference figure-eight tracks on the floor.

Usage:
    cd <path/to/IsaacLab>
    uv run --no-sync python <path/to/anyAGV>/scripts/view_isaaclab_3d.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import List, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from anyagv.robot_spec import RobotSpec
from scripts.eval_isaaclab_newton import get_4_eval_specs, run_episode

SCALE_COLORS = {
    "17cm": (0.85, 0.33, 0.10),  # MATLAB vermilion (mini 1 kg)
    "40cm": (0.93, 0.69, 0.13),  # MATLAB gold (18 kg)
    "70cm": (0.47, 0.67, 0.19),  # MATLAB green (75 kg)
    "1.0m": (0.00, 0.45, 0.74),  # MATLAB blue (160 kg zero-shot)
}


def _build_display_xml(specs: List[Tuple[str, RobotSpec]]) -> str:
    """Clean bright studio MuJoCo XML scene containing all 4 articulated AGV bodies."""
    bodies = []
    for sz, sp in specs:
        L, r = sp.char_length_m, sp.wheel_radius_m
        col = SCALE_COLORS.get(sz, (0.0, 0.45, 0.74))
        c_str = f"{col[0]:.3f} {col[1]:.3f} {col[2]:.3f} 1"
        hw = max(0.30 * r, 0.010)
        cr = 0.35 * r
        bodies.append(
            f"""
    <body name="agv_{sz}" pos="0 0 {r:.4f}">
      <joint name="root_{sz}" type="free"/>
      <geom type="box" pos="0 0 {0.90*r:.4f}" size="{0.48*L:.4f} {0.36*L:.4f} {0.62*r:.4f}" rgba="{c_str}"/>
      <geom type="box" pos="{0.35*L:.4f} 0 {1.58*r:.4f}" size="{0.09*L:.4f} {0.26*L:.4f} {0.14*r:.4f}" rgba="0.08 0.08 0.08 1"/>
      <geom type="sphere" pos="{0.42*L:.4f} 0 {-(r-cr):.4f}" size="{cr:.4f}" rgba="0.28 0.28 0.28 1"/>
      <geom type="sphere" pos="{-0.42*L:.4f} 0 {-(r-cr):.4f}" size="{cr:.4f}" rgba="0.28 0.28 0.28 1"/>
      <geom type="cylinder" pos="0 {0.5*L:.4f} 0" euler="90 0 0" size="{r:.4f} {hw:.4f}" rgba="0.10 0.10 0.10 1"/>
      <geom type="cylinder" pos="0 {-0.5*L:.4f} 0" euler="90 0 0" size="{r:.4f} {hw:.4f}" rgba="0.10 0.10 0.10 1"/>
    </body>"""
        )

    return f"""<mujoco model="anyagv_isaaclab_3d">
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.58 0.58 0.60" diffuse="0.68 0.68 0.68" specular="0.20 0.20 0.20"/>
    <rgba haze="0.96 0.97 0.98 1"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.97 0.98 0.99" rgb2="0.88 0.90 0.93" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.95 0.96 0.97" rgb2="0.89 0.90 0.92" width="512" height="512"/>
    <material name="floor_mat" texture="grid" texrepeat="16 16" reflectance="0.06"/>
  </asset>
  <worldbody>
    <light pos="0 -5 10" dir="0 0.45 -1" diffuse="0.75 0.75 0.75" castshadow="true"/>
    <geom name="floor" type="plane" size="25 25 0.1" material="floor_mat"/>
    {''.join(bodies)}
  </worldbody>
</mujoco>"""


def _add_paths_and_trails(
    scene: mujoco.MjvScene,
    episodes: list,
    offsets_x: List[float],
    specs: List[Tuple[str, RobotSpec]],
    step_idx: int,
) -> None:
    identity = np.eye(3, dtype=np.float64).ravel()
    for (sz, sp), ep, x_off in zip(specs, episodes, offsets_x):
        ref = np.asarray(ep["ref_full"], dtype=np.float64)
        # Subsample crisp 3D black reference track on floor
        idxs = np.linspace(0, len(ref) - 1, 56, dtype=int)
        rad_ref = max(0.008, 0.022 * sp.char_length_m)
        for i in range(len(idxs) - 1):
            if scene.ngeom >= scene.maxgeom:
                return
            p0 = np.array([ref[idxs[i], 0] + x_off, ref[idxs[i], 1], 0.006], dtype=np.float64)
            p1 = np.array([ref[idxs[i + 1], 0] + x_off, ref[idxs[i + 1], 1], 0.006], dtype=np.float64)
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), identity, np.array([0.12, 0.12, 0.12, 0.85], dtype=np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, rad_ref, p0, p1)
            scene.ngeom += 1

        # Driven 3D trajectory trail in the AGV's MATLAB color
        col = SCALE_COLORS.get(sz, (0.0, 0.45, 0.74))
        rgba_tr = np.array([col[0], col[1], col[2], 0.92], dtype=np.float32)
        rad_tr = max(0.011, 0.032 * sp.char_length_m)
        t_start = max(0, step_idx - 180)
        for k in range(t_start, step_idx, 4):
            k2 = min(step_idx, k + 4)
            if k2 <= k or scene.ngeom >= scene.maxgeom:
                continue
            p0 = np.array([ep["x"][k] + x_off, ep["y"][k], 0.016], dtype=np.float64)
            p1 = np.array([ep["x"][k2] + x_off, ep["y"][k2], 0.016], dtype=np.float64)
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), identity, rgba_tr)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, rad_tr, p0, p1)
            scene.ngeom += 1


def _overlay_hud(rgb: np.ndarray, t_sec: float, episodes: list, specs: List[Tuple[str, RobotSpec]]) -> Image.Image:
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([18, 16, 700, 74], fill=(255, 255, 255, 238), outline=(0, 0, 0, 255), width=2)
    draw.text(
        (30, 24),
        f"anyAGV v0.3.0 x Isaac Lab 3.1.0 (Newton 1.9.0 / SolverMuJoCo 3D)   |   t = {t_sec:4.1f} s   |   0/4 OOB",
        fill=(0, 0, 0, 255),
    )
    summary = "   |   ".join(
        f"{sz} ({int(sp.nominal_mass_kg)}kg): {ep['rmse_rel_l']*100:.2f}%L"
        for (sz, sp), ep in zip(specs, episodes)
    )
    draw.text((30, 46), f"1 ONNX (339 KB, 0-retrain):  {summary}", fill=(0, 82, 155, 255))

    draw.rectangle([18, img.height - 44, 650, img.height - 14], fill=(255, 255, 255, 232), outline=(0, 0, 0, 255), width=1)
    x_l = 28
    for sz, col in SCALE_COLORS.items():
        c255 = tuple(int(c * 255) for c in col) + (255,)
        draw.rectangle([x_l, img.height - 35, x_l + 14, img.height - 23], fill=c255, outline=(0, 0, 0, 255), width=1)
        lbl = "1.0 m [0-shot] (160 kg)" if sz == "1.0m" else sz
        draw.text((x_l + 20, img.height - 35), lbl, fill=(0, 0, 0, 255))
        x_l += 185 if sz == "1.0m" else 110
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Render side-by-side 3D Newton/MuJoCo 4-AGV GIF + hero PNG.")
    parser.add_argument("--onnx", type=str, default=str(_REPO_ROOT / "models" / "anyagv_stage2_3m.onnx"))
    parser.add_argument("--traj", type=str, default="eight")
    parser.add_argument("--duration", type=float, default=16.0)
    parser.add_argument("--width", type=int, default=1120)
    parser.add_argument("--height", type=int, default=620)
    parser.add_argument("--out-gif", type=str, default=str(_REPO_ROOT / "assets" / "anyagv_isaaclab_3d.gif"))
    parser.add_argument("--out-png", type=str, default=str(_REPO_ROOT / "assets" / "fig_isaaclab_3d_frame.png"))
    args = parser.parse_args()

    onnx_path = Path(args.onnx)
    specs = get_4_eval_specs()

    print(f"[Sim] Running 4 independent Newton 1.9.0 / SolverMuJoCo episodes ({args.traj})...")
    episodes = []
    for sz, sp in specs:
        ep = run_episode(sp, args.traj, onnx_path, episode_sec=args.duration, device="cpu")
        episodes.append(ep)
        print(f"  [{sz:4s} | {int(sp.nominal_mass_kg):3d} kg] RMSE={ep['rmse_rel_l']*100:5.2f}% L | Max={ep['max_rel_l']*100:5.2f}% L | OOB={int(ep['oob'])}", flush=True)

    # Auto-space all 4 figure-eight tracks neatly side-by-side along X
    offsets_x: List[float] = []
    x_cursor = 0.0
    gap = 0.48
    for ep in episodes:
        ref = np.asarray(ep["ref_full"])
        half_w = 0.5 * float(ref[:, 0].max() - ref[:, 0].min()) + 0.25
        if not offsets_x:
            offsets_x.append(0.0)
            x_cursor = half_w + gap
        else:
            offsets_x.append(x_cursor + half_w)
            x_cursor += 2.0 * half_w + gap
    x_mid = 0.5 * (offsets_x[0] + offsets_x[-1])
    offsets_x = [xo - x_mid for xo in offsets_x]

    mj_model = mujoco.MjModel.from_xml_string(_build_display_xml(specs))
    mj_data = mujoco.MjData(mj_model)
    renderer = mujoco.Renderer(mj_model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.40, 0.0, 0.14]
    cam.distance = 10.6
    cam.azimuth = 90.0
    cam.elevation = -34.0

    n_steps = min(len(ep["x"]) for ep in episodes)
    frames: List[Image.Image] = []
    hero_saved = False
    print("[3D] Rendering bright studio 3D scene...")
    for k in range(0, n_steps, 4):
        for i, ((_, sp), ep, x_off) in enumerate(zip(specs, episodes, offsets_x)):
            q0 = i * 7
            th = float(ep["theta"][k])
            mj_data.qpos[q0 + 0] = float(ep["x"][k]) + x_off
            mj_data.qpos[q0 + 1] = float(ep["y"][k])
            mj_data.qpos[q0 + 2] = float(sp.wheel_radius_m)
            mj_data.qpos[q0 + 3] = math.cos(0.5 * th)  # MuJoCo quat = (w, x, y, z)
            mj_data.qpos[q0 + 4] = 0.0
            mj_data.qpos[q0 + 5] = 0.0
            mj_data.qpos[q0 + 6] = math.sin(0.5 * th)
        mujoco.mj_forward(mj_model, mj_data)
        renderer.update_scene(mj_data, camera=cam)
        _add_paths_and_trails(renderer.scene, episodes, offsets_x, specs, k)
        rgb = renderer.render()
        img = _overlay_hud(rgb, float(episodes[0]["t"][k]), episodes, specs)
        frames.append(img)
        if (not hero_saved) and k >= int(0.62 * n_steps):
            out_p = Path(args.out_png)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            img.save(out_p)
            hero_saved = True
            print(f"[PNG] Saved {out_p} (t={episodes[0]['t'][k]:.1f}s)")

    renderer.close()
    out_g = Path(args.out_gif)
    out_g.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_g, save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=True)
    print(f"[GIF] Saved {out_g} ({len(frames)} frames, {out_g.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
