"""Audit Sim-to-Real Gate Tests: No-Leak History, Odom Slip, Burst Blackout, Heavy CoM/Slope/Jerk, Docking & Pivot."""

import math
from pathlib import Path

import numpy as np
import yaml

from anyagv.control import AegisSafetyShield, PhysicsBaseCore
from anyagv.envs import (
    ACTOR_CURRENT_DIM,
    ACTOR_DIM,
    CRITIC_DIM,
    HISTORY_FEAT_DIM,
    AnyAGVEnv,
    DomainRandConfig,
    DynamicsParams,
    MultiScaleDiffDrivePlant,
)
from anyagv.robot_spec import RobotSpec
from anyagv.training.train_ppo import _make_dr
from anyagv.trajectories import ReferenceTrajectory, TrajectorySpec, wrap_angle

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_gate_a1_no_gt_leak_in_actor_history_and_odom_slip() -> None:
    """Actor 116D history must NEVER leak ground-truth eth_true, and _obs_vw must exhibit realistic odom slip."""
    spec = RobotSpec.agv_40cm()
    dyn = DynamicsParams(mass_scale=1.5, lat_slip_coeff=0.18, deadzone_rel_v=0.04)
    dr = DomainRandConfig(
        cam_drop_prob=0.0,
        burst_blackout_prob=0.0,
        ang_spike_prob=0.0,
        cam_delay_steps_range=(0, 0),
        cmd_delay_steps_range=(0, 0),
        latency_jitter_prob=0.0,
        cam_noise_rel_l=0.0,
        ang_noise_rad=0.25,  # Deliberately large heading noise to distinguish e_th_obs from eth_true
        odom_slip_blend_range=(1.0, 1.0),
        odom_v_noise_rel=0.01,
        odom_w_noise_rel=0.01,
    )
    env = AnyAGVEnv(fixed_robot=spec, fixed_traj_type="circle", fixed_dynamics=dyn, dr_config=dr, max_episode_steps=40, seed=17)
    env.reset(seed=17)

    max_eth_mismatch = 0.0
    max_w_slip_gap = 0.0
    for _ in range(20):
        obs, _, term, _, _ = env.step(np.zeros(2, dtype=np.float32))
        assert obs.shape == (CRITIC_DIM,)
        # Latest history entry sits at the end of obs[ACTOR_CURRENT_DIM:ACTOR_DIM]
        last_hist = obs[ACTOR_DIM - HISTORY_FEAT_DIM : ACTOR_DIM]
        hist_eth_rad = float(last_hist[5]) * math.pi
        # True eth is encoded in privileged critic block obs[ACTOR_DIM + 2 : ACTOR_DIM + 4]
        eth_true = math.atan2(float(obs[ACTOR_DIM + 3]), float(obs[ACTOR_DIM + 2]))
        max_eth_mismatch = max(max_eth_mismatch, abs(wrap_angle(hist_eth_rad - eth_true)))
        max_w_slip_gap = max(max_w_slip_gap, abs(env._obs_vw[1] - env.plant.w_true))
        if term:
            break
    env.close()

    assert max_eth_mismatch > 0.05, "Actor history heading error matched ground-truth too closely (possible leak!)"
    assert max_w_slip_gap > 0.05, "Observed w_obs matched slipping ground-truth w_true too closely!"


def test_gate_a1_burst_blackout_and_command_latency_stability() -> None:
    """Contiguous 250-350ms burst blackouts + command downlink delay + jitter must run stably with OOB=0."""
    dr = DomainRandConfig(
        burst_blackout_prob=1.0,
        burst_blackout_steps_range=(5, 7),
        cam_drop_prob=0.0,
        cmd_delay_steps_range=(1, 1),
        cam_delay_steps_range=(1, 2),
        latency_jitter_prob=0.5,
        payload_jump_prob=0.0,
        floor_patch_prob=0.0,
    )
    env = AnyAGVEnv(
        fixed_robot=RobotSpec.agv_40cm(),
        fixed_traj_type="circle",
        dr_config=dr,
        max_episode_steps=120,
        enable_cbf=True,
        seed=23,
    )
    env.reset(seed=23)
    max_streak = 0
    cur_streak = 0
    for _ in range(120):
        obs, _, term, _, info = env.step(np.zeros(2, dtype=np.float32))
        assert np.all(np.isfinite(obs))
        assert not info["out_of_bounds"]
        if info["cam_stale"]:
            cur_streak += 1
            max_streak = max(max_streak, cur_streak)
        else:
            cur_streak = 0
        if term:
            break
    env.close()
    assert max_streak >= 5, f"Expected contiguous burst blackout >= 5 steps, observed max streak = {max_streak}"


def test_gate_a2_heavy_1m_agv_com_slope_torque_and_jerk_limit() -> None:
    """Verify shifted CoM, floor ramp slope, torque cap, 1.0m heavy AGV stability, and 2nd-order Jerk Limiter."""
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

    # 1. Verify uphill slope slows acceleration & lateral CoM creates yaw reaction torque
    p_flat = MultiScaleDiffDrivePlant(heavy_1m, DynamicsParams(mass_scale=2.0, inertia_scale=2.5, slope_rad=0.0))
    p_hill = MultiScaleDiffDrivePlant(
        heavy_1m,
        DynamicsParams(
            mass_scale=2.0,
            inertia_scale=2.5,
            com_y_rel_l=0.16,
            slope_rad=math.radians(5.5),
            slope_dir_rad=0.0,
            torque_accel_rel=0.65,
        ),
    )
    p_flat.reset()
    p_hill.reset()
    for _ in range(15):
        p_flat.step(1.2, 0.0, dt=0.05)
        p_hill.step(1.2, 0.0, dt=0.05)
    assert p_hill.v_long < p_flat.v_long, "Uphill slope + reduced torque should reduce forward acceleration"
    assert abs(p_hill.w_true) > 1e-3, "Lateral CoM offset should induce yaw coupling under linear acceleration"

    # 2. Verify AegisSafetyShield 2nd-order Jerk Limiter strictly bounds ddv & ddw in nominal interior
    shield = AegisSafetyShield(heavy_1m)
    shield.reset()
    prev_cmd = (0.0, 0.0)
    prev_dv = 0.0
    prev_dw = 0.0
    dt2 = heavy_1m.dt_outer_s ** 2
    for step_k in range(10):
        v_cand = heavy_1m.v_max_ms if step_k % 2 == 0 else -0.2
        w_cand = heavy_1m.char_omega_rads if step_k % 2 == 0 else -heavy_1m.char_omega_rads
        v_out, w_out = shield.filter(v_cand, w_cand, x_obs=0.0, y_obs=0.0, theta_obs=0.0, prev_cmd=prev_cmd)
        assert not shield.last_cbf_active
        dv = v_out - prev_cmd[0]
        dw = w_out - prev_cmd[1]
        assert abs(dv - prev_dv) <= heavy_1m.j_max_ms3 * dt2 + 1e-9
        assert abs(dw - prev_dw) <= heavy_1m.j_w_max_rads3 * dt2 + 1e-9
        prev_dv, prev_dw = dv, dw
        prev_cmd = (v_out, w_out)


def test_gate_a3_smooth_docking_no_limit_cycle_and_in_place_pivot() -> None:
    """Verify smooth residual fade-out + zero-speed docking latch and in-place pivot for >65 deg heading error."""
    spec = RobotSpec.agv_40cm()
    traj = ReferenceTrajectory(
        TrajectorySpec.from_robot(spec, traj_type="open_point_to_point", rel_scale=0.55, rel_speed=0.55, closed=False, traj_seed=9)
    )
    assert traj.closed is False
    assert traj.v[-1] == 0.0

    core = PhysicsBaseCore(spec)
    core.reset()

    # --- Part A: In-Place Pivot at 120 deg heading error ---
    x0, y0, th0, _, _ = traj.query(0.0)
    th_misaligned = wrap_angle(th0 - math.radians(120.0))
    vb, wb, km, ey = core.compute_base_command(x0, y0, th_misaligned, 0.0, 0.0, traj, 0.0)
    assert abs(vb) < 1e-6, f"Expected pure in-place pivot (v_base=0) at 120 deg error, got {vb}"
    assert abs(wb) > 0.3, "Expected strong pivot angular velocity toward target heading"
    assert core.last_pivot_fade == 0.0
    assert core.last_res_fade == 0.0
    vc, wc = core.fuse_residual(np.array([1.0, -1.0]), vb, wb, km, ey)
    assert abs(vc - vb) < 1e-9 and abs(wc - wb) < 1e-9, "RL residual must fade cleanly to 0 during pure pivot"

    # Smooth fade-in as heading aligns (55 deg is midway in [45, 65] deg)
    core.reset()
    vb_mid, wb_mid, _, _ = core.compute_base_command(x0, y0, wrap_angle(th0 - math.radians(55.0)), 0.0, 0.0, traj, 0.0)
    assert 0.2 < core.last_pivot_fade < 0.8

    # --- Part B: Terminal Docking Latch (no limit cycle under nonzero RL residual) ---
    core.reset()
    xg, yg, thg = traj.goal_pose()
    core.s_prev = traj.total_length - 0.02 * spec.axle_track_m
    vb_g, wb_g, km_g, ey_g = core.compute_base_command(
        xg - 0.01 * spec.axle_track_m, yg, thg, 0.0, 0.0, traj, traj.period, s_star=traj.total_length
    )
    assert core.dock_latched is True
    assert core.last_dock_fade == 0.0
    assert vb_g == 0.0 and wb_g == 0.0
    vc_g, wc_g = core.fuse_residual(np.array([1.0, 1.0]), vb_g, wb_g, km_g, ey_g)
    assert vc_g == 0.0 and wc_g == 0.0, "Station docking latch must zero residual completely to prevent limit cycle"


def test_curriculum_yaml_dr_progression() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "train_universal.yaml").read_text(encoding="utf-8"))
    dr1 = _make_dr(cfg["stages"]["stage1_nominal_multiscale"])
    dr2 = _make_dr(cfg["stages"]["stage2_payload_slip_stress"])
    dr3 = _make_dr(cfg["stages"]["stage3_mm2m_refinement"])

    assert dr1.axle_track_range_m[1] <= dr2.axle_track_range_m[1] <= dr3.axle_track_range_m[1] == 1.0
    assert dr1.slope_rad_range[1] < dr2.slope_rad_range[1] < dr3.slope_rad_range[1]
    assert dr1.com_x_range[1] < dr2.com_x_range[1] < dr3.com_x_range[1]
    assert dr1.burst_blackout_prob == 0.0 < dr2.burst_blackout_prob < dr3.burst_blackout_prob
