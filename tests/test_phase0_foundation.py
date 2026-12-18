"""Gate 0 tests: RobotSpec YAML presets, exact Buckingham-Pi Scale-Invariance, CBF, and Enhancer."""

import math
from pathlib import Path
import time

import numpy as np
import pytest

from anyagv.control import (
    AegisSafetyShield,
    ParallelControlEnhancer,
    ParallelEnhancerConfig,
    PhysicsBaseCore,
    integrate_arc_state,
)
from anyagv.robot_spec import RobotSpec
from anyagv.trajectories import ReferenceTrajectory, TrajectorySpec


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_robot_presets_load_cleanly() -> None:
    for fname in ("mini_robot_17cm.yaml", "agv_40cm.yaml", "heavy_70cm.yaml"):
        spec = RobotSpec.from_yaml(REPO_ROOT / "configs" / "robots" / fname)
        assert spec.axle_track_m > 0.0
        assert spec.char_time_s > 0.0
        assert spec.dynamic_w_max(0.0) >= spec.dynamic_w_max(spec.v_max_ms)


@pytest.mark.parametrize("traj_type", ["circle", "eight", "butterfly", "rounded_rect"])
@pytest.mark.parametrize("scale_factor", [2.5, 4.0])
def test_gate0_exact_buckingham_pi_scale_invariance(traj_type: str, scale_factor: float) -> None:
    """Scaling (L, V, a, arena, trajectory) by k must yield IDENTICAL dimensionless commands."""
    spec1 = RobotSpec.mini_robot_17cm()
    spec2 = spec1.scaled(scale_factor)

    traj1 = ReferenceTrajectory(TrajectorySpec.from_robot(spec1, traj_type=traj_type, rel_scale=0.55, rel_speed=0.64))
    traj2 = ReferenceTrajectory(TrajectorySpec.from_robot(spec2, traj_type=traj_type, rel_scale=0.55, rel_speed=0.64))

    core1 = PhysicsBaseCore(spec1)
    core2 = PhysicsBaseCore(spec2)
    enh1 = ParallelControlEnhancer(spec1, ParallelEnhancerConfig())
    enh2 = ParallelControlEnhancer(spec2, ParallelEnhancerConfig())
    core1.reset()
    core2.reset()
    enh1.reset()
    enh2.reset()

    x1, y1, th1, v1, w1 = traj1.query(0.0)
    x1 += 0.05 * spec1.axle_track_m
    y1 -= 0.04 * spec1.axle_track_m
    th1 += 0.08

    x2, y2, th2, v2, w2 = traj2.query(0.0)
    x2 += 0.05 * spec2.axle_track_m
    y2 -= 0.04 * spec2.axle_track_m
    th2 += 0.08

    rng = np.random.default_rng(123)
    dt = spec1.dt_outer_s

    for _ in range(50):
        act = rng.uniform(-0.8, 0.8, size=2)

        s1, t1, *_ = core1.project_spatial_tracked(traj1, x1, y1, core1.t_ref, v_est=v1)
        s2, t2, *_ = core2.project_spatial_tracked(traj2, x2, y2, core2.t_ref, v_est=v2)
        assert abs(s1 / spec1.axle_track_m - s2 / spec2.axle_track_m) < 1e-4

        int1, k1, d1 = core1.update_telemetry_state(x1, y1, th1, w1, traj1, core1.t_ref, s_star=s1)
        int2, k2, d2 = core2.update_telemetry_state(x2, y2, th2, w2, traj2, core2.t_ref, s_star=s2)
        assert abs(k1 * spec1.axle_track_m - k2 * spec2.axle_track_m) < 1e-4
        assert abs(d1 / spec1.char_omega_rads - d2 / spec2.char_omega_rads) < 1e-5
        assert abs(
            int1 / (spec1.axle_track_m * spec1.char_time_s)
            - int2 / (spec2.axle_track_m * spec2.char_time_s)
        ) < 1e-5

        vb1, wb1, km1, ey1 = core1.compute_base_command(x1, y1, th1, v1, w1, traj1, core1.t_ref, s_star=s1)
        vb2, wb2, km2, ey2 = core2.compute_base_command(x2, y2, th2, v2, w2, traj2, core2.t_ref, s_star=s2)
        assert abs(vb1 / spec1.v_max_ms - vb2 / spec2.v_max_ms) < 1e-4
        assert abs(wb1 / spec1.char_omega_rads - wb2 / spec2.char_omega_rads) < 1e-4

        vc1, wc1 = core1.fuse_residual(act, vb1, wb1, km1, ey1)
        vc2, wc2 = core2.fuse_residual(act, vb2, wb2, km2, ey2)

        vc1, wc1 = enh1.process(
            vc1, wc1, traj=traj1, s_star=s1, t_star=t1, x_obs=x1, y_obs=y1, theta_obs=th1, w_obs=w1, kappa_max=km1, dt=dt
        )
        vc2, wc2 = enh2.process(
            vc2, wc2, traj=traj2, s_star=s2, t_star=t2, x_obs=x2, y_obs=y2, theta_obs=th2, w_obs=w2, kappa_max=km2, dt=dt
        )

        vo1, wo1 = core1.apply_cbf_safety_shield(vc1, wc1, x1, y1, th1, slip_brake_derate=enh1.slip_brake_derate)
        vo2, wo2 = core2.apply_cbf_safety_shield(vc2, wc2, x2, y2, th2, slip_brake_derate=enh2.slip_brake_derate)

        assert abs(vo1 / spec1.v_max_ms - vo2 / spec2.v_max_ms) < 1e-4
        assert abs(wo1 / spec1.char_omega_rads - wo2 / spec2.char_omega_rads) < 1e-4

        enh1.record_executed_command(vo1, wo1)
        enh2.record_executed_command(vo2, wo2)
        core1.record_command(vo1, wo1)
        core2.record_command(vo2, wo2)
        core1.advance_time_ref(traj1, s1)
        core2.advance_time_ref(traj2, s2)

        # Ideal scaled kinematics advance
        x1, y1, th1 = integrate_arc_state(x1, y1, th1, vo1, wo1, dt)
        x2, y2, th2 = integrate_arc_state(x2, y2, th2, vo2, wo2, dt)
        v1, w1 = vo1, wo1
        v2, w2 = vo2, wo2


def test_authority_scheduling_and_aegis_cbf_speed() -> None:
    for spec in (RobotSpec.mini_robot_17cm(), RobotSpec.agv_40cm(), RobotSpec.heavy_70cm()):
        core = PhysicsBaseCore(spec)
        dv_s, dw_s = core.residual_authority_bounds(kappa_max=0.0, ey_m=0.0)
        dv_c, dw_c = core.residual_authority_bounds(kappa_max=1.0 / spec.axle_track_m, ey_m=0.25 * spec.axle_track_m)
        assert abs(dv_s / spec.v_max_ms - 0.20) < 1e-6
        assert abs(dw_s / spec.char_omega_rads - 0.20) < 1e-6
        assert abs(dv_c / spec.v_max_ms - 0.35) < 1e-6
        assert abs(dw_c / spec.char_omega_rads - 0.40) < 1e-6

        shield = AegisSafetyShield(spec)
        near_wall = spec.workspace_half_m - 0.9 * shield.margin_m
        v_safe, w_safe = shield.filter(
            v_cand=spec.v_max_ms,
            w_cand=0.0,
            x_obs=near_wall,
            y_obs=0.0,
            theta_obs=0.0,
            prev_cmd=(0.9 * spec.v_max_ms, 0.0),
        )
        assert shield.last_cbf_active is True
        assert v_safe < 0.9 * spec.v_max_ms
        assert abs(w_safe) <= spec.dynamic_w_max(v_safe) + 1e-6

    shield = AegisSafetyShield(RobotSpec.agv_40cm())
    t0 = time.perf_counter()
    for _ in range(2000):
        shield.filter(0.9, 0.5, 1.1, 0.2, 0.3, (0.85, 0.4))
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 2000.0
    assert dt_ms < 0.05


def test_open_path_disables_ilc_automatically() -> None:
    spec = RobotSpec.agv_40cm()
    traj = ReferenceTrajectory(TrajectorySpec.from_robot(spec, traj_type="open_point_to_point", closed=False, traj_seed=7))
    assert traj.closed is False
    enh = ParallelControlEnhancer(spec, ParallelEnhancerConfig())
    v_out, w_out = enh.process(
        0.5, 0.3, traj=traj, s_star=0.1, t_star=0.1, x_obs=0.0, y_obs=0.0, theta_obs=0.0, w_obs=0.2, kappa_max=0.2, dt=0.05
    )
    assert math.isfinite(v_out) and math.isfinite(w_out)
    assert enh._ilc_v is None
