"""Gate 1 tests: Multi-size dynamics, universal env, payload/slip events, and 32-size CBF wall-rush OOB=0."""

import time

import numpy as np
import pytest

from anyagv.envs import ACTOR_DIM, CRITIC_DIM, AnyAGVEnv, DomainRandConfig, DynamicsParams
from anyagv.robot_spec import RobotSpec


def test_universal_env_reset_step_and_zero_ceiling_reward() -> None:
    env = AnyAGVEnv(max_episode_steps=80, seed=42)
    for ep in range(4):
        obs, info = env.reset(seed=42 + ep)
        assert obs.shape == (CRITIC_DIM,)
        assert np.all(np.isfinite(obs))
        assert 0.14 <= info["axle_track_m"] <= 1.00
        for _ in range(30):
            act = np.zeros(2, dtype=np.float32)
            obs, reward, term, trunc, sinfo = env.step(act)
            assert obs.shape == (CRITIC_DIM,)
            assert np.all(np.isfinite(obs))
            assert reward <= 0.0 + 1e-9  # Zero-ceiling bounded cost
            if term or trunc:
                break
    env.close()


def test_gate1_cbf_wall_rush_zero_oob_across_32_random_agv_sizes() -> None:
    """Gate 1: AegisSafetyShield must achieve 0/32 OOB under full-throttle wall-rush across L in [0.14, 0.85] m."""
    dr = DomainRandConfig(
        cam_drop_prob=0.0,
        ang_spike_prob=0.0,
        cam_delay_steps_range=(0, 1),
        lat_slip_range=(0.0, 0.08),
        deadzone_rel_v_range=(0.0, 0.05),
        payload_jump_prob=0.0,
        floor_patch_prob=0.0,
    )
    oob_count = 0
    for seed in range(32):
        env = AnyAGVEnv(dr_config=dr, max_episode_steps=100, enable_cbf=True, seed=1000 + seed)
        env.reset(seed=1000 + seed)
        for _ in range(100):
            _, _, term, trunc, info = env.step(np.array([1.0, 0.0], dtype=np.float32))
            if info["out_of_bounds"]:
                oob_count += 1
                break
            if term or trunc:
                break
        env.close()
    assert oob_count == 0, f"Expected 0/32 OOB across random AGV sizes, got {oob_count}/32"


@pytest.mark.parametrize("preset", [RobotSpec.mini_robot_17cm(), RobotSpec.agv_40cm(), RobotSpec.heavy_70cm()])
def test_base_law_tracks_circle_across_all_three_presets(preset: RobotSpec) -> None:
    dr = DomainRandConfig(cam_drop_prob=0.0, ang_spike_prob=0.0, cam_noise_rel_l=0.005, ang_noise_rad=0.005)
    dyn = DynamicsParams(mass_scale=1.0, motor_lag_s=preset.nominal_motor_lag_s, deadzone_rel_v=0.02, lat_slip_coeff=0.02)
    env = AnyAGVEnv(
        fixed_robot=preset,
        fixed_traj_type="circle",
        fixed_dynamics=dyn,
        dr_config=dr,
        max_episode_steps=150,
        enable_cbf=True,
        seed=7,
    )
    env.reset(seed=7)
    ctes_rel = []
    for _ in range(150):
        _, _, term, _, info = env.step(np.zeros(2, dtype=np.float32))
        assert not term
        ctes_rel.append(info["cte_rel_l"])
    assert float(np.mean(ctes_rel)) < 0.25
    env.close()


def test_mid_episode_payload_jump_and_floor_slip_events() -> None:
    dr = DomainRandConfig(payload_jump_prob=1.0, floor_patch_prob=1.0, cam_drop_prob=0.0, ang_spike_prob=0.0)
    env = AnyAGVEnv(fixed_robot=RobotSpec.agv_40cm(), fixed_traj_type="circle", dr_config=dr, max_episode_steps=120, seed=99)
    env.reset(seed=99)
    saw_payload_jump = False
    saw_slip_patch = False
    for _ in range(120):
        obs, _, term, trunc, _ = env.step(np.zeros(2, dtype=np.float32))
        if obs[ACTOR_DIM + 19] > 0.5:
            saw_payload_jump = True
        if obs[ACTOR_DIM + 20] > 0.5:
            saw_slip_patch = True
        if term or trunc:
            break
    env.close()
    assert saw_payload_jump is True
    assert saw_slip_patch is True


def test_env_step_throughput() -> None:
    env = AnyAGVEnv(fixed_robot=RobotSpec.agv_40cm(), fixed_traj_type="eight", max_episode_steps=300, seed=11)
    env.reset(seed=11)
    t0 = time.perf_counter()
    for _ in range(200):
        _, _, term, trunc, _ = env.step(np.zeros(2, dtype=np.float32))
        if term or trunc:
            env.reset()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
    env.close()
    assert dt_ms < 5.0
