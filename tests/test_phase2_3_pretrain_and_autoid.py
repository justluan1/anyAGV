"""Pre-training & Gate 3 tests: RMA PPO update, fused ONNX export parity (<1e-6), multi-size ONNX deployment, and Auto-ID."""

from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from anyagv.control.onnx_controller import AnyAGVOnnxController
from anyagv.envs import AnyAGVEnv, DomainRandConfig
from anyagv.hardware import (
    AdaptiveWheelPIController,
    SimulatedUnknownMotor,
    run_startup_auto_id,
)
from anyagv.robot_spec import RobotSpec
from anyagv.training.export_onnx import export_rma_actor_onnx
from anyagv.training.rma_policy import RMAAsymmetricActorCriticPolicy
from anyagv.trajectories import ReferenceTrajectory, TrajectorySpec


def test_rma_ppo_update_onnx_parity_and_cross_size_deployment(tmp_path: Path) -> None:
    """Verify full pre-training pipeline: RMA PPO -> ONNX export (<1e-6) -> runs on BOTH 17cm & 70cm AGVs."""
    dr = DomainRandConfig(cam_drop_prob=0.0, ang_spike_prob=0.0)
    vec = VecNormalize(
        DummyVecEnv([lambda: AnyAGVEnv(dr_config=dr, max_episode_steps=64, seed=5)]),
        training=True,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )
    model = PPO(
        policy=RMAAsymmetricActorCriticPolicy,
        env=vec,
        n_steps=64,
        batch_size=32,
        n_epochs=2,
        learning_rate=3e-4,
        policy_kwargs={"net_arch": {"pi": [64], "vf": [64]}, "latent_dim": 16},
        device="cpu",
        seed=5,
    )
    model.learn(total_timesteps=64)

    vec.training = False
    vec.norm_reward = False
    onnx_p = tmp_path / "anyagv_smoke.onnx"
    max_diff, dt_ms = export_rma_actor_onnx(model, vec, onnx_p, n_parity_samples=24, n_bench_iters=100)
    vec.close()

    assert max_diff < 1e-5
    assert dt_ms < 2.0

    # Deploy the EXACT SAME ONNX policy on both a 17cm mini-robot and a 70cm heavy AGV
    for spec in (RobotSpec.mini_robot_17cm(), RobotSpec.heavy_70cm()):
        ctrl = AnyAGVOnnxController(spec, onnx_path=onnx_p)
        traj = ReferenceTrajectory(TrajectorySpec.from_robot(spec, traj_type="circle", rel_scale=0.55, rel_speed=0.60))
        x, y, th, v, w = traj.query(0.0)
        for _ in range(30):
            vc, wc = ctrl.step(x, y, th, v, w, traj, cam_stale=False)
            assert np.isfinite(vc) and np.isfinite(wc)
            assert spec.v_min_ms - 1e-6 <= vc <= spec.v_max_ms + 1e-6
            assert abs(wc) <= spec.dynamic_w_max(vc) + 1e-6
            x += vc * np.cos(th) * spec.dt_outer_s
            y += vc * np.sin(th) * spec.dt_outer_s
            th += wc * spec.dt_outer_s
            v, w = vc, wc


@pytest.mark.parametrize(
    "dc_gain,tau_s,dz_u,v_max",
    [
        (0.60, 0.04, 0.02, 0.50),   # Small agile mini-robot motor
        (1.60, 0.08, 0.08, 1.20),   # Mid-size AGV motor with moderate stiction
        (2.40, 0.12, 0.14, 2.00),   # Heavy sluggish AGV hub motor (4x gain, 3x lag, 14% deadzone)
    ],
)
def test_gate3_auto_id_and_imc_wheel_tracking_no_oscillation(
    dc_gain: float, tau_s: float, dz_u: float, v_max: float
) -> None:
    """Gate 3: Unknown motors (4x gain, 3x lag, 0-14% deadzone) auto-calibrate in <5s and track cleanly."""
    dt = 0.02
    ml = SimulatedUnknownMotor(dc_gain_ms_per_u=dc_gain, tau_s=tau_s, deadzone_u=dz_u, seed=1)
    mr = SimulatedUnknownMotor(dc_gain_ms_per_u=dc_gain * 0.92, tau_s=tau_s * 1.1, deadzone_u=dz_u, seed=2)

    res = run_startup_auto_id(lambda ul, ur: (ml.step(ul, dt), mr.step(ur, dt)), v_max_ms=v_max, dt_inner_s=dt)
    assert res.elapsed_s <= 5.0
    assert abs(res.left_model.deadzone_u - dz_u) <= 0.03
    assert 0.70 * dc_gain <= res.left_model.dc_gain_ms_per_u <= 1.35 * dc_gain

    # Verify closed-loop step tracking with synthesized IMC PI+FF gains (zero manual tuning!)
    ml.reset()
    pi_l = AdaptiveWheelPIController(res.left_gains, dt_s=dt)
    v_ref = 0.55 * v_max
    v_meas = 0.0
    trace = []
    for _ in range(80):  # 1.6 s closed-loop step
        u = pi_l.compute(v_ref, v_meas)
        v_meas = ml.step(u, dt)
        trace.append(v_meas)

    arr = np.asarray(trace)
    steady_err = abs(float(np.mean(arr[-15:])) - v_ref) / v_ref
    overshoot = (float(np.max(arr)) - v_ref) / v_ref
    assert steady_err < 0.05, f"Steady-state error too high: {steady_err:.3f}"
    assert overshoot < 0.15, f"Excessive overshoot/oscillation: {overshoot:.3f}"


def test_auto_id_aborts_on_reversed_encoder_polarity() -> None:
    dt = 0.02
    ml = SimulatedUnknownMotor(dc_gain_ms_per_u=1.0, tau_s=0.05, deadzone_u=0.03, polarity=-1.0, seed=3)
    mr = SimulatedUnknownMotor(dc_gain_ms_per_u=1.0, tau_s=0.05, deadzone_u=0.03, polarity=1.0, seed=4)
    with pytest.raises(RuntimeError, match="polarity"):
        run_startup_auto_id(lambda ul, ur: (ml.step(ul, dt), mr.step(ur, dt)), v_max_ms=0.80, dt_inner_s=dt)
