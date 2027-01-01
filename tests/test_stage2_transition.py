"""Unit tests for Stage 1 -> Stage 2 cross-stage resume, Critic Warmup freezing, and Dual Regression Eval."""

import json
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from anyagv.envs import AnyAGVEnv, DomainRandConfig
from anyagv.training.rma_policy import RMAAsymmetricActorCriticPolicy
from anyagv.training.train_ppo import _freeze_actor_for_critic_warmup, run_chunk


def _make_tiny_stage1_ckpt(tmp_path: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    """Create a minimal Stage 1 checkpoint with high global_step, low best_rmse, and non-trivial obs_rms/ret_rms."""
    ckpt_dir = tmp_path / "stage1_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    dr = DomainRandConfig(cam_drop_prob=0.0, ang_spike_prob=0.0)
    vec = VecNormalize(
        DummyVecEnv([lambda: AnyAGVEnv(dr_config=dr, max_episode_steps=64, seed=7)]),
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
        seed=7,
    )
    model.learn(total_timesteps=64)

    # Simulate large Stage 1 statistics
    vec.obs_rms.mean[:] = 0.25
    vec.obs_rms.var[:] = 1.50
    vec.obs_rms.count = 1_000_000.0
    vec.ret_rms.count = 1_000_000.0

    obs_mean_orig = vec.obs_rms.mean.copy()
    obs_var_orig = vec.obs_rms.var.copy()

    model.save(str(ckpt_dir / "model.zip"))
    vec.save(str(ckpt_dir / "vecnorm.pkl"))
    state = {
        "global_step": 1_007_616,
        "total_target_steps": 1_000_000,
        "lr_initial": 3e-4,
        "stage_name": "stage1_nominal_multiscale",
        "best_rmse": 0.0192,
    }
    (ckpt_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    vec.close()
    return ckpt_dir, obs_mean_orig, obs_var_orig


def _write_tiny_config(tmp_path: Path) -> Path:
    cfg = yaml.safe_load(Path("configs/train_universal.yaml").read_text(encoding="utf-8"))
    cfg["ppo"]["n_envs"] = 1
    cfg["ppo"]["n_steps"] = 64
    cfg["ppo"]["batch_size"] = 32
    cfg["ppo"]["n_epochs"] = 2
    cfg["ppo"]["hidden_dim"] = 64
    cfg["stages"]["stage2_payload_slip_stress"]["critic_warmup_steps"] = 64
    cfg_path = tmp_path / "tiny_train.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_cross_stage_resume_resets_counters_preserves_obs_rms_and_runs_dual_eval(tmp_path: Path) -> None:
    ckpt_dir, obs_mean_orig, obs_var_orig = _make_tiny_stage1_ckpt(tmp_path)
    cfg_path = _write_tiny_config(tmp_path)
    run_dir = tmp_path / "stage2_run"

    summary = run_chunk(
        cfg_path=cfg_path,
        stage_name="stage2_payload_slip_stress",
        chunk_steps=128,
        run_dir=run_dir,
        resume_dir=ckpt_dir,
        total_target_steps=3_000_000,
        eval_freq=200,
        n_envs_override=1,
        device_override="cpu",
        w_act_l2=0.005,
        regression_stage="stage1_nominal_multiscale",
    )

    assert summary["status"] == "COMPLETED"
    assert summary["start_global_step"] == 0
    assert summary["end_global_step"] == 128

    # Verify saved state.json reset Stage 1 counters & adopted Stage 2 LR (1e-4)
    st = json.loads((Path(summary["milestone_dir"]) / "state.json").read_text(encoding="utf-8"))
    assert st["stage_name"] == "stage2_payload_slip_stress"
    assert st["parent_stage"] == "stage1_nominal_multiscale"
    assert st["stage_changed"] is True
    assert abs(st["lr_initial"] - 1e-4) < 1e-12
    assert st["reward_kwargs"]["w_act_l2"] == 0.005

    # Verify obs_rms was preserved (~1M count) while ret_rms was reset (<< 1M count)
    dummy = DummyVecEnv([lambda: AnyAGVEnv(max_episode_steps=32, seed=0)])
    vn = VecNormalize.load(str(Path(summary["milestone_dir"]) / "vecnorm.pkl"), dummy)
    assert vn.obs_rms.count >= 1_000_000.0
    assert np.allclose(vn.obs_rms.mean, obs_mean_orig, atol=5e-3)
    assert np.allclose(vn.obs_rms.var, obs_var_orig, atol=5e-2)
    assert vn.ret_rms.count < 10_000.0
    dummy.close()

    # Verify Dual Regression Eval populated cleanly
    reg = summary["regression_eval"]
    assert reg is not None
    assert reg["stage"] == "stage1_nominal_multiscale"
    assert "overall" in reg["report"]
    assert "cross_track_rmse_rel_l" in reg["report"]["overall"]


def test_critic_warmup_freezes_actor_and_updates_critic() -> None:
    dr = DomainRandConfig(cam_drop_prob=0.0, ang_spike_prob=0.0)
    vec = VecNormalize(
        DummyVecEnv([lambda: AnyAGVEnv(dr_config=dr, max_episode_steps=64, seed=11)]),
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
        learning_rate=1e-4,
        policy_kwargs={"net_arch": {"pi": [64], "vf": [64]}, "latent_dim": 16},
        device="cpu",
        seed=11,
    )

    ext = model.policy.mlp_extractor
    actor_before = [
        p.detach().clone()
        for mod in (ext.history_encoder, ext.policy_net, model.policy.action_net)
        for p in mod.parameters()
    ]
    log_std_before = model.policy.log_std.detach().clone()
    critic_before = [p.detach().clone() for p in ext.value_net.parameters()]

    _freeze_actor_for_critic_warmup(model, freeze=True)
    model.learn(total_timesteps=64, reset_num_timesteps=False)
    _freeze_actor_for_critic_warmup(model, freeze=False)

    actor_after = [
        p.detach().clone()
        for mod in (ext.history_encoder, ext.policy_net, model.policy.action_net)
        for p in mod.parameters()
    ]
    for b, a in zip(actor_before, actor_after):
        assert torch.equal(b, a), "Actor parameter mutated during critic warmup!"
    assert torch.equal(log_std_before, model.policy.log_std.detach())

    critic_after = [p.detach().clone() for p in ext.value_net.parameters()]
    critic_diff = max(float((a - b).abs().max().item()) for b, a in zip(critic_before, critic_after))
    assert critic_diff > 0.0, "Critic weights did not update during critic warmup!"
    vec.close()


def test_spatial_sync_prevents_tref_drift_under_heavy_slope_and_slip() -> None:
    """Verify spatial arc-length anchoring keeps t_ref synced to s* (< 0.25 L) even under 3.5 deg slope + 16% slip."""
    import math
    from anyagv.envs import DynamicsParams
    from anyagv.robot_spec import RobotSpec

    spec = RobotSpec.heavy_70cm()
    dyn = DynamicsParams(
        mass_scale=1.9,
        inertia_scale=2.0,
        lat_slip_coeff=0.16,
        slope_rad=math.radians(3.5),
        deadzone_rel_v=0.06,
        torque_accel_rel=0.75,
    )
    dr = DomainRandConfig(
        cam_drop_prob=0.0,
        burst_blackout_prob=0.0,
        ang_spike_prob=0.0,
        payload_jump_prob=0.0,
        floor_patch_prob=0.0,
    )
    env = AnyAGVEnv(
        fixed_robot=spec,
        fixed_traj_type="fourier_blob",
        fixed_dynamics=dyn,
        dr_config=dr,
        max_episode_steps=200,
        enable_cbf=True,
        seed=42,
    )
    env.reset(seed=42)
    max_desync_l = 0.0
    max_cte_l = 0.0
    for _ in range(200):
        s_star = float(env._cached_base[0])
        xr_t, yr_t, _, _, _ = env.traj.query(env.core.t_ref)
        xr_s, yr_s, _, _, _, _, _ = env.traj.query_at_s(s_star)
        max_desync_l = max(max_desync_l, math.hypot(xr_t - xr_s, yr_t - yr_s) / spec.axle_track_m)
        _, _, term, trunc, info = env.step(np.zeros(2, dtype=np.float32))
        max_cte_l = max(max_cte_l, float(info["cte_rel_l"]))
        assert not info["out_of_bounds"]
        if term or trunc:
            break
    env.close()

    assert max_desync_l < 0.25, f"t_ref drifted too far from s*: {max_desync_l:.3f} L"
    assert max_cte_l < 0.35, f"Base law CTE spiked too high under slope+slip: {max_cte_l:.3f} L"

