"""Checkpoint-Gated Curriculum PPO Trainer for anyAGV (Chunked Resume + 4-Size Eval + Auto-Abort)."""

import argparse
from dataclasses import asdict
import functools
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from anyagv.envs import AnyAGVEnv, DomainRandConfig
from anyagv.training.eval_stage1 import build_stage_dr, evaluate_policy_4sizes
from anyagv.training.export_onnx import export_rma_actor_onnx
from anyagv.training.rma_policy import RMAAsymmetricActorCriticPolicy


def _make_dr(stage_cfg: Dict[str, Any]) -> DomainRandConfig:
    return build_stage_dr(stage_cfg)


def _create_env(seed: int, dr_dict: Dict[str, Any], reward_kwargs: Dict[str, float]) -> AnyAGVEnv:
    """Top-level picklable env factory for Windows SubprocVecEnv."""
    dr = DomainRandConfig(
        **{k: (tuple(v) if isinstance(v, list) else v) for k, v in dr_dict.items()}
    )
    return AnyAGVEnv(dr_config=dr, seed=seed, **reward_kwargs)


def _freeze_actor_for_critic_warmup(model: PPO, freeze: bool) -> None:
    ext = model.policy.mlp_extractor
    for mod in (ext.history_encoder, ext.policy_net, model.policy.action_net):
        for p in mod.parameters():
            p.requires_grad = not freeze
    if hasattr(model.policy, "log_std"):
        model.policy.log_std.requires_grad = not freeze


def _has_nonfinite_params(model: PPO) -> bool:
    for p in model.policy.parameters():
        if not torch.isfinite(p).all():
            return True
    return False


def _save_checkpoint_dir(
    ckpt_dir: Path,
    model: PPO,
    vec_env: VecNormalize,
    state: Dict[str, Any],
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(ckpt_dir / "model.zip"))
    vec_env.save(str(ckpt_dir / "vecnorm.pkl"))
    (ckpt_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


class CheckpointEvalAutoAbortCallback(BaseCallback):
    """Runs 4-size Eval every eval_freq steps, saves best/last checkpoints, and triggers Auto-Abort."""

    def __init__(
        self,
        *,
        vec_env: VecNormalize,
        dr_config: DomainRandConfig,
        run_dir: Path,
        eval_freq: int,
        global_step_offset: int,
        total_target_steps: int,
        lr_initial: float,
        stage_name: str,
        baseline_speed_ratio: float,
        reward_kwargs: Dict[str, float],
        best_rmse_init: float = 1e9,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.vec_env = vec_env
        self.dr_config = dr_config
        self.run_dir = run_dir
        self.eval_freq = int(eval_freq)
        self.global_step_offset = int(global_step_offset)
        self.total_target_steps = int(total_target_steps)
        self.lr_initial = float(lr_initial)
        self.stage_name = stage_name
        self.baseline_speed_ratio = float(baseline_speed_ratio)
        self.reward_kwargs = dict(reward_kwargs)

        self.best_rmse = float(best_rmse_init)
        self.next_eval_global = ((self.global_step_offset // self.eval_freq) + 1) * self.eval_freq
        self.eval_records: List[Dict[str, Any]] = []
        self.ppo_logs: List[Dict[str, float]] = []
        self.bad_eval_streak = 0
        self.aborted = False
        self.abort_reason = ""

    @property
    def global_step(self) -> int:
        return int(self.model.num_timesteps)

    def _collect_ppo_log(self) -> None:
        kv = getattr(self.model.logger, "name_to_value", {}) or {}
        if not kv:
            return
        rec: Dict[str, float] = {"step": float(self.global_step)}
        for src, dst in (
            ("train/explained_variance", "explained_variance"),
            ("train/approx_kl", "approx_kl"),
            ("train/clip_fraction", "clip_fraction"),
            ("train/entropy_loss", "entropy_loss"),
            ("train/value_loss", "value_loss"),
            ("train/learning_rate", "learning_rate"),
        ):
            if src in kv and math.isfinite(float(kv[src])):
                rec[dst] = float(kv[src])
        if len(rec) > 1:
            self.ppo_logs.append(rec)

    def run_eval_now(self, tag: str) -> Dict[str, Any]:
        # Snapshot VecNormalize stats without mutating training mode
        prev_train = self.vec_env.training
        prev_norm_r = self.vec_env.norm_reward
        self.vec_env.training = False
        self.vec_env.norm_reward = False
        try:
            report = evaluate_policy_4sizes(
                model=self.model,
                vec_norm=self.vec_env,
                dr_config=self.dr_config,
                reward_kwargs=self.reward_kwargs,
            )
        finally:
            self.vec_env.training = prev_train
            self.vec_env.norm_reward = prev_norm_r

        ov = report["overall"]
        gstep = self.global_step
        record = {"global_step": gstep, "tag": tag, "report": report}
        self.eval_records.append(record)

        state_meta = {
            "global_step": gstep,
            "total_target_steps": self.total_target_steps,
            "lr_initial": self.lr_initial,
            "stage_name": self.stage_name,
            "best_rmse": self.best_rmse,
            "tag": tag,
        }
        _save_checkpoint_dir(self.run_dir / "last_model", self.model, self.vec_env, state_meta)

        is_best = (
            ov["oob_rate"] <= 1e-9
            and ov["mean_speed_ratio"] >= 0.85 * self.baseline_speed_ratio
            and ov["cross_track_rmse_rel_l"] < self.best_rmse
        )
        if is_best:
            self.best_rmse = float(ov["cross_track_rmse_rel_l"])
            state_meta["best_rmse"] = self.best_rmse
            _save_checkpoint_dir(self.run_dir / "best_model", self.model, self.vec_env, state_meta)

        print(
            f"[Eval @{gstep:,} ({tag})] rew={ov['mean_reward']:.2f} | cte/L={ov['cross_track_rmse_rel_l']:.4f} | "
            f"head={ov['heading_rmse_rad']:.4f} | spd={ov['mean_speed_ratio']:.3f} | "
            f"jerk={ov['mean_jerk']:.4f} | oob={ov['oob_rate']*100:.1f}% | dock={ov['docking_success_rate']*100:.0f}% | "
            f"sat={ov['action_sat_rate']*100:.1f}% {'*BEST*' if is_best else ''}",
            flush=True,
        )

        # Auto-Abort condition: 2 consecutive evals with OOB > 5% or speed below stage-relative floor
        speed_abort_floor = min(0.60, 0.78 * self.baseline_speed_ratio)
        if ov["oob_rate"] > 0.05 or ov["mean_speed_ratio"] < speed_abort_floor:
            self.bad_eval_streak += 1
        else:
            self.bad_eval_streak = 0

        if self.bad_eval_streak >= 2:
            self.aborted = True
            self.abort_reason = (
                f"2 consecutive bad evals (oob_rate={ov['oob_rate']:.3f}, "
                f"mean_speed_ratio={ov['mean_speed_ratio']:.3f} < {speed_abort_floor:.3f})"
            )
        return record

    def _on_rollout_end(self) -> None:
        self._collect_ppo_log()
        if _has_nonfinite_params(self.model):
            self.aborted = True
            self.abort_reason = "NaN/Inf detected in policy parameters"

    def _on_step(self) -> bool:
        if self.aborted:
            return False
        if self.global_step >= self.next_eval_global:
            self.run_eval_now(tag=f"eval_{self.global_step // 1000}k")
            self.next_eval_global += self.eval_freq
            if self.aborted:
                return False
        return True


def _make_continuous_lr_schedule(lr_initial: float, total_target_steps: int, lr_min_frac: float = 0.25):
    """Smooth linear decay schedule anchored to global progress (0 -> total_target_steps)."""
    def _schedule(progress_remaining: float) -> float:
        # Note: SB3 passes progress_remaining in [1 -> 0] for current learn() call.
        # We compute exact global schedule via closure updated per chunk below.
        return float(lr_initial)
    return _schedule


def _make_chunk_lr_schedule(lr_start: float, lr_end: float):
    def _schedule(progress_remaining: float) -> float:
        p = max(0.0, min(1.0, float(progress_remaining)))
        return float(lr_end + p * (lr_start - lr_end))
    return _schedule


def run_chunk(
    *,
    cfg_path: str | Path,
    stage_name: str,
    chunk_steps: int,
    run_dir: str | Path,
    resume_dir: Optional[str | Path] = None,
    total_target_steps: int = 1_000_000,
    eval_freq: int = 100_000,
    baseline_json: Optional[str | Path] = None,
    n_envs_override: Optional[int] = None,
    device_override: Optional[str] = None,
    lr_override: Optional[float] = None,
    clip_range_override: Optional[float] = None,
    ent_coef_override: Optional[float] = None,
    vf_coef_override: Optional[float] = None,
    critic_warmup_override: Optional[int] = None,
    w_smooth: float = 0.08,
    w_jerk: float = 0.06,
    w_progress: float = 0.0,
    w_act_l2: float = 0.0,
    export_onnx_path: Optional[str | Path] = None,
    reset_stage_counters: bool = False,
    regression_stage: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    ppo_cfg = cfg["ppo"]
    stage_cfg = cfg["stages"][stage_name]
    dr = build_stage_dr(stage_cfg)
    dr_dict = asdict(dr)
    reward_kwargs = {
        "w_smooth": float(w_smooth),
        "w_jerk": float(w_jerk),
        "w_progress": float(w_progress),
        "w_act_l2": float(w_act_l2),
    }

    run_p = Path(run_dir)
    run_p.mkdir(parents=True, exist_ok=True)

    baseline_speed_ratio = 1.0
    if baseline_json is not None and Path(baseline_json).exists():
        bdata = json.loads(Path(baseline_json).read_text(encoding="utf-8"))
        baseline_speed_ratio = float(bdata["overall"]["mean_speed_ratio"])

    n_envs = int(n_envs_override if n_envs_override is not None else min(16, int(ppo_cfg["n_envs"])))
    device = str(device_override if device_override is not None else ppo_cfg["device"])
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    env_fns = [functools.partial(_create_env, 100 + i, dr_dict, reward_kwargs) for i in range(n_envs)]
    base_vec = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)

    lr_base = float(lr_override if lr_override is not None else stage_cfg["learning_rate"])
    clip_val = float(clip_range_override if clip_range_override is not None else ppo_cfg["clip_range"])
    ent_val = float(ent_coef_override if ent_coef_override is not None else ppo_cfg["ent_coef"])
    vf_val = float(vf_coef_override if vf_coef_override is not None else 0.5)

    start_global_step = 0
    best_rmse_init = 1e9
    parent_stage: Optional[str] = None
    stage_changed = False

    if resume_dir is not None:
        rdir = Path(resume_dir)
        state_p = rdir / "state.json"
        prev_state: Dict[str, Any] = {}
        if state_p.exists():
            prev_state = json.loads(state_p.read_text(encoding="utf-8"))
            parent_stage = prev_state.get("stage_name")

        stage_changed = bool(reset_stage_counters or (parent_stage is not None and parent_stage != stage_name))

        vec_env = VecNormalize.load(str(rdir / "vecnorm.pkl"), base_vec)
        vec_env.training = True
        vec_env.norm_reward = True

        if stage_changed:
            # Cross-stage transition: preserve obs_rms for Actor stability, reset counters/best_rmse/ret_rms
            start_global_step = 0
            best_rmse_init = 1e9
            vec_env.ret_rms = RunningMeanStd(shape=())
            vec_env.returns = np.zeros(n_envs, dtype=np.float32)
            warmup_steps = int(
                critic_warmup_override
                if critic_warmup_override is not None
                else stage_cfg.get("critic_warmup_steps", 0)
            )
            print(
                f"[Stage Transition] {parent_stage} -> {stage_name} | reset global_step=0, best_rmse=inf, "
                f"ret_rms=reset (obs_rms preserved) | lr_base={lr_base:.2e} | critic_warmup={warmup_steps:,}",
                flush=True,
            )
        else:
            start_global_step = int(prev_state.get("global_step", 0))
            best_rmse_init = float(prev_state.get("best_rmse", 1e9))
            if lr_override is None and "lr_initial" in prev_state:
                lr_base = float(prev_state["lr_initial"])
            warmup_steps = int(critic_warmup_override if critic_warmup_override is not None else 0)

        # Continuous linear LR schedule across global_step -> total_target_steps
        end_global_step = start_global_step + int(chunk_steps)
        lr_min = 0.25 * lr_base
        frac_start = min(1.0, start_global_step / max(1, total_target_steps))
        frac_end = min(1.0, end_global_step / max(1, total_target_steps))
        lr_chunk_start = lr_base - (lr_base - lr_min) * frac_start
        lr_chunk_end = lr_base - (lr_base - lr_min) * frac_end

        model = PPO.load(
            str(rdir / "model.zip"),
            env=vec_env,
            device=device,
            custom_objects={
                "learning_rate": _make_chunk_lr_schedule(lr_chunk_start, lr_chunk_end),
                "clip_range": lambda _: clip_val,
            },
        )
        model.num_timesteps = start_global_step
        model.ent_coef = ent_val
        model.vf_coef = vf_val
    else:
        vec_env = VecNormalize(base_vec, training=True, norm_obs=True, norm_reward=True, clip_obs=10.0)
        end_global_step = int(chunk_steps)
        lr_min = 0.25 * lr_base
        frac_end = min(1.0, end_global_step / max(1, total_target_steps))
        lr_chunk_start = lr_base
        lr_chunk_end = lr_base - (lr_base - lr_min) * frac_end

        n_steps_env = int(ppo_cfg["n_steps"])
        model = PPO(
            policy=RMAAsymmetricActorCriticPolicy,
            env=vec_env,
            learning_rate=_make_chunk_lr_schedule(lr_chunk_start, lr_chunk_end),
            n_steps=n_steps_env,
            batch_size=min(int(ppo_cfg["batch_size"]), n_steps_env * n_envs),
            n_epochs=int(ppo_cfg["n_epochs"]),
            gamma=float(ppo_cfg["gamma"]),
            gae_lambda=float(ppo_cfg["gae_lambda"]),
            clip_range=clip_val,
            ent_coef=ent_val,
            vf_coef=vf_val,
            max_grad_norm=float(ppo_cfg["max_grad_norm"]),
            policy_kwargs={
                "net_arch": {"pi": [int(ppo_cfg["hidden_dim"])], "vf": [int(ppo_cfg["hidden_dim"])]},
                "latent_dim": int(ppo_cfg["latent_dim"]),
            },
            device=device,
            verbose=0,
        )
        warmup_steps = int(
            critic_warmup_override if critic_warmup_override is not None else stage_cfg.get("critic_warmup_steps", 40000)
        )

    t0 = time.perf_counter()
    cb = CheckpointEvalAutoAbortCallback(
        vec_env=vec_env,
        dr_config=dr,
        run_dir=run_p,
        eval_freq=eval_freq,
        global_step_offset=start_global_step,
        total_target_steps=total_target_steps,
        lr_initial=lr_base,
        stage_name=stage_name,
        baseline_speed_ratio=baseline_speed_ratio,
        reward_kwargs=reward_kwargs,
        best_rmse_init=best_rmse_init,
    )

    actual_warmup = min(max(0, warmup_steps), int(chunk_steps))
    rem_steps = max(0, int(chunk_steps) - actual_warmup)

    if actual_warmup > 0:
        print(
            f"[Chunk] Critic Warmup: {actual_warmup:,} steps (global {model.num_timesteps:,} -> {model.num_timesteps + actual_warmup:,}, "
            f"LR={lr_chunk_start:.2e} const)",
            flush=True,
        )
        warmup_lr_fn = _make_chunk_lr_schedule(lr_chunk_start, lr_chunk_start)
        model.learning_rate = warmup_lr_fn
        model.lr_schedule = warmup_lr_fn
        _freeze_actor_for_critic_warmup(model, freeze=True)
        model.learn(total_timesteps=actual_warmup, reset_num_timesteps=False, callback=cb)
        _freeze_actor_for_critic_warmup(model, freeze=False)

    if rem_steps > 0 and not cb.aborted:
        joint_lr_fn = _make_chunk_lr_schedule(lr_chunk_start, lr_chunk_end)
        model.learning_rate = joint_lr_fn
        model.lr_schedule = joint_lr_fn
        print(
            f"[Chunk] Joint Actor-Critic: {rem_steps:,} steps (global {model.num_timesteps:,} -> {model.num_timesteps + rem_steps:,}, "
            f"LR={lr_chunk_start:.2e}->{lr_chunk_end:.2e}, clip={clip_val}, ent={ent_val}, vf={vf_val})",
            flush=True,
        )
        model.learn(total_timesteps=rem_steps, reset_num_timesteps=False, callback=cb)

    # Final chunk evaluation & checkpoint save
    final_eval = cb.run_eval_now(tag=f"chunk_end_{model.num_timesteps // 1000}k")

    # Optional Dual Regression Eval (e.g., Stage 1 nominal check during Stage 2 stress training)
    regression_eval: Optional[Dict[str, Any]] = None
    if regression_stage is not None and regression_stage in cfg["stages"]:
        reg_dr = build_stage_dr(cfg["stages"][regression_stage])
        prev_train = vec_env.training
        prev_norm_r = vec_env.norm_reward
        vec_env.training = False
        vec_env.norm_reward = False
        try:
            reg_report = evaluate_policy_4sizes(
                model=model,
                vec_norm=vec_env,
                dr_config=reg_dr,
                reward_kwargs=reward_kwargs,
            )
        finally:
            vec_env.training = prev_train
            vec_env.norm_reward = prev_norm_r
        rov = reg_report["overall"]
        regression_eval = {
            "stage": regression_stage,
            "global_step": int(model.num_timesteps),
            "report": reg_report,
        }
        print(
            f"[Regression Eval @{model.num_timesteps:,} ({regression_stage})] rew={rov['mean_reward']:.2f} | "
            f"cte/L={rov['cross_track_rmse_rel_l']:.4f} | head={rov['heading_rmse_rad']:.4f} | "
            f"spd={rov['mean_speed_ratio']:.3f} | jerk={rov['mean_jerk']:.4f} | "
            f"oob={rov['oob_rate']*100:.1f}% | dock={rov['docking_success_rate']*100:.0f}% | "
            f"sat={rov['action_sat_rate']*100:.1f}%",
            flush=True,
        )

    # Save an immutable milestone copy for this chunk
    milestone_dir = run_p / f"ckpt_{model.num_timesteps // 1000}k"
    state_final = {
        "global_step": int(model.num_timesteps),
        "total_target_steps": int(total_target_steps),
        "lr_initial": float(lr_base),
        "stage_name": stage_name,
        "parent_stage": parent_stage,
        "parent_checkpoint": str(resume_dir) if resume_dir is not None else None,
        "stage_changed": stage_changed,
        "best_rmse": float(cb.best_rmse),
        "reward_kwargs": reward_kwargs,
        "hyperparams": {"lr_start": lr_chunk_start, "lr_end": lr_chunk_end, "clip": clip_val, "ent": ent_val, "vf": vf_val},
    }
    _save_checkpoint_dir(milestone_dir, model, vec_env, state_final)

    onnx_info: Dict[str, Any] = {}
    if export_onnx_path is not None and not cb.aborted:
        vec_env.training = False
        vec_env.norm_reward = False
        max_diff, dt_ms = export_rma_actor_onnx(model, vec_env, export_onnx_path)
        onnx_info = {"onnx_path": str(export_onnx_path), "parity_max_diff": max_diff, "latency_ms": dt_ms}
        print(f"[ONNX Export] {export_onnx_path} | parity={max_diff:.2e} | latency={dt_ms:.4f} ms/step", flush=True)

    # Summarize PPO diagnostics across the chunk (post-warmup if available)
    post_logs = [x for x in cb.ppo_logs if x["step"] > start_global_step + actual_warmup] or cb.ppo_logs
    def _tail_mean(key: str, n: int = 5) -> Optional[float]:
        vals = [x[key] for x in post_logs[-n:] if key in x]
        return float(np.mean(vals)) if vals else None

    def _max_val(key: str) -> Optional[float]:
        vals = [x[key] for x in post_logs if key in x]
        return float(np.max(vals)) if vals else None

    ppo_diag = {
        "explained_variance_tail": _tail_mean("explained_variance"),
        "approx_kl_tail": _tail_mean("approx_kl"),
        "approx_kl_max": _max_val("approx_kl"),
        "clip_fraction_tail": _tail_mean("clip_fraction"),
        "entropy_loss_tail": _tail_mean("entropy_loss"),
        "value_loss_tail": _tail_mean("value_loss"),
        "n_rollouts_logged": len(cb.ppo_logs),
    }

    summary = {
        "status": "ABORTED" if cb.aborted else "COMPLETED",
        "abort_reason": cb.abort_reason,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "start_global_step": start_global_step,
        "end_global_step": int(model.num_timesteps),
        "milestone_dir": str(milestone_dir),
        "best_model_dir": str(run_p / "best_model"),
        "last_model_dir": str(run_p / "last_model"),
        "ppo_diagnostics": ppo_diag,
        "final_eval": final_eval,
        "regression_eval": regression_eval,
        "eval_history": cb.eval_records,
        "onnx": onnx_info,
    }
    (run_p / "chunk_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (milestone_dir / "chunk_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    vec_env.close()
    print(
        f"[Chunk Done] status={summary['status']} | steps={start_global_step:,}->{model.num_timesteps:,} | "
        f"elapsed={summary['elapsed_s']}s | EV={ppo_diag['explained_variance_tail']} | "
        f"KL_tail={ppo_diag['approx_kl_tail']} (max={ppo_diag['approx_kl_max']}) | "
        f"clip={ppo_diag['clip_fraction_tail']} | ent={ppo_diag['entropy_loss_tail']}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Checkpoint-Gated PPO Trainer for anyAGV.")
    parser.add_argument("--config", type=str, default="configs/train_universal.yaml")
    parser.add_argument("--stage", type=str, default="stage1_nominal_multiscale")
    parser.add_argument("--chunk-steps", type=int, default=150_000)
    parser.add_argument("--total-target-steps", type=int, default=1_000_000)
    parser.add_argument("--eval-freq", type=int, default=100_000)
    parser.add_argument("--run-dir", type=str, default="outputs/stage1_gated")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint dir containing model.zip, vecnorm.pkl, state.json")
    parser.add_argument("--baseline-json", type=str, default="outputs/stage1_gated/baseline_metrics.json")
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--clip-range", type=float, default=None)
    parser.add_argument("--ent-coef", type=float, default=None)
    parser.add_argument("--vf-coef", type=float, default=None)
    parser.add_argument("--critic-warmup", type=int, default=None)
    parser.add_argument("--w-smooth", type=float, default=0.08)
    parser.add_argument("--w-jerk", type=float, default=0.06)
    parser.add_argument("--w-progress", type=float, default=0.0)
    parser.add_argument("--w-act-l2", type=float, default=0.0)
    parser.add_argument("--export-onnx", type=str, default=None)
    parser.add_argument(
        "--reset-stage-counters",
        action="store_true",
        help="Force reset global_step/best_rmse/ret_rms on resume (auto-enabled when stage changes)",
    )
    parser.add_argument(
        "--regression-stage",
        type=str,
        default=None,
        help="Optional secondary stage evaluated at chunk end for catastrophic-forgetting checks",
    )
    args = parser.parse_args()

    summary = run_chunk(
        cfg_path=args.config,
        stage_name=args.stage,
        chunk_steps=args.chunk_steps,
        run_dir=args.run_dir,
        resume_dir=args.resume,
        total_target_steps=args.total_target_steps,
        eval_freq=args.eval_freq,
        baseline_json=args.baseline_json,
        n_envs_override=args.n_envs,
        device_override=args.device,
        lr_override=args.lr,
        clip_range_override=args.clip_range,
        ent_coef_override=args.ent_coef,
        vf_coef_override=args.vf_coef,
        critic_warmup_override=args.critic_warmup,
        w_smooth=args.w_smooth,
        w_jerk=args.w_jerk,
        w_progress=args.w_progress,
        w_act_l2=args.w_act_l2,
        export_onnx_path=args.export_onnx,
        reset_stage_counters=args.reset_stage_counters,
        regression_stage=args.regression_stage,
    )
    if summary["status"] == "ABORTED":
        sys.exit(2)


if __name__ == "__main__":
    main()
