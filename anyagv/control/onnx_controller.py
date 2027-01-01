"""Unified 20 Hz Scale-Invariant ONNX Deployment Controller for anyAGV."""

from collections import deque
import math
from pathlib import Path
from typing import Deque, Optional, Tuple

import numpy as np
import onnxruntime as ort

from anyagv.control.parallel_enhancer import ParallelControlEnhancer, ParallelEnhancerConfig
from anyagv.control.physics_base import PhysicsBaseCore, integrate_arc_state
from anyagv.envs.universal_env import (
    HISTORY_FEAT_DIM,
    HISTORY_STEPS,
    build_current_actor_obs,
)
from anyagv.robot_spec import RobotSpec
from anyagv.trajectories import ReferenceTrajectory, wrap_angle

_DEFAULT_ENHANCER = object()


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


class AnyAGVOnnxController:
    """Plug-and-play 20 Hz controller for any RobotSpec: PhysicsBase + 112D RMA ONNX + 4-Layer Enhancer + Aegis CBF."""

    def __init__(
        self,
        spec: RobotSpec,
        onnx_path: Optional[str | Path] = None,
        enhancer_config: Optional[ParallelEnhancerConfig] = _DEFAULT_ENHANCER,  # type: ignore[assignment]
    ) -> None:
        self.spec = spec
        self.onnx_path = Path(onnx_path) if onnx_path is not None else None
        self.sess: Optional[ort.InferenceSession] = None
        if self.onnx_path is not None:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            self.sess = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

        self.core = PhysicsBaseCore(spec)
        cfg = ParallelEnhancerConfig() if enhancer_config is _DEFAULT_ENHANCER else enhancer_config
        self.enhancer: Optional[ParallelControlEnhancer] = (
            ParallelControlEnhancer(spec, cfg) if cfg is not None else None
        )
        self._dr_pose: Optional[Tuple[float, float, float]] = None
        self._history: Deque[np.ndarray] = deque(maxlen=HISTORY_STEPS)
        self._history_warm = False
        self._time_since_cam = 0.0
        self.reset()

    def reset(self) -> None:
        self.core.reset()
        if self.enhancer is not None:
            self.enhancer.reset()
        self._dr_pose = None
        self._time_since_cam = 0.0
        self._history_warm = False
        self._history.clear()
        for _ in range(HISTORY_STEPS):
            self._history.append(np.zeros(HISTORY_FEAT_DIM, dtype=np.float32))

    def step(
        self,
        x_m: float,
        y_m: float,
        theta_rad: float,
        v_obs_long: float,
        w_obs: float,
        traj: ReferenceTrajectory,
        cam_stale: bool = False,
    ) -> Tuple[float, float]:
        """Compute safe (v_cmd [m/s], w_cmd [rad/s]) from localized pose & velocity."""
        dt = self.core.dt_outer
        if cam_stale and self._dr_pose is not None:
            self._time_since_cam += dt
            x_prev, y_prev, th_prev = self._dr_pose
            v_use = float(self.core.prev_cmd[0])
            w_use = float(self.core.prev_cmd[1]) - self.core.d_hat_w
            x_u, y_u, th_u = integrate_arc_state(x_prev, y_prev, th_prev, v_use, w_use, dt)
            v_eff, w_eff = v_use, w_use
        else:
            self._time_since_cam = 0.0
            x_u = float(x_m)
            y_u = float(y_m)
            th_u = self.core.clean_phi_rad(math.degrees(float(theta_rad)), w_obs, dt=dt)
            v_eff = float(v_obs_long)
            w_eff = float(w_obs)

        self._dr_pose = (x_u, y_u, th_u)
        t_ref = self.core.t_ref
        s_star, t_star, _, _, thr, _, _, _ = self.core.project_spatial_tracked(
            traj, x_u, y_u, t_ref, cam_stale=cam_stale, v_est=v_eff, consume_resync=True
        )
        int_ey, _, _ = self.core.update_telemetry_state(
            x_u, y_u, th_u, w_eff, traj, t_ref, dt=dt, s_star=s_star, cam_stale=cam_stale
        )
        v_base, w_base, k_max, ey_body = self.core.compute_base_command(
            x_u, y_u, th_u, v_eff, w_eff, traj, t_ref, s_star=s_star
        )
        wprof = self.core.compute_wheel_velocity_profile(traj, t_ref, s_star, dt=dt)

        if not self._history_warm:
            v_n = _clamp(v_eff / max(self.spec.char_speed_ms, 1e-6), -1.5, 1.5)
            w_n = _clamp(w_eff / max(self.spec.char_omega_rads, 1e-6), -1.5, 1.5)
            init_h = np.array([v_n, w_n, v_n, w_n, 0.0, 0.0], dtype=np.float32)
            self._history.clear()
            for _ in range(HISTORY_STEPS):
                self._history.append(init_h.copy())
            self.core.prev_cmd = (float(v_eff), float(w_eff))
            self._history_warm = True

        if self.sess is not None:
            cur_40 = build_current_actor_obs(
                spec=self.spec,
                core=self.core,
                traj=traj,
                x_obs=x_u,
                y_obs=y_u,
                theta_obs=th_u,
                v_obs_long=v_eff,
                w_obs=w_eff,
                s_star=s_star,
                t_star=t_star,
                v_base=v_base,
                w_base=w_base,
                kappa_max=k_max,
                ey_body=ey_body,
                integral_ey_m=int_ey,
                wheel_prof_6=wprof,
                cam_stale=cam_stale,
                time_since_cam_s=self._time_since_cam,
            )
            hist_72 = np.concatenate(list(self._history), dtype=np.float32)
            raw_obs = np.concatenate([cur_40, hist_72])[None, :]
            residual = self.sess.run(["residual_action"], {"raw_obs": raw_obs})[0][0]
        else:
            residual = np.zeros(2, dtype=np.float32)

        v_cand, w_cand = self.core.fuse_residual(residual, v_base, w_base, k_max, ey_body)
        slip_derate = 1.0
        if self.enhancer is not None:
            v_cand, w_cand = self.enhancer.process(
                v_cand,
                w_cand,
                traj=traj,
                s_star=s_star,
                t_star=t_star,
                x_obs=x_u,
                y_obs=y_u,
                theta_obs=th_u,
                w_obs=w_eff,
                kappa_max=k_max,
                dt=dt,
                cam_stale=cam_stale,
                authority_fade=self.core.last_res_fade,
            )
            slip_derate = self.enhancer.slip_brake_derate

        v_cmd, w_cmd = self.core.apply_cbf_safety_shield(
            v_cand, w_cand, x_u, y_u, th_u, slip_brake_derate=slip_derate
        )
        if self.enhancer is not None:
            self.enhancer.record_executed_command(v_cmd, w_cmd)
        self.core.record_command(v_cmd, w_cmd)
        self.core.advance_time_ref(traj, s_star, dt=dt)

        e_th = wrap_angle(thr - th_u)
        self._history.append(
            np.array(
                [
                    _clamp(v_cmd / self.spec.char_speed_ms, -1.5, 1.5),
                    _clamp(w_cmd / self.spec.char_omega_rads, -1.5, 1.5),
                    _clamp(v_eff / self.spec.char_speed_ms, -1.5, 1.5),
                    _clamp(w_eff / self.spec.char_omega_rads, -1.5, 1.5),
                    _clamp(ey_body / self.spec.char_length_m, -4.0, 4.0),
                    _clamp(e_th, -math.pi, math.pi) / math.pi,
                ],
                dtype=np.float32,
            )
        )
        return float(v_cmd), float(w_cmd)
