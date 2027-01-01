"""Universal Scale-Invariant Multi-AGV Gymnasium Environment (116D Actor / 144D Asymmetric Critic)."""

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Deque, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from anyagv.control import ParallelControlEnhancer, ParallelEnhancerConfig, PhysicsBaseCore
from anyagv.envs.diffdrive_dynamics import DynamicsParams, MultiScaleDiffDrivePlant
from anyagv.robot_spec import RobotSpec
from anyagv.trajectories import ReferenceTrajectory, TrajectorySpec, wrap_angle

ACTOR_CURRENT_DIM = 44
HISTORY_STEPS = 12
HISTORY_FEAT_DIM = 6
ACTOR_HISTORY_DIM = HISTORY_STEPS * HISTORY_FEAT_DIM  # 72
ACTOR_DIM = ACTOR_CURRENT_DIM + ACTOR_HISTORY_DIM     # 116
PRIVILEGED_DIM = 28
CRITIC_DIM = ACTOR_DIM + PRIVILEGED_DIM               # 144


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def traj_v_nom_safe(traj: ReferenceTrajectory, v_max: float) -> float:
    return max(0.05 * v_max, float(traj.spec.v_nom))


@dataclass
class DomainRandConfig:
    """Curriculum-configurable multi-size, multi-payload, multi-floor, and sensor DR envelope."""

    axle_track_range_m: Tuple[float, float] = (0.14, 1.00)
    v_max_per_l_range: Tuple[float, float] = (1.2, 3.6)     # Covers slow heavy AGVs (L=1m, V=1.2m/s) & fast minis
    mass_scale_range: Tuple[float, float] = (0.70, 2.30)
    inertia_scale_range: Tuple[float, float] = (0.65, 2.80) # Decoupled from mass_scale for bulky/long pallets
    tau_over_tc_range: Tuple[float, float] = (0.06, 0.55)
    deadzone_rel_v_range: Tuple[float, float] = (0.0, 0.12)
    lat_slip_range: Tuple[float, float] = (0.0, 0.20)
    wheel_asym_range: Tuple[float, float] = (-0.09, 0.09)
    batt_factor_range: Tuple[float, float] = (0.86, 1.00)
    com_x_range: Tuple[float, float] = (-0.15, 0.15)
    com_y_range: Tuple[float, float] = (-0.14, 0.14)
    slope_rad_range: Tuple[float, float] = (0.0, 0.087)     # 0 .. ~5 deg
    torque_accel_rel_range: Tuple[float, float] = (0.65, 1.25)

    # Sensor noise, odometry slip, variable latency & contiguous burst blackouts
    cam_delay_steps_range: Tuple[int, int] = (0, 2)
    cmd_delay_steps_range: Tuple[int, int] = (0, 1)
    latency_jitter_prob: float = 0.12
    cam_noise_rel_l_range: Tuple[float, float] = (0.004, 0.022)
    ang_noise_rad_range: Tuple[float, float] = (0.006, 0.024)
    cam_noise_rel_l: Optional[float] = None  # Optional fixed override for deterministic tests
    ang_noise_rad: Optional[float] = None
    odom_v_noise_rel: float = 0.020
    odom_w_noise_rel: float = 0.030
    odom_slip_blend_range: Tuple[float, float] = (0.0, 0.80)
    cam_drop_prob: float = 0.02
    burst_blackout_prob: float = 0.30
    burst_blackout_steps_range: Tuple[int, int] = (3, 7)    # 150 .. 350 ms contiguous occlusion
    ang_spike_prob: float = 0.01

    payload_jump_prob: float = 0.50
    floor_patch_prob: float = 0.50
    traj_types: Tuple[str, ...] = field(
        default_factory=lambda: (
            "circle",
            "eight",
            "butterfly",
            "rounded_rect",
            "spiral_smooth",
            "clothoid_spiral",
            "chicane_slalom",
            "fourier_blob",
            "random_polygon",
            "open_point_to_point",
        )
    )


def build_current_actor_obs(
    *,
    spec: RobotSpec,
    core: PhysicsBaseCore,
    traj: ReferenceTrajectory,
    x_obs: float,
    y_obs: float,
    theta_obs: float,
    v_obs_long: float,
    w_obs: float,
    s_star: float,
    t_star: float,
    v_base: float,
    w_base: float,
    kappa_max: float,
    ey_body: float,
    integral_ey_m: float,
    wheel_prof_6: Tuple[float, float, float, float, float, float],
    cam_stale: bool,
    time_since_cam_s: float,
) -> np.ndarray:
    """Build 44D completely dimensionless current-state Actor observation vector (zero privileged data)."""
    L = spec.char_length_m
    V = spec.char_speed_ms
    T_c = spec.char_time_s
    Omega = spec.char_omega_rads
    h = spec.workspace_half_m

    xr, yr, thr, _, _, kap_s, _ = traj.query_at_s(s_star)
    dx, dy = xr - x_obs, yr - y_obs
    ct, st = math.cos(theta_obs), math.sin(theta_obs)
    ex_body = ct * dx + st * dy
    ey_b = -st * dx + ct * dy
    e_th = wrap_angle(thr - theta_obs)

    look_6 = traj.query_spatial_lookahead_body(
        s_star, x_obs, y_obs, theta_obs, spec.lookahead_ds_m, norm_length=1.5 * L
    )
    dv_auth, dw_auth = core.residual_authority_bounds(kappa_max, ey_body)

    _, _, _, _, _, kap_p, _ = traj.query_at_s(s_star + 0.82 * L)
    _, _, _, _, _, kap_m, _ = traj.query_at_s(s_star + 0.12 * L)
    dk_ds_dimless = ((kap_p - kap_m) / max(0.70 * L, 1e-6)) * (L * L)

    v_gov = core.last_v_ref_safe if core.last_v_ref_safe > 0.0 else max(0.1 * V, traj.spec.v_nom)
    w_ref_gov = v_gov * kap_s

    obs = np.empty(ACTOR_CURRENT_DIM, dtype=np.float32)
    obs[0] = _clamp(ex_body / L, -5.0, 5.0)
    obs[1] = _clamp(ey_b / L, -5.0, 5.0)
    obs[2] = math.cos(e_th)
    obs[3] = math.sin(e_th)
    obs[4] = _clamp(integral_ey_m / max(0.684 * L * T_c, 1e-6), -1.0, 1.0)
    obs[5] = _clamp(v_obs_long / V, -1.5, 1.5)
    obs[6] = _clamp(w_obs / Omega, -1.5, 1.5)
    obs[7] = _clamp(core.prev_cmd[0] / V, -1.5, 1.5)
    obs[8] = _clamp(core.prev_cmd[1] / Omega, -1.5, 1.5)
    obs[9] = _clamp(kap_s * L, -4.0, 4.0)
    obs[10] = _clamp(kappa_max * L, 0.0, 4.0)
    obs[11:17] = np.clip(look_6, -4.0, 4.0)
    obs[17] = _clamp(v_base / V, -1.5, 1.5)
    obs[18] = _clamp(w_base / Omega, -1.5, 1.5)
    obs[19:25] = np.clip(np.asarray(wheel_prof_6, dtype=np.float32) / float(V), -2.0, 2.0)
    obs[25] = _clamp((h - x_obs) / h, -1.0, 2.0)
    obs[26] = _clamp((h + x_obs) / h, -1.0, 2.0)
    obs[27] = _clamp((h - y_obs) / h, -1.0, 2.0)
    obs[28] = _clamp((h + y_obs) / h, -1.0, 2.0)
    obs[29] = _clamp(v_gov / V, 0.0, 1.5)
    obs[30] = _clamp((v_obs_long - v_gov) / V, -2.0, 2.0)
    obs[31] = _clamp((w_obs - w_ref_gov) / Omega, -2.0, 2.0)
    obs[32] = _clamp(core.d_hat_w / Omega, -1.0, 1.0)
    obs[33] = 1.0 if cam_stale else 0.0
    obs[34] = _clamp(time_since_cam_s / max(T_c, 1e-4), 0.0, 2.0)
    obs[35] = dv_auth / V
    obs[36] = dw_auth / Omega
    obs[37] = _clamp(dk_ds_dimless, -4.0, 4.0)
    obs[38] = _clamp(abs(ey_body) / L, 0.0, 5.0)
    obs[39] = 1.0 if core.last_cbf_active else 0.0
    # 44D extensions: dimensionless dynamic envelope & docking/pivot fade state
    obs[40] = _clamp(spec.a_lat_max_ms2 * T_c / max(V, 1e-6), 0.0, 3.0)
    obs[41] = _clamp(spec.a_brake_max_ms2 * T_c / max(V, 1e-6), 0.0, 5.0)
    obs[42] = _clamp(core.last_dist_to_goal_rel_l, 0.0, 1.0)
    obs[43] = _clamp(core.last_res_fade, 0.0, 1.0)
    return obs


class AnyAGVEnv(gym.Env):
    """Universal multi-size, multi-payload, multi-floor differential-drive Gymnasium environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        fixed_robot: Optional[RobotSpec] = None,
        fixed_traj_type: Optional[str] = None,
        fixed_dynamics: Optional[DynamicsParams] = None,
        dr_config: Optional[DomainRandConfig] = None,
        max_episode_steps: int = 400,
        enable_cbf: bool = True,
        enable_enhancer: bool = False,
        w_smooth: float = 0.08,
        w_jerk: float = 0.06,
        w_progress: float = 0.0,
        w_act_l2: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.fixed_robot = fixed_robot
        self.fixed_traj_type = fixed_traj_type
        self.fixed_dynamics = fixed_dynamics
        self.dr = dr_config if dr_config is not None else DomainRandConfig()
        self.max_episode_steps = int(max_episode_steps)
        self.enable_cbf = bool(enable_cbf)
        self.enable_enhancer = bool(enable_enhancer)
        self.w_smooth = float(w_smooth)
        self.w_jerk = float(w_jerk)
        self.w_progress = float(w_progress)
        self.w_act_l2 = float(w_act_l2)
        self._rng = np.random.default_rng(seed)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(CRITIC_DIM,), dtype=np.float32)

        self.spec_robot: RobotSpec = fixed_robot if fixed_robot is not None else RobotSpec.mini_robot_17cm()
        self.dyn_params: DynamicsParams = fixed_dynamics if fixed_dynamics is not None else DynamicsParams()
        self.core: PhysicsBaseCore = PhysicsBaseCore(self.spec_robot)
        self.enhancer: Optional[ParallelControlEnhancer] = None
        self.plant: MultiScaleDiffDrivePlant = MultiScaleDiffDrivePlant(self.spec_robot, self.dyn_params)
        self.traj: Optional[ReferenceTrajectory] = None

        self._step_idx = 0
        self._t_sec = 0.0
        self._history: Deque[np.ndarray] = deque(maxlen=HISTORY_STEPS)
        # Queue tuple: (x, y, th, v_true, w_true, v_kin, w_kin)
        self._cam_queue: Deque[Tuple[float, float, float, float, float, float, float]] = deque(maxlen=8)
        self._cmd_queue: Deque[Tuple[float, float]] = deque(maxlen=6)
        self._cam_delay_steps = 1
        self._cmd_delay_steps = 0
        self._ep_cam_noise_rel_l = 0.012
        self._ep_ang_noise_rad = 0.015
        self._ep_odom_slip_blend = 0.40
        self._burst_windows: List[Tuple[int, int]] = []
        self._time_since_cam = 0.0
        self._prev_act = np.zeros(2, dtype=np.float64)
        self._prev_cmd_exec = (0.0, 0.0)
        self._prev_dv_exec = 0.0
        self._prev_dw_exec = 0.0
        self._prev_reward = 0.0
        self._payload_jump_step = -1
        self._payload_jumped = False
        self._slip_patch_range = (-1, -1)
        self._slip_patch_active = False
        self._orig_lat_slip = 0.0
        self._orig_deadzone = 0.0

        self._obs_pose = (0.0, 0.0, 0.0)
        self._obs_vw = (0.0, 0.0)
        self._cached_base: Tuple[Any, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, (0.0,) * 6)

    def _sample_robot_and_dynamics(self) -> Tuple[RobotSpec, DynamicsParams]:
        rng = self._rng
        if self.fixed_robot is not None:
            robot = self.fixed_robot
        else:
            L = float(rng.uniform(*self.dr.axle_track_range_m))
            v_max = float(rng.uniform(*self.dr.v_max_per_l_range)) * L
            wheel_r = float(rng.uniform(0.18, 0.22)) * L
            body_r = float(rng.uniform(0.58, 0.68)) * L
            w_max = float(rng.uniform(0.85, 1.15)) * min(3.2, 1.05 * v_max / L)
            T_c = L / max(v_max, 1e-4)
            # Decoupled realistic accel/braking & cargo jerk envelope across mini -> 1.0m heavy AGVs
            a_lat = float(rng.uniform(0.16, 0.30)) * (v_max / T_c)
            a_brake = float(rng.uniform(0.35, 0.72)) * (v_max / T_c)
            j_max = float(rng.uniform(1.8, 3.6)) * (v_max / (T_c * T_c))
            j_w_max = float(rng.uniform(2.0, 4.0)) * (w_max / (T_c * T_c))
            ws_half = float(rng.uniform(2.8, 4.4)) * L
            robot = RobotSpec(
                name=f"dr_agv_{int(round(L * 100))}cm",
                wheel_radius_m=wheel_r,
                axle_track_m=L,
                body_radius_m=body_r,
                v_max_ms=v_max,
                v_min_ms=-0.22 * v_max,
                w_max_rads=w_max,
                a_lat_max_ms2=a_lat,
                a_brake_max_ms2=a_brake,
                j_max_ms3=j_max,
                j_w_max_rads3=j_w_max,
                workspace_half_m=ws_half,
                nominal_mass_kg=1.0 * ((L / 0.171) ** 3),
                nominal_yaw_inertia_kgm2=0.008 * ((L / 0.171) ** 5),
                nominal_motor_lag_s=0.15 * T_c,
            )

        if self.fixed_dynamics is not None:
            dyn = DynamicsParams(**vars(self.fixed_dynamics))
        else:
            T_c = robot.char_time_s
            mass_s = float(rng.uniform(*self.dr.mass_scale_range))
            inertia_s = float(rng.uniform(*self.dr.inertia_scale_range))
            dyn = DynamicsParams(
                mass_scale=mass_s,
                inertia_scale=inertia_s,
                motor_lag_s=float(rng.uniform(*self.dr.tau_over_tc_range)) * T_c,
                deadzone_rel_v=float(rng.uniform(*self.dr.deadzone_rel_v_range)),
                lat_slip_coeff=float(rng.uniform(*self.dr.lat_slip_range)),
                wheel_asym=float(rng.uniform(*self.dr.wheel_asym_range)),
                batt_factor=float(rng.uniform(*self.dr.batt_factor_range)),
                com_x_rel_l=float(rng.uniform(*self.dr.com_x_range)),
                com_y_rel_l=float(rng.uniform(*self.dr.com_y_range)),
                slope_rad=float(rng.uniform(*self.dr.slope_rad_range)),
                slope_dir_rad=float(rng.uniform(-math.pi, math.pi)),
                torque_accel_rel=float(rng.uniform(*self.dr.torque_accel_rel_range)),
            )
        return robot, dyn

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.spec_robot, self.dyn_params = self._sample_robot_and_dynamics()
        self.core = PhysicsBaseCore(self.spec_robot)
        self.core.reset()
        self.enhancer = (
            ParallelControlEnhancer(self.spec_robot, ParallelEnhancerConfig()) if self.enable_enhancer else None
        )

        if self.fixed_traj_type is not None:
            tt = self.fixed_traj_type
        else:
            # Hard-curvature curriculum weighting across the 10 seen families (3 unseen shapes remain strictly held out)
            hard_weights = {
                "circle": 0.70,
                "spiral_smooth": 0.75,
                "eight": 1.00,
                "fourier_blob": 1.00,
                "butterfly": 1.15,
                "rounded_rect": 1.15,
                "chicane_slalom": 1.20,
                "clothoid_spiral": 1.25,
                "random_polygon": 1.30,
                "open_point_to_point": 1.35,
            }
            ws = np.array([hard_weights.get(t, 1.0) for t in self.dr.traj_types], dtype=np.float64)
            ws /= ws.sum()
            tt = str(self._rng.choice(self.dr.traj_types, p=ws))
        rel_scale = float(self._rng.uniform(0.40, 0.64)) if self.fixed_traj_type is None else 0.56
        rel_speed = float(self._rng.uniform(0.42, 0.80)) if self.fixed_traj_type is None else 0.64
        closed = tt != "open_point_to_point"
        t_spec = TrajectorySpec.from_robot(
            self.spec_robot,
            traj_type=tt,
            rel_scale=rel_scale,
            rel_speed=rel_speed,
            reverse=bool(self._rng.integers(0, 2)) if self.fixed_traj_type is None else False,
            phase_offset=float(self._rng.uniform(0.0, 1.0)) if (closed and self.fixed_traj_type is None) else 0.0,
            closed=closed,
            traj_seed=int(self._rng.integers(0, 100000)),
        )
        self.traj = ReferenceTrajectory(t_spec)
        x0, y0, th0, v0, w0 = self.traj.query(0.0)
        L = self.spec_robot.char_length_m
        if self.fixed_traj_type is None:
            x0 += float(self._rng.uniform(-0.08, 0.08)) * L
            y0 += float(self._rng.uniform(-0.08, 0.08)) * L
            th0 = wrap_angle(th0 + float(self._rng.uniform(-0.12, 0.12)))

        self.plant = MultiScaleDiffDrivePlant(self.spec_robot, self.dyn_params)
        self.plant.reset(x=x0, y=y0, theta=th0, v_init=v0, w_init=w0, params=self.dyn_params)

        self._step_idx = 0
        self._t_sec = 0.0
        self._time_since_cam = 0.0
        self._prev_act = np.zeros(2, dtype=np.float64)
        self._prev_cmd_exec = (v0, w0)
        self.core.prev_cmd = (float(v0), float(w0))
        self._prev_dv_exec = 0.0
        self._prev_dw_exec = 0.0
        self._prev_reward = 0.0

        self._cam_delay_steps = int(
            self._rng.integers(self.dr.cam_delay_steps_range[0], self.dr.cam_delay_steps_range[1] + 1)
        )
        self._cmd_delay_steps = int(
            self._rng.integers(self.dr.cmd_delay_steps_range[0], self.dr.cmd_delay_steps_range[1] + 1)
        )
        self._ep_cam_noise_rel_l = (
            float(self.dr.cam_noise_rel_l)
            if self.dr.cam_noise_rel_l is not None
            else float(self._rng.uniform(*self.dr.cam_noise_rel_l_range))
        )
        self._ep_ang_noise_rad = (
            float(self.dr.ang_noise_rad)
            if self.dr.ang_noise_rad is not None
            else float(self._rng.uniform(*self.dr.ang_noise_rad_range))
        )
        self._ep_odom_slip_blend = float(self._rng.uniform(*self.dr.odom_slip_blend_range))

        # Schedule contiguous multi-frame burst blackouts (150-400 ms)
        self._burst_windows = []
        if float(self._rng.random()) < self.dr.burst_blackout_prob and self.max_episode_steps >= 40:
            n_bursts = int(self._rng.integers(1, 3))
            lo_b, hi_b = self.dr.burst_blackout_steps_range
            for _ in range(n_bursts):
                dur = int(self._rng.integers(lo_b, hi_b + 1))
                start = int(self._rng.integers(15, max(16, self.max_episode_steps - dur - 5)))
                self._burst_windows.append((start, start + dur - 1))

        V0_norm = _clamp(v0 / max(self.spec_robot.char_speed_ms, 1e-6), -1.5, 1.5)
        W0_norm = _clamp(w0 / max(self.spec_robot.char_omega_rads, 1e-6), -1.5, 1.5)
        init_hist = np.array([V0_norm, W0_norm, V0_norm, W0_norm, 0.0, 0.0], dtype=np.float32)
        self._history.clear()
        for _ in range(HISTORY_STEPS):
            self._history.append(init_hist.copy())

        self._cam_queue.clear()
        for _ in range(max(2, self._cam_delay_steps + 2)):
            self._cam_queue.append((x0, y0, th0, v0, w0, v0, w0))

        self._cmd_queue.clear()
        for _ in range(max(1, self._cmd_delay_steps + 1)):
            self._cmd_queue.append((v0, w0))

        self._obs_pose = (x0, y0, th0)
        self._obs_vw = (v0, w0)

        # Schedule mid-episode payload jump & floor slip patch
        self._payload_jumped = False
        self._slip_patch_active = False
        self._orig_lat_slip = self.dyn_params.lat_slip_coeff
        self._orig_deadzone = self.dyn_params.deadzone_rel_v
        if self.fixed_dynamics is None and float(self._rng.random()) < self.dr.payload_jump_prob:
            self._payload_jump_step = int(
                self._rng.integers(int(0.30 * self.max_episode_steps), int(0.70 * self.max_episode_steps))
            )
        else:
            self._payload_jump_step = -1

        if self.fixed_dynamics is None and float(self._rng.random()) < self.dr.floor_patch_prob:
            s_start = int(self._rng.integers(int(0.20 * self.max_episode_steps), int(0.60 * self.max_episode_steps)))
            self._slip_patch_range = (s_start, s_start + int(self._rng.integers(40, 100)))
        else:
            self._slip_patch_range = (-1, -1)

        obs = self._build_full_obs(cam_stale=False)
        info = {"robot_name": self.spec_robot.name, "axle_track_m": L, "traj_type": tt}
        return obs, info

    def _in_burst_blackout(self, step_idx: int) -> bool:
        return any(s0 <= step_idx <= s1 for s0, s1 in self._burst_windows)

    def _build_full_obs(self, cam_stale: bool) -> np.ndarray:
        assert self.traj is not None
        spec = self.spec_robot
        x_obs, y_obs, th_obs = self._obs_pose
        v_obs, w_obs = self._obs_vw
        t_ref = self.core.t_ref

        s_star, t_star, _, _, thr_obs, _, _, _ = self.core.project_spatial_tracked(
            self.traj, x_obs, y_obs, t_ref, cam_stale=cam_stale, v_est=v_obs, consume_resync=True
        )
        int_ey, _, _ = self.core.update_telemetry_state(
            x_obs, y_obs, th_obs, w_obs, self.traj, t_ref, s_star=s_star, cam_stale=cam_stale
        )
        v_base, w_base, k_max, ey_body = self.core.compute_base_command(
            x_obs, y_obs, th_obs, v_obs, w_obs, self.traj, t_ref, s_star=s_star
        )
        wprof = self.core.compute_wheel_velocity_profile(self.traj, t_ref, s_star)
        self._cached_base = (s_star, t_star, v_base, w_base, k_max, ey_body, int_ey, wprof, thr_obs)

        cur_44 = build_current_actor_obs(
            spec=spec,
            core=self.core,
            traj=self.traj,
            x_obs=x_obs,
            y_obs=y_obs,
            theta_obs=th_obs,
            v_obs_long=v_obs,
            w_obs=w_obs,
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

        # Privileged 28D Critic block (strictly isolated from Actor obs[0:116])
        L = spec.char_length_m
        V = spec.char_speed_ms
        T_c = spec.char_time_s
        Omega = spec.char_omega_rads
        p = self.dyn_params

        s_true, _, xr, yr, thr, _, _, _ = self.traj.project_spatial(self.plant.x, self.plant.y, s_prev=s_star)
        dx_t, dy_t = xr - self.plant.x, yr - self.plant.y
        ct, st = math.cos(self.plant.theta), math.sin(self.plant.theta)
        ex_t = ct * dx_t + st * dy_t
        ey_t = -st * dx_t + ct * dy_t
        eth_t = wrap_angle(thr - self.plant.theta)
        h = spec.workspace_half_m
        min_cl = min(h - abs(self.plant.x), h - abs(self.plant.y))

        priv = np.array(
            [
                _clamp(ex_t / L, -5.0, 5.0),
                _clamp(ey_t / L, -5.0, 5.0),
                math.cos(eth_t),
                math.sin(eth_t),
                _clamp(self.plant.v_long / V, -1.5, 1.5),
                _clamp(self.plant.w_true / Omega, -1.5, 1.5),
                _clamp(self.plant.v_lat / V, -1.0, 1.0),
                _clamp(self.plant.v_l / V, -2.0, 2.0),
                _clamp(self.plant.v_r / V, -2.0, 2.0),
                math.log(max(L / 0.35, 0.1)),
                math.log(max(V / 1.0, 0.1)),
                math.log(max(p.mass_scale, 0.2)),
                math.log(max(p.inertia_scale, 0.2)),
                _clamp(p.motor_lag_s / max(T_c, 1e-4), 0.0, 2.0),
                p.deadzone_rel_v,
                p.lat_slip_coeff,
                p.wheel_asym,
                p.batt_factor,
                (self._cam_delay_steps * spec.dt_outer_s) / max(T_c, 1e-4),
                1.0 if self._payload_jumped else 0.0,
                1.0 if self._slip_patch_active else 0.0,
                _clamp(min_cl / max(spec.body_radius_m, 1e-4), -2.0, 6.0),
                _clamp(s_true / max(self.traj.total_length, 1e-4), 0.0, 1.0),
                _clamp(self._prev_reward, -5.0, 1.0),
                # 4 additional heavy-duty privileged terms
                p.com_x_rel_l,
                p.com_y_rel_l,
                p.slope_rad,
                p.torque_accel_rel,
            ],
            dtype=np.float32,
        )
        return np.concatenate([cur_44, hist_72, priv]).astype(np.float32)

    def _apply_mid_episode_events(self) -> None:
        if self._step_idx == self._payload_jump_step and not self._payload_jumped:
            new_mass = float(self._rng.uniform(*self.dr.mass_scale_range))
            new_iz = float(self._rng.uniform(*self.dr.inertia_scale_range))
            new_cx = float(self._rng.uniform(*self.dr.com_x_range))
            new_cy = float(self._rng.uniform(*self.dr.com_y_range))
            self.plant.apply_payload_jump(new_mass, new_iz, new_cx, new_cy)
            self._payload_jumped = True

        s0, s1 = self._slip_patch_range
        if s0 >= 0:
            if s0 <= self._step_idx <= s1 and not self._slip_patch_active:
                self.plant.apply_floor_patch(
                    new_lat_slip=min(0.24, self._orig_lat_slip + float(self._rng.uniform(0.08, 0.16))),
                    new_deadzone_rel_v=min(0.14, self._orig_deadzone + float(self._rng.uniform(0.02, 0.06))),
                )
                self._slip_patch_active = True
            elif self._step_idx > s1 and self._slip_patch_active:
                self.plant.apply_floor_patch(self._orig_lat_slip, self._orig_deadzone)
                self._slip_patch_active = False

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.traj is not None
        spec = self.spec_robot
        dt = spec.dt_outer_s
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        s_star, t_star, v_base, w_base, k_max, ey_body, _, wprof, thr_obs = self._cached_base
        v_cand, w_cand = self.core.fuse_residual(act, v_base, w_base, k_max, ey_body)

        slip_derate = 1.0
        if self.enhancer is not None:
            v_cand, w_cand = self.enhancer.process(
                v_cand,
                w_cand,
                traj=self.traj,
                s_star=s_star,
                t_star=t_star,
                x_obs=self._obs_pose[0],
                y_obs=self._obs_pose[1],
                theta_obs=self._obs_pose[2],
                w_obs=self._obs_vw[1],
                kappa_max=k_max,
                dt=dt,
                cam_stale=(self._time_since_cam > 0.0),
                authority_fade=self.core.last_res_fade,
            )
            slip_derate = self.enhancer.slip_brake_derate

        if self.enable_cbf:
            v_cmd, w_cmd = self.core.apply_cbf_safety_shield(
                v_cand, w_cand, self._obs_pose[0], self._obs_pose[1], self._obs_pose[2], slip_brake_derate=slip_derate
            )
        else:
            v_cmd = _clamp(v_cand, spec.v_min_ms, spec.v_max_ms)
            w_lim = spec.dynamic_w_max(v_cmd)
            w_cmd = _clamp(w_cand, -w_lim, w_lim)

        if self.enhancer is not None:
            self.enhancer.record_executed_command(v_cmd, w_cmd)
        self.core.record_command(v_cmd, w_cmd)
        self.core.advance_time_ref(self.traj, s_star, dt=dt)

        # Command downlink delay queue (models RF/Wi-Fi/CAN/ROS2 actuation latency)
        self._cmd_queue.append((v_cmd, w_cmd))
        cmd_idx = max(0, len(self._cmd_queue) - 1 - self._cmd_delay_steps)
        v_act_plant, w_act_plant = self._cmd_queue[cmd_idx]

        self._step_idx += 1
        self._t_sec += dt
        self._apply_mid_episode_events()

        x_t, y_t, th_t, v_t, w_t = self.plant.step(v_act_plant, w_act_plant, dt=dt, substeps=5)
        self._cam_queue.append((x_t, y_t, th_t, v_t, w_t, self.plant.v_kin, self.plant.w_kin))

        # Realistic sensor model: contiguous burst blackouts + jittered latency + noisy/slipping odometry
        L = spec.char_length_m
        V = spec.char_speed_ms
        Omega = spec.char_omega_rads
        cam_stale = bool(self._in_burst_blackout(self._step_idx) or (self._rng.random() < self.dr.cam_drop_prob))
        if cam_stale:
            self._time_since_cam += dt
            x_o, y_o, th_o = self._obs_pose
            # Dead-reckoning with noisy wheel-odometry estimate instead of clean truth
            v_dr = self.plant.v_kin + float(self._rng.normal(0.0, self.dr.odom_v_noise_rel * V))
            w_dr = (self.plant.w_kin - self.core.d_hat_w) + float(self._rng.normal(0.0, self.dr.odom_w_noise_rel * Omega))
            th_mid = wrap_angle(th_o + 0.5 * w_dr * dt)
            self._obs_pose = (
                x_o + v_dr * math.cos(th_mid) * dt,
                y_o + v_dr * math.sin(th_mid) * dt,
                wrap_angle(th_o + w_dr * dt),
            )
            self._obs_vw = (v_dr, w_dr)
        else:
            self._time_since_cam = 0.0
            jitter = int(self._rng.choice([-1, 1])) if (float(self._rng.random()) < self.dr.latency_jitter_prob) else 0
            eff_delay = max(0, min(len(self._cam_queue) - 1, self._cam_delay_steps + jitter))
            qd = self._cam_queue[len(self._cam_queue) - 1 - eff_delay]
            nx = float(self._rng.normal(0.0, self._ep_cam_noise_rel_l * L))
            ny = float(self._rng.normal(0.0, self._ep_cam_noise_rel_l * L))
            nth = float(self._rng.normal(0.0, self._ep_ang_noise_rad))
            if float(self._rng.random()) < self.dr.ang_spike_prob:
                nth += float(self._rng.choice([-1.0, 1.0])) * math.radians(float(self._rng.uniform(30.0, 50.0)))

            # Blend slipping kinematic encoder (qd[5], qd[6]) with noisy visual velocity (qd[3], qd[4])
            b_slip = self._ep_odom_slip_blend
            v_meas = b_slip * qd[5] + (1.0 - b_slip) * qd[3] + float(self._rng.normal(0.0, self.dr.odom_v_noise_rel * V))
            w_meas = b_slip * qd[6] + (1.0 - b_slip) * qd[4] + float(self._rng.normal(0.0, self.dr.odom_w_noise_rel * Omega))
            phi_clean = self.core.clean_phi_rad(math.degrees(wrap_angle(qd[2] + nth)), w_meas, dt=dt)
            self._obs_pose = (qd[0] + nx, qd[1] + ny, phi_clean)
            self._obs_vw = (v_meas, w_meas)

        # True geometric tracking error & zero-ceiling dimensionless MM2M + Jerk reward
        _, _, xr, yr, thr, _, _, kap_true = self.traj.project_spatial(x_t, y_t, s_prev=s_star)
        ec_true = -math.sin(thr) * (x_t - xr) + math.cos(thr) * (y_t - yr)
        eth_true = wrap_angle(thr - th_t)

        ec_norm = abs(ec_true) / L
        cut_mult = 1.80 if (ec_true * kap_true < 0.0 and abs(kap_true) * L > 0.30) else 1.0
        # Multi-scale precision MM2M kernel: sharp fine pull below 2% L + mid-range + linear wide pull
        cost_track_fine = 1.0 - math.exp(-((ec_norm * cut_mult) / 0.020) ** 2)
        cost_track_mid = 1.0 - math.exp(-((ec_norm * cut_mult) / 0.065) ** 2)
        cost_track_wide = 0.50 * min(ec_norm * cut_mult, 2.0)
        # Dual-scale heading kernel: sharp fine alignment below ~5 deg + global cosine pull
        cost_head = 0.55 * (1.0 - math.exp(-((eth_true) / 0.085) ** 2)) + 0.40 * (1.0 - math.cos(eth_true))

        # Ground-frame velocity & yaw-rate matching (rewards compensating tire slip instead of penalizing wheel spin)
        v_gov_cur = self.core.last_v_ref_safe if self.core.last_v_ref_safe > 0.0 else traj_v_nom_safe(self.traj, V)
        in_dock_approach = (not self.traj.closed) and (
            (self.traj.total_length - s_star) < 0.75 * L or self.core.last_dist_to_goal_rel_l < 0.25
        )
        if in_dock_approach:
            cost_wheel = 0.0
            d_goal_true = self.traj.distance_to_goal(x_t, y_t)
            cost_dock = 0.0 if self.core.dock_latched else (0.60 * min(d_goal_true / L, 1.0))
        else:
            w_ref_true = v_gov_cur * kap_true
            vel_err = math.hypot((self.plant.v_long - v_gov_cur) / V, 0.55 * (self.plant.w_true - w_ref_true) / Omega)
            cost_wheel = 0.25 * min(vel_err, 2.0)
            cost_dock = 0.0

        du = float(np.linalg.norm(act - self._prev_act))
        cost_smooth = self.w_smooth * du * du
        # Disable action L2 regularization inside open-path docking approach (< 1.0 L) to avoid deadzone stall
        eff_act_l2 = 0.0 if in_dock_approach else self.w_act_l2
        cost_act_l2 = eff_act_l2 * float(act[0] * act[0] + act[1] * act[1])
        self._prev_act = act.copy()

        # Actual command jerk penalty (protects stacked cargo on heavy AGVs)
        dv_exec = v_cmd - self._prev_cmd_exec[0]
        dw_exec = w_cmd - self._prev_cmd_exec[1]
        ddv_norm = (dv_exec - self._prev_dv_exec) / max(V, 1e-6)
        ddw_norm = (dw_exec - self._prev_dw_exec) / max(Omega, 1e-6)
        jerk_norm = math.sqrt(ddv_norm * ddv_norm + 0.5 * ddw_norm * ddw_norm)
        cost_jerk = self.w_jerk * (jerk_norm * jerk_norm)
        self._prev_cmd_exec = (v_cmd, w_cmd)
        self._prev_dv_exec = dv_exec
        self._prev_dw_exec = dw_exec

        # Optional symmetric speed-matching penalty (keeps zero-ceiling <= 0, prevents both crawling and overspeeding)
        if v_gov_cur > 0.08 * V and not self.core.dock_latched and not in_dock_approach:
            speed_err = _clamp(abs(self.plant.v_long - v_gov_cur) / max(v_gov_cur, 1e-6), 0.0, 1.0)
        else:
            speed_err = 0.0
        cost_progress = self.w_progress * speed_err

        bound = spec.workspace_half_m - 0.15 * spec.body_radius_m
        oob = bool(abs(x_t) > bound or abs(y_t) > bound)
        reward = -(
            1.25 * cost_track_fine
            + 1.00 * cost_track_mid
            + cost_track_wide
            + cost_head
            + cost_wheel
            + cost_dock
            + cost_smooth
            + cost_jerk
            + cost_act_l2
            + cost_progress
        )
        if oob:
            reward -= 25.0
        self._prev_reward = float(reward)

        # Push strictly OBSERVED (zero-leak!) normalized history step
        e_th_obs = wrap_angle(float(thr_obs) - float(self._obs_pose[2]))
        hist_item = np.array(
            [
                _clamp(v_cmd / V, -1.5, 1.5),
                _clamp(w_cmd / Omega, -1.5, 1.5),
                _clamp(self._obs_vw[0] / V, -1.5, 1.5),
                _clamp(self._obs_vw[1] / Omega, -1.5, 1.5),
                _clamp(ey_body / L, -4.0, 4.0),
                _clamp(e_th_obs, -math.pi, math.pi) / math.pi,
            ],
            dtype=np.float32,
        )
        self._history.append(hist_item)

        terminated = oob
        truncated = self._step_idx >= self.max_episode_steps
        obs = self._build_full_obs(cam_stale=cam_stale)
        info = {
            "cte_m": abs(ec_true),
            "cte_rel_l": ec_norm,
            "heading_err_rad": abs(eth_true),
            "v_true_ms": float(self.plant.v_long),
            "v_gov_ms": float(v_gov_cur),
            "jerk_norm": float(jerk_norm),
            "dist_to_goal_rel_l": float(self.core.last_dist_to_goal_rel_l),
            "out_of_bounds": oob,
            "v_cmd_ms": v_cmd,
            "w_cmd_rads": w_cmd,
            "cbf_active": self.core.last_cbf_active,
            "cam_stale": cam_stale,
            "mass_scale": self.dyn_params.mass_scale,
            "lat_slip_coeff": self.dyn_params.lat_slip_coeff,
            "axle_track_m": L,
            "dock_latched": self.core.dock_latched,
        }
        return obs, float(reward), terminated, truncated, info
