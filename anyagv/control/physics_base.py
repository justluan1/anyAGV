"""Scale-Invariant Physics Base Core for anyAGV (Buckingham-Pi normalized by L, V, Omega, T_c)."""

import collections
import math
from typing import Deque, Optional, Tuple

import numpy as np

from anyagv.control.aegis_cbf import AegisSafetyShield
from anyagv.robot_spec import RobotSpec
from anyagv.trajectories import ReferenceTrajectory, wrap_angle

_LOOKAHEAD_STEPS_ARR = np.arange(10, dtype=np.float64)
_LOOKAHEAD_WEIGHTS_ARR = np.exp(-0.08 * _LOOKAHEAD_STEPS_ARR)


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _smoothstep(t: float) -> float:
    s = _clamp(t, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def integrate_arc_state(
    x: float,
    y: float,
    theta: float,
    v_long: float,
    w: float,
    dt: float,
) -> Tuple[float, float, float]:
    """Midpoint differential-drive arc integration over interval dt."""
    th_mid = wrap_angle(theta + 0.5 * w * dt)
    return (
        x + v_long * math.cos(th_mid) * dt,
        y + v_long * math.sin(th_mid) * dt,
        wrap_angle(theta + w * dt),
    )


class PhysicsBaseCore:
    """Scale-invariant Midpoint Backstepping + d(kappa)/ds FF + Delay-Matched DOB + Aegis CBF."""

    def __init__(self, spec: RobotSpec) -> None:
        self.spec = spec
        L = spec.char_length_m
        V = spec.char_speed_ms
        T_c = spec.char_time_s
        Omega = spec.char_omega_rads

        self.dt_outer = spec.dt_outer_s
        self.lookahead_ds = spec.lookahead_ds_m

        # Dimensionless time constants & gains scaled strictly by (L, V, T_c, Omega)
        self.delay_comp_s = 0.1316 * T_c
        self.dob_tau_s = 0.45 * T_c
        self.dob_plant_tau_s = 0.38 * T_c
        self.dob_cam_tau_s = 0.18 * T_c
        self.dob_gain = 0.85
        self.dob_vis_blend = 0.72
        self.dob_max_dist = 0.28 * Omega
        self.dob_spike_dw_limit = 0.45 * Omega

        self.int_cte_active_m = 0.117 * L
        self.int_cte_reset_m = 0.234 * L
        self.int_cte_clamp_ms = 0.684 * L * T_c  # Normalized by L * T_c -> obs in [-1, 1]
        self.ki_ey = 0.14 * Omega / max(self.int_cte_clamp_ms, 1e-6)
        self.int_w_cap = 0.12 * Omega

        # Buckingham-Pi Backstepping gains (exact parity with kx=2.2, ky=24.0, kpsi=2.8 on mini_robot_17cm)
        self.kx = 0.7524 / max(T_c, 1e-4)
        self.ky = 0.7018 / max(L * L, 1e-6)
        self.kpsi = 0.9576 / max(T_c, 1e-4)
        self.jerk_ff_coeff = 0.105 * L
        self.jerk_ff_cap = 0.115 * Omega

        # Authority-scheduled residual bounds (20% straightaways -> 35% v / 40% w in sharp turns)
        self.res_alpha_v_straight = 0.20
        self.res_alpha_w_straight = 0.20
        self.res_alpha_v_corner = 0.35
        self.res_alpha_w_corner = 0.40

        self.cbf = AegisSafetyShield(spec)

        # Stateful buffers
        self.integral_ey_m = 0.0
        self.d_hat_w = 0.0
        self.w_nom_filt = 0.0
        self.prev_cmd: Tuple[float, float] = (0.0, 0.0)
        self.prev_w_obs: Optional[float] = None
        self.prev_theta_dob: Optional[float] = None
        self.w_cam_filt: float = 0.0
        self.w_cmd_delay_q: Deque[float] = collections.deque(maxlen=3)
        self.prev_phi_rad: Optional[float] = None
        self.spike_streak = 0
        self.last_dob_frozen = False
        self.s_prev: Optional[float] = None
        self.v_gov_filt: Optional[float] = None
        self.last_v_ref_safe: float = 0.0
        self.last_kappa_3pt: float = 0.0
        self.t_ref: float = 0.0
        self.resync_window_rem: int = 0
        self.blind_ticks: int = 0
        self.last_dock_fade: float = 1.0
        self.last_pivot_fade: float = 1.0
        self.last_res_fade: float = 1.0
        self.last_dist_to_goal_rel_l: float = 1.0
        self.dock_latched: bool = False

    @property
    def last_cbf_active(self) -> bool:
        return self.cbf.last_cbf_active

    def reset(self) -> None:
        self.integral_ey_m = 0.0
        self.d_hat_w = 0.0
        self.w_nom_filt = 0.0
        self.prev_cmd = (0.0, 0.0)
        self.prev_w_obs = None
        self.prev_theta_dob = None
        self.w_cam_filt = 0.0
        self.w_cmd_delay_q.clear()
        self.prev_phi_rad = None
        self.spike_streak = 0
        self.last_dob_frozen = False
        self.s_prev = None
        self.v_gov_filt = None
        self.last_v_ref_safe = 0.0
        self.last_kappa_3pt = 0.0
        self.t_ref = 0.0
        self.resync_window_rem = 0
        self.blind_ticks = 0
        self.last_dock_fade = 1.0
        self.last_pivot_fade = 1.0
        self.last_res_fade = 1.0
        self.last_dist_to_goal_rel_l = 1.0
        self.dock_latched = False
        self.cbf.reset()

    def record_command(self, v_cmd: float, w_cmd: float) -> None:
        self.prev_cmd = (float(v_cmd), float(w_cmd))
        self.w_cmd_delay_q.append(float(w_cmd))

    def clean_phi_rad(self, phi_deg: float, w_rads: float, dt: Optional[float] = None) -> float:
        """Reject transient 1-2 frame heading spikes while clamping post-blackout resync jumps."""
        dt_use = self.dt_outer if dt is None else float(dt)
        phi_rad = wrap_angle(math.radians(float(phi_deg)))
        if self.prev_phi_rad is None:
            self.prev_phi_rad = phi_rad
            return phi_rad
        da = abs(wrap_angle(phi_rad - self.prev_phi_rad))
        max_da = max(math.radians(25.0), abs(float(w_rads)) * dt_use * 2.5 + math.radians(12.0))
        if da > max_da and self.spike_streak < 2:
            self.spike_streak += 1
            return self.prev_phi_rad
        if self.resync_window_rem > 0 and da > math.radians(18.0):
            diff = wrap_angle(phi_rad - self.prev_phi_rad)
            clamped = wrap_angle(self.prev_phi_rad + _clamp(diff, -math.radians(6.0), math.radians(6.0)))
            self.spike_streak = 0
            self.prev_phi_rad = clamped
            return clamped
        self.spike_streak = 0
        self.prev_phi_rad = phi_rad
        return phi_rad

    def multi_horizon_curvature(self, traj: ReferenceTrajectory, t_sec: float, dt: Optional[float] = None) -> float:
        dt_use = self.dt_outer if dt is None else float(dt)
        return traj.query_curvature_window(t_sec + _LOOKAHEAD_STEPS_ARR * dt_use, _LOOKAHEAD_WEIGHTS_ARR)

    def modulate_speed_by_curvature(self, v_ref: float, kappa_max: float) -> float:
        L = self.spec.char_length_m
        V = self.spec.char_speed_ms
        if abs(kappa_max) * L <= 0.77:
            return float(v_ref)
        a_lat_hi = 1.286 * self.spec.a_lat_max_ms2
        v_lat = math.sqrt(a_lat_hi / (abs(kappa_max) + 1e-6 / L))
        return float(min(v_ref, max(0.12 * V, v_lat)))

    def update_telemetry_state(
        self,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        w_obs: float,
        traj: ReferenceTrajectory,
        t_sec: float,
        dt: Optional[float] = None,
        spike_active: bool = False,
        s_star: Optional[float] = None,
        cam_stale: bool = False,
    ) -> Tuple[float, float, float]:
        """Update conditional anti-windup integral CTE and Visual-Inertial Delay-Matched DOB."""
        dt_use = self.dt_outer if dt is None else float(dt)
        if s_star is not None:
            xr, yr, thr, _, _, _, t_ref = traj.query_at_s(s_star)
            e_y = -(-math.sin(thr) * (x_obs - xr) + math.cos(thr) * (y_obs - yr))
        else:
            xr, yr, _, _, _ = traj.query(t_sec)
            t_ref = t_sec
            e_y = -math.sin(theta_obs) * (xr - x_obs) + math.cos(theta_obs) * (yr - y_obs)

        abs_ey = abs(e_y)
        if abs_ey > self.int_cte_reset_m:
            self.integral_ey_m = 0.0
        elif abs_ey < self.int_cte_active_m:
            self.integral_ey_m = _clamp(
                self.integral_ey_m + e_y * dt_use,
                -self.int_cte_clamp_ms,
                self.int_cte_clamp_ms,
            )

        # Visual-Inertial yaw-rate estimation from consecutive clean camera headings (detects encoder-blind tire slip)
        w_obs_f = float(w_obs)
        th_f = float(theta_obs)
        w_meas_dob = w_obs_f
        vis_spike = False
        if not cam_stale and self.prev_theta_dob is not None and dt_use > 1e-6:
            w_cam_raw = wrap_angle(th_f - self.prev_theta_dob) / dt_use
            if abs(w_cam_raw) < 1.8 * self.spec.char_omega_rads:
                gamma_cam = dt_use / (self.dob_cam_tau_s + dt_use)
                self.w_cam_filt += gamma_cam * (w_cam_raw - self.w_cam_filt)
                w_meas_dob = (1.0 - self.dob_vis_blend) * w_obs_f + self.dob_vis_blend * self.w_cam_filt
            else:
                vis_spike = True
        elif not cam_stale:
            self.w_cam_filt = w_obs_f
        if not cam_stale:
            self.prev_theta_dob = th_f

        # Prevent fake startup disturbance spike before command delay queue is populated
        if len(self.w_cmd_delay_q) < 2:
            self.w_nom_filt = w_meas_dob
            self.prev_w_obs = w_obs_f
            self.last_dob_frozen = True
            kappa_max = self.multi_horizon_curvature(traj, t_ref, dt=dt_use)
            return self.integral_ey_m, kappa_max, self.d_hat_w

        w_delayed = 0.9 * self.w_cmd_delay_q[-2] + 0.1 * self.w_cmd_delay_q[-1]
        gamma_lag = dt_use / (self.dob_plant_tau_s + dt_use)
        self.w_nom_filt += gamma_lag * (w_delayed - self.w_nom_filt)

        dw_meas = 0.0 if self.prev_w_obs is None else abs(w_obs_f - self.prev_w_obs)
        self.prev_w_obs = w_obs_f
        dob_frozen = bool(spike_active or vis_spike or cam_stale or (dw_meas > self.dob_spike_dw_limit))
        self.last_dob_frozen = dob_frozen

        if not dob_frozen:
            d_raw = self.dob_gain * (w_meas_dob - self.w_nom_filt)
            gamma_dob = dt_use / (self.dob_tau_s + dt_use)
            self.d_hat_w = _clamp(
                self.d_hat_w + gamma_dob * (d_raw - self.d_hat_w),
                -self.dob_max_dist,
                self.dob_max_dist,
            )

        kappa_max = self.multi_horizon_curvature(traj, t_ref, dt=dt_use)
        return self.integral_ey_m, kappa_max, self.d_hat_w

    def project_spatial_tracked(
        self,
        traj: ReferenceTrajectory,
        x_obs: float,
        y_obs: float,
        t_sec: float,
        cam_stale: bool = False,
        v_est: float = 0.0,
        consume_resync: bool = True,
    ) -> Tuple[float, float, float, float, float, float, float, float]:
        """Scale-invariant anti-phase-jump windowed spatial projection."""
        L = self.spec.char_length_m
        V = self.spec.char_speed_ms
        if cam_stale:
            self.blind_ticks += 1
            self.resync_window_rem = 2
            if self.s_prev is not None:
                s_pred = self.s_prev + max(0.0, float(v_est)) * self.dt_outer
                s_pred = (s_pred % traj.total_length) if traj.closed else min(max(s_pred, 0.0), traj.total_length)
                res = traj.project_spatial(
                    x_obs,
                    y_obs,
                    t_hint=t_sec,
                    s_prev=s_pred,
                    allow_global_fallback=False,
                    s_window_back=0.35 * L,
                    s_window_fwd=0.47 * L,
                )
            else:
                res = traj.project_spatial(x_obs, y_obs, t_hint=t_sec, s_prev=None)
        elif self.resync_window_rem > 0 and self.s_prev is not None:
            t_blind = max(1, self.blind_ticks) * self.dt_outer
            max_fwd = V * t_blind + 0.70 * L
            res = traj.project_spatial(
                x_obs,
                y_obs,
                t_hint=t_sec,
                s_prev=self.s_prev,
                allow_global_fallback=False,
                s_window_back=0.30 * L,
                s_window_fwd=max_fwd,
            )
            if consume_resync:
                self.resync_window_rem -= 1
                if self.resync_window_rem <= 0:
                    self.blind_ticks = 0
        else:
            if consume_resync:
                self.blind_ticks = 0
            res = traj.project_spatial(x_obs, y_obs, t_hint=t_sec, s_prev=self.s_prev)
        self.s_prev = res[0]
        return res

    def compute_governed_speed(
        self,
        v_nom: float,
        traj: ReferenceTrajectory,
        s_star: float,
        slip_a_lat_derate: float = 1.0,
    ) -> Tuple[float, float]:
        """Scale-invariant smooth curvature speed governor."""
        V = self.spec.char_speed_ms
        a_lat_eff = self.spec.a_lat_max_ms2 * _clamp(float(slip_a_lat_derate), 0.75, 1.0)
        kappa_3pt = traj.query_spatial_kappa_max(s_star, self.lookahead_ds)
        v_raw = min(float(v_nom), math.sqrt(a_lat_eff / (abs(kappa_3pt) + 1e-6 / self.spec.char_length_m)))
        # Allow smooth ramp all the way to 0.0 when approaching an open-path station stop
        near_open_goal = (not traj.closed) and ((traj.total_length - s_star) < 1.25 * self.spec.char_length_m)
        v_floor = 0.0 if near_open_goal else (0.12 * V)
        v_raw = max(v_floor, v_raw) if float(v_nom) >= v_floor else float(v_nom)
        if self.v_gov_filt is None:
            self.v_gov_filt = v_raw
        else:
            dv_cap = 0.07 * V
            dv = _clamp(v_raw - self.v_gov_filt, -dv_cap, dv_cap)
            self.v_gov_filt += 0.55 * dv
        self.last_v_ref_safe = float(self.v_gov_filt)
        self.last_kappa_3pt = float(kappa_3pt)
        return self.last_v_ref_safe, self.last_kappa_3pt

    def compute_wheel_velocity_profile(
        self,
        traj: ReferenceTrajectory,
        t_sec: float,
        s_star: float,
        dt: Optional[float] = None,
    ) -> Tuple[float, float, float, float, float, float]:
        """Spatially anchored feasible (v_L_ref, v_R_ref) at s*, s*+v*dt, s*+2*v*dt (6D profile)."""
        dt_use = self.dt_outer if dt is None else float(dt)
        half_l = self.spec.half_axle_m
        L = self.spec.char_length_m
        V = self.spec.char_speed_ms

        out = []
        s_cursor = float(s_star)
        for step_k in range(3):
            near_open_goal = (not traj.closed) and ((traj.total_length - s_cursor) < 1.25 * L)
            v_floor = 0.0 if near_open_goal else (0.12 * V)
            _, _, _, vr, _, kap, _ = traj.query_at_s(s_cursor)
            if step_k == 0 and self.last_v_ref_safe > 0.0:
                v_ff = self.last_v_ref_safe
            else:
                k3 = traj.query_spatial_kappa_max(s_cursor, self.lookahead_ds)
                v_ff = min(float(vr), math.sqrt(self.spec.a_lat_max_ms2 / (abs(k3) + 1e-6 / L)))
                v_ff = max(v_floor, v_ff) if float(vr) >= v_floor else float(vr)
            w_ff = v_ff * kap
            out.append(float(v_ff - half_l * w_ff))
            out.append(float(v_ff + half_l * w_ff))
            s_cursor += max(0.0, v_ff) * dt_use
        return out[0], out[1], out[2], out[3], out[4], out[5]

    def advance_time_ref(self, traj: ReferenceTrajectory, s_star: float, dt: Optional[float] = None) -> float:
        """Keep reference clock tightly synchronized to actual spatial progress s_star (prevents open-loop drift)."""
        dt_use = self.dt_outer if dt is None else float(dt)
        _, _, _, vr_s, _, _, t_at_s = traj.query_at_s(s_star)
        v_nom = float(traj.spec.v_nom)
        v_gov = self.last_v_ref_safe
        if v_gov <= 0.0:
            v_gov, _ = self.compute_governed_speed(vr_s, traj, s_star)
        scale = _clamp(v_gov / max(abs(v_nom), 1e-6 * self.spec.char_speed_ms), 0.25, 1.0)
        self.t_ref = float(t_at_s) + dt_use * scale
        if traj.closed and traj.period > 1e-6:
            self.t_ref = self.t_ref % traj.period
        else:
            self.t_ref = min(max(self.t_ref, 0.0), traj.period)
        return self.t_ref

    def compute_base_command(
        self,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        v_obs_long: float,
        w_obs: float,
        traj: ReferenceTrajectory,
        t_sec: float,
        s_star: Optional[float] = None,
        slip_a_lat_derate: float = 1.0,
    ) -> Tuple[float, float, float, float]:
        """Compute Scale-Invariant Spatially-Anchored Midpoint Backstepping + d(kappa)/ds FF + DOB.

        Returns (v_base [m/s], w_base [rad/s], kappa_max [1/m], ey_body [m]).
        """
        spec = self.spec
        L = spec.char_length_m
        V = spec.char_speed_ms

        if s_star is None:
            s_use, _, _, _, _, _, _, _ = self.project_spatial_tracked(traj, x_obs, y_obs, t_sec)
        else:
            s_use = float(s_star)
            self.s_prev = s_use

        # Spatial arc-length anchoring: eliminates open-loop t_ref drift under slopes, slip, and payload jumps
        _, _, _, vr_s, _, _, t_at_s = traj.query_at_s(s_use)
        v_gov, kappa_3pt = self.compute_governed_speed(vr_s, traj, s_use, slip_a_lat_derate=slip_a_lat_derate)
        kappa_max = max(abs(kappa_3pt), self.multi_horizon_curvature(traj, t_at_s, dt=self.dt_outer))
        vr_mod = min(v_gov, self.modulate_speed_by_curvature(vr_s, kappa_max))

        s_target = s_use + max(0.0, vr_mod) * self.delay_comp_s
        xr, yr, thr, _, _, kap_target, _ = traj.query_at_s(s_target)
        w_ff_gov = vr_mod * kap_target
        x_p, y_p, th_p = integrate_arc_state(x_obs, y_obs, theta_obs, v_obs_long, w_obs, self.delay_comp_s)

        cos_p, sin_p = math.cos(th_p), math.sin(th_p)
        dx, dy = xr - x_p, yr - y_p
        ex = cos_p * dx + sin_p * dy
        ey = -sin_p * dx + cos_p * dy
        epsi = wrap_angle(thr - th_p)

        # --- Smooth Docking / Station Stop (open trajectories) ---
        if not traj.closed:
            dist_goal = traj.distance_to_goal(x_obs, y_obs)
            s_rem = max(0.0, traj.total_length - s_use)
            self.last_dist_to_goal_rel_l = _clamp(dist_goal / (4.0 * L), 0.0, 1.0)
            dist_fade = _smoothstep((dist_goal - 0.025 * L) / (0.20 * L))
            # Use min(dist_goal, s_rem) for RL residual fade so residual can never drive forward past the endpoint
            dock_fade = _smoothstep((min(dist_goal, s_rem) - 0.025 * L) / (0.20 * L))
            min_wall_cl = spec.workspace_half_m - max(abs(x_obs), abs(y_obs))
            safe_to_latch = min_wall_cl > 1.15 * self.cbf.margin_m
            # Hysteresis latch to eliminate deadzone limit-cycle hunting around station goal
            if safe_to_latch and s_rem < 0.28 * L and dist_goal < 0.065 * L and abs(epsi) < 0.12:
                self.dock_latched = True
            elif (not safe_to_latch) or dist_goal > 0.12 * L or abs(epsi) > 0.22:
                self.dock_latched = False
        else:
            s_rem = traj.total_length
            self.last_dist_to_goal_rel_l = 1.0
            dist_fade = 1.0
            dock_fade = 1.0
            self.dock_latched = False

        # --- Smooth Turn-in-Place (Pivot) Transition when |epsi| > 45 deg -> 65 deg ---
        abs_epsi = abs(epsi)
        pivot_fade = 1.0 - _smoothstep((abs_epsi - math.radians(45.0)) / math.radians(20.0))
        self.last_dock_fade = float(dock_fade)
        self.last_pivot_fade = float(pivot_fade)
        self.last_res_fade = float(min(dock_fade, pivot_fade))

        if self.dock_latched:
            return 0.0, 0.0, float(kappa_max), float(ey)

        # Forward velocity fades smoothly to 0 during pure in-place pivot (|epsi| >= 65 deg)
        v_bs_raw = (vr_mod * max(0.0, math.cos(epsi)) + self.kx * ex) * pivot_fade
        if not traj.closed and s_rem < 0.70 * L:
            # Fine terminal positioning pull toward station goal (overcomes motor deadzone & downhill slopes cleanly)
            xg, yg, _ = traj.goal_pose()
            ex_goal = cos_p * (xg - x_p) + sin_p * (yg - y_p)
            v_pull = _clamp(1.25 * self.kx * ex_goal, -0.25 * V * dist_fade, 0.35 * V * dock_fade) * pivot_fade
            if ex_goal > 0.035 * L:
                # Ensure minimum creep exceeds static deadzone (~0.10 V) so AGV never stalls short of station
                v_pull = max(v_pull, 0.125 * V * dock_fade * pivot_fade)
            elif ex_goal < -0.030 * L:
                # Active reverse hill-hold when gravity rolls AGV past the station endpoint (covers 17cm 4-deg ramps)
                v_pull = min(v_pull, -0.18 * V * dist_fade * pivot_fade)
            if ex_goal > 0.0:
                v_bs_raw = max(v_bs_raw, v_pull)
            else:
                v_bs_raw = min(v_bs_raw, v_pull)
            # Never drive forward past the terminal station once longitudinally at/beyond the endpoint
            if s_rem < 0.08 * L and ex_goal <= 0.015 * L:
                v_bs_raw = min(v_bs_raw, 0.0)
            v_bs_raw = _clamp(v_bs_raw, -0.25 * V * dist_fade, max(vr_mod, 0.35 * V * dock_fade))
        v_bs = _clamp(v_bs_raw, spec.v_min_ms, spec.v_max_ms)

        # Scale down v_eff smoothly when docking so lateral steering doesn't hunt at zero speed
        v_eff_floor = (0.24 * V) * dist_fade * pivot_fade
        v_eff = max(v_eff_floor, vr_mod * pivot_fade)

        # Scale-invariant curvature-derivative feedforward (dk/ds)
        ds_p = 0.82 * L
        ds_m = 0.12 * L
        _, _, _, _, _, kap_p, _ = traj.query_at_s(s_use + ds_p)
        _, _, _, _, _, kap_m, _ = traj.query_at_s(s_use + ds_m)
        dk_ds = (kap_p - kap_m) / max(ds_p - ds_m, 1e-6)
        w_ff_jerk = _clamp(self.jerk_ff_coeff * v_gov * dk_ds, -self.jerk_ff_cap, self.jerk_ff_cap) * self.last_res_fade

        sinc_e = 1.0 if abs_epsi < 1e-4 else (math.sin(epsi) / epsi)
        w_int = _clamp(self.ki_ey * self.integral_ey_m, -self.int_w_cap, self.int_w_cap) * self.last_res_fade
        if pivot_fade < 0.99:
            # Smooth proportional-sin pivot torque when turning in place (handles > 90 deg cleanly)
            w_pivot = _clamp(self.kpsi * 1.15 * epsi, -spec.char_omega_rads, spec.char_omega_rads)
            w_track = w_ff_gov + v_eff * self.ky * ey * sinc_e + self.kpsi * math.sin(epsi) - self.d_hat_w + w_ff_jerk + w_int
            w_bs = pivot_fade * w_track + (1.0 - pivot_fade) * w_pivot
        else:
            w_bs = w_ff_gov + v_eff * self.ky * ey * sinc_e + self.kpsi * math.sin(epsi) - self.d_hat_w + w_ff_jerk + w_int

        v_out = _clamp(v_bs, spec.v_min_ms, spec.v_max_ms)
        w_lim = spec.dynamic_w_max(v_out)
        w_out = _clamp(w_bs, -w_lim, w_lim)
        return float(v_out), float(w_out), float(kappa_max), float(ey)

    def residual_authority_bounds(self, kappa_max: float, ey_m: float) -> Tuple[float, float]:
        """Curvature- and error-scheduled adaptive residual authority (dv_max [m/s], dw_max [rad/s])."""
        L = self.spec.char_length_m
        k_dim = abs(float(kappa_max)) * L
        e_dim = abs(float(ey_m)) / L
        blend_k = _smoothstep((k_dim - 0.12) / 0.45)
        blend_e = _smoothstep((e_dim - 0.025) / 0.10)
        b = max(blend_k, blend_e)
        alpha_v = self.res_alpha_v_straight + (self.res_alpha_v_corner - self.res_alpha_v_straight) * b
        alpha_w = self.res_alpha_w_straight + (self.res_alpha_w_corner - self.res_alpha_w_straight) * b
        return float(alpha_v * self.spec.char_speed_ms), float(alpha_w * self.spec.char_omega_rads)

    def fuse_residual(
        self,
        residual_act: np.ndarray,
        v_base: float,
        w_base: float,
        kappa_max: float,
        ey_m: float,
    ) -> Tuple[float, float]:
        """Fuse dimensionless residual action in [-1, 1]^2 onto Base Law with smooth dock/pivot fade-out."""
        act = np.clip(np.asarray(residual_act, dtype=np.float64), -1.0, 1.0)
        dv_max, dw_max = self.residual_authority_bounds(kappa_max, ey_m)
        fade = self.last_res_fade
        return float(v_base + fade * dv_max * float(act[0])), float(w_base + fade * dw_max * float(act[1]))

    def apply_cbf_safety_shield(
        self,
        v_cand: float,
        w_cand: float,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        slip_brake_derate: float = 1.0,
    ) -> Tuple[float, float]:
        return self.cbf.filter(
            v_cand=v_cand,
            w_cand=w_cand,
            x_obs=x_obs,
            y_obs=y_obs,
            theta_obs=theta_obs,
            prev_cmd=self.prev_cmd,
            slip_brake_derate=slip_brake_derate,
        )

    def fuse_and_shield(
        self,
        residual_act: np.ndarray,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        v_obs_long: float,
        w_obs: float,
        traj: ReferenceTrajectory,
        t_sec: float,
        s_star: Optional[float] = None,
        slip_brake_derate: float = 1.0,
    ) -> Tuple[float, float]:
        v_base, w_base, kappa_max, ey_m = self.compute_base_command(
            x_obs, y_obs, theta_obs, v_obs_long, w_obs, traj, t_sec, s_star=s_star
        )
        v_cand, w_cand = self.fuse_residual(residual_act, v_base, w_base, kappa_max, ey_m)
        return self.apply_cbf_safety_shield(
            v_cand, w_cand, x_obs, y_obs, theta_obs, slip_brake_derate=slip_brake_derate
        )
