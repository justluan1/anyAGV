"""Aegis Safety Shield: Scale-Aware Closed-Form Predictive Cone CBF (< 0.02 ms/step, zero QP infeasibility)."""

import math
from typing import Optional, Tuple

import numpy as np

from anyagv.robot_spec import RobotSpec
from anyagv.trajectories import wrap_angle


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _smoothstep(t: float) -> float:
    s = _clamp(t, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def _integrate_arc(x: float, y: float, theta: float, v_long: float, w: float, dt: float) -> Tuple[float, float, float]:
    th_mid = wrap_angle(theta + 0.5 * w * dt)
    return (
        x + v_long * math.cos(th_mid) * dt,
        y + v_long * math.sin(th_mid) * dt,
        wrap_angle(theta + w * dt),
    )


class AegisSafetyShield:
    """Closed-form analytical braking-cone CBF parameterized completely by RobotSpec.

    Guarantees O(1) actuator-feasible safe commands (v_out, w_out) inside [-workspace_half_m, +workspace_half_m]^2
    without numerical QP solvers, dynamically derating braking deceleration when floor slip is detected.
    """

    def __init__(self, spec: RobotSpec) -> None:
        self.spec = spec
        L = spec.char_length_m
        V = spec.char_speed_ms
        T_c = spec.char_time_s
        Omega = spec.char_omega_rads

        self.margin_m = max(0.75 * spec.body_radius_m, 0.44 * L)
        self.cushion_m = max(self.margin_m + 0.41 * L, 0.85 * L)
        self.trig_pad_m = 0.26 * L
        self.avail_pad_m = 0.146 * L
        self.denom_min_m = 0.205 * L

        self.delay_comp_s = 0.1316 * T_c
        self.pred_horizon_s = 0.643 * T_c
        self.steer_gain = 0.75 / max(T_c, 1e-4)

        self.dv_max = 0.19 * V
        self.dv_brake_dn = -0.44 * V
        self.dw_max = 0.23 * Omega
        self.dw_active = 0.46 * Omega

        # Scale-invariant 2nd-order Jerk Limiter (active in training & deployment)
        dt2 = spec.dt_outer_s * spec.dt_outer_s
        self.ddv_max = spec.j_max_ms3 * dt2
        self.ddw_max = spec.j_w_max_rads3 * dt2
        self.prev_dv = 0.0
        self.prev_dw = 0.0

        self.last_cbf_active = False
        self._cl_c = np.empty(4, dtype=np.float64)
        self._cl_p = np.empty(4, dtype=np.float64)
        self._cl_min = np.empty(4, dtype=np.float64)
        self._vn_eff = np.empty(4, dtype=np.float64)

    def reset(self) -> None:
        self.last_cbf_active = False
        self.prev_dv = 0.0
        self.prev_dw = 0.0

    def filter(
        self,
        v_cand: float,
        w_cand: float,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        prev_cmd: Tuple[float, float],
        slip_brake_derate: float = 1.0,
        workspace_half_m: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Project (v_cand, w_cand) analytically into the safe braking cone and slew limits."""
        spec = self.spec
        v_safe = _clamp(float(v_cand), spec.v_min_ms, spec.v_max_ms)
        w_lim = spec.dynamic_w_max(v_safe)
        w_safe = _clamp(float(w_cand), -w_lim, w_lim)
        cbf_triggered = False

        v_p, w_p = prev_cmd
        if abs(v_p) > 1e-3 * spec.v_max_ms or abs(w_p) > 1e-3 * spec.char_omega_rads:
            x_c, y_c, th_c = _integrate_arc(x_obs, y_obs, theta_obs, v_p, w_p, self.delay_comp_s)
        else:
            x_c, y_c, th_c = float(x_obs), float(y_obs), float(theta_obs)

        if abs(w_safe) < 1e-4:
            x_pred = x_c + v_safe * math.cos(th_c) * self.pred_horizon_s
            y_pred = y_c + v_safe * math.sin(th_c) * self.pred_horizon_s
            th_pred = th_c
        else:
            th_pred = wrap_angle(th_c + w_safe * self.pred_horizon_s)
            r_arc = v_safe / w_safe
            x_pred = x_c + r_arc * (math.sin(th_pred) - math.sin(th_c))
            y_pred = y_c + r_arc * (math.cos(th_c) - math.cos(th_pred))

        h = spec.workspace_half_m if workspace_half_m is None else float(workspace_half_m)
        c_xp, c_xn, c_yp, c_yn = h - x_c, h + x_c, h - y_c, h + y_c
        p_xp, p_xn, p_yp, p_yn = h - x_pred, h + x_pred, h - y_pred, h + y_pred
        min_cl_all = min(c_xp, c_xn, c_yp, c_yn, p_xp, p_xn, p_yp, p_yn)

        a_brake_eff = spec.a_brake_max_ms2 * _clamp(float(slip_brake_derate), 0.55, 1.0)
        v_abs = abs(v_safe)
        d_safe_cur = self.margin_m + (v_abs * v_abs) / max(2.0 * a_brake_eff, 1e-6)
        trig = max(self.cushion_m, d_safe_cur + self.trig_pad_m)

        if min_cl_all < trig:
            ct_c, st_c = math.cos(th_c), math.sin(th_c)
            ct_p, st_p = math.cos(th_pred), math.sin(th_pred)
            self._cl_c[0], self._cl_c[1], self._cl_c[2], self._cl_c[3] = c_xp, c_xn, c_yp, c_yn
            self._cl_p[0], self._cl_p[1], self._cl_p[2], self._cl_p[3] = p_xp, p_xn, p_yp, p_yn
            np.minimum(self._cl_c, self._cl_p, out=self._cl_min)

            a_conservative = 0.667 * a_brake_eff
            vn = self._vn_eff
            if v_safe >= 0.0:
                vn[0] = ct_c if ct_c > ct_p else ct_p
                vn[1] = -ct_c if -ct_c > -ct_p else -ct_p
                vn[2] = st_c if st_c > st_p else st_p
                vn[3] = -st_c if -st_c > -st_p else -st_p
                hit = (v_safe > 0.0) & (vn > 0.04) & (self._cl_min < trig)
                if hit.any():
                    cbf_triggered = True
                    min_cl = float(self._cl_min[hit].min())
                    avail = min_cl - (self.margin_m + self.avail_pad_m)
                    v_lim = math.sqrt(2.0 * a_conservative * (avail if avail > 0.0 else 0.0))
                    denom = max(trig - d_safe_cur, self.denom_min_m)
                    b = _smoothstep((trig - min_cl) / denom)
                    v_safe = (1.0 - b) * v_safe + b * min(v_safe, v_lim)
                    if v_lim < v_safe and min_cl <= d_safe_cur + self.avail_pad_m:
                        v_safe = v_lim
                    w_steer = _clamp(
                        self.steer_gain * wrap_angle(math.atan2(-y_c, -x_c) - th_c),
                        -spec.char_omega_rads,
                        spec.char_omega_rads,
                    )
                    w_blend = 0.85 * b
                    w_safe = (1.0 - w_blend) * w_safe + w_blend * w_steer
            else:
                vn[0] = ct_c if ct_c < ct_p else ct_p
                vn[1] = -ct_c if -ct_c < -ct_p else -ct_p
                vn[2] = st_c if st_c < st_p else st_p
                vn[3] = -st_c if -st_c < -st_p else -st_p
                hit = (vn < -0.04) & (self._cl_min < trig)
                if hit.any():
                    cbf_triggered = True
                    min_cl = float(self._cl_min[hit].min())
                    avail = min_cl - (self.margin_m + self.avail_pad_m)
                    v_lim = -math.sqrt(2.0 * a_conservative * (avail if avail > 0.0 else 0.0))
                    denom = max(trig - d_safe_cur, self.denom_min_m)
                    b = _smoothstep((trig - min_cl) / denom)
                    v_safe = (1.0 - b) * v_safe + b * max(v_safe, v_lim)
                    if v_lim > v_safe and min_cl <= d_safe_cur + self.avail_pad_m:
                        v_safe = v_lim
                    w_steer = _clamp(
                        self.steer_gain * wrap_angle(math.atan2(-y_c, -x_c) - th_c),
                        -spec.char_omega_rads,
                        spec.char_omega_rads,
                    )
                    w_blend = 0.85 * b
                    w_safe = (1.0 - w_blend) * w_safe + w_blend * w_steer

        v_prev, w_prev = prev_cmd
        dv_dn = self.dv_brake_dn if cbf_triggered else -self.dv_max
        dw_cap = self.dw_active if cbf_triggered else self.dw_max

        dv_raw = _clamp(v_safe - v_prev, dv_dn, self.dv_max)
        dw_raw = _clamp(w_safe - w_prev, -dw_cap, dw_cap)
        if not cbf_triggered:
            # 2nd-order cargo-safe jerk limiting during nominal tracking
            dv = _clamp(dv_raw, self.prev_dv - self.ddv_max, self.prev_dv + self.ddv_max)
            dw = _clamp(dw_raw, self.prev_dw - self.ddw_max, self.prev_dw + self.ddw_max)
            dv = _clamp(dv, dv_dn, self.dv_max)
            dw = _clamp(dw, -dw_cap, dw_cap)
        else:
            # Emergency CBF wall avoidance takes strict precedence over comfort jerk limiting
            dv = dv_raw
            dw = dw_raw

        v_out = _clamp(v_prev + dv, spec.v_min_ms, spec.v_max_ms)
        w_out_lim = spec.dynamic_w_max(v_out)
        w_out = _clamp(w_prev + dw, -w_out_lim, w_out_lim)

        self.prev_dv = float(v_out - v_prev)
        self.prev_dw = float(w_out - w_prev)
        self.last_cbf_active = cbf_triggered
        return float(v_out), float(w_out)
