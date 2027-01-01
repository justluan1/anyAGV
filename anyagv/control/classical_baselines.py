"""Scale-aware classical trajectory tracking baselines for multi-size anyAGV benchmarking.

All controllers are parameterized strictly by RobotSpec (L, V, Omega, T_c) and spatially
anchored to s_star so every classical baseline operates fairly across 17 cm -> 1.0 m AGVs:
  - KanayamaController: Classic Kanayama (1990) kinematic tracking law.
  - BacksteppingController: Delay-compensated kinematic backstepping (without DOB or dk/ds FF).
  - AdaptiveSMCController: Coupled integral sliding mode controller with smooth tanh boundary layer.
  - NMPCController: Lag-aware nonlinear MPC (horizon H=8) with exact reverse-mode autodiff SLSQP.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.optimize import minimize

from anyagv.control.physics_base import integrate_arc_state
from anyagv.robot_spec import RobotSpec
from anyagv.trajectories import ReferenceTrajectory, wrap_angle


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _governed_speed_at_s(spec: RobotSpec, traj: ReferenceTrajectory, s_use: float) -> Tuple[float, float]:
    L = spec.char_length_m
    V = spec.char_speed_ms
    _, _, _, vr_s, _, _, _ = traj.query_at_s(s_use)
    k3 = traj.query_spatial_kappa_max(s_use, spec.lookahead_ds_m)
    v_gov = min(float(vr_s), math.sqrt(spec.a_lat_max_ms2 / (abs(k3) + 1e-6 / L)))
    near_goal = (not traj.closed) and ((traj.total_length - s_use) < 1.25 * L)
    v_floor = 0.0 if near_goal else (0.12 * V)
    v_gov = max(v_floor, v_gov) if float(vr_s) >= v_floor else float(vr_s)
    return float(v_gov), float(k3)


class KanayamaController:
    """Scale-invariant Kanayama kinematic tracking controller."""

    def __init__(self, spec: RobotSpec) -> None:
        self.spec = spec
        L = spec.char_length_m
        T_c = spec.char_time_s
        self.kx = 0.65 / max(T_c, 1e-4)
        self.ky = 0.55 / max(L * L, 1e-6)
        self.kth = 0.85 / max(T_c, 1e-4)

    def reset(self) -> None:
        pass

    def compute(
        self,
        traj: ReferenceTrajectory,
        s_star: float,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        v_obs: float = 0.0,
        w_obs: float = 0.0,
    ) -> Tuple[float, float]:
        spec = self.spec
        v_gov, _ = _governed_speed_at_s(spec, traj, s_star)
        xr, yr, thr, _, _, kap, _ = traj.query_at_s(s_star)

        c, s = math.cos(theta_obs), math.sin(theta_obs)
        dx, dy = xr - x_obs, yr - y_obs
        ex = c * dx + s * dy
        ey = -s * dx + c * dy
        eth = wrap_angle(thr - theta_obs)

        v_cmd = v_gov * math.cos(eth) + self.kx * ex
        w_cmd = v_gov * kap + max(0.18 * spec.v_max_ms, v_gov) * self.ky * ey + self.kth * math.sin(eth)
        v_out = _clamp(v_cmd, spec.v_min_ms, spec.v_max_ms)
        w_lim = spec.dynamic_w_max(v_out)
        return float(v_out), float(_clamp(w_cmd, -w_lim, w_lim))


class BacksteppingController:
    """Delay-compensated nonlinear Backstepping controller (no DOB, no dk/ds feedforward)."""

    def __init__(self, spec: RobotSpec) -> None:
        self.spec = spec
        L = spec.char_length_m
        T_c = spec.char_time_s
        self.delay_comp_s = 0.1316 * T_c
        self.kx = 0.7524 / max(T_c, 1e-4)
        self.ky = 0.7018 / max(L * L, 1e-6)
        self.kpsi = 0.9576 / max(T_c, 1e-4)

    def reset(self) -> None:
        pass

    def compute(
        self,
        traj: ReferenceTrajectory,
        s_star: float,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        v_obs: float = 0.0,
        w_obs: float = 0.0,
    ) -> Tuple[float, float]:
        spec = self.spec
        v_gov, _ = _governed_speed_at_s(spec, traj, s_star)
        s_target = s_star + max(0.0, v_gov) * self.delay_comp_s
        xr, yr, thr, _, _, kap, _ = traj.query_at_s(s_target)
        x_p, y_p, th_p = integrate_arc_state(x_obs, y_obs, theta_obs, v_obs, w_obs, self.delay_comp_s)

        c, s = math.cos(th_p), math.sin(th_p)
        dx, dy = xr - x_p, yr - y_p
        ex = c * dx + s * dy
        ey = -s * dx + c * dy
        epsi = wrap_angle(thr - th_p)
        sinc_e = 1.0 if abs(epsi) < 1e-4 else (math.sin(epsi) / epsi)

        v_cmd = v_gov * max(0.0, math.cos(epsi)) + self.kx * ex
        v_eff = max(0.20 * spec.v_max_ms, v_gov)
        w_cmd = v_gov * kap + v_eff * self.ky * ey * sinc_e + self.kpsi * math.sin(epsi)
        v_out = _clamp(v_cmd, spec.v_min_ms, spec.v_max_ms)
        w_lim = spec.dynamic_w_max(v_out)
        return float(v_out), float(_clamp(w_cmd, -w_lim, w_lim))


class AdaptiveSMCController:
    """Scale-invariant coupled Sliding Mode Controller with tanh boundary layer & yaw adaptation."""

    def __init__(self, spec: RobotSpec) -> None:
        self.spec = spec
        L = spec.char_length_m
        V = spec.char_speed_ms
        T_c = spec.char_time_s
        Omega = spec.char_omega_rads
        self.delay_comp_s = 0.1316 * T_c
        self.c_y = 0.72 / max(L * V, 1e-6)
        self.k_s1 = 0.82 / max(T_c, 1e-4)
        self.k_s2 = 0.95 / max(T_c, 1e-4)
        self.ky = 0.55 / max(L * L, 1e-6)
        self.eta_v = 0.18 * V
        self.eta_w = 0.25 * Omega
        self.phi_s = 0.14
        self.d_hat_cap = 0.16 * Omega
        self.d_hat_rate = 0.06 * Omega
        self.d_hat_w = 0.0

    def reset(self) -> None:
        self.d_hat_w = 0.0

    def compute(
        self,
        traj: ReferenceTrajectory,
        s_star: float,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        v_obs: float = 0.0,
        w_obs: float = 0.0,
    ) -> Tuple[float, float]:
        spec = self.spec
        L = spec.char_length_m
        dt = spec.dt_outer_s
        v_gov, _ = _governed_speed_at_s(spec, traj, s_star)
        s_target = s_star + max(0.0, v_gov) * self.delay_comp_s
        xr, yr, thr, _, _, kap, _ = traj.query_at_s(s_target)

        c, s = math.cos(theta_obs), math.sin(theta_obs)
        dx, dy = xr - x_obs, yr - y_obs
        ex = c * dx + s * dy
        ey = -s * dx + c * dy
        eth = wrap_angle(thr - theta_obs)

        s1 = ex
        s2 = eth + self.c_y * v_gov * ey
        self.d_hat_w = _clamp(self.d_hat_w + self.d_hat_rate * math.tanh(s2 / self.phi_s) * dt, -self.d_hat_cap, self.d_hat_cap)

        v_cmd = v_gov * max(0.0, math.cos(eth)) + self.k_s1 * s1 + self.eta_v * math.tanh(s1 / (0.24 * L))
        w_cmd = (
            v_gov * kap
            + max(0.20 * spec.v_max_ms, v_gov) * self.ky * ey
            + self.k_s2 * s2
            + self.eta_w * math.tanh(s2 / self.phi_s)
            + self.d_hat_w
        )
        v_out = _clamp(v_cmd, spec.v_min_ms, spec.v_max_ms)
        w_lim = spec.dynamic_w_max(v_out)
        return float(v_out), float(_clamp(w_cmd, -w_lim, w_lim))


class NMPCController:
    """Scale-invariant lag-aware Nonlinear MPC (horizon H=8) via warm-started exact-grad SLSQP."""

    def __init__(self, spec: RobotSpec, horizon: int = 8, maxiter: int = 12) -> None:
        self.spec = spec
        self.N = int(horizon)
        self.dt = float(spec.dt_outer_s)
        self.maxiter = int(maxiter)
        self.delay_comp_s = 0.1316 * spec.char_time_s
        tau_act = max(0.03, spec.nominal_motor_lag_s * 1.4)
        self.alpha_act = self.dt / (tau_act + self.dt)
        self.u_prev_seq = np.zeros((self.N, 2), dtype=np.float64)
        self.prev_u = np.zeros(2, dtype=np.float64)
        self.bounds = [(spec.v_min_ms, spec.v_max_ms), (-spec.char_omega_rads, spec.char_omega_rads)] * self.N

    def reset(self) -> None:
        self.u_prev_seq.fill(0.0)
        self.prev_u.fill(0.0)

    def compute(
        self,
        traj: ReferenceTrajectory,
        s_star: float,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        v_obs: float = 0.0,
        w_obs: float = 0.0,
    ) -> Tuple[float, float]:
        spec = self.spec
        L = spec.char_length_m
        V = spec.char_speed_ms
        Omega = spec.char_omega_rads
        inv_l2 = 1.0 / max(L * L, 1e-6)
        inv_v2 = 1.0 / max(V * V, 1e-6)
        inv_w2 = 1.0 / max(Omega * Omega, 1e-6)

        x0, y0, th0 = integrate_arc_state(x_obs, y_obs, theta_obs, v_obs, w_obs, self.delay_comp_s)
        v0 = _clamp(float(v_obs), spec.v_min_ms, spec.v_max_ms)
        w0 = _clamp(float(w_obs), -Omega, Omega)

        refs = np.empty((self.N, 5), dtype=np.float64)
        s_cur = float(s_star)
        for k in range(self.N):
            v_g, _ = _governed_speed_at_s(spec, traj, s_cur)
            s_cur += max(0.0, v_g) * self.dt
            xr, yr, thr, _, _, kap, _ = traj.query_at_s(s_cur)
            refs[k] = (xr, yr, thr, v_g, v_g * kap)

        u_init = np.empty((self.N, 2), dtype=np.float64)
        if np.all(self.u_prev_seq == 0.0):
            u_init[:, 0] = np.clip(refs[:, 3], spec.v_min_ms, spec.v_max_ms)
            u_init[:, 1] = np.clip(refs[:, 4], -Omega, Omega)
        else:
            u_init[:-1] = self.u_prev_seq[1:]
            u_init[-1] = [
                _clamp(float(refs[-1, 3]), spec.v_min_ms, spec.v_max_ms),
                _clamp(float(refs[-1, 4]), -Omega, Omega),
            ]

        prev_v, prev_w = float(self.prev_u[0]), float(self.prev_u[1])
        dt = self.dt
        al = self.alpha_act
        arena_lim = spec.workspace_half_m - 0.65 * spec.body_radius_m
        N = self.N

        # Dimensionless cost weights (identical behavior across 17cm -> 1.0m)
        wx = 1.6 * inv_l2
        wy = 3.2 * inv_l2
        wth = 0.70
        w_vr = 0.50 * inv_v2
        w_wr = 0.25 * inv_w2
        w_dv = 1.40 * inv_v2
        w_dw = 0.75 * inv_w2
        w_wall = 120.0 * inv_l2

        def cost_and_grad(u_flat: np.ndarray) -> Tuple[float, np.ndarray]:
            xs = [0.0] * (N + 1)
            ys = [0.0] * (N + 1)
            ths = [0.0] * (N + 1)
            vas = [0.0] * (N + 1)
            was = [0.0] * (N + 1)
            xs[0], ys[0], ths[0], vas[0], was[0] = x0, y0, th0, v0, w0

            total = 0.0
            grads = np.zeros(2 * N, dtype=np.float64)
            pv, pw = prev_v, prev_w

            ex_c = [0.0] * N
            ey_c = [0.0] * N
            eth_c = [0.0] * N
            ct_c = [0.0] * N
            st_c = [0.0] * N

            for k in range(N):
                vc = float(u_flat[2 * k])
                wc = float(u_flat[2 * k + 1])
                va = vas[k] + al * (vc - vas[k])
                wa = was[k] + al * (wc - was[k])
                vas[k + 1] = va
                was[k + 1] = wa

                th_n = wrap_angle(ths[k] + wa * dt)
                ct = math.cos(th_n)
                st = math.sin(th_n)
                x_n = xs[k] + va * ct * dt
                y_n = ys[k] + va * st * dt
                xs[k + 1], ys[k + 1], ths[k + 1] = x_n, y_n, th_n
                ct_c[k], st_c[k] = ct, st

                xr, yr, thr, vr, wr = refs[k]
                dx, dy = xr - x_n, yr - y_n
                ex = ct * dx + st * dy
                ey = -st * dx + ct * dy
                eth = wrap_angle(thr - th_n)
                ex_c[k], ey_c[k], eth_c[k] = ex, ey, eth

                sw = 1.0 if k < N - 1 else 2.0
                total += sw * (wx * ex * ex + wy * ey * ey + wth * eth * eth)
                total += w_vr * (vc - vr) ** 2 + w_wr * (wc - wr) ** 2
                total += w_dv * (vc - pv) ** 2 + w_dw * (wc - pw) ** 2

                ox = max(0.0, abs(x_n) - arena_lim)
                oy = max(0.0, abs(y_n) - arena_lim)
                if ox > 0.0:
                    total += w_wall * ox * ox
                if oy > 0.0:
                    total += w_wall * oy * oy
                pv, pw = vc, wc

            gx = gy = gth = gva = gwa = 0.0
            g_next_vc = g_next_wc = 0.0
            for k in range(N - 1, -1, -1):
                vc = float(u_flat[2 * k])
                wc = float(u_flat[2 * k + 1])
                xr, yr, thr, vr, wr = refs[k]
                pv_k = prev_v if k == 0 else float(u_flat[2 * (k - 1)])
                pw_k = prev_w if k == 0 else float(u_flat[2 * (k - 1) + 1])

                sw = 1.0 if k < N - 1 else 2.0
                ct, st = ct_c[k], st_c[k]
                ex, ey, eth = ex_c[k], ey_c[k], eth_c[k]

                g_ex = 2.0 * sw * wx * ex
                g_ey = 2.0 * sw * wy * ey
                g_eth = 2.0 * sw * wth * eth

                gx_cur = gx - ct * g_ex + st * g_ey
                gy_cur = gy - st * g_ex - ct * g_ey
                gth_cur = gth + ey * g_ex - ex * g_ey - g_eth

                x_n, y_n = xs[k + 1], ys[k + 1]
                if abs(x_n) > arena_lim:
                    gx_cur += 2.0 * w_wall * (abs(x_n) - arena_lim) * (1.0 if x_n > 0.0 else -1.0)
                if abs(y_n) > arena_lim:
                    gy_cur += 2.0 * w_wall * (abs(y_n) - arena_lim) * (1.0 if y_n > 0.0 else -1.0)

                va_n = vas[k + 1]
                gva_n = gva + (ct * gx_cur + st * gy_cur) * dt
                gth_tot = gth_cur + (-va_n * st * gx_cur + va_n * ct * gy_cur) * dt
                gwa_n = gwa + gth_tot * dt
                gth = gth_tot

                grads[2 * k] = 2.0 * w_vr * (vc - vr) + 2.0 * w_dv * (vc - pv_k) + g_next_vc + al * gva_n
                grads[2 * k + 1] = 2.0 * w_wr * (wc - wr) + 2.0 * w_dw * (wc - pw_k) + g_next_wc + al * gwa_n

                g_next_vc = -2.0 * w_dv * (vc - pv_k)
                g_next_wc = -2.0 * w_dw * (wc - pw_k)
                gva = (1.0 - al) * gva_n
                gwa = (1.0 - al) * gwa_n
                gx, gy = gx_cur, gy_cur

            return total, grads

        res = minimize(
            cost_and_grad,
            u_init.ravel(),
            method="SLSQP",
            jac=True,
            bounds=self.bounds,
            options={"maxiter": self.maxiter, "ftol": 1e-4, "disp": False},
        )
        opt_seq = np.asarray(res.x, dtype=np.float64).reshape(self.N, 2)
        self.u_prev_seq = opt_seq
        v_out = _clamp(float(opt_seq[0, 0]), spec.v_min_ms, spec.v_max_ms)
        w_lim = spec.dynamic_w_max(v_out)
        w_out = _clamp(float(opt_seq[0, 1]), -w_lim, w_lim)
        self.prev_u[:] = (v_out, w_out)
        return float(v_out), float(w_out)
