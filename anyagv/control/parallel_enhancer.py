"""Scale-Normalized Zero-Training 4-Layer Parallel Control Enhancer for anyAGV.

Mandatory conflict-free order (all layers sit BEFORE AegisSafetyShield):
  1. SpatialILC                   -- s/L-indexed repetitive error compensation for closed paths
  2. OnlineSteeringGainCalibrator -- yaw-gain estimation with deadband (never fights DOB)
  3. CurvatureAdaptiveEMA         -- smooth straightaways, full bandwidth in turns/corrections
  4. InnerWheelAntiStiction       -- lift v gently to keep inner wheel out of static deadzone
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional, Tuple

import numpy as np

from anyagv.robot_spec import RobotSpec
from anyagv.trajectories import ReferenceTrajectory, wrap_angle


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _soft_deadzone(val: float, dz: float) -> float:
    if abs(val) <= dz:
        return 0.0
    return val - math.copysign(dz, val)


@dataclass
class ParallelEnhancerConfig:
    """Dimensionless toggleable configuration scaled automatically by RobotSpec (L, V, Omega, T_c)."""

    enable_ilc: bool = True
    enable_gain_cal: bool = True
    enable_adaptive_ema: bool = True
    enable_anti_stiction: bool = True

    # Layer 1: Spatial ILC (closed trajectories only, all geometric thresholds relative to L, V, Omega)
    ilc_bin_rel_l: float = 0.088
    ilc_lr_v: float = 0.04
    ilc_lr_w: float = 0.08
    ilc_decay: float = 0.990
    ilc_lead_bins: int = 2
    ilc_delay_steps: int = 2
    ilc_dv_max_rel_v: float = 0.050
    ilc_dw_max_rel_w: float = 0.115
    ilc_gain_v_tc: float = 0.103
    ilc_gain_w_ec_rel: float = 0.112
    ilc_gain_w_eth_rel: float = 0.213
    ilc_ex_deadzone_rel_l: float = 0.035
    ilc_ey_deadzone_rel_l: float = 0.023
    ilc_eth_deadzone_rad: float = 0.03

    # Layer 2: Online Steering-Gain Calibration (deadband prevents fighting built-in DOB)
    gain_delay_steps: int = 2
    gain_warmup_tc: float = 23.4  # ~8.0 s on mini_robot_17cm
    gain_alpha_fast: float = 0.05
    gain_alpha_slow_ilc: float = 0.004
    gain_alpha_slow_solo: float = 0.02
    gain_min: float = 0.78
    gain_max: float = 1.25
    gain_deadband: float = 0.12
    gain_comp_power: float = 0.40
    gain_min_w_rel: float = 0.13
    gain_min_v_rel: float = 0.16

    # Layer 3: Curvature-Adaptive EMA (placed BEFORE Anti-Stiction)
    ema_alpha_straight: float = 0.78
    ema_kappa_full_dimless: float = 0.43  # |kappa| * L
    ema_ey_full_rel_l: float = 0.047

    # Layer 4: Inner-Wheel Anti-Stiction (placed AFTER EMA, BEFORE Aegis CBF)
    stiction_w_thresh_rel_w: float = 0.54
    stiction_vin_thresh_rel_v: float = 0.036
    stiction_dv_max_rel_v: float = 0.036


class ParallelControlEnhancer:
    """Scale-invariant 4-layer parallel enhancer wrapping (v_cand, w_cand) upstream of Aegis CBF."""

    def __init__(self, spec: RobotSpec, config: Optional[ParallelEnhancerConfig] = None) -> None:
        self.spec = spec
        self.cfg = config if config is not None else ParallelEnhancerConfig()

        L = spec.char_length_m
        V = spec.char_speed_ms
        T_c = spec.char_time_s
        Omega = spec.char_omega_rads

        self._ilc_bin_m = self.cfg.ilc_bin_rel_l * L
        self._ilc_dv_max = self.cfg.ilc_dv_max_rel_v * V
        self._ilc_dw_max = self.cfg.ilc_dw_max_rel_w * Omega
        self._ilc_gain_v = self.cfg.ilc_gain_v_tc / max(T_c, 1e-4)
        self._ilc_gain_w_ec = self.cfg.ilc_gain_w_ec_rel * Omega / max(L, 1e-6)
        self._ilc_gain_w_eth = self.cfg.ilc_gain_w_eth_rel * Omega
        self._ilc_ex_dz = self.cfg.ilc_ex_deadzone_rel_l * L
        self._ilc_ey_dz = self.cfg.ilc_ey_deadzone_rel_l * L

        self._gain_warmup_s = self.cfg.gain_warmup_tc * T_c
        self._gain_min_w = self.cfg.gain_min_w_rel * Omega
        self._gain_min_v = self.cfg.gain_min_v_rel * V

        self._ema_ey_full_m = self.cfg.ema_ey_full_rel_l * L

        self._stiction_w_thresh = self.cfg.stiction_w_thresh_rel_w * Omega
        self._stiction_vin_thresh = self.cfg.stiction_vin_thresh_rel_v * V
        self._stiction_dv_max = self.cfg.stiction_dv_max_rel_v * V

        self._ilc_v: Optional[np.ndarray] = None
        self._ilc_w: Optional[np.ndarray] = None
        self._ilc_length_m: float = 0.0
        self._s_hist: Deque[float] = deque(maxlen=8)
        self._cmd_hist: Deque[Tuple[float, float]] = deque(maxlen=8)
        self._gain_num: float = 0.0
        self._gain_den: float = 0.0
        self._g_w_hat: float = 1.0
        self._ema_v: Optional[float] = None
        self._ema_w: Optional[float] = None
        self._elapsed_s: float = 0.0

    def reset(self) -> None:
        self._ilc_v = None
        self._ilc_w = None
        self._ilc_length_m = 0.0
        self._s_hist.clear()
        self._cmd_hist.clear()
        self._gain_num = 0.0
        self._gain_den = 0.0
        self._g_w_hat = 1.0
        self._ema_v = None
        self._ema_w = None
        self._elapsed_s = 0.0

    @property
    def steering_gain_hat(self) -> float:
        return self._g_w_hat

    @property
    def slip_brake_derate(self) -> float:
        """Conservatively derate CBF braking deceleration when floor slip understeer is detected."""
        if self._g_w_hat < 0.85:
            return _clamp(self._g_w_hat / 0.85, 0.70, 1.0)
        return 1.0

    def _ensure_ilc_table(self, traj: ReferenceTrajectory) -> bool:
        if not bool(traj.closed):
            return False
        total_len = float(traj.total_length)
        if total_len <= 0.5 * self.spec.char_length_m:
            return False
        if self._ilc_v is None or abs(total_len - self._ilc_length_m) > 1e-3 * self.spec.char_length_m:
            n_bins = max(16, int(round(total_len / max(self._ilc_bin_m, 1e-4))))
            self._ilc_v = np.zeros(n_bins, dtype=np.float64)
            self._ilc_w = np.zeros(n_bins, dtype=np.float64)
            self._ilc_length_m = total_len
        return True

    def _s_to_bin(self, s_m: float) -> int:
        assert self._ilc_v is not None and self._ilc_length_m > 0.0
        n_bins = len(self._ilc_v)
        frac = (s_m % self._ilc_length_m) / self._ilc_length_m
        return int(frac * n_bins) % n_bins

    def _update_ilc(self, s_star: float, ex_path: float, ey_path: float, e_th: float) -> None:
        if self._ilc_v is None or self._ilc_w is None:
            return
        self._s_hist.append(float(s_star))
        if len(self._s_hist) <= self.cfg.ilc_delay_steps:
            return
        idx = self._s_to_bin(self._s_hist[-1 - self.cfg.ilc_delay_steps])
        n_bins = len(self._ilc_v)

        ex_eff = _soft_deadzone(ex_path, self._ilc_ex_dz)
        ey_eff = _soft_deadzone(ey_path, self._ilc_ey_dz)
        eth_eff = _soft_deadzone(e_th, self.cfg.ilc_eth_deadzone_rad)

        dv_err = _clamp(self._ilc_gain_v * ex_eff, -self._ilc_dv_max, self._ilc_dv_max)
        dw_err = _clamp(
            self._ilc_gain_w_ec * ey_eff + self._ilc_gain_w_eth * eth_eff,
            -self._ilc_dw_max,
            self._ilc_dw_max,
        )
        for offset, weight in ((-1, 0.2), (0, 0.6), (1, 0.2)):
            j = (idx + offset) % n_bins
            self._ilc_v[j] = _clamp(
                self.cfg.ilc_decay * self._ilc_v[j] + self.cfg.ilc_lr_v * weight * dv_err,
                -self._ilc_dv_max,
                self._ilc_dv_max,
            )
            self._ilc_w[j] = _clamp(
                self.cfg.ilc_decay * self._ilc_w[j] + self.cfg.ilc_lr_w * weight * dw_err,
                -self._ilc_dw_max,
                self._ilc_dw_max,
            )

    def _read_ilc(self, s_star: float) -> Tuple[float, float]:
        if self._ilc_v is None or self._ilc_w is None:
            return 0.0, 0.0
        idx = (self._s_to_bin(s_star) + self.cfg.ilc_lead_bins) % len(self._ilc_v)
        return float(self._ilc_v[idx]), float(self._ilc_w[idx])

    def _update_gain_cal(self, w_obs: float, cam_stale: bool) -> None:
        if cam_stale or len(self._cmd_hist) <= self.cfg.gain_delay_steps:
            return
        v_del, w_del = self._cmd_hist[-1 - self.cfg.gain_delay_steps]
        if abs(w_del) < self._gain_min_w or abs(v_del) < self._gain_min_v:
            return

        if self._elapsed_s <= self._gain_warmup_s:
            alpha = self.cfg.gain_alpha_fast
        elif self.cfg.enable_ilc:
            alpha = self.cfg.gain_alpha_slow_ilc
        else:
            alpha = self.cfg.gain_alpha_slow_solo

        omega2 = max(self.spec.char_omega_rads ** 2, 1e-4)
        w_obs_n = float(w_obs) / self.spec.char_omega_rads
        w_del_n = float(w_del) / self.spec.char_omega_rads
        self._gain_num = (1.0 - alpha) * self._gain_num + alpha * (w_obs_n * w_del_n)
        self._gain_den = (1.0 - alpha) * self._gain_den + alpha * (w_del_n * w_del_n)
        if self._gain_den > 0.005 * (omega2 / omega2):
            ratio = self._gain_num / (self._gain_den + 1e-4)
            self._g_w_hat = _clamp(ratio, self.cfg.gain_min, self.cfg.gain_max)

    def process(
        self,
        v_cand: float,
        w_cand: float,
        *,
        traj: ReferenceTrajectory,
        s_star: float,
        t_star: float,
        x_obs: float,
        y_obs: float,
        theta_obs: float,
        w_obs: float,
        kappa_max: float,
        dt: float,
        cam_stale: bool = False,
        authority_fade: float = 1.0,
    ) -> Tuple[float, float]:
        """Apply enabled layers in strict order: ILC -> GainCal -> Adaptive EMA -> Anti-Stiction."""
        self._elapsed_s += float(dt)
        xr, yr, thr, _, _ = traj.query(t_star)
        dx, dy = float(x_obs) - float(xr), float(y_obs) - float(yr)
        c_th, s_th = math.cos(float(thr)), math.sin(float(thr))
        ex_path = -(c_th * dx + s_th * dy)
        ey_path = -(-s_th * dx + c_th * dy)
        e_th = wrap_angle(float(thr) - float(theta_obs))

        v_out = float(v_cand)
        w_out = float(w_cand)

        # Layer 1: Spatial ILC (auto-disabled for open paths)
        if self.cfg.enable_ilc and self._ensure_ilc_table(traj):
            if not cam_stale:
                self._update_ilc(s_star, ex_path, ey_path, e_th)
            dv_ilc, dw_ilc = self._read_ilc(s_star)
            v_out += dv_ilc
            w_out += dw_ilc

        # Layer 2: Online Steering-Gain Calibration (deadband prevents fighting DOB)
        if self.cfg.enable_gain_cal:
            self._update_gain_cal(w_obs, cam_stale)
            if abs(self._g_w_hat - 1.0) > self.cfg.gain_deadband:
                g_eff = 1.0 + _soft_deadzone(self._g_w_hat - 1.0, self.cfg.gain_deadband)
                w_out = w_out / (g_eff ** self.cfg.gain_comp_power)

        # Layer 3: Curvature-Adaptive EMA (MUST precede Anti-Stiction)
        if self.cfg.enable_adaptive_ema:
            if self._ema_v is None or self._ema_w is None:
                self._ema_v = v_out
                self._ema_w = w_out
            else:
                k_act = min((abs(float(kappa_max)) * self.spec.char_length_m) / self.cfg.ema_kappa_full_dimless, 1.0)
                e_act = min(abs(ey_path) / max(self._ema_ey_full_m, 1e-6), 1.0)
                activity = max(k_act, e_act)
                alpha = self.cfg.ema_alpha_straight + (1.0 - self.cfg.ema_alpha_straight) * activity
                v_out = (1.0 - alpha) * self._ema_v + alpha * v_out
                w_out = (1.0 - alpha) * self._ema_w + alpha * w_out
                self._ema_v = v_out
                self._ema_w = w_out

        # Layer 4: Inner-Wheel Anti-Stiction Shaping (disabled smoothly during docking/pivot fade)
        if (
            self.cfg.enable_anti_stiction
            and authority_fade >= 0.5
            and abs(w_out) >= self._stiction_w_thresh
            and v_out >= 0.0
        ):
            v_in = v_out - self.spec.half_axle_m * abs(w_out)
            if abs(v_in) < self._stiction_vin_thresh:
                need_dv = self._stiction_vin_thresh - v_in
                if 0.0 < need_dv <= self._stiction_dv_max * 1.5:
                    v_out += min(need_dv, self._stiction_dv_max)

        v_out = _clamp(v_out, self.spec.v_min_ms, self.spec.v_max_ms)
        w_lim = self.spec.dynamic_w_max(v_out)
        w_out = _clamp(w_out, -w_lim, w_lim)
        return float(v_out), float(w_out)

    def record_executed_command(self, v_cmd: float, w_cmd: float) -> None:
        self._cmd_hist.append((float(v_cmd), float(w_cmd)))
