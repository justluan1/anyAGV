"""Layer 0: 3-5s Startup Auto-ID & IMC Adaptive Inner-Loop Wheel PI+FF Synthesizer.

Eliminates manual inner-loop PID tuning across unknown DC/BLDC wheel motors by:
  1. Deadzone Sweep: ramping normalized effort u in [0, 1] until consistent wheel velocity > 2% v_max.
  2. Polarity Check: aborting cleanly if positive effort yields negative encoder motion.
  3. Step-Response Fit: fitting steady-state DC gain K_dc [(m/s)/unit_u] and time constant tau_m [s].
  4. IMC Pole-Placement Synthesis: computing stable (Kp, Ki, Kff, deadzone_ff) automatically.
"""

from dataclasses import dataclass
import math
from typing import Callable, Tuple

import numpy as np


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


@dataclass(frozen=True)
class MotorIdentificationResult:
    """Identified first-order + deadzone model for one wheel channel."""

    deadzone_u: float         # Minimum control effort u in [0, 1] to overcome static friction
    dc_gain_ms_per_u: float   # Steady-state wheel speed gain K_dc [(m/s) / (u - deadzone_u)]
    tau_s: float              # Effective electromechanical lag time constant [s]
    polarity_ok: bool         # True if positive effort yields positive velocity


@dataclass(frozen=True)
class IMCWheelGains:
    """Synthesized Internal Model Control (IMC) PI + Feedforward + Smooth Deadzone gains."""

    kp: float
    ki: float
    k_ff: float
    deadzone_u: float
    v_smooth_ms: float
    dob_alpha: float


@dataclass(frozen=True)
class AutoIDResult:
    """Complete dual-wheel identification and synthesized inner-loop gains."""

    left_model: MotorIdentificationResult
    right_model: MotorIdentificationResult
    left_gains: IMCWheelGains
    right_gains: IMCWheelGains
    elapsed_s: float


class SimulatedUnknownMotor:
    """Simulated unknown motor + gearbox + stiction plant for Gate 3 Auto-ID verification."""

    def __init__(
        self,
        dc_gain_ms_per_u: float,
        tau_s: float,
        deadzone_u: float,
        polarity: float = 1.0,
        noise_std: float = 0.002,
        seed: int = 0,
    ) -> None:
        self.dc_gain = float(dc_gain_ms_per_u)
        self.tau_s = float(max(0.015, tau_s))
        self.deadzone_u = float(max(0.0, deadzone_u))
        self.polarity = float(polarity)
        self.noise_std = float(noise_std)
        self._rng = np.random.default_rng(seed)
        self.v = 0.0

    def reset(self) -> None:
        self.v = 0.0

    def step(self, u: float, dt: float) -> float:
        u_cl = _clamp(float(u), -1.0, 1.0)
        if abs(u_cl) <= self.deadzone_u:
            u_eff = 0.0
        else:
            u_eff = math.copysign(abs(u_cl) - self.deadzone_u, u_cl)
        v_ss = self.polarity * self.dc_gain * u_eff
        alpha = dt / (self.tau_s + dt)
        self.v += alpha * (v_ss - self.v)
        return float(self.v + self._rng.normal(0.0, self.noise_std))


def synthesize_imc_pi_gains(
    model: MotorIdentificationResult,
    v_max_ms: float,
    dt_inner_s: float = 0.02,
    closed_loop_tau_ratio: float = 0.65,
) -> IMCWheelGains:
    """Compute guaranteed-stable IMC PI + Feedforward gains from identified (K_dc, tau_m, dz).

    For first-order plant G(s) = K_dc / (tau_m s + 1), choosing desired closed-loop time constant
    lambda_cl = max(2.5 * dt_inner, closed_loop_tau_ratio * tau_m) gives:
      Kp = tau_m / (K_dc * lambda_cl),   Ki = 1 / (K_dc * lambda_cl),   K_ff = 1 / K_dc.
    """
    k_dc = max(model.dc_gain_ms_per_u, 1e-3)
    tau_m = max(model.tau_s, dt_inner_s)
    lam_cl = max(2.5 * dt_inner_s, closed_loop_tau_ratio * tau_m)

    # With feedforward handling 85% of steady-state drive, scale PI conservatively for zero overshoot
    kp = 0.70 * (tau_m / (k_dc * lam_cl))
    ki = 0.65 * (1.0 / (k_dc * lam_cl))
    k_ff = 0.85 / k_dc
    v_smooth = max(0.03 * v_max_ms, 0.008)
    dob_alpha = dt_inner_s / (max(3.0 * dt_inner_s, 0.8 * tau_m) + dt_inner_s)
    return IMCWheelGains(
        kp=float(kp),
        ki=float(ki),
        k_ff=float(k_ff),
        deadzone_u=float(model.deadzone_u),
        v_smooth_ms=float(v_smooth),
        dob_alpha=float(dob_alpha),
    )


class AdaptiveWheelPIController:
    """50 Hz inner-loop PI + Feedforward + Smooth Deadzone + DOB controller using IMCWheelGains."""

    def __init__(self, gains: IMCWheelGains, dt_s: float = 0.02) -> None:
        self.g = gains
        self.dt_s = float(dt_s)
        self.integral = 0.0

    def reset(self) -> None:
        self.integral = 0.0

    def compute(self, v_ref_ms: float, v_meas_ms: float) -> float:
        err = float(v_ref_ms) - float(v_meas_ms)
        u_ff = self.g.k_ff * float(v_ref_ms)
        u_dz = self.g.deadzone_u * math.tanh(float(v_ref_ms) / max(self.g.v_smooth_ms, 1e-4))
        u_unsat = u_ff + u_dz + self.g.kp * err + self.g.ki * self.integral
        u_cmd = _clamp(u_unsat, -1.0, 1.0)

        # Conditional anti-windup: integrate only if unsaturated or error pushes out of saturation
        if abs(u_unsat) < 1.0 or (u_unsat * err < 0.0):
            self.integral = _clamp(self.integral + err * self.dt_s, -0.5 / max(self.g.ki, 1e-3), 0.5 / max(self.g.ki, 1e-3))
        return float(u_cmd)


def _identify_single_channel(
    step_fn: Callable[[float], float],
    v_max_ms: float,
    dt_s: float = 0.02,
) -> Tuple[MotorIdentificationResult, float]:
    """Identify polarity, lag-free deadzone, DC gain, and tau_m via 2-level step response (~2.2 s)."""
    elapsed = 0.0
    v_thresh = 0.025 * v_max_ms

    # Phase A: Quick breakaway & polarity detection (ramp u up to 0.35)
    u_break = 0.0
    polarity_ok = True
    found_motion = False
    for k in range(25):
        u_test = 0.015 * k
        v_meas = step_fn(u_test)
        elapsed += dt_s
        if abs(v_meas) > v_thresh:
            u_break = u_test
            polarity_ok = v_meas > 0.0
            found_motion = True
            break

    # Brief stop before step-response identification
    for _ in range(10):
        step_fn(0.0)
        elapsed += dt_s

    if not found_motion or not polarity_ok:
        return MotorIdentificationResult(u_break, max(v_max_ms, 0.2), 0.08, polarity_ok=False), elapsed

    # Phase B: Two steady-state levels (u1, u2) -> exact lag-free linear fit for K_dc and deadzone_u
    u1 = min(0.55, max(u_break + 0.10, 0.25))
    u2 = min(0.88, u1 + 0.30)

    v_trace1 = []
    for _ in range(38):  # 0.76 s -> settles > 99% even for tau_m = 0.15 s
        v_trace1.append(step_fn(u1))
        elapsed += dt_s

    v_trace2 = []
    for _ in range(38):  # 0.76 s
        v_trace2.append(step_fn(u2))
        elapsed += dt_s

    for _ in range(8):
        step_fn(0.0)
        elapsed += dt_s

    arr1 = np.asarray(v_trace1, dtype=np.float64)
    arr2 = np.asarray(v_trace2, dtype=np.float64)
    v_ss1 = float(np.mean(arr1[-8:]))
    v_ss2 = float(np.mean(arr2[-8:]))
    if v_ss2 <= v_ss1 + 1e-4 or v_ss1 <= 1e-4:
        return MotorIdentificationResult(u_break, max(v_max_ms, 0.2), 0.08, polarity_ok=False), elapsed

    dc_gain = (v_ss2 - v_ss1) / max(u2 - u1, 1e-4)
    dz_u = _clamp(u1 - (v_ss1 / max(dc_gain, 1e-4)), 0.0, 0.30)

    # Estimate tau_m via 63.2% rise crossing on the second step (v_ss1 -> v_ss2)
    target_63 = v_ss1 + 0.632 * (v_ss2 - v_ss1)
    idx_63 = int(np.argmax(arr2 >= target_63))
    tau_est = max(dt_s, (idx_63 + 0.5) * dt_s)
    return MotorIdentificationResult(dz_u, dc_gain, tau_est, polarity_ok=True), elapsed


def run_startup_auto_id(
    step_dual_fn: Callable[[float, float], Tuple[float, float]],
    v_max_ms: float,
    dt_inner_s: float = 0.02,
) -> AutoIDResult:
    """Run full dual-wheel Auto-ID in < 5 seconds and synthesize IMC PI+FF gains."""
    left_model, t_l = _identify_single_channel(lambda u: step_dual_fn(u, 0.0)[0], v_max_ms, dt_inner_s)
    right_model, t_r = _identify_single_channel(lambda u: step_dual_fn(0.0, u)[1], v_max_ms, dt_inner_s)

    if not left_model.polarity_ok or not right_model.polarity_ok:
        raise RuntimeError(
            f"Auto-ID polarity/encoder check failed: left_ok={left_model.polarity_ok}, right_ok={right_model.polarity_ok}"
        )

    left_gains = synthesize_imc_pi_gains(left_model, v_max_ms=v_max_ms, dt_inner_s=dt_inner_s)
    right_gains = synthesize_imc_pi_gains(right_model, v_max_ms=v_max_ms, dt_inner_s=dt_inner_s)
    return AutoIDResult(
        left_model=left_model,
        right_model=right_model,
        left_gains=left_gains,
        right_gains=right_gains,
        elapsed_s=float(t_l + t_r),
    )
