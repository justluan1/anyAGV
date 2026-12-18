"""Parameterized 2nd-order electromechanical + lateral-tire-slip diff-drive plant for anyAGV.

Models arbitrary chassis scale (L in [0.14, 1.00] m), dynamic payload shifts (mass/inertia scaling),
shifted Center-of-Mass (CoM), floor slope / ramp grade, motor torque/current saturation, smooth
Coulomb stiction deadzone, wheel asymmetry, battery sag, and floor slip understeer.
"""

from dataclasses import dataclass
import math
from typing import Tuple

from anyagv.robot_spec import RobotSpec
from anyagv.trajectories import wrap_angle

_G_MS2 = 9.81


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


@dataclass
class DynamicsParams:
    """Episode-level (and dynamically mutable mid-episode) plant physical parameters."""

    mass_scale: float = 1.0           # Relative to spec.nominal_mass_kg (0.7 .. 2.5)
    inertia_scale: float = 1.0        # Independent yaw inertia multiplier (0.6 .. 3.0)
    motor_lag_s: float = 0.05         # Base wheel-loop time constant [s]
    deadzone_rel_v: float = 0.04      # Static friction deadzone as fraction of v_max (0.0 .. 0.14)
    lat_slip_coeff: float = 0.03      # Tire lateral slip understeer coefficient (0.0 .. 0.22)
    wheel_asym: float = 0.0           # Left/right gain mismatch (-0.10 .. +0.10)
    batt_factor: float = 1.0          # Battery voltage sag factor (0.85 .. 1.00)
    damping_ratio: float = 0.85       # 2nd-order wheel servo damping ratio
    # Heavy-duty & real-world extensions
    com_x_rel_l: float = 0.0          # Longitudinal CoM offset / L (-0.20 .. +0.20)
    com_y_rel_l: float = 0.0          # Lateral CoM offset / L (-0.18 .. +0.18, +y = left wheel heavier)
    slope_rad: float = 0.0            # Floor ramp slope angle [rad] (0.0 .. 0.105 rad ~ 6 deg)
    slope_dir_rad: float = 0.0        # Uphill direction in world frame [rad]
    torque_accel_rel: float = 1.0     # Motor torque/current capability multiplier (0.55 .. 1.35)


class MultiScaleDiffDrivePlant:
    """100 Hz substep differential-drive plant supporting live payload jumps, CoM shift, & slope."""

    def __init__(self, spec: RobotSpec, params: DynamicsParams) -> None:
        self.spec = spec
        self.params = params
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.v_l = 0.0
        self.v_r = 0.0
        self.a_l = 0.0
        self.a_r = 0.0
        self.v_kin = 0.0
        self.w_kin = 0.0
        self.v_long = 0.0
        self.v_lat = 0.0
        self.w_true = 0.0

    def reset(
        self,
        x: float = 0.0,
        y: float = 0.0,
        theta: float = 0.0,
        v_init: float = 0.0,
        w_init: float = 0.0,
        params: DynamicsParams | None = None,
    ) -> None:
        if params is not None:
            self.params = params
        self.x = float(x)
        self.y = float(y)
        self.theta = wrap_angle(float(theta))
        half_l = self.spec.half_axle_m
        self.v_l = float(v_init) - half_l * float(w_init)
        self.v_r = float(v_init) + half_l * float(w_init)
        self.a_l = 0.0
        self.a_r = 0.0
        self.v_kin = float(v_init)
        self.w_kin = float(w_init)
        self.v_long = float(v_init)
        self.v_lat = 0.0
        self.w_true = float(w_init)

    def apply_payload_jump(
        self,
        new_mass_scale: float,
        new_inertia_scale: float | None = None,
        new_com_x_rel_l: float | None = None,
        new_com_y_rel_l: float | None = None,
    ) -> None:
        self.params.mass_scale = float(max(0.4, new_mass_scale))
        self.params.inertia_scale = (
            float(max(0.4, new_inertia_scale)) if new_inertia_scale is not None else self.params.mass_scale
        )
        if new_com_x_rel_l is not None:
            self.params.com_x_rel_l = _clamp(float(new_com_x_rel_l), -0.25, 0.25)
        if new_com_y_rel_l is not None:
            self.params.com_y_rel_l = _clamp(float(new_com_y_rel_l), -0.25, 0.25)

    def apply_floor_patch(
        self,
        new_lat_slip: float,
        new_deadzone_rel_v: float | None = None,
        new_slope_rad: float | None = None,
    ) -> None:
        self.params.lat_slip_coeff = float(max(0.0, new_lat_slip))
        if new_deadzone_rel_v is not None:
            self.params.deadzone_rel_v = float(max(0.0, new_deadzone_rel_v))
        if new_slope_rad is not None:
            self.params.slope_rad = _clamp(float(new_slope_rad), 0.0, 0.15)

    @staticmethod
    def _apply_deadzone(v_ref: float, v_cur: float, dz_v: float) -> float:
        if dz_v <= 1e-6:
            return v_ref
        if abs(v_cur) < 0.5 * dz_v and abs(v_ref) < dz_v:
            return 0.0
        if abs(v_ref) < dz_v:
            return 0.35 * v_ref
        return v_ref

    def step(self, v_cmd: float, w_cmd: float, dt: float, substeps: int = 5) -> Tuple[float, float, float, float, float]:
        """Integrate plant over dt with CoM shift, torque saturation, floor slope, and tire slip.

        Returns (x, y, theta, v_long, w_true). Encoder kinematic state is stored in (self.v_kin, self.w_kin).
        """
        spec = self.spec
        p = self.params
        dt_sub = float(dt) / max(1, int(substeps))

        L = spec.axle_track_m
        half_l = spec.half_axle_m
        v_max = spec.v_max_ms
        wheel_max = 1.25 * v_max * p.batt_factor
        dz_v = p.deadzone_rel_v * v_max

        # Parallel-axis yaw inertia boost from shifted CoM
        com_r2 = p.com_x_rel_l * p.com_x_rel_l + p.com_y_rel_l * p.com_y_rel_l
        eff_iz = max(0.4, p.inertia_scale + 2.5 * p.mass_scale * com_r2)
        eff_m = max(0.4, p.mass_scale)
        eff_inertia = math.sqrt(0.5 * (eff_m + eff_iz))
        tau_eff = max(0.015, p.motor_lag_s * eff_inertia)
        tau_elec = max(0.008, 0.25 * tau_eff)
        alpha_a = dt_sub / (tau_elec + dt_sub)

        # Physical torque/current saturation [m/s^2] coupled to mass & battery voltage
        base_torque_acc = max(spec.a_brake_max_ms2 * 1.50, 1.8 * v_max / max(tau_eff, 0.02))
        torque_cap_ms2 = (base_torque_acc * _clamp(p.torque_accel_rel, 0.45, 1.50) * p.batt_factor) / eff_m

        # Lateral CoM shift causes asymmetric normal load & mild wheel drag mismatch
        com_asym = 0.14 * _clamp(p.com_y_rel_l, -0.25, 0.25)
        asym_eff = p.wheel_asym + com_asym

        v_l_des = _clamp((float(v_cmd) - half_l * float(w_cmd)) * (1.0 - asym_eff), -wheel_max, wheel_max)
        v_r_des = _clamp((float(v_cmd) + half_l * float(w_cmd)) * (1.0 + asym_eff), -wheel_max, wheel_max)

        sin_slope = math.sin(p.slope_rad) if abs(p.slope_rad) > 1e-6 else 0.0

        for _ in range(max(1, int(substeps))):
            vl_tgt = self._apply_deadzone(v_l_des, self.v_l, dz_v)
            vr_tgt = self._apply_deadzone(v_r_des, self.v_r, dz_v)

            # Gravity projection along body longitudinal & lateral axes on sloped floor
            if sin_slope > 0.0:
                ang_rel = self.theta - p.slope_dir_rad
                a_g_long = -_G_MS2 * sin_slope * math.cos(ang_rel)
                a_g_lat = -_G_MS2 * sin_slope * math.sin(ang_rel)
            else:
                a_g_long = 0.0
                a_g_lat = 0.0

            # Speed-dependent back-EMF torque ceiling [m/s^2] + physical gravity load
            v_l_headroom = max(0.40, 1.0 - 0.30 * (abs(self.v_l) / max(wheel_max, 1e-4)))
            v_r_headroom = max(0.40, 1.0 - 0.30 * (abs(self.v_r) / max(wheel_max, 1e-4)))
            cap_l = torque_cap_ms2 * v_l_headroom
            cap_r = torque_cap_ms2 * v_r_headroom

            # 2nd-order wheel servo: velocity loop -> torque-clamped motor accel + slope gravity -> electrical lag
            a_motor_l = _clamp((vl_tgt - self.v_l) / tau_eff, -cap_l, cap_l)
            a_motor_r = _clamp((vr_tgt - self.v_r) / tau_eff, -cap_r, cap_r)
            a_net_l = a_motor_l + a_g_long
            a_net_r = a_motor_r + a_g_long
            self.a_l += alpha_a * (a_net_l - self.a_l)
            self.a_r += alpha_a * (a_net_r - self.a_r)
            self.v_l = _clamp(self.v_l + self.a_l * dt_sub, -wheel_max, wheel_max)
            self.v_r = _clamp(self.v_r + self.a_r * dt_sub, -wheel_max, wheel_max)

            v_kin = 0.5 * (self.v_l + self.v_r)
            w_kin = (self.v_r - self.v_l) / max(L, 1e-6)
            a_long = 0.5 * (self.a_l + self.a_r)

            # Lateral CoM shift induces yaw reaction torque under linear acceleration (-y_com * a_long / Iz)
            w_com_dist = -(p.com_y_rel_l * a_long) / max(L * eff_iz, 1e-4) * 0.20

            # Tire lateral slip understeer (scales with mass, yaw inertia, and speed^2)
            v_ratio2 = (v_kin / max(v_max, 1e-6)) ** 2
            understeer_denom = 1.0 + p.lat_slip_coeff * eff_m * (1.2 + 2.5 * v_ratio2) * (1.0 + 0.5 * abs(p.com_x_rel_l))
            w_eff = (w_kin + w_com_dist) / understeer_denom
            v_lat = -p.lat_slip_coeff * v_kin * w_eff * L * 0.50 + 0.12 * a_g_lat * p.lat_slip_coeff

            th_mid = wrap_angle(self.theta + 0.5 * w_eff * dt_sub)
            c_m, s_m = math.cos(th_mid), math.sin(th_mid)
            self.x += (v_kin * c_m - v_lat * s_m) * dt_sub
            self.y += (v_kin * s_m + v_lat * c_m) * dt_sub
            self.theta = wrap_angle(self.theta + w_eff * dt_sub)
            self.v_kin = v_kin
            self.w_kin = w_kin
            self.v_long = v_kin
            self.v_lat = v_lat
            self.w_true = w_eff

        return self.x, self.y, self.theta, self.v_long, self.w_true
