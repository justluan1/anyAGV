"""RobotSpec dataclass and Buckingham-Pi dimensionless scaling basis for anyAGV."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


@dataclass(frozen=True)
class RobotSpec:
    """Minimal hardware and kinematic envelope specification for any differential-drive AGV."""

    name: str = "mini_robot_17cm"

    # Geometry & Footprint
    wheel_radius_m: float = 0.034
    axle_track_m: float = 0.171
    body_radius_m: float = 0.100

    # Kinematic & Dynamic Envelope
    v_max_ms: float = 0.50
    v_min_ms: float = -0.10
    w_max_rads: float = 3.05
    a_lat_max_ms2: float = 0.28
    a_brake_max_ms2: float = 0.78
    j_max_ms3: float = 12.0        # Cargo-safe linear jerk limit [m/s^3]
    j_w_max_rads3: float = 80.0    # Angular jerk limit [rad/s^3]

    # Workspace & Timing
    workspace_half_m: float = 0.50
    dt_outer_s: float = 0.05
    dt_inner_s: float = 0.02

    # Nominal Dynamics (used as simulation center for DR & Auto-ID baselines)
    nominal_mass_kg: float = 1.0
    nominal_yaw_inertia_kgm2: float = 0.008
    nominal_motor_lag_s: float = 0.05

    def __post_init__(self) -> None:
        if self.wheel_radius_m <= 0.0:
            raise ValueError("wheel_radius_m must be > 0")
        if self.axle_track_m <= 0.0:
            raise ValueError("axle_track_m must be > 0")
        if self.body_radius_m < 0.5 * self.axle_track_m:
            raise ValueError("body_radius_m must be >= 0.5 * axle_track_m")
        if self.v_max_ms <= 0.0:
            raise ValueError("v_max_ms must be > 0")
        if self.w_max_rads <= 0.0:
            raise ValueError("w_max_rads must be > 0")
        if self.a_lat_max_ms2 <= 0.0 or self.a_brake_max_ms2 <= 0.0:
            raise ValueError("acceleration limits must be > 0")
        if self.j_max_ms3 <= 0.0 or self.j_w_max_rads3 <= 0.0:
            raise ValueError("jerk limits must be > 0")
        if self.workspace_half_m <= self.body_radius_m:
            raise ValueError("workspace_half_m must exceed body_radius_m")

    # --- Dimensionless Scaling Basis ---
    @property
    def half_axle_m(self) -> float:
        return 0.5 * self.axle_track_m

    @property
    def char_length_m(self) -> float:
        """Characteristic length L = axle_track_m [m]."""
        return self.axle_track_m

    @property
    def char_speed_ms(self) -> float:
        """Characteristic linear speed V = v_max_ms [m/s]."""
        return self.v_max_ms

    @property
    def char_time_s(self) -> float:
        """Characteristic turning time T_c = L / V [s]."""
        return self.axle_track_m / self.v_max_ms

    @property
    def char_omega_rads(self) -> float:
        """Characteristic angular rate Omega = min(w_max, 2V / L) [rad/s]."""
        return min(self.w_max_rads, 2.0 * self.v_max_ms / self.axle_track_m)

    @property
    def lookahead_ds_m(self) -> np.ndarray:
        """Scale-invariant 3-point spatial lookahead grid: [0.35, 0.85, 1.50] * L."""
        return np.array([0.35, 0.85, 1.50], dtype=np.float64) * self.axle_track_m

    def dynamic_w_max(self, v_ms: float) -> float:
        """Scale-invariant speed-dependent angular velocity cap [rad/s]."""
        v_ratio = abs(float(v_ms)) / self.v_max_ms
        frac = _clamp(1.03 - 0.30 * v_ratio, 0.705, 1.0)
        return float(self.char_omega_rads * frac)

    def scaled(self, length_scale: float, speed_scale: Optional[float] = None) -> "RobotSpec":
        """Create a geometrically/kinematically scaled copy for scale-invariance tests & DR.

        When speed_scale == length_scale (default), characteristic time T_c = L / V and
        characteristic angular rate Omega remain invariant, while linear speeds, accelerations,
        and workspace scale linearly by length_scale.
        """
        k_l = float(length_scale)
        k_v = k_l if speed_scale is None else float(speed_scale)
        k_w = k_v / k_l
        k_a = (k_v * k_v) / k_l
        k_j = (k_v ** 3) / (k_l ** 2)
        k_jw = (k_v / k_l) ** 3
        return replace(
            self,
            name=f"{self.name}_x{k_l:.2f}",
            wheel_radius_m=self.wheel_radius_m * k_l,
            axle_track_m=self.axle_track_m * k_l,
            body_radius_m=self.body_radius_m * k_l,
            v_max_ms=self.v_max_ms * k_v,
            v_min_ms=self.v_min_ms * k_v,
            w_max_rads=self.w_max_rads * k_w,
            a_lat_max_ms2=self.a_lat_max_ms2 * k_a,
            a_brake_max_ms2=self.a_brake_max_ms2 * k_a,
            j_max_ms3=self.j_max_ms3 * k_j,
            j_w_max_rads3=self.j_w_max_rads3 * k_jw,
            workspace_half_m=self.workspace_half_m * k_l,
            nominal_mass_kg=self.nominal_mass_kg * (k_l ** 3),
            nominal_yaw_inertia_kgm2=self.nominal_yaw_inertia_kgm2 * (k_l ** 5),
            nominal_motor_lag_s=self.nominal_motor_lag_s * (k_l / k_v),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RobotSpec":
        data: Dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    @classmethod
    def mini_robot_17cm(cls) -> "RobotSpec":
        return cls()

    @classmethod
    def agv_40cm(cls) -> "RobotSpec":
        return cls(
            name="agv_40cm",
            wheel_radius_m=0.080,
            axle_track_m=0.400,
            body_radius_m=0.260,
            v_max_ms=1.20,
            v_min_ms=-0.30,
            w_max_rads=2.60,
            a_lat_max_ms2=0.65,
            a_brake_max_ms2=1.80,
            j_max_ms3=14.0,
            j_w_max_rads3=70.0,
            workspace_half_m=1.50,
            nominal_mass_kg=18.0,
            nominal_yaw_inertia_kgm2=0.65,
            nominal_motor_lag_s=0.10,
        )

    @classmethod
    def heavy_70cm(cls) -> "RobotSpec":
        return cls(
            name="heavy_70cm",
            wheel_radius_m=0.140,
            axle_track_m=0.700,
            body_radius_m=0.450,
            v_max_ms=2.00,
            v_min_ms=-0.50,
            w_max_rads=2.20,
            a_lat_max_ms2=1.10,
            a_brake_max_ms2=2.80,
            j_max_ms3=16.0,
            j_w_max_rads3=60.0,
            workspace_half_m=3.00,
            nominal_mass_kg=75.0,
            nominal_yaw_inertia_kgm2=6.50,
            nominal_motor_lag_s=0.16,
        )
