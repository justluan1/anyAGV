# anyAGV — Master Technical Architecture & Reference Blueprint (`v0.3.0`)

> **Status:** Released (`v0.3.0` — Phases 0–4 verified: `31/31 pytest`, `0/104 OOB` dual-seed stress, `17.83 kHz` single-thread ONNX, `4/4` GitHub Actions CI green)
> **Lineage / Predecessor:** Generalized successor to [SafeServo](https://github.com/justluan1/SafeServo) (`v3.0`, formerly `mobile_robot_tracking_rl`)
> **Target:** Scale-invariant, plug-and-play, safety-shielded trajectory tracking for **any differential-drive AGV** (from `17 cm` / `1 kg` mini-robots to `1.0 m` / `160 kg` industrial AGVs), capable of handling **multi-size geometries, dynamic payload shifts, diverse floor friction/slip, `4°` slopes, `150–300 ms` sensor blackouts, and zero manual PID tuning**.

---

## 0. Executive Summary for Agents & Engineers

When an agent starts implementing `anyAGV`, understand these four non-negotiable architectural decisions:

1. **Neither 100% Pure RL nor fixed 80/20 Residual RL:**
   - **Why NOT 100% Pure RL:** Re-learning differential kinematics from scratch across `L ∈ [0.12, 0.90] m` and `mass ∈ [0.4, 100] kg` wastes tens of millions of steps and provides zero Lyapunov/OOD safety guarantee for heavy hardware.
   - **Why NOT fixed 80/20 Residual RL:** Works well for a single `0.4 kg` mini-robot, but caps turning authority on extreme apexes (`R < L/2`) and cannot compensate large inertial lag or heavy understeer on big/loaded AGVs.
   - **Chosen Architecture:** **Scale-Invariant Physics Base (`~65–70%`) + History-Conditioned Scale-Invariant Residual RL (`~30–35%` adaptive authority) + 4-Layer Parallel Enhancer + Scale-Aware Aegis CBF Shield + Inner-Loop Auto-ID.**

2. **True "Zero-Tune Plug-and-Play" Requires Two Distinct Mechanisms:**
   - **Outer Loop (`v_cmd, w_cmd`):** 100% scale-invariant and zero-tune using dimensionless normalization by `(L, v_max, a_lat_max)`.
   - **Inner Loop (Wheel Speed PID -> PWM):** One hardcoded `(Kp, Ki, Kd)` cannot safely drive both a `12V` toy motor and a `48V` AGV hub motor. Zero-tune means automating inner-loop identification via a **3–5 second Auto-ID startup step** (estimating `deadzone_pwm`, `DC_gain`, and motor lag `τ_m`) plus an **online Disturbance Observer (DOB)** and adaptive feedforward.

3. **Multi-Payload & Multi-Floor Adaptation Relies on RMA-Style History Conditioning:**
   - A single-frame observation cannot distinguish an unloaded AGV on high-grip concrete from a heavily loaded AGV on slippery tile.
   - `anyAGV` uses **Asymmetric Actor-Critic PPO**: the Critic receives privileged true physics (`mass`, `inertia`, `motor_lag_s`, `lat_slip`, `deadzone`), while the deployed Actor observes a **dimensionless current state + short temporal history window (`K = 12` steps = `0.6 s` @ `20 Hz`)** compressed into a latent context vector `z_t` (Rapid Motor Adaptation paradigm).

4. **Strict Preservation of Hard-Won Invariants from [SafeServo](https://github.com/justluan1/SafeServo):**
   - Reuse and upgrade the proven `AKF`, `Windowed Spatial Projection`, `Midpoint Backstepping + dκ/ds FF + DOB`, `Predictive Cone CBF`, and `ParallelControlEnhancer` (upgraded in `v0.2.0`–`v0.3.0` to **direct spatial arc-length anchoring `query_at_s(s*)`**, **Visual-Inertial Slip DOB** using spike-rejected `d(θ_obs)/dt`, **bounded conditional integral CTE**, and **decoupled downhill hill-hold docking**).
   - **Never** hardcode mini-robot constants (`0.0855`, `0.50`, `2.50`) inside the core controller or obs builder.

---

## 1. Robot Parameterization & Dimensionless Scaling Contract

Every module in `anyAGV` MUST accept a `RobotSpec` configuration rather than reading global constants.

### 1.1 `RobotSpec` Schema (User-Provided Minimal Hardware Profile)

```python
@dataclass(frozen=True)
class RobotSpec:
    # Geometry & Footprint
    wheel_radius_m: float          # Wheel radius R [m] (e.g., 0.034 .. 0.15)
    axle_track_m: float            # Distance between left & right wheels L [m] (e.g., 0.14 .. 0.85)
    body_radius_m: float           # Circumscribed collision radius [m] (>= 0.55 * L)

    # Kinematic & Dynamic Envelope
    v_max_ms: float                # Max forward speed [m/s] (e.g., 0.30 .. 2.50)
    v_min_ms: float                # Min / reverse limit [m/s] (e.g., -0.25 * v_max)
    w_max_rads: float              # Max angular speed [rad/s] (e.g., 1.2 .. 4.0)
    a_lat_max_ms2: float           # Nominal safe lateral accel for cornering governor [m/s²]
    a_brake_max_ms2: float         # Conservative guaranteed braking decel for CBF [m/s²]

    # Timing
    dt_outer_s: float = 0.05       # 20 Hz trajectory-tracking policy loop
    dt_inner_s: float = 0.02       # 50 Hz (or faster) wheel PID loop
```

### 1.2 Dimensionless Normalization Basis

Given `spec: RobotSpec`, define characteristic scales:

| Quantity | Formula | Why It Matters |
| :--- | :--- | :--- |
| Characteristic Length | $L = \text{axle\_track\_m}$ | Directly couples differential wheel speeds $\Delta v_{\text{wheels}} = L \cdot \omega$. |
| Characteristic Speed | $V = v_{\max}$ | Normalizes linear speeds and wheel velocities: $\tilde{v} = v / V$. |
| Characteristic Time | $T_c = L / V$ | Time required to travel one wheelbase length; scales lookahead & dynamic lag. |
| Characteristic Yaw Rate | $\Omega = \min\!\left(\omega_{\max},\; \frac{2 V}{L}\right)$ or $\omega_{\max}$ | Normalizes angular rates cleanly within $[-1, 1]$. |
| Dimensionless Curvature | $\tilde{\kappa} = \kappa \cdot L$ | **Key invariant:** Regardless of whether $L = 0.15\text{ m}$ or $L = 0.80\text{ m}$, $\tilde{\kappa} = 2$ always corresponds to pivoting around the inner wheel ($v_{\text{in}} = 0$)! |
| Dimensionless Lag Ratio | $\tilde{\tau}_m = \tau_m / T_c$ | Measures how sluggish the vehicle dynamics are relative to its turning time constant. |
| Spatial Lookahead Grid | $d_i = \alpha_i \cdot L,\quad \alpha = [0.35, 0.85, 1.50]$ | Replaces fixed `[0.06, 0.14, 0.24] m` so lookahead scales with any chassis size. |

**Invariant Sanity Check:** Two robots `(L=0.171 m, V=0.50 m/s)` and `(L=0.684 m, V=2.00 m/s)` executing geometrically scaled paths (`scale_2 = 4 * scale_1`) produce **identical normalized observations and identical dimensionless control policies** if $\tilde{\tau}_m$ matches!

---

## 2. Five-Layer Closed-Loop System Architecture

```mermaid
flowchart TB
    subgraph HW["Hardware & Inner-Loop Layer (Onboard MCU / Driver)"]
        AUTO["Layer 0a: Startup Auto-ID (3-5 s)<br/>Measures deadzone_pwm, DC gain, lag τ_m"] --> ADAPT_PID["Layer 0b: Adaptive Wheel PID + FF + DOB<br/>Smooth Deadzone FF: dz * tanh(v / v_s)"]
        ENC["Wheel Encoders"] --> ADAPT_PID
    end

    subgraph EST["Layer 1: Localization & Spatial Governor (20-30 Hz)"]
        SENS["Overhead Cam / LiDAR / Odometry"] --> AKF["Scale-Aware AKF + Spike Rejector"]
        AKF --> PROJ["Windowed Spatial Projection (s*/L)<br/>+ Time-Warped Clock (t_ref)"]
        PROJ --> GOV["Curvature Speed Governor<br/>(v_max, a_lat_max, κ·L)"]
    end

    subgraph CTRL["Layers 2 & 3: Hybrid Scale-Invariant Control Core (20 Hz)"]
        GOV --> BASE["Layer 2: Dimensionless Physics Base (~65-70%)<br/>Midpoint Backstepping + dκ/ds FF + DOB"]
        AKF --> HIST["K-Step History Buffer (0.6 s)<br/>+ Context Encoder (z_t)"]
        GOV --> OBS["Dimensionless Current Obs"]
        HIST --> OBS
        OBS --> RRL["Layer 3: Scale-Invariant PPO Actor (ONNX)<br/>Adaptive Residual (Δv/V, Δω/Ω)"]
        BASE --> FUSE["Authority-Scheduled Fusion<br/>u_cand = u_base + schedule(κ·L) * u_res"]
        RRL --> FUSE
    end

    subgraph POST["Layers 4 & 5: Parallel Adaptation & Hard Safety (20 Hz)"]
        FUSE --> ILC["Layer 4a: Spatial ILC (s/L bins, deadzone)"]
        ILC --> GAIN["Layer 4b: Online Steering Gain Cal (ĝ_ω w/ deadband)"]
        GAIN --> EMA["Layer 4c: Curvature-Adaptive EMA"]
        EMA --> STIC["Layer 4d: Inner-Wheel Anti-Stiction"]
        STIC --> CBF["Layer 5: Aegis Scale-Aware Cone CBF<br/>(body_radius_m, derated a_brake, OOB/Obstacle Shield)"]
    end

    CBF -->|"(v_cmd, w_cmd) + Watchdog"| ADAPT_PID
```

---

## 3. Detailed Specification of Each Layer

### 3.1 Layer 0 — Inner-Loop Auto-ID & Adaptive Wheel Control
*Goal: Eliminate manual PID tuning when users swap motors, gearboxes, batteries, or payloads.*

1. **Startup Auto-ID (`3–5 s`, optional cached calibration file per vehicle):**
   - Runs safely on blocks OR over a short open-space calibration pulse (`< 0.3 m` travel).
   - **Step A (Deadzone Sweep):** Ramps PWM slowly from `0` until wheel encoder ticks register consistent motion (`> 0.02 * v_max`) → records `deadzone_pwm_L`, `deadzone_pwm_R`.
   - **Step B (Polarity & Symmetry Check):** Verifies positive PWM yields positive encoder velocity on both channels; aborts cleanly with clear diagnostic if wired backwards.
   - **Step C (PRBS / Step Response Fit):** Applies 2 small step pulses and fits a discrete first/second-order + lag model (`DC_gain_L/R`, `τ_m`), then computes **IMC / Pole-Placement PI+FF gains** automatically (`Kp, Ki, Kd_ff`).
2. **Runtime Smooth Deadzone + DOB:**
   - Applies `u_ff = dz_eff * tanh(v_ref / (0.04 * v_max))` (avoiding hard `sign()` chattering at `v ≈ 0`).
   - An inner disturbance observer compensates battery voltage sag (`85%–100%`) and rolling resistance changes (e.g., tile → carpet).

### 3.2 Layer 1 — Scale-Aware State Estimation, Projection & Speed Governor
*Generalized from [SafeServo](https://github.com/justluan1/SafeServo) (`models/physics_residual_core.py`) and upgraded in `v0.2.0`–`v0.3.0`.*

- **`AKF`:** Process & measurement covariances scale with `(v_max, w_max, sensor_noise_m)`. Heading unwrapping rejects single-tick optical/IMU spikes (`|Δθ| > 6°` when incompatible with `w * dt`).
- **`Windowed Spatial Projection`:** Searches local window `±0.5 * v_max * dt_window` around `s_prev` (expanded monotonically during `cam_stale`), strictly preventing phase-jump shortcuts on figure-eight (`Eight`) or self-intersecting crossings.
- **`Speed Governor`:** Limits reference velocity along forward lookahead `[0.35L, 0.85L, 1.50L]` via:
  $$v_{\text{gov}}(s) = \min\!\left(v_{\text{nom}},\; \sqrt{\frac{a_{\text{lat,max}}}{\max(|\kappa(s)|, \epsilon)}}\right)$$
  *(Note: When high slip is detected online by Layer 4b, `a_lat_max` can be dynamically derated by `0.75–1.0x` for safety).*

### 3.3 Layer 2 — Scale-Invariant Physics Base Law (`~65–70%` Nominal Control)
Replaces fixed gains (`kx=2.0, ky=14.0`) with **time-constant normalized gains** derived from $T_c = L / v_{\max}$ and tracking natural frequency $\omega_n \propto 1 / T_c$:

- Body-frame tracking errors transformed at midpoint heading $\theta_{\text{mid}} = \theta + 0.5\,\omega\,\Delta t$:
  $$\tilde{e}_x = \frac{e_x}{L}, \qquad \tilde{e}_y = \frac{e_y}{L}, \qquad e_\theta = \text{wrap}(\theta_{\text{ref}} - \theta)$$
- Base linear & angular control:
  $$v_{\text{base}} = \text{clip}\!\left(v_{\text{gov}} \cos(e_\theta) + k_x \, e_x,\; v_{\min},\; v_{\max}\right)$$
  $$\omega_{\text{base}} = \text{clip}\!\left(\omega_{\text{ff}} + \dot{\kappa}\text{-FF} + k_y \, v_{\text{gov}} \, e_y \frac{\sin(e_\theta)}{e_\theta} + k_\theta \sin(e_\theta) + \hat{d}_\omega,\; -w_{\text{lim}}(v),\; +w_{\text{lim}}(v)\right)$$
  where gains scale cleanly as $k_x \propto \frac{1}{T_c}$, $k_y \propto \frac{1}{L^2}$ (normalized to dimensionless damping $\zeta \in [0.7, 1.0]$), and **Visual-Inertial Delay-Matched DOB (`v0.3.0`)** fuses spike-rejected visual angular velocity `d(θ_obs)/dt` with encoder rates against delayed command history (warm-held during the first 2 ticks) to expose encoder-blind tire slip understeer—cutting pure Base Law error by `-33.6%` (`0.1330 L → 0.0883 L`). Conditional anti-windup **bounded integral CTE (`ki_ey`)** removes persistent slope/asymmetry offsets.

### 3.4 Layer 3 — History-Conditioned Scale-Invariant Residual RL (RMA + Asymmetric PPO)

#### A. Actor Observation Vector (Completely Dimensionless)
The Actor network receives two concatenated blocks (before fused `VecNormalize` stats inside ONNX):

1. **Current Dimensionless State Block (`44D`, Actor total `116D`, Critic total `144D`):**
   - Body-frame normalized pose error: `[ex/L, ey/L, cos(e_θ), sin(e_θ)]`
   - Normalized integral cross-track error: `integral_ey / L`
   - Normalized vehicle velocities & previous executed commands: `[v_obs/V, w_obs/Ω, v_prev/V, w_prev/Ω]`
   - Relative curvature & lookahead geometry (`0.35L, 0.85L, 1.50L`): `[κ(s*)·L, κ_max·L, lookahead_body_x/L, lookahead_body_y/L]`
   - Normalized Base Law output (so RL knows what Base is proposing): `[v_base/V, w_base/Ω]`
   - Normalized feasible wheel-velocity profile (`t, t+Δt, t+2Δt`): `[v_L_ref/V, v_R_ref/V]` (6D, directly inherited from `v2.0 MM2M` breakthrough!)
   - Boundary / clearance proximity normalized by `body_radius_m` or `arena_half / L`.
   - Sensor health / staleness indicator: `[cam_stale_flag, time_since_cam / T_c]`.

2. **Temporal History Context (`K = 12` steps = `0.6 s` @ `20 Hz`):**
   - Ring buffer of `12 × 6 = 72` raw history values:
     $$h_{t-i} = \left[\frac{v_{\text{cmd}}}{V},\; \frac{\omega_{\text{cmd}}}{\Omega},\; \frac{v_{\text{obs}}}{V},\; \frac{\omega_{\text{obs}}}{\Omega},\; \frac{e_y}{L},\; e_\theta\right]_{t-i}$$
   - Processed inside the **same exported ONNX Actor graph** via a lightweight 1D Temporal Conv / MLP Encoder producing an 8D–16D latent context embedding $z_t \approx \text{infer}(\text{mass, lag, slip, deadzone})$!
   - *Design Rule:* Keep the ONNX graph stateless (feed `obs_current + flattened_history` from Python/C++ ring buffer) OR export fixed-shape `[1, obs_dim + 72]` so `max |SB3 - ORT| < 1e-6` remains trivial to verify and latency stays `< 0.10 ms/step`.

#### B. Privileged Critic Observation (Training Only)
During PPO training, the **Asymmetric Value Critic** additionally receives ground-truth hidden parameters so value estimation is razor-sharp across wildly different AGVs:
- True normalized pose errors & velocities (without camera noise or delay)
- Privileged dynamics: `[L_norm, V_norm, mass_log_norm, tau_m / T_c, deadzone_norm, lat_slip_coeff, batt_factor, wheel_asym, cbf_active]`
- Latent target supervision (optional auxiliary loss supervising $z_t \to \text{privileged physics}$ as in **RMA Phase 1/2**!).

#### C. Authority-Scheduled Residual Fusion
Rather than a rigid `20%` (`±0.12 m/s, ±0.60 rad/s`) cap:
- Actor outputs $(\tilde{a}_v, \tilde{a}_\omega) \in [-1, 1]^2$.
- Nominal residual bounds: $\Delta v_{\max} = \alpha_v(s) \cdot V$, $\Delta \omega_{\max} = \alpha_\omega(s) \cdot \Omega$, where:
  - Straightaways ($|\tilde{\kappa}| < 0.2$ and $|e_y/L| < 0.05$): tighter authority ($\alpha_v \approx 0.20, \alpha_\omega \approx 0.20$) for silky smoothness.
  - Tight corners / high transient error ($|\tilde{\kappa}| \ge 0.8$): expanded authority ($\alpha_v \approx 0.35, \alpha_\omega \approx 0.40$) so RL can overcome severe understeer, heavy payload inertia, or tight $R < L/2$ apexes without fighting Base Law.

### 3.5 Layer 4 — Zero-Training Parallel Control Enhancer
*Directly ported from [SafeServo](https://github.com/justluan1/SafeServo) (`models/parallel_enhancer.py`) and upgraded to scale with `(L, V, Ω)`:*

**Mandatory Execution Order (Never Reorder!):**
1. **`SpatialILC`** (`s/L`-indexed bins, only for `closed=True` trajectories):
   - Noise deadzone scaled by sensor accuracy (`ilc_ey_deadzone = max(0.004, 0.02 * L)`), 2-bin phase-lead, circular 3-tap `[0.2, 0.6, 0.2]` smoothing.
2. **`OnlineSteeringGainCalibrator`** ($\hat{g}_\omega$):
   - Uses a `0.12` deadband around `1.0` so it stays dormant on nominal floors and **never fights `DOB`**.
   - Fast adaptation in first `8 s` (`gain_alpha_fast`), drops to ultra-slow (`gain_alpha_slow_ilc`) once `ILC` engages so the two loops never oscillate against each other.
3. **`CurvatureAdaptiveEMA`**:
   - Smooths straightaways, opens bandwidth to `1.0` at $|\tilde{\kappa}| > 0.4$ or $|e_y/L| > 0.07$.
   - **MUST execute BEFORE `Anti-Stiction`.**
4. **`InnerWheelAntiStiction`**:
   - Evaluates inner wheel speed $v_{\text{in}} = v - 0.5 L |\omega|$. When $|\omega| \ge 0.55\,\Omega$ and $|v_{\text{in}}| < v_{\text{stiction}}$, gently lifts $v$ to prevent inner-wheel static friction stall at tight apexes.

### 3.6 Layer 5 — Aegis Safety Shield (`Scale-Aware Predictive Cone CBF`)
*Always executes LAST before sending `(v_cmd, w_cmd)` to hardware.*

- Integrates predicted future stopping footprint along candidate arc `(v_cand, w_cand)` over braking horizon $T_{\text{brake}} = v / a_{\text{brake,eff}} + \tau_{\text{lag}}$ using exact `body_radius_m` and workspace/corridor signed-distance field (arena walls or dynamic obstacle keep-out zones).
- Dynamically derates $a_{\text{brake,eff}}$ when `OnlineSteeringGainCalibrator` detects a slippery floor ($\hat{g}_\omega < 0.85$) or sluggish response.
- Guarantees `OOB / Collision = 0%` regardless of RL residual, ILC table, or user reference curve.

---

## 4. Multi-Size, Multi-Payload & Multi-Floor Domain Randomization

To prevent the policy from overfitting to one vehicle size, PPO MUST sample across a unified dimensionless distribution every episode (plus mid-episode shifts!):

| Parameter | Mini-Robot End | Mid / Heavy AGV End | Mid-Episode Jump? |
| :--- | :---: | :---: | :---: |
| Wheelbase `L` [m] | `0.14` | `0.85` | Fixed per episode |
| Wheel Radius `R` [m] | `0.028` | `0.16` | Fixed per episode |
| Nominal Speed `v_nom` [m/s] | `0.22` | `2.00` | Smooth reference scaling |
| Mass / Inertia Scaling | `0.4 kg` | `80.0 kg` (0.7×–2.5× rated load) | **YES (`t ∈ [30%, 70%]` payload drop/load)** |
| Motor Lag Ratio $\tilde{\tau}_m = \tau_m / T_c$ | `0.05` (agile) | `0.65` (heavy sluggish hub) | Coupled to payload |
| Deadzone Ratio (`dz / v_max`) | `0.0` | `0.14` (carpet / gearbox drag) | Floor transitions |
| Lateral Slip `lat_slip_coeff` | `0.0` | `0.22` (wet/glossy tile understeer) | **YES (simulated floor patch transition)** |
| Wheel Asymmetry | `-0.10` | `+0.10` | Fixed per episode |
| Camera/Loc Delay (`delay / T_c`) | `0.05` | `0.35` + `250 ms` blackouts | Stochastic packet drops |

**Key Simulation Upgrade (`UniversalEnv`):**
In [SafeServo](https://github.com/justluan1/SafeServo), `_DiscreteWheelPlant` modeled a fixed 2nd-order DC motor for a single mini-robot. In `anyAGV`, `diffdrive_dynamics.py` generalizes the plant to a **parameterized 2nd-order electromechanical + lateral-tire-slip diff-drive dynamic model** (incorporating mass $m$, decoupled yaw inertia $I_z$, shifted CoM, floor slope grade, motor time constant $\tau_m$, torque/current saturation, Coulomb stiction, and asymmetric drag), while maintaining exact numerical parity with the mini-robot preset!

---

## 5. Reward Shaping & Training Playbook (Lessons Learned)

Preserve every proven breakthrough from [SafeServo](https://github.com/justluan1/SafeServo) (`v1.0 -> v2.0 MM2M -> v3.0`) and add `anyAGV v0.3.0` findings:

1. **Bounded / Zero-Ceiling Cost Shaping vs Pointwise Minimax (`MM2M`):**
   - Avoid unbounded positive survival bonuses that cause reward inflation and distort critic Q-values.
   - Use negative exponential/Huber tracking penalties + **pointwise worst-case penalty** on peak cross-track error (`P95` / `Max` focus), keeping gradient sensitivity even near zero (`wheel_ec_floor` + `w_track_wide`).
2. **Anti-Corner-Cutting Multiplier:**
   - Penalize inward cutting ($e_c \cdot \tilde{\kappa} < 0$) at `1.8×` to prevent RL from cheating trajectories by slicing corners.
3. **Ground-Frame Velocity & Yaw-Rate Matching (`v0.3.0`):**
   - Replaced kinematic wheel-speed matching `(v_L, v_R)` (which penalized compensating lateral tire slip) with ground-frame `(v_long, w_true)` matching plus multi-scale precision MM2M kernels (`σ = 0.020 / 0.065 L`) and dual-scale heading alignment (`σ_θ = 0.085 rad`).
4. **Action Smoothness (`du` penalty) + Velocity-Aware Regularization:**
   - Penalize `(Δu_res)` rates so heavy AGVs don't suffer gearbox chatter.
5. **Curriculum Staging:**
   - **Stage 1:** Nominal sizing across `L ∈ [0.15, 0.70] m`, analytical curves (`Circle, Butterfly, Rounded_Rect, Eight, Chicane`), zero spikes/blackouts, establish `Base + Residual + Critic` stability.
   - **Stage 2:** Expand to multi-payload jumps, high `lat_slip` floor patches, stiction, sensor delays & blackouts, plus procedural random curves.
   - **Stage 3 (`MM2M` Refinement):** Pointwise minimax + low learning rate (`3e-6 -> 1e-6`), **always running Critic Warmup** (`policy LR = 0` for initial iterations whenever reward weights or obs dims change!).

---

## 6. Performance Architecture: Python Orchestration + Rust/C++ Core (`aegis_core`)

Because multi-size, multi-payload Domain Randomization requires **50M–100M+ timesteps** and `PARETO` multi-scale sweeps, `anyAGV` splits cleanly into:

1. **Compiled High-Speed Core (`aegis_core/` — Rust via `PyO3`/`maturin` OR C++ via `pybind11`/`scikit-build-core`):**
   - `100 Hz` vehicle dynamics substep & wheel plant
   - `AKF` + heading spike rejection
   - `Windowed Spatial Projection s*`
   - `Aegis Predictive Cone CBF`
   - `Vectorized Batch Env Stepping` (enables 64–256 parallel envs on CPU at `5×–15×` Python speed!).
   - *Recommendation:* Choose **C++ (`pybind11`)** if sharing core geometry/CBF directly with ROS 2 C++ or ESP32; choose **Rust (`PyO3`)** if prioritizing zero-UB memory safety and clean cross-platform CI wheels. Decide cleanly in Phase 0 before writing `envs/`.

2. **Python Training, Analysis & Deployment Layer:**
   - Gymnasium wrapper, `RMA` Asymmetric Actor-Critic (`torch` / `sb3`), ONNX export & parity checks (`max |SB3 - ORT| < 1e-6`), `ParallelControlEnhancer`, benchmark suite, and hardware deployment CLI (`Serial` / `UDP` / `ROS 2`).

---

## 7. Current Repository Layout (`anyAGV v0.3.0`)

```text
anyAGV/
├── ARCHITECTURE.md               # This technical blueprint
├── CITATION.cff                  # Academic citation metadata (v0.3.0)
├── LICENSE                       # MIT License
├── README.md / README_VI.md      # Bilingual docs synced to v0.3.0
├── pyproject.toml                # Package & pytest config (v0.3.0)
├── requirements.txt              # Core Python dependencies (incl. onnx>=1.15.0)
├── .github/workflows/ci.yml      # Multi-OS CI (lint/hygiene, pytest matrix, 4-size ONNX smoke)
├── assets/                       # 220-dpi MATLAB/IEEE posters, Pareto, ablation, heatmap & demo GIF
├── configs/
│   ├── robots/                   # Presets: mini_robot_17cm.yaml, agv_40cm.yaml, heavy_70cm.yaml
│   └── train_universal.yaml      # 3-stage multi-size Domain Randomization curriculum
├── anyagv/
│   ├── robot_spec.py             # RobotSpec dataclass & Buckingham-Pi scaling utilities
│   ├── trajectories.py           # 13 analytical + procedural trajectory families (10 seen / 3 unseen)
│   ├── envs/
│   │   ├── diffdrive_dynamics.py # Mass, inertia, CoM, slope, lag, slip, deadzone plant
│   │   └── universal_env.py      # Gym env (116D zero-leak Actor / 144D privileged Critic)
│   ├── control/
│   │   ├── physics_base.py       # Spatially-anchored Backstepping + VisDOB + IntCTE + hill-hold
│   │   ├── classical_baselines.py# Scale-invariant Kanayama, Backstepping, Adaptive SMC, NMPC (H=8)
│   │   ├── parallel_enhancer.py  # Scale-normalized 4-layer zero-training enhancer
│   │   ├── aegis_cbf.py          # Scale-aware Predictive Cone CBF + 2nd-order jerk limiter
│   │   └── onnx_controller.py    # Unified 20 Hz runtime wrapper (warm-start history + ONNX)
│   ├── hardware/
│   │   └── auto_id.py            # 3-5s startup Auto-ID + IMC adaptive wheel PI+FF controller
│   └── training/
│       ├── rma_policy.py         # Asymmetric Actor (1D-CNN HistoryEncoder) + Privileged Critic
│       ├── train_ppo.py          # Checkpoint-gated curriculum PPO trainer w/ auto-abort
│       ├── eval_stage1.py        # 4-size / 13-trajectory deterministic evaluator
│       └── export_onnx.py        # Fused VecNormalize + 1D-CNN + Actor ONNX exporter & parity check
├── models/                       # Released 339.1 KB ONNX weights & model card (README_MODELS.md)
├── scripts/
│   ├── train_ablation_baselines.py    # Real trained Gap-1 ablations (No-RMA / No-Buckingham)
│   ├── eval_benchmarks_and_ablation.py# 13x4 classical + ablation benchmark runner
│   ├── plot_publication_figures.py    # 220-dpi MATLAB/Simulink/IEEE publication figure suite
│   └── render_stage2_videos.py        # 2x2 MP4/GIF & 4x4 poster renderer
└── tests/                        # 31 pytest tests (Gate 0-3, Sim-to-Real audits, spatial sync, ONNX parity)
```

---

## 8. Phased Implementation Roadmap & Acceptance Gates

Agents executing this project MUST progress sequentially and pass each gate before advancing:

- **Phase 0 — Core Specification & Pure-Math Foundation**
  - Implement `RobotSpec`, dimensionless scaling helpers, `physics_base.py`, `aegis_cbf.py`, and `parallel_enhancer.py`.
  - **Gate 0 (`PASS`):** Verify exact regression parity when instantiated with `mini_robot_17cm.yaml` vs [SafeServo](https://github.com/justluan1/SafeServo) Base Law (`< 1e-4`), and verify mathematical **Scale-Invariance Test** (scaling `L`, `v_max`, and trajectory by `3.0×` yields identical normalized actions without RL!).

- **Phase 1 — Multi-Size & Dynamic Payload Simulation Environment**
  - Implement `diffdrive_dynamics.py` (mass/inertia/lateral-slip/deadzone) and `universal_env.py` with `K=12` temporal history buffer + privileged critic obs.
  - **Gate 1:** Step latency target met (pure Python or compiled `aegis_core`); `CBF` achieves `0/32 OOB` across random `L ∈ [0.14, 0.85] m` wall-rush tests.

- **Phase 2 — RMA Asymmetric PPO Training & ONNX Export**
  - Train Stage 1–3 curriculum with multi-size, mid-run payload jumps, and slippery-tile patches. Export deterministic fused `VecNormalize + HistoryEncoder + Actor` ONNX.
  - **Gate 2:** `max |SB3 - ORT| < 1e-6`; across unseen trajectories on **4 unseen robot scales (`L = 0.15, 0.30, 0.50, 0.75 m`)**, mean dimensionless error `< 0.06 * L`, `OOB = 0%`.

- **Phase 3 — Inner-Loop Auto-ID & Hardware Bridge**
  - Implement `auto_id.py` (deadzone/gain/lag estimation + IMC PI tuning) and hardware bridges (`Serial STARTVW`, `UDP`, `ROS 2 /cmd_vel` + `/odom`).
  - **Gate 3:** Simulated unknown motors (gain varied `4×`, lag `3×`, deadzone `0–15%`) auto-calibrated within `5 s` in closed loop without manual tuning and with zero oscillation.

- **Phase 4 — Cross-Size Stress Benchmark & Open-Source Packaging (`v0.2.0`–`v0.3.0 PASS`)**
  - Ran full 13-trajectory × 4-size stress benchmark (`Kanayama`, `Backstepping`, `Adaptive SMC`, `NMPC H=8`, `Base Law`, `anyAGV v0.3.0`), real trained Gap-1 ablations (`No-RMA`, `No-Buckingham`), dual-seed verification (`0/104 OOB`), 220-dpi IEEE/MATLAB visuals, green Linux/Windows CI, and bilingual docs.

---

## 9. Critical Engineering Rules for Future AI Agents

1. **Never break unit homogeneity:** Every observation fed to the RL Actor and every reward geometric term MUST be normalized by `(L, V, Ω, T_c)`. No magic meter/radian thresholds inside Actor code.
2. **Keep Critic-only variables strictly out of Actor deployment:** Privileged parameters (`mass`, `lat_slip`, `deadzone`, true unnoised pose) may only enter `obs_critic`.
3. **Preserve `ParallelControlEnhancer` ordering:** `SpatialILC` → `OnlineSteeringGainCalibrator (w/ deadband)` → `CurvatureAdaptiveEMA` → `InnerWheelAntiStiction` → `Aegis CBF`. **Never** place EMA after Anti-Stiction, and **never** bypass CBF.
4. **Always run Critic Warmup** when resuming checkpoints after changing reward weights, authority bounds, or observation spaces.
5. **Verify ONNX parity (`< 1e-6`)** and exact headless CI compatibility before claiming any milestone complete.
