# anyAGV (`v0.3.0`)

[![CI](https://github.com/justluan1/anyAGV/actions/workflows/ci.yml/badge.svg)](https://github.com/justluan1/anyAGV/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> Language: **English** | [Tiếng Việt](README_VI.md)

> **Core Question:** *How do you deploy a single `339 KB` control policy from a `1 kg` (`17 cm`) mini-robot to a `160 kg` (`1.0 m`) industrial AGV zero-shot — without retraining, manual PID tuning, or losing safety?*

**Scale-Invariant Physics-Informed Residual RL & Aegis Safety-Shielded Control for Any Differential-Drive AGV.**  
Generalized multi-scale successor to [SafeServo](https://github.com/justluan1/SafeServo) (`v3.0`, formerly `mobile_robot_tracking_rl`), replacing fixed single-robot parameters with a **Buckingham-$\Pi$ dimensionless control & RL architecture** so a **single `339 KB` ONNX policy** runs plug-and-play from **`17 cm` (`1 kg`) mini-robots up to `1.0 m` (`160 kg`) industrial AGVs** (zero-shot scale extrapolation) across **13 trajectory families (including 3 completely unseen zero-shot shapes)** under floor slip, sudden mid-run payload jumps, `4°` slopes, and `150–300 ms` sensor blackouts—with **`0/104 OOB`** across two independent stress-seed suites (`base_seed=2026` & `3000`).

![anyAGV Stage-2 4-Size Demo](assets/anyagv_stage2_demo.gif)

---

## What Is New in `v0.3.0` (Visual-Inertial Slip DOB, Multi-Scale Slip Reward & Publication Figures)

1. **Visual-Inertial Slip DOB & Bounded Integral CTE ([physics_base.py](anyagv/control/physics_base.py)):**
   - Fused spike-rejected visual angular velocity `d(θ_obs)/dt` into the Buckingham-$\Pi$ delay-matched DOB (100% zero privileged data), exposing encoder-blind tire slip understeer and cutting pure **Base Law** error by **`-33.6%`** (`0.1330 L → 0.0883 L`, beating `Adaptive SMC` `0.1138 L` before RL even engages).
   - Added bounded conditional anti-windup integral CTE (`ki_ey`) and decoupled terminal reverse hill-hold (`dist_fade`) from RL residual fade (`min(dist_goal, s_rem)`).
2. **Ground-Frame Slip-Aware Reward & Startup Consistency ([universal_env.py](anyagv/envs/universal_env.py), [onnx_controller.py](anyagv/control/onnx_controller.py)):**
   - Replaced kinematic wheel-speed matching `(v_l, v_r)` (which penalized RL for compensating lateral tire slip) with ground-frame `(v_long, w_true)` matching, multi-scale precision MM2M kernels (`σ = 0.020 / 0.065 L`), and dual-scale heading alignment (`σ_θ = 0.085 rad`).
   - Fixed `t=0` startup transients: warm-initialized history buffer, synced `core.prev_cmd = (v0, w0)`, and held `w_nom_filt` during the first 2 ticks (`len(w_cmd_delay_q) < 2`), driving **`0/104 OOB`** across both independent seed suites (`seed=2026`: **`0.0211 L`**, Unseen **`0.0198 L`**, `Head 0.056 rad`; `seed=3000`: **`0.0352 L`**, Unseen **`0.0254 L`**, `1.0 m [0-shot] 0.0170 L`).
3. **Publication-Grade MATLAB / Simulink / IEEE Visual Suite ([plot_publication_figures.py](scripts/plot_publication_figures.py)):**
   - Redesigned all 220-dpi figures with auto-zoomed tight 2D paths, faint remaining-loop context, active black dashed `Ref` strictly on top (`zorder=6`), unified horizontal legends, merged event shading, and a new **13-trajectory × 6-controller heatmap**.

---

## Architecture Overview

```mermaid
flowchart LR
    SPEC["RobotSpec (L, V, Ω, T_c)<br/>Buckingham-Π Scaling Basis"] --> BASE["Layer 2: Spatially-Anchored Physics Base<br/>Midpoint Backstepping + Governed w_ff + dκ/ds + DOB"]
    SENS["Localization + Encoders<br/>(Noise, Delay/Jitter, Burst Blackouts)"] --> OBS["44D Current Obs + 12×6 History<br/>(116D Zero-Leak Actor Input)"]
    OBS --> ONNX["Layer 3: Fused RMA Actor (ONNX)<br/>VecNorm + 1D-CNN (z_t) + MLP → [a_v, a_ω]"]
    BASE --> FUSE["Authority-Scheduled Fusion<br/>20% Straight → 35–40% Corner + Dock/Pivot Fade"]
    ONNX --> FUSE
    FUSE --> ENH["Layer 4: 4-Layer Parallel Enhancer<br/>ILC → GainCal → Adaptive EMA → Anti-Stiction"]
    ENH --> CBF["Layer 5: Aegis Analytical Cone CBF<br/>+ 2nd-Order Jerk Limiter (Emergency Bypass)"]
    CBF -->|"(v_cmd, ω_cmd)"| INNER["Layer 0: Startup Auto-ID (3–5s)<br/>+ IMC Adaptive Wheel PI+FF"]
```

For full mathematical derivations, scaling laws, and phased acceptance gates, see [`ARCHITECTURE.md`](ARCHITECTURE.md).

### Core Mathematical Formulation

1. **Buckingham-Π Dimensionless Scaling Basis (`robot_spec.py`):**

```math
L = L_{\text{track}}, \quad V = v_{\max}, \quad T_c = \frac{L}{V}, \quad \Omega = \min\!\left(\omega_{\max},\; \frac{2V}{L}\right)
```

```math
\tilde{e}_x = \frac{e_x}{L}, \quad \tilde{e}_y = \frac{e_y}{L}, \quad \tilde{\kappa} = \kappa L, \quad \tilde{\tau}_m = \frac{\tau_m}{T_c}, \quad \tilde{v} = \frac{v}{V}, \quad \tilde{\omega} = \frac{\omega}{\Omega}
```

   *Key invariant:* $|\tilde{\kappa}| = 2$ always corresponds to pivoting around the inner wheel ($v_{\text{in}} = 0$), independent of chassis size (`17 cm` or `1.0 m`), where $L_{\text{track}}$ is `axle_track_m`.

2. **Visual-Inertial Delay-Matched Slip DOB (`physics_base.py`):**

```math
\omega_{\text{meas}} = (1 - \beta)\,\omega_{\text{odom}} + \beta\,\omega_{\text{cam,LPF}}, \qquad \hat{d}_\omega \leftarrow \mathrm{clip}\!\left(\hat{d}_\omega + \gamma_{\text{dob}}\big(k_{\text{dob}}(\omega_{\text{meas}} - \hat{\omega}_{\text{nom}}) - \hat{d}_\omega\big),\; \pm 0.28\,\Omega\right)
```

   Fuses spike-rejected visual heading rate $\omega_{\text{cam}} = \mathrm{wrap}(\Delta\theta_{\text{obs}})/\Delta t$ with encoder rates to expose encoder-blind tire slip understeer (zero privileged inputs).

3. **Aegis Analytical Braking-Cone CBF (`aegis_cbf.py`):**

```math
d_{\text{safe}}(v) = m_{\text{wall}} + \frac{v^2}{2\,a_{\text{brake,eff}}}, \qquad v_{\text{lim}}(d_{\text{cl}}) = \sqrt{2\,(0.667\,a_{\text{brake,eff}})\,\max\!\left(0,\; d_{\text{cl}} - m_{\text{wall}} - p_{\text{pad}}\right)}
```

   with slip-derated deceleration $a_{\text{brake,eff}}$ and `O(1)` closed-form projection (no QP solver, `< 0.02 ms/step`, `0/104 OOB`).

---

## Benchmark & Ablation Suite (`13` Trajectories × `4` Scales = `52` Stage-2 Stress Episodes)

Reproducible via `python scripts/eval_benchmarks_and_ablation.py`. Every controller is evaluated under **identical Stage-2 Heavy Stress seeds** (`mass ∈ [0.70, 2.10]×`, `inertia ∈ [0.65, 2.40]×`, `lat_slip ≤ 16%`, `deadzone ≤ 10%`, `CoM ∈ ±0.12 L`, `slope ≤ 4°`, `odom_slip_blend ≤ 70%`, `cam/cmd delay + 10% jitter`, `30%` burst blackouts `150–300 ms`, `50%` payload jumps, `50%` slip patches) with identical `AegisSafetyShield` & 2nd-order jerk limiting.

> **Double Zero-Shot Evaluation:** Training uses `L ∈ [0.14, 0.85] m` on `10` trajectory families. Both the **`1.0 m` (`160 kg`) industrial AGV** and the **`3` trajectories marked `*` (`rose3`, `lissajous_2_3`, `star_petal`)** are strictly **unseen zero-shot** tests.

### 1. Classical Controllers vs `anyAGV v0.3.0` (RMSE / Max in multiples of `L`, `base_seed=3000`)

![Classical Controllers vs anyAGV v0.3.0](assets/benchmark_classical_vs_anyagv.png)
![Per-Trajectory Heatmap Matrix](assets/benchmark_per_trajectory_heatmap.png)

| Trajectory (`*` = Unseen Zero-Shot) | `Kanayama` | `Backstepping` | `Adaptive SMC` | `NMPC (H=8)` | `Base Law` | **`anyAGV v0.3.0`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `circle` | `0.318` (`0.49`) | `0.286` (`0.46`) | `0.103` (`0.32`) | `0.157` (`0.30`) | `0.111` (`0.27`) | **`0.019`** (**`0.08`**) |
| `eight` | `0.126` (`0.35`) | `0.109` (`0.29`) | `0.091` (`0.26`) | `0.154` (`0.60`) | `0.096` (`0.25`) | **`0.018`** (**`0.06`**) |
| `rose3`* | `0.144` (`0.36`) | `0.133` (`0.34`) | `0.065` (`0.25`) | `0.221` (`0.96`) | `0.070` (`0.24`) | **`0.016`** (**`0.07`**) |
| `butterfly` | `0.109` (`0.29`) | `0.089` (`0.22`) | `0.084` (`0.27`) | `0.072` (`0.32`) | `0.056` (`0.17`) | **`0.016`** (**`0.05`**) |
| `rounded_rect` | `0.116` (`0.31`) | `0.119` (`0.25`) | `0.172` (`0.78`) | `0.198` (`0.89`) | `0.094` (`0.40`) | **`0.024`** (**`0.15`**) |
| `lissajous_2_3`* | `0.205` (`0.49`) | `0.180` (`0.45`) | `0.103` (`0.28`) | `0.099` (`0.25`) | `0.101` (`0.32`) | **`0.036`** (**`0.18`**) |
| `spiral_smooth` | `0.111` (`0.27`) | `0.104` (`0.27`) | `0.058` (`0.20`) | `0.052` (`0.15`) | `0.069` (`0.28`) | **`0.013`** (**`0.04`**) |
| `fourier_blob` | `0.276` (`0.51`) | `0.251` (`0.47`) | `0.116` (`0.36`) | `0.096` (`0.21`) | `0.055` (`0.16`) | **`0.024`** (**`0.08`**) |
| `random_polygon` | `0.137` (`0.31`) | `0.129` (`0.28`) | `0.164` (`0.59`) | `0.132` (`0.58`) | `0.084` (`0.25`) | **`0.025`** (**`0.09`**) |
| `clothoid_spiral` | `0.268` (`0.61`) | `0.249` (`0.59`) | `0.130` (`0.38`) | `0.150` (`0.38`) | `0.110` (`0.25`) | **`0.022`** (**`0.10`**) |
| `chicane_slalom` | `0.142` (`0.28`) | `0.135` (`0.26`) | `0.086` (`0.38`) | `0.085` (`0.20`) | `0.074` (`0.24`) | **`0.015`** (**`0.05`**) |
| `star_petal`* | `0.109` (`0.30`) | `0.093` (`0.26`) | `0.109` (`0.29`) | `0.138` (`0.55`) | `0.069` (`0.24`) | **`0.019`** (**`0.08`**) |
| `open_point_to_point` | `0.226` (`0.57`) | `0.198` (`0.52`) | `0.134` (`0.33`) | `0.136` (`0.47`) | `0.124` (`0.34`) | **`0.103`** (**`0.36`**) |
| **Seen (10 trajs) RMSE** | `0.1982 L` | `0.1805 L` | `0.1190 L` | `0.1304 L` | `0.0902 L` | **`0.0376 L`** (`-58.3%` vs VisDOB Base) |
| **Unseen (3 zero-shot) RMSE** | `0.1577 L` | `0.1399 L` | `0.0944 L` | `0.1608 L` | `0.0813 L` | **`0.0254 L`** (`-68.8%` vs VisDOB Base) |
| **All 13 Trajectories RMSE** | `0.1896 L` | `0.1720 L` | `0.1138 L` | `0.1380 L` | `0.0883 L` | **`0.0352 L`** (`3.2×–5.4×` lower) |
| **Heading RMSE / Speed / OOB** | `0.130 / 0.971 / 0/52` | `0.100 / 0.983 / 0/52` | `0.146 / 1.184 / 0/52` | `0.130 / 0.898 / 0/52` | `0.116 / 0.985 / 0/52` | **`0.063 / 0.815 / 0/52`** |
| **Compute Latency (1 CPU core)** | `0.0301 ms` | `0.0334 ms` | `0.0333 ms` | `2.4058 ms` | `0.0011 ms` | **`0.0561 ms`** *(pure ONNX; `0.1264 ms` e2e)* |

> **Dual-Seed Verification (`0/104 OOB`):** On the held-out `base_seed=2026` suite (52 Stress episodes), `anyAGV v0.3.0` achieves **`0.0211 L` All-13**, **`0.0198 L` Unseen Zero-Shot**, **`0.056 rad` Heading RMSE**, and **`0.0153–0.0160 L`** on Stage-1 Nominal. Across `seed=3000`, `12/13` continuous trajectories achieve **`0.0129–0.0363 L`** (**`4.0×–5.8×`** lower than the best classical controller), with one `17 cm` `open_point_to_point` downhill-ramp episode (`3.3°`) dominating the `open_point_to_point` mean.

### 2. Scientific Ablation Study (Buckingham-$\Pi$ + RMA Synergy & 4-Layer Enhancer)

![Scientific Ablation Study](assets/ablation_study_summary.png)

#### A. Real Trained Gap-1 Ablation (`13` Trajectories × `4` Scales, Stage-2 Stress, `base_seed=3000`)
Both ablation baselines are trained end-to-end on the same Stage-1 + Stage-2 multi-trajectory curriculum (`scripts/train_ablation_baselines.py`):

| Variant | All-13 `cte/L` | Seen-10 `cte/L` | Unseen-3 `cte/L` | `17 cm` | `40 cm` | `70 cm` | **`1.0 m` [0-shot]** | Heading | `OOB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Law** (`v0.3.0` VisDOB + IntCTE) | `0.0883` | `0.0902` | `0.0813` | `0.1061` | `0.0786` | `0.0839` | `0.0817` | `0.116` | `0/52` |
| **No-RMA (Pure Buckingham-$\Pi$)** *(72D history zeroed)* | `0.0426` | `0.0434` | `0.0402` | **`0.0518`** | `0.0487` | `0.0381` | `0.0277` | `0.090` | `0/52` |
| **No-Buckingham (Raw Units RMA)** *(m, m/s, rad/s)* | `0.0526` | `0.0537` | `0.0490` | `0.0792` | `0.0422` | `0.0309` | `0.0455` | `0.100` | `0/52` |
| **`anyAGV v0.3.0` Full** (`Buck-Pi + RMA 1D-CNN`) | **`0.0352`** | **`0.0376`** | **`0.0254`** | `0.0574` | **`0.0311`** | **`0.0201`** | **`0.0170`** (`17.0 mm`) | **`0.063`** | **`0/52`** |

- **Key Takeaway:** Combining Buckingham-$\Pi$ dimensionless scaling with 1D-CNN RMA achieves **`0.0170 L` (`17.0 mm`)** zero-shot on a `160 kg` `1.0 m` AGV (**2.7× better** than `No-Buckingham` `0.0455 L` and **1.6× better** than `No-RMA` `0.0277 L`) and cuts Unseen-3 zero-shot shape error to **`0.0254 L`** (`seed=3000`) / **`0.0198 L`** (`seed=2026`).

#### B. Modular 4-Layer Parallel Enhancer Ablation (on `anyAGV v0.3.0`, 15 s Stress Episodes)

| Variant (`OOB = 0/52` across all) | All-13 `cte/L` | Seen-10 `cte/L` | Unseen-3 Zero-Shot `cte/L` | Heading RMSE |
| :--- | :---: | :---: | :---: | :---: |
| `v0.3.0` Base + ONNX | **`0.0352`** | `0.0376` | **`0.0254`** | `0.063` |
| `+SpatialILC` *(closed multi-lap memory)* | **`0.0352`** | `0.0376` | **`0.0254`** | `0.063` |
| `+GainCal` *(online steering-gain cal)* | `0.0365` | `0.0390` | `0.0263` | `0.063` |
| `+AdaptiveEMA` *(curvature-adaptive filter)* | `0.0359` | `0.0380` | `0.0279` | **`0.061`** |
| `+AntiStiction` *(inner-wheel deadzone lift)* | `0.0354` | `0.0379` | `0.0255` | `0.063` |
| `Full +4L Enhancer` | `0.0356` | **`0.0373`** | `0.0288` | `0.064` |

### 3. Head-to-Head Disturbance Regime & Dual-Seed Benchmark (`6` Controllers × `104` Stress Episodes)

Reproducible via [`scripts/eval_regime_benchmark.py`](scripts/eval_regime_benchmark.py) (`~3.5 min CPU`). All 6 controllers run on identical Stage-2 Heavy Stress episodes (`13 trajs × 4 sizes × 2 seeds [2026 & 3000] = 104 eps`, `31,200` steps/controller) with identical `AegisSafetyShield`. Values report **`RMSE% L` (`P95% L`)** — lower is better.

![Head-to-Head Disturbance Regime and Cross-Scale Benchmark](assets/fig_size_and_regime_breakdown.png)

| Slice / Disturbance Regime | `Kanayama` | `Backstepping` | `Adaptive SMC` | `NMPC (H=8)` | `Base Law` | **`anyAGV v0.3.0`** | Gain vs Classical |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Seen` (`10` trajs, `n=24,000`) | `18.07` (`37.27`) | `16.60` (`33.32`) | `11.13` (`23.44`) | `12.93` (`23.88`) | `8.81` (`18.93`) | **`3.05`** (**`4.92`**) | `3.6×–5.9×` |
| `Unseen [0-shot]` (`3` trajs, `n=7,200`) | `14.54` (`32.25`) | `13.07` (`30.37`) | `8.76` (`18.86`) | `14.37` (`28.29`) | `7.69` (`15.64`) | **`2.27`** (**`4.52`**) | `3.9×–6.4×` |
| `Clean Straight`* (`n≈1,285`) | `17.59` (`33.85`) | `16.32` (`38.36`) | `11.09` (`27.72`) | `14.66` (`40.82`) | `9.28` (`21.47`) | **`7.27`** (**`11.08`**) | `1.5×–2.4×` |
| `Clean Corner` (`n≈19,149`) | `15.33` (`32.31`) | `13.77` (`28.76`) | `9.25` (`20.35`) | `10.99` (`21.31`) | `7.87` (`17.91`) | **`2.07`** (**`4.06`**) | `4.5×–7.4×` |
| `Slip Patch` (`n=3,360`) | `22.07` (`43.20`) | `20.68` (`40.95`) | `14.86` (`28.54`) | `15.17` (`33.57`) | `11.36` (`21.98`) | **`4.49`** (**`8.28`**) | `3.3×–4.9×` |
| `Payload Jump` (`n=6,613`) | `19.82` (`37.23`) | `18.41` (`33.68`) | `11.67` (`22.76`) | `17.47` (`38.12`) | `8.61` (`18.77`) | **`2.33`** (**`5.15`**) | **`5.0×–8.5×`** |
| `Cam Blackout` (`150–300 ms`, `n=793`) | `17.30` (`36.77`) | `15.82` (`33.14`) | `10.81` (`23.00`) | `12.74` (`22.47`) | `9.03` (`19.04`) | **`2.93`** (**`5.02`**) | `3.7×–5.9×` |
| `High Delay` (`≥ 100 ms`†, `n=8,400`) | `17.91` (`39.42`) | `16.40` (`37.93`) | `12.39` (`25.43`) | `11.30` (`24.43`) | `8.99` (`20.05`) | **`2.05`** (**`4.37`**) | **`5.5×–8.7×`** |
| `17 cm` (`1 kg`, `n=7,800`) | `17.16` (`38.35`) | `15.37` (`34.49`) | `9.47` (`20.23`) | `8.12` (`14.69`) | `10.08` (`21.08`) | **`4.44`** (**`6.76`**) | `1.8×–3.9×` |
| `40 cm` (`18 kg`, `n=7,800`) | `17.37` (`33.47`) | `15.46` (`29.99`) | `10.19` (`21.13`) | `11.21` (`22.32`) | `7.99` (`18.32`) | **`2.74`** (**`6.43`**) | `3.7×–6.3×` |
| `70 cm` (`75 kg`, `n=7,800`) | `19.07` (`41.56`) | `17.77` (`38.91`) | `13.27` (`26.16`) | `19.34` (`46.48`) | `8.11` (`18.38`) | **`1.91`** (**`3.95`**) | **`6.9×–10.1×`** |
| **`1.0 m` (`160 kg`) `[0-shot]`** (`n=7,800`) | `15.49` (`30.58`) | `14.65` (`28.12`) | `9.09` (`20.23`) | `11.81` (`22.40`) | `7.88` (`16.94`) | **`1.60`** (**`3.30`**) | **`5.7×–9.7×`** |
| `seed=2026` (`52` eps, `n=15,600`) | `15.51` (`29.94`) | `14.38` (`27.98`) | `9.83` (`20.75`) | `12.73` (`23.22`) | `8.29` (`18.77`) | **`2.08`** (**`4.41`**) | `4.7×–7.5×` |
| `seed=3000` (`52` eps, `n=15,600`) | `18.96` (`41.01`) | `17.20` (`37.40`) | `11.38` (`23.85`) | `13.80` (`26.05`) | `8.83` (`19.06`) | **`3.52`** (**`5.46`**) | `3.2×–5.4×` |
| **`Overall` (`104` eps, `n=31,200`)** | **`17.32`** (`35.76`) | **`15.85`** (`32.39`) | **`10.63`** (`22.53`) | **`13.28`** (`25.16`) | **`8.56`** (`18.83`) | **`2.89`** (**`4.80`**) | **`3.7×–6.0×`** (`3.0×` vs Base) |
| **Heading RMSE (`rad`) / `OOB`** | `0.129 / 0/104` | `0.097 / 0/104` | `0.147 / 0/104` | `0.128 / 0/104` | `0.123 / 0/104` | **`0.060 / 0/104`** | `1.6×–2.5×` |

> **Partition & Diagnostic Notes:** `Clean Straight + Clean Corner + Slip Patch + Payload Jump + Cam Blackout = 31,200` mutually exclusive steps per controller (`n≈` reflects minor path-dependent curvature transitions across controllers); `†` `High Delay` overlaps steps where camera delay is `≥ 2` ticks (`100 ms`).  
> `*` **Honest Outlier Note (`Clean Straight`):** The unfiltered `7.27% L` figure (`n=1,285`) is skewed by a single `seed=3000` `17 cm` `open_point_to_point` downhill-ramp episode (`172` steps at `18.96% L`); excluding `open_point_to_point`, the remaining `1,018` straight steps average **`2.36% L`**. On the unseen `1.0 m` (`160 kg`) AGV, `anyAGV v0.3.0` reaches **`1.60% L` (`16.0 mm`)** — **`9.7×`** better than `Kanayama`, **`7.4×`** better than `NMPC (H=8)`, and **`5.7×`** better than `Adaptive SMC`.

### 4. Trajectory, `x(t)/y(t)` & CTE Time Series (MATLAB / Simulink Style, `220 dpi`)

![Unseen & Diverse Trajectories Summary](assets/stage2_v2_unseen_diverse_summary.png)
![Figure-Eight Stress Summary](assets/stage2_4size_eight_summary.png)
![Multi-Trajectory Stress Summary](assets/stage2_4size_multi_traj_summary.png)

### 5. ONNX Runtime Verification (`models/anyagv_stage2_3m.onnx`)

- **Interface:** `raw_obs` (`116D` float32, fused `VecNormalize` + `1D-CNN` + `Actor` + `[-1, 1]` clamp) → `residual_action` (`2D` float32)
- **File size:** `339.1 KB` (see [`models/README_MODELS.md`](models/README_MODELS.md))
- **Parity `max |SB3 - ORT|`:** **`7.75e-07`** (`< 1e-5`)
- **Single-thread CPU latency:** **`0.0561 ms/step`** pure ONNX (**`17.83 kHz`**, **`43×` faster** than `NMPC H=8`; `0.1264 ms/step` end-to-end Python loop)

---

## Directory Structure

```text
anyAGV/
├── .github/workflows/       # Multi-OS CI (ruff/compile/hygiene, pytest matrix, 4-size ONNX smoke)
├── assets/                  # MATLAB/Simulink demo GIF, 4x4 tracking posters & benchmark/ablation charts
├── configs/
│   ├── robots/              # Presets: mini_robot_17cm.yaml, agv_40cm.yaml, heavy_70cm.yaml
│   └── train_universal.yaml # 3-stage multi-scale Domain Randomization curriculum
├── anyagv/
│   ├── robot_spec.py        # RobotSpec dataclass & Buckingham-Pi dimensionless scaling basis
│   ├── trajectories.py      # 13 scale-parameterized analytical & procedural trajectory families
│   ├── control/             # PhysicsBaseCore, Classical Baselines (Kanayama/BS/SMC/NMPC), AegisCBF, ParallelEnhancer, ONNX
│   ├── envs/                # MultiScaleDiffDrivePlant (mass/Iz/CoM/slope/slip) & AnyAGVEnv (116D/144D)
│   ├── hardware/            # 3-5s Startup Auto-ID & IMC Adaptive Wheel PI+FF controller
│   └── training/            # RMA Asymmetric PPO, checkpoint-gated trainer, 4-size/13-traj eval, ONNX exporter
├── models/                  # Released single-file ONNX policies (~339 KB) & model card
├── scripts/                 # Classical benchmark & ablation runner, ablation trainer, MATLAB video/GIF renderer
├── tests/                   # 31 pytest cases (Gate 0–3, Sim-to-Real audits, spatial sync, ONNX parity)
├── ARCHITECTURE.md          # Complete 5-layer technical blueprint & acceptance gates
├── CITATION.cff             # Citation metadata
├── LICENSE                  # MIT License
├── pyproject.toml           # Package & pytest configuration
└── requirements.txt         # Core Python dependencies
```

---

## Quickstart & Reproducing Benchmarks

```bash
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt

# 1. Run full test suite (31 tests: Gate 0 Buckingham-Pi, Gate 1 CBF, Gate 3 Auto-ID, spatial sync, ONNX parity)
pytest tests/ -v

# 2. Evaluate all 13 trajectories (10 seen + 3 unseen zero-shot) across 4 AGV scales
python -m anyagv.training.eval_stage1 --stage stage2_payload_slip_stress --all-trajs --baseline --out outputs/baseline_13trajs.json

# 3. Reproduce Classical Controllers vs anyAGV v0.3.0 & Ablation Benchmarks (~2 min CPU)
python scripts/eval_benchmarks_and_ablation.py --onnx models/anyagv_stage2_3m.onnx
# 3b. Reproduce 104-episode 6-controller Disturbance Regime Master Table & Chart (~3.5 min CPU)
python scripts/eval_regime_benchmark.py --onnx models/anyagv_stage2_3m.onnx
# (Optional: retrain Gap-1 ablation baselines from scratch)
python scripts/train_ablation_baselines.py --mode both --stage1-steps 400000 --stage2-steps 800000

# 4. Generate all 220-dpi IEEE/MATLAB publication figures (posters, Pareto, ablation, heatmap)
python scripts/plot_publication_figures.py --onnx models/anyagv_stage2_3m.onnx

# 5. Render 2x2 MATLAB/Simulink comparison MP4 videos & GIF (optional: pip install opencv-python pillow)
python scripts/render_stage2_videos.py --onnx models/anyagv_stage2_3m.onnx
```

### Minimal Python ONNX Inference Snippet

```python
from anyagv.control.onnx_controller import AnyAGVOnnxController
from anyagv.robot_spec import RobotSpec
from anyagv.trajectories import ReferenceTrajectory, TrajectorySpec

# Swap RobotSpec.mini_robot_17cm() / agv_40cm() / heavy_70cm() with the EXACT SAME ONNX file
spec = RobotSpec.heavy_70cm()
ctrl = AnyAGVOnnxController(spec, onnx_path="models/anyagv_stage2_3m.onnx")
traj = ReferenceTrajectory(TrajectorySpec.from_robot(spec, traj_type="lissajous_2_3", rel_scale=0.55, rel_speed=0.60))

x, y, theta, v_obs, w_obs = traj.query(0.0)
v_cmd, w_cmd = ctrl.step(x, y, theta, v_obs, w_obs, traj, cam_stale=False)
```

---

## Roadmap (`v0.4.0`)

- **From-Scratch Stage-1 → Stage-2 on `v0.3.0` VisDOB Core:** Fresh end-to-end retrain on the Visual-Inertial DOB + warm-start `prev_cmd` core to push governed speed back to `≥ 0.90 × v_gov` while keeping `< 0.020 L` CTE.
- **Stage 3 (`stage3_mm2m_refinement`):** Full `1.0 m` training distribution, `6°` ramps, `22%` lateral slip, and active steep-slope station-hold refinement.
- **Hardware Deployment Layer (Group B):** Dynamic obstacle & keep-out zone hooks in `AegisSafetyShield`, watchdog timeout + ONNX inference-budget fallback, and ROS 2 / Serial / UDP hardware bridges.

---

## License

Released under the [MIT License](LICENSE).
