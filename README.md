# anyAGV (`v0.2.0`)

[![CI](https://github.com/justluan1/anyAGV/actions/workflows/ci.yml/badge.svg)](https://github.com/justluan1/anyAGV/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> Language: **English** | [Tiếng Việt](README_VI.md)

**Scale-Invariant Physics-Informed Residual RL & Aegis Safety-Shielded Control for Any Differential-Drive AGV.**  
Generalized multi-scale successor to [mobile_robot_tracking_rl](https://github.com/justluan1/mobile_robot_tracking_rl) (`v3.0`), replacing fixed single-robot parameters with a **Buckingham-$\Pi$ dimensionless control & RL architecture** so a **single `339 KB` ONNX policy** runs plug-and-play from **`17 cm` (`1 kg`) mini-robots up to `1.0 m` (`160 kg`) industrial AGVs** (zero-shot scale extrapolation) across **13 trajectory families (including 3 completely unseen zero-shot shapes)** under floor slip, sudden mid-run payload jumps, `4°` slopes, and `150–300 ms` sensor blackouts—with **`0/52 OOB`**.

![anyAGV Stage-2 4-Size Demo](assets/anyagv_stage2_demo.gif)

---

## What Is New in `v0.2.0` (Spatial-Anchored Multi-Trajectory Core + Detailed Benchmarks)

1. **Spatial Arc-Length Anchoring & Governed Feedforward ([physics_base.py](anyagv/control/physics_base.py), [trajectories.py](anyagv/trajectories.py)):**
   - Replaced open-loop `t_ref` lookups with direct spatial arc-length anchoring `s_star` (`query_at_s`) and fixed closed-loop seam wrapping (`i0 = N-1 → 0`), eliminating up to `1.56 L` phase drift under uphill slopes, slip patches, and payload jumps (`fourier_blob` error cut **7.1×**: `0.2022 L → 0.0286 L`).
   - Scaled angular feedforward by governed velocity (`w_ff = vr_mod * kap_target`) and added symmetric speed-matching (`|v - v_gov|/v_gov`), boosting tracking speed from `~0.73` → **`0.90–0.96 × v_gov`** while cutting action saturation **~6×** (`20–55% → 5.2%`).
2. **Diverse 10-Family Training + 3 Held-Out Unseen Zero-Shot Trajectories ([universal_env.py](anyagv/envs/universal_env.py)):**
   - Expanded training to `10` analytical & procedural trajectory families (`rel_scale ∈ [0.40, 0.64]`, `rel_speed ∈ [0.42, 0.80]`), holding out **`rose3`**, **`lissajous_2_3`**, and **`star_petal`** strictly for zero-shot evaluation (`0.0281 L` RMSE—matching seen trajectories!).
3. **Full Classical Benchmark & Real Trained Scientific Ablation Suite ([classical_baselines.py](anyagv/control/classical_baselines.py), [eval_benchmarks_and_ablation.py](scripts/eval_benchmarks_and_ablation.py)):**
   - Head-to-head comparison against scale-invariant **`Kanayama`**, **`Backstepping`**, **`Adaptive SMC`**, **`NMPC (H=8)`**, and **`Base Law`** across all `13 × 4 = 52` Stage-2 Stress episodes.
   - Real trained **Gap-1 Ablation** (*Pure Buckingham-$\Pi$ w/o RMA* vs *Raw-Units RMA w/o Buckingham-$\Pi$* vs *`anyAGV Full`*) + modular **4-Layer Parallel Enhancer Ablation**.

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

---

## Benchmark & Ablation Suite (`13` Trajectories × `4` Scales = `52` Stage-2 Stress Episodes)

Reproducible via `python scripts/eval_benchmarks_and_ablation.py`. Every controller is evaluated under **identical Stage-2 Heavy Stress seeds** (`mass ∈ [0.70, 2.10]×`, `inertia ∈ [0.65, 2.40]×`, `lat_slip ≤ 16%`, `deadzone ≤ 10%`, `CoM ∈ ±0.12 L`, `slope ≤ 4°`, `odom_slip_blend ≤ 70%`, `cam/cmd delay + 10% jitter`, `30%` burst blackouts `150–300 ms`, `50%` payload jumps, `50%` slip patches) with identical `AegisSafetyShield` & 2nd-order jerk limiting.

> **Double Zero-Shot Evaluation:** Training uses `L ∈ [0.14, 0.85] m` on `10` trajectory families. Both the **`1.0 m` (`160 kg`) industrial AGV** and the **`3` trajectories marked `*` (`rose3`, `lissajous_2_3`, `star_petal`)** are strictly **unseen zero-shot** tests.

### 1. Classical Controllers vs `anyAGV v0.2.0` (RMSE / Max in multiples of `L`)

![Classical Controllers vs anyAGV v0.2.0](assets/benchmark_classical_vs_anyagv.png)

| Trajectory (`*` = Unseen Zero-Shot) | `Kanayama` | `Backstepping` | `Adaptive SMC` | `NMPC (H=8)` | `Base Law` | **`anyAGV v0.2.0`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `circle` | `0.318` (`0.49`) | `0.282` (`0.46`) | `0.113` (`0.42`) | `0.122` (`0.29`) | `0.189` (`0.41`) | **`0.044`** (**`0.14`**) |
| `eight` | `0.132` (`0.35`) | `0.189` (`0.69`) | `0.110` (`0.40`) | `0.232` (`0.78`) | `0.193` (`0.79`) | **`0.026`** (**`0.09`**) |
| `rose3`* | `0.145` (`0.36`) | `0.133` (`0.35`) | `0.064` (`0.23`) | `0.239` (`0.90`) | `0.103` (`0.32`) | **`0.022`** (**`0.09`**) |
| `butterfly` | `0.113` (`0.31`) | `0.091` (`0.21`) | `0.092` (`0.33`) | `0.116` (`0.52`) | `0.069` (`0.19`) | **`0.021`** (**`0.08`**) |
| `rounded_rect` | `0.118` (`0.28`) | `0.123` (`0.40`) | `0.127` (`0.35`) | `0.156` (`0.62`) | `0.090` (`0.22`) | **`0.026`** (**`0.09`**) |
| `lissajous_2_3`* | `0.205` (`0.48`) | `0.183` (`0.44`) | `0.102` (`0.27`) | `0.173` (`0.74`) | `0.123` (`0.31`) | **`0.031`** (**`0.10`**) |
| `spiral_smooth` | `0.109` (`0.26`) | `0.106` (`0.27`) | `0.054` (`0.17`) | `0.055` (`0.14`) | `0.091` (`0.23`) | **`0.024`** (**`0.09`**) |
| `fourier_blob` | `0.278` (`0.51`) | `0.249` (`0.46`) | `0.124` (`0.45`) | `0.097` (`0.30`) | `0.128` (`0.33`) | **`0.029`** (**`0.10`**) |
| `random_polygon` | `0.142` (`0.30`) | `0.139` (`0.31`) | `0.144` (`0.44`) | `0.123` (`0.52`) | `0.110` (`0.26`) | **`0.031`** (**`0.10`**) |
| `clothoid_spiral` | `0.268` (`0.62`) | `0.253` (`0.58`) | `0.148` (`0.45`) | `0.152` (`0.43`) | `0.183` (`0.43`) | **`0.038`** (**`0.20`**) |
| `chicane_slalom` | `0.140` (`0.27`) | `0.130` (`0.25`) | `0.084` (`0.38`) | `0.134` (`0.49`) | `0.089` (`0.19`) | **`0.021`** (**`0.08`**) |
| `star_petal`* | `0.110` (`0.30`) | `0.092` (`0.25`) | `0.104` (`0.29`) | `0.147` (`0.56`) | `0.092` (`0.24`) | **`0.030`** (**`0.14`**) |
| `open_point_to_point` | `0.230` (`0.57`) | `0.203` (`0.53`) | `0.126` (`0.32`) | `0.135` (`0.47`) | `0.177` (`0.47`) | **`0.073`** (**`0.26`**) |
| **Seen (10 trajs) RMSE** | `0.1995 L` | `0.1880 L` | `0.1155 L` | `0.1391 L` | `0.1399 L` | **`0.0365 L`** (`-73.9%`) |
| **Unseen (3 zero-shot) RMSE** | `0.1585 L` | `0.1411 L` | `0.0918 L` | `0.1907 L` | `0.1066 L` | **`0.0281 L`** (`-73.6%`) |
| **All 13 Trajectories RMSE** | `0.1908 L` | `0.1783 L` | `0.1105 L` | `0.1525 L` | `0.1330 L` | **`0.0347 L`** (`3.2×–5.5× lower`) |
| **Heading RMSE / Speed / OOB** | `0.133 / 0.968 / 0/52` | `0.109 / 0.982 / 0/52` | `0.148 / 1.177 / 0/52` | `0.166 / 0.897 / 0/52` | `0.114 / 0.987 / 0/52` | **`0.070 / 0.896 / 0/52`** |
| **Compute Latency (1 CPU core)** | `0.0284 ms` | `0.0318 ms` | `0.0329 ms` | `2.4783 ms` | `0.0011 ms` | **`0.0517 ms`** *(ONNX, `48×` faster than NMPC)* |

### 2. Scientific Ablation Study (Buckingham-$\Pi$ + RMA Synergy & 4-Layer Enhancer)

![Scientific Ablation Study](assets/ablation_study_summary.png)

#### A. Real Trained Gap-1 Ablation (`13` Trajectories × `4` Scales, Stage-2 Stress)
Both ablation baselines are trained end-to-end on the same Stage-1 + Stage-2 multi-trajectory curriculum (`scripts/train_ablation_baselines.py`):

| Variant | All-13 `cte/L` | Seen-10 `cte/L` | Unseen-3 `cte/L` | `17 cm` | `40 cm` | `70 cm` | **`1.0 m` [0-shot]** | Heading | `OOB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Law** (Zero-Residual) | `0.1330` | `0.1399` | `0.1066` | `0.1326` | `0.1067` | `0.1682` | `0.1159` | `0.114` | `0/52` |
| **No-RMA (Pure Buckingham-$\Pi$)** *(72D history zeroed)* | `0.0576` | `0.0627` | `0.0354` | `0.0984` | `0.0435` | `0.0297` | `0.0285` | `0.149` | `0/52` |
| **No-Buckingham (Raw Units RMA)** *(m, m/s, rad/s)* | `0.0481` | `0.0480` | `0.0486` | `0.0681` | `0.0444` | `0.0282` | `0.0435` | `0.115` | `1/52` |
| **`anyAGV v0.2.0` Full** (`Buck-Pi + RMA 1D-CNN`) | **`0.0347`** | **`0.0365`** | **`0.0281`** | **`0.0457`** | **`0.0278`** | `0.0386` | **`0.0218`** (`21.8 mm`) | **`0.070`** | **`0/52`** |

- **Key Takeaway:** Pure Buckingham-$\Pi$ (`No-RMA`) degrades under fast slip/payload/blackout transients (`0.0984 L` on `17 cm`, `Head = 0.149`), while Raw-Units RMA (`No-Buckingham`) fails zero-shot scale & shape extrapolation (`1.0 m` error doubles to `0.0435 L`, Unseen `0.0486 L`, and hits `1/52 OOB`). Combining both achieves **`0.0218 L` (`21.8 mm`)** zero-shot on a `160 kg` AGV with **`0/52 OOB`**.

#### B. Modular 4-Layer Parallel Enhancer Ablation (on `anyAGV v0.2.0`, 15 s Stress Episodes)

| Variant (`OOB = 0/52` across all) | All-13 `cte/L` | Seen-10 `cte/L` | Unseen-3 Zero-Shot `cte/L` | Heading RMSE |
| :--- | :---: | :---: | :---: | :---: |
| `v0.2.0` Base + ONNX | `0.0347` | `0.0365` | `0.0281` | `0.070` |
| `+SpatialILC` *(closed multi-lap memory)* | `0.0351` | `0.0370` | `0.0283` | `0.072` |
| `+GainCal` *(online steering-gain cal)* | `0.0370` | `0.0396` | **`0.0269`** | `0.071` |
| `+AdaptiveEMA` *(curvature-adaptive filter)* | **`0.0346`** | **`0.0364`** | `0.0279` | **`0.070`** |
| `+AntiStiction` *(inner-wheel deadzone lift)* | `0.0350` | `0.0369` | `0.0281` | `0.073` |
| `Full +4L Enhancer` | `0.0434` | `0.0472` | `0.0272` | `0.082` |

### 3. Trajectory, `x(t)/y(t)` & CTE Time Series (MATLAB / Simulink Style)

![Unseen & Diverse Trajectories Summary](assets/stage2_v2_unseen_diverse_summary.png)
![Figure-Eight Stress Summary](assets/stage2_4size_eight_summary.png)
![Multi-Trajectory Stress Summary](assets/stage2_4size_multi_traj_summary.png)

### 4. ONNX Runtime Verification (`models/anyagv_stage2_3m.onnx`)

- **Interface:** `raw_obs` (`116D` float32, fused `VecNormalize` + `1D-CNN` + `Actor` + `[-1, 1]` clamp) → `residual_action` (`2D` float32)
- **File size:** `339.1 KB` (see [`models/README_MODELS.md`](models/README_MODELS.md))
- **Parity `max |SB3 - ORT|`:** **`5.36e-07`** (`< 1e-5`)
- **Single-thread CPU latency:** **`0.0517 ms/step`** (**`19.34 kHz`**, **48× faster** than `NMPC H=8`)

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

# 3. Reproduce Classical Controllers vs anyAGV v0.2.0 & Ablation Benchmarks + MATLAB charts
python scripts/train_ablation_baselines.py --mode both --stage1-steps 400000 --stage2-steps 800000
python scripts/eval_benchmarks_and_ablation.py --onnx models/anyagv_stage2_3m.onnx

# 4. Render 2x2 MATLAB/Simulink comparison MP4 videos, GIF & 4x4 summary posters (optional: pip install opencv-python pillow)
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

## Roadmap (`v0.3.0`)

- **Stage 3 (`stage3_mm2m_refinement`):** Full `1.0 m` training distribution, `6°` ramps, `22%` lateral slip, and terminal docking refinement on steep slopes.
- **Hardware Deployment Layer (Group B):** Dynamic obstacle & keep-out zone hooks in `AegisSafetyShield`, watchdog timeout + ONNX inference-budget fallback, and ROS 2 / Serial / UDP hardware bridges.

---

## License

Released under the [MIT License](LICENSE).
