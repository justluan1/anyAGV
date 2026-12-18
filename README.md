# anyAGV (`v0.1.0`)

[![CI](https://github.com/justluan1/anyAGV/actions/workflows/ci.yml/badge.svg)](https://github.com/justluan1/anyAGV/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> Language: **English** | [Tiếng Việt](README_VI.md)

**Scale-Invariant Physics-Informed Residual RL & Aegis Safety-Shielded Control for Any Differential-Drive AGV.**  
Generalized multi-scale successor to [mobile_robot_tracking_rl](https://github.com/justluan1/mobile_robot_tracking_rl) (`v3.0`), replacing fixed single-robot parameters with a **Buckingham-$\Pi$ dimensionless control & RL architecture** so a **single `339 KB` ONNX policy** runs plug-and-play from **`17 cm` (`1 kg`) mini-robots up to `1.0 m` (`160 kg`) industrial AGVs** (zero-shot extrapolation) under floor slip, sudden mid-run payload jumps, `4°` slopes, and `150–300 ms` sensor blackouts—with **`OOB = 0.0%`**.

![anyAGV Stage-2 4-Size Demo](assets/anyagv_stage2_demo.gif)

---

## Key Capabilities (`v0.1.0`)

1. **Buckingham-$\Pi$ Dimensionless Normalization ([robot_spec.py](anyagv/robot_spec.py)):** Every observation, lookahead distance (`[0.35, 0.85, 1.50] * L`), curvature ($\tilde{\kappa} = \kappa L$), control gain ($k_x, k_\psi \propto 1/T_c$, $k_y \propto 1/L^2$), jerk limit, and CBF margin scales strictly by characteristic units $(L, V, \Omega, T_c = L/V)$. Verified by **Gate 0 exact scale-invariance tests** (`2.5×` & `4.0×` chassis scaling).
2. **Authority-Scheduled Physics-Informed Residual RL ([physics_base.py](anyagv/control/physics_base.py), [rma_policy.py](anyagv/training/rma_policy.py)):**
   - **Physics Base Core (~65–70% control authority):** Curvature speed governor + Midpoint Backstepping + $d\kappa/ds$ feedforward + Delay-Matched DOB + smooth docking/pivot authority fade.
   - **RMA History-Conditioned Actor (`116D → 2D`):** `44D` dimensionless current state + `12 × 6` observed history encoded via a lightweight `1D-CNN` into a `16D` latent context $z_t$ to handle *broken dimensional similarity* (mid-run payload jumps, slippery floor patches, deadzone, sensor blackouts). Trained with a **`144D` Asymmetric Privileged Critic** (`28D` ground-truth physics isolated strictly to training).
   - **Curvature-Scheduled Residual Authority:** Smoothly scales residual bounds from `±20%` on straightaways to `±35% v / ±40% ω` on tight corners ($R < L/2$).
3. **Closed-Form Analytical `AegisSafetyShield` + In-Loop Jerk Limiter ([aegis_cbf.py](anyagv/control/aegis_cbf.py)):**
   - `O(1)` scale-aware Predictive Cone CBF (`< 0.02 ms/step`, zero QP infeasibility) with slip-derated braking deceleration.
   - Co-trained inside the RL loop alongside a **2nd-order cargo-safe jerk limiter** with **emergency CBF priority bypass**, guaranteeing `0/32` wall-rush OOB across random chassis scales `L ∈ [0.14, 0.85] m`.
4. **Zero-Tune Inner-Loop Auto-ID & 4-Layer Parallel Enhancer ([auto_id.py](anyagv/hardware/auto_id.py), [parallel_enhancer.py](anyagv/control/parallel_enhancer.py)):**
   - `3–5 s` startup Auto-ID (deadzone sweep, encoder polarity check, step-response fit → automatic IMC PI+FF inner-loop synthesis; Gate 3 verified across `4×` motor gain & `3×` lag variation).
   - Scale-normalized zero-training post-fusion stack: `SpatialILC → OnlineSteeringGainCalibrator → CurvatureAdaptiveEMA → InnerWheelAntiStiction`.

---

## Architecture Overview

```mermaid
flowchart LR
    SPEC["RobotSpec (L, V, Ω, T_c)<br/>Buckingham-Π Scaling Basis"] --> BASE["Layer 2: Dimensionless Physics Base<br/>Midpoint Backstepping + dκ/ds FF + DOB"]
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

## Benchmark Results (Single ONNX Across 4 AGV Scales: `17 cm → 1.0 m`)

Evaluated deterministically across **4 robot scales × 5 trajectories** (`circle`, `eight`, `butterfly`, `rounded_rect`, `open_point_to_point` = 20 episodes, `300` steps/episode) with `AegisSafetyShield` and 2nd-order jerk limiting active (`enable_enhancer=False` to isolate the raw Base + ONNX core).

> **Zero-Shot Extrapolation Note:** Stage 1 trains on `L ∈ [0.15, 0.70] m` and Stage 2 trains on `L ∈ [0.14, 0.85] m`. All **`1.0 m` (`160 kg`)** results are strict **zero-shot extrapolation** outside the training size range.

### 1. Stage 2 Heavy Sim-to-Real Stress (`stage2_payload_slip_stress`)
*Includes `mass ∈ [0.70, 2.10]×`, `inertia ∈ [0.65, 2.40]×`, `lat_slip ≤ 16%`, `deadzone ≤ 10%`, `CoM ∈ ±0.12 L`, `slope ≤ 4°`, `odom_slip_blend ≤ 70%`, `cam_delay ∈ [0, 2]`, `cmd_delay ∈ [0, 1]`, `10%` latency jitter, `30%` burst blackouts (`150–300 ms`), `50%` mid-run payload jumps, and `50%` slippery floor patches.*

| Policy / Checkpoint | Overall `cte/L` (RMSE) | vs Base Law | Heading RMSE | `OOB` | Action Sat (`\|a\|>0.9`) | Nominal Regression `cte/L` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Residual Base Law** (`act=[0,0]`) | `0.1070` | — | `0.1595 rad` | `0.0%` | `0.0%` | `0.0776` |
| **Stage 1 ONNX** (`anyagv_stage1_1m.onnx`, zero-shot) | `0.0339` | `-68.3%` | `0.0986 rad` | `0.0%` | `34.5%` | **`0.0194`** |
| **Stage 2 ONNX** (`anyagv_stage2_3m.onnx`, default) | **`0.0275`** | **`-74.3%`** | **`0.0637 rad`** | **`0.0%`** | **`27.8%`** | `0.0226` (`head 0.0512`) |

### 2. Per-Size Breakdown (`anyagv_stage2_3m.onnx` on Stage 2 Heavy Stress)

| AGV Scale (`L`, Mass) | Base Law `cte/L` | **Stage 2 ONNX `cte/L`** | Reduction | Physical RMSE | Stress `head` | Stress `sat` | `OOB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`17 cm`** (`0.171 m`, `1 kg`) | `0.0870` | **`0.0233`** | **`-73.2%`** | `4.0 mm` | `0.070 rad` | `26.4%` | `0.0%` |
| **`40 cm`** (`0.400 m`, `18 kg`) | `0.0872` | **`0.0288`** | **`-67.0%`** | `11.5 mm` | `0.064 rad` | `29.8%` | `0.0%` |
| **`70 cm`** (`0.700 m`, `75 kg`) | `0.1290` | **`0.0347`** | **`-73.1%`** | `24.3 mm` | `0.074 rad` | `31.2%` | `0.0%` |
| **`1.0 m`** (`1.000 m`, `160 kg`, **zero-shot**) | `0.1184` | **`0.0212`** | **`-82.1%`** | `21.2 mm` | `0.049 rad` | `23.8%` | `0.0%` |

### 3. Trajectory & Cross-Track Error Time Series (Stage 2 Stress)

![Figure-Eight Stress Summary](assets/stage2_4size_eight_summary.png)
![Multi-Trajectory Stress Summary](assets/stage2_4size_multi_traj_summary.png)

### 4. ONNX Runtime Verification (`models/anyagv_stage2_3m.onnx`)

- **Interface:** `raw_obs` (`116D` float32, fused `VecNormalize` + `1D-CNN` + `Actor` + `[-1, 1]` clamp) → `residual_action` (`2D` float32)
- **File size:** `339.1 KB` (see [`models/README_MODELS.md`](models/README_MODELS.md))
- **Parity `max |SB3 - ORT|`:** **`5.96e-07`** (`< 1e-5`)
- **Single-thread CPU latency:** **`0.0489 ms/step`** (**`20.45 kHz`**)

---

## Directory Structure

```text
anyAGV/
├── .github/workflows/       # Multi-OS CI (ruff/compile/hygiene, pytest matrix, 4-size ONNX smoke)
├── assets/                  # 2x2 Stage-2 demo GIF & trajectory/CTE summary posters
├── configs/
│   ├── robots/              # Presets: mini_robot_17cm.yaml, agv_40cm.yaml, heavy_70cm.yaml
│   └── train_universal.yaml # 3-stage multi-scale Domain Randomization curriculum
├── anyagv/
│   ├── robot_spec.py        # RobotSpec dataclass & Buckingham-Pi dimensionless scaling basis
│   ├── trajectories.py      # Scale-parameterized analytical & procedural trajectories
│   ├── control/             # PhysicsBaseCore, AegisSafetyShield (CBF+Jerk), ParallelEnhancer, OnnxController
│   ├── envs/                # MultiScaleDiffDrivePlant (mass/Iz/CoM/slope/slip) & AnyAGVEnv (116D/144D)
│   ├── hardware/            # 3-5s Startup Auto-ID & IMC Adaptive Wheel PI+FF controller
│   └── training/            # RMA Asymmetric PPO, checkpoint-gated trainer, 4-size eval, ONNX exporter
├── models/                  # Released single-file ONNX policies (~339 KB) & model card
├── scripts/                 # Multi-size comparison video & poster renderer
├── tests/                   # 30 pytest cases (Gate 0–3, Sim-to-Real audits, Stage-2 transition, ONNX parity)
├── ARCHITECTURE.md          # Complete 5-layer technical blueprint & acceptance gates
├── CITATION.cff             # Citation metadata
├── LICENSE                  # MIT License
├── pyproject.toml           # Package & pytest configuration
└── requirements.txt         # Core Python dependencies
```

---

## Quickstart & Commands

```bash
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt

# 1. Run full test suite (30 tests: Gate 0 Buckingham-Pi, Gate 1 CBF, Gate 3 Auto-ID, ONNX parity)
pytest tests/ -v

# 2. Evaluate Stage-2 ONNX or Zero-Residual Baseline across all 4 AGV sizes
python -m anyagv.training.eval_stage1 --stage stage2_payload_slip_stress --baseline --out outputs/baseline_s2.json

# 3. Checkpoint-gated Stage-2 training (with Critic Warmup + Dual Nominal Regression Eval)
python -m anyagv.training.train_ppo \
  --stage stage2_payload_slip_stress \
  --regression-stage stage1_nominal_multiscale \
  --resume outputs/stage1_gated/ckpt_1007k \
  --run-dir outputs/stage2_gated \
  --chunk-steps 500000 --total-target-steps 3000000 \
  --n-envs 16 --lr 1e-4 --critic-warmup 100000 --w-act-l2 0.025 \
  --export-onnx models/anyagv_stage2_3m.onnx

# 4. Render 2x2 Stage-2 comparison MP4 videos & summary posters (optional: pip install opencv-python pillow)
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
traj = ReferenceTrajectory(TrajectorySpec.from_robot(spec, traj_type="eight", rel_scale=0.55, rel_speed=0.60))

x, y, theta, v_obs, w_obs = traj.query(0.0)
v_cmd, w_cmd = ctrl.step(x, y, theta, v_obs, w_obs, traj, cam_stale=False)
```

---

## Known Limitations & Roadmap (`v0.2.0`)

- **Terminal Docking Stiction (`v0.1.0` caveat):** Under `w_act_l2` regularization on heavy deadzone (`≤ 10%`), `open_point_to_point` stops smoothly (`v/V ≈ 0.01`) slightly early (`0.29–0.35 L` vs `0.25 L` latch threshold) on `40 cm` & `1.0 m` in Stage 2 (`dock = 50%` stress / `75%` nominal; Stage 1 achieves `100%`). Planned fix in `v0.2.0`: disable `w_act_l2` inside the docking zone (`dist < 0.8 L`).
- **Stage 3 (`stage3_mm2m_refinement`):** Full `1.0 m` training distribution, `6°` ramps, `22%` lateral slip, and pointwise minimax (`MM2M`) refinement.
- **Hardware Deployment Layer (Group B):** Dynamic obstacle / keep-out zone hooks in `AegisSafetyShield`, watchdog timeout + ONNX inference-budget fallback, and ROS 2 / Serial / UDP bridges.

---

## License

Released under the [MIT License](LICENSE).
