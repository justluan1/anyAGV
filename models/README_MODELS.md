# Pretrained ONNX Models (`anyAGV v0.3.0`)

All released models are **stateless fused ONNX graphs** (`VecNormalize` + `1D-CNN RMA HistoryEncoder` + `Residual PPO Actor` + `[-1, 1]` action clamp) sharing a single universal interface:

- **Input:** `raw_obs` — `float32[batch, 116]` (`44D` Buckingham-$\Pi$ dimensionless current state + `12 × 6 = 72D` warm-initialized observed history buffer; zero privileged parameters)
- **Output:** `residual_action` — `float32[batch, 2]` in `[-1, 1]` (`[a_v, a_w]`)
- **Footprint:** `339.1 KB` each (`347,275` bytes) · Single-thread CPU pure ONNX latency `~0.056 ms/step` (`~17.8 kHz`)

| Model File | Training Stage (`v0.3.0` Visual-Inertial DOB + IntCTE) | Steps | Stress `cte/L` (`seed=3000` / `2026`) | Unseen-3 Zero-Shot (`3000` / `2026`) | Nominal-52 `cte/L` | `OOB` (104 eps) | Action Sat | Parity `max \|SB3 - ORT\|` | Pure ONNX Latency | Recommended Use |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`anyagv_stage2_3m.onnx`** | `stage2_payload_slip_stress` *(R3: VisDOB + IntCTE + HardCurr)* | `2.0M` *(+1.5M R1 + 2M S2 + 1M S1)* | **`0.0352`** / **`0.0211`** | **`0.0254`** / **`0.0198`** | **`0.0153–0.0160`** | **`0/104`** (`0.0%`) | **`5.4%`** | **`7.75e-07`** | `0.0561 ms` (`17.83 kHz`) | **Default deployment** (all 13 trajectories, slip, payload jumps, 4° slopes, `150–300 ms` blackouts) |
| `anyagv_stage1_1m.onnx` | `stage1_nominal_multiscale` *(10 diverse trajs)* | `1.0M` | — | — | `0.0154` (`head 0.037`, `spd 0.940`) | `0.0%` | `6.2%` | `3.58e-07` | `0.0556 ms` (`17.99 kHz`) | Clean-floor nominal benchmark & Stage-1 baseline |
