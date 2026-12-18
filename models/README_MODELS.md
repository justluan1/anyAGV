# Pretrained ONNX Models (`anyAGV v0.1.0`)

All released models are **stateless fused ONNX graphs** (`VecNormalize` + `1D-CNN RMA HistoryEncoder` + `Residual PPO Actor` + `[-1, 1]` action clamp) sharing a single universal interface:

- **Input:** `raw_obs` — `float32[batch, 116]` (`44D` Buckingham-$\Pi$ dimensionless current state + `12 × 6 = 72D` observed history buffer; zero privileged parameters)
- **Output:** `residual_action` — `float32[batch, 2]` in `[-1, 1]` (`[a_v, a_w]`)
- **Footprint:** `~339 KB` each · Single-thread CPU latency `< 0.055 ms/step` (`~19–20 kHz`)

| Model File | Training Stage | Steps | Stress `cte/L` (4-Size) | Nominal `cte/L` (4-Size) | `OOB` | Parity `max \|SB3 - ORT\|` | CPU Latency | Recommended Use |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`anyagv_stage2_3m.onnx`** | `stage2_payload_slip_stress` *(polished)* | `3.0M` *(+1M S1)* | **`0.0275`** (`-74.3%` vs Base) | `0.0226` | **`0.0%`** | **`5.96e-07`** | `0.0489 ms` (`20.45 kHz`) | **Default deployment** (slip, payload jumps, 4° slopes, `150–300 ms` blackouts) |
| `anyagv_stage1_1m.onnx` | `stage1_nominal_multiscale` | `1.0M` | `0.0339` (`-68.3%` vs Base) | **`0.0194`** (`-75.0%` vs Base) | **`0.0%`** | `7.75e-07` | `0.0517 ms` (`19.34 kHz`) | Clean-floor nominal benchmark & Stage-1 ablation baseline |
