# Pretrained ONNX Models (`anyAGV v0.2.0`)

All released models are **stateless fused ONNX graphs** (`VecNormalize` + `1D-CNN RMA HistoryEncoder` + `Residual PPO Actor` + `[-1, 1]` action clamp) sharing a single universal interface:

- **Input:** `raw_obs` — `float32[batch, 116]` (`44D` Buckingham-$\Pi$ dimensionless current state + `12 × 6 = 72D` observed history buffer; zero privileged parameters)
- **Output:** `residual_action` — `float32[batch, 2]` in `[-1, 1]` (`[a_v, a_w]`)
- **Footprint:** `~339 KB` each · Single-thread CPU latency `~0.052–0.056 ms/step` (`~18–19 kHz`)

| Model File | Training Stage (`v0.2.0` Spatial-Anchored) | Steps | All-13 Stress `cte/L` | Unseen-3 Zero-Shot `cte/L` | Nominal-5 `cte/L` | `OOB` | Action Sat | Parity `max \|SB3 - ORT\|` | CPU Latency | Recommended Use |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`anyagv_stage2_3m.onnx`** | `stage2_payload_slip_stress` *(10 diverse trajs)* | `2.0M` *(+1M S1)* | **`0.0347`** (`+73.9%` vs Base) | **`0.0281`** (`+73.6%` vs Base) | `0.0216` (`head 0.040`) | **`0/52`** (`0.0%`) | **`5.2%`** | **`5.36e-07`** | `0.0517 ms` (`19.34 kHz`) | **Default deployment** (all 13 trajectories, slip, payload jumps, 4° slopes, `150–300 ms` blackouts) |
| `anyagv_stage1_1m.onnx` | `stage1_nominal_multiscale` *(10 diverse trajs)* | `1.0M` | — | — | **`0.0154`** (`head 0.037`, `spd 0.940`) | **`0.0%`** | **`6.2%`** | `3.58e-07` | `0.0556 ms` (`17.99 kHz`) | Clean-floor nominal benchmark & Stage-1 baseline |
