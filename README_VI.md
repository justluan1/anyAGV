# anyAGV (`v0.2.0`)

[![CI](https://github.com/justluan1/anyAGV/actions/workflows/ci.yml/badge.svg)](https://github.com/justluan1/anyAGV/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> Ngôn ngữ: [English](README.md) | **Tiếng Việt**

**Lõi Điều khiển Residual RL Vật lý Bất biến Tỷ lệ & Lá chắn An toàn Aegis CBF cho Mọi AGV Dẫn động Vi sai.**  
Phiên bản kế nhiệm tổng quát hóa từ [mobile_robot_tracking_rl](https://github.com/justluan1/mobile_robot_tracking_rl) (`v3.0`), thay thế toàn bộ hằng số gắn cứng của một robot đơn lẻ bằng **kiến trúc điều khiển & RL không thứ nguyên theo định lý Buckingham-$\Pi$**, cho phép **1 file ONNX duy nhất (`339 KB`)** chạy xuyên dải từ **mini-robot `17 cm` (`1 kg`) tới AGV công nghiệp `1.0 m` (`160 kg`, ngoại suy zero-shot)** trên **13 họ quỹ đạo (gồm 3 họ chưa từng thấy khi train)** dưới điều kiện sàn trơn, nhảy tải đột ngột, dốc `4°` và mất định vị `150–300 ms` — giữ **`0/52 OOB`**.

![Demo 4 cỡ xe Stage-2](assets/anyagv_stage2_demo.gif)

---

## Điểm mới của `v0.2.0` (Lõi Neo Không gian `s*` + Bộ Benchmark & Ablation Toàn diện)

1. **Neo cung đường không gian `s*` & Feedforward theo tốc độ hãm ([physics_base.py](anyagv/control/physics_base.py), [trajectories.py](anyagv/trajectories.py)):**
   - Thay thế hoàn toàn tra cứu `t_ref` vòng hở bằng neo không gian trực tiếp `query_at_s(s_star)` và vá lỗi nội suy tại điểm khép vòng (`i0 = N-1 → 0`), triệt tiêu độ trôi pha tới `1.56 L` khi lên dốc/nhảy tải (`fourier_blob` giảm sai số **7.1×**: `0.2022 L → 0.0286 L`).
   - Scale feedforward góc quay theo tốc độ đã hãm (`w_ff = vr_mod * kap_target`) và dùng phạt tốc độ đối xứng `|v - v_gov|/v_gov`, nâng tốc độ bám từ `~0.73` → **`0.90–0.96 × v_gov`** đồng thời giảm bão hòa action **~6×** (`20–55% → 5.2%`).
2. **Mở rộng 10 họ quỹ đạo huấn luyện + 3 họ kiểm chứng Zero-Shot chưa từng thấy ([universal_env.py](anyagv/envs/universal_env.py)):**
   - Mở rộng tập train lên `10` họ quỹ đạo đa dạng (`rel_scale ∈ [0.40, 0.64]`, `rel_speed ∈ [0.42, 0.80]`), tách riêng 3 họ phức tạp **`rose3`**, **`lissajous_2_3`**, **`star_petal`** để kiểm chứng zero-shot (`0.0281 L` RMSE — ngang/tốt hơn tập train!).
3. **Bộ Benchmark Kinh điển & Ablation Khoa học đầy đủ ([classical_baselines.py](anyagv/control/classical_baselines.py), [eval_benchmarks_and_ablation.py](scripts/eval_benchmarks_and_ablation.py)):**
   - Đối chiếu trực tiếp với **`Kanayama`**, **`Backstepping`**, **`Adaptive SMC`**, **`NMPC (H=8)`** và **`Base Law`** (đều chuẩn hóa theo `RobotSpec`) trên toàn bộ `13 × 4 = 52` episodes Stage-2 Stress.
   - Chạy **Ablation Gap-1 được train thật** (*Pure Buckingham-$\Pi$ tắt RMA* vs *Raw-Units RMA tắt Buckingham-$\Pi$* vs *`anyAGV Full`*) + **Ablation 4 tầng Parallel Enhancer**.

---

## Kiến trúc Hệ thống

```mermaid
flowchart LR
    SPEC["RobotSpec (L, V, Ω, T_c)<br/>Hệ Chuẩn hóa Buckingham-Π"] --> BASE["Tầng 2: Nền Vật lý Neo Không gian s*<br/>Midpoint Backstepping + Governed w_ff + dκ/ds + DOB"]
    SENS["Định vị + Encoder<br/>(Nhiễu, Trễ/Jitter, Burst Blackout)"] --> OBS["44D Hiện tại + 12×6 Lịch sử<br/>(Đầu vào Actor 116D Thuần Cảm biến)"]
    OBS --> ONNX["Tầng 3: RMA Actor ONNX Hợp nhất<br/>VecNorm + 1D-CNN (z_t) + MLP → [a_v, a_ω]"]
    BASE --> FUSE["Hòa trộn Điều độ Thẩm quyền<br/>20% Thẳng → 35–40% Cua Gắt + Dock/Pivot Fade"]
    ONNX --> FUSE
    FUSE --> ENH["Tầng 4: Bộ Nâng cấp Song song 4 Tầng<br/>ILC → GainCal → Adaptive EMA → Anti-Stiction"]
    ENH --> CBF["Tầng 5: Aegis Cone CBF Giải tích<br/>+ Jerk Limiter Bậc 2 (Emergency Bypass)"]
    CBF -->|"(v_cmd, ω_cmd)"| INNER["Tầng 0: Auto-ID (3–5s)<br/>+ IMC PI+FF Bánh xe Thích nghi"]
```

Xem chi tiết công thức toán học và 5 tầng kiến trúc tại [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## Bộ Benchmark & Ablation (`13` Quỹ đạo × `4` Cỡ xe = `52` Episodes Stage-2 Stress)

Tái lập hoàn toàn bằng `python scripts/eval_benchmarks_and_ablation.py`. Mọi bộ điều khiển chạy trên **cùng bộ seed Stage-2 Heavy Stress** (`mass ∈ [0.70, 2.10]×`, `inertia ∈ [0.65, 2.40]×`, `lat_slip ≤ 16%`, `deadzone ≤ 10%`, `CoM ∈ ±0.12 L`, dốc `≤ 4°`, `odom_slip_blend ≤ 70%`, trễ `cam/cmd` + `10%` jitter, `30%` blackout `150–300 ms`, `50%` nhảy tải, `50%` mảng sàn trơn) cùng lá chắn `AegisSafetyShield` & Jerk Limiter bậc 2.

> **Kiểm chứng Zero-Shot kép:** Tập train chỉ dùng `L ∈ [0.14, 0.85] m` trên `10` họ quỹ đạo. Cả **AGV công nghiệp `1.0 m` (`160 kg`)** lẫn **`3` quỹ đạo đánh dấu `*` (`rose3`, `lissajous_2_3`, `star_petal`)** đều là kiểm thử **zero-shot chưa từng thấy**.

### 1. Bộ điều khiển Kinh điển vs `anyAGV v0.2.0` (RMSE / Max tính theo bội số của `L`)

![So sánh bộ điều khiển kinh điển vs anyAGV v0.2.0](assets/benchmark_classical_vs_anyagv.png)

| Quỹ đạo (`*` = Chưa từng thấy) | `Kanayama` | `Backstepping` | `Adaptive SMC` | `NMPC (H=8)` | `Base Law` | **`anyAGV v0.2.0`** |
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
| **10 Quỹ đạo đã train (RMSE)** | `0.1995 L` | `0.1880 L` | `0.1155 L` | `0.1391 L` | `0.1399 L` | **`0.0365 L`** (`-73.9%`) |
| **3 Quỹ đạo Zero-Shot (RMSE)** | `0.1585 L` | `0.1411 L` | `0.0918 L` | `0.1907 L` | `0.1066 L` | **`0.0281 L`** (`-73.6%`) |
| **Tổng 13 Quỹ đạo (RMSE)** | `0.1908 L` | `0.1783 L` | `0.1105 L` | `0.1525 L` | `0.1330 L` | **`0.0347 L`** (`thấp hơn 3.2×–5.5×`) |
| **Góc đầu / Tốc độ / OOB** | `0.133 / 0.968 / 0/52` | `0.109 / 0.982 / 0/52` | `0.148 / 1.177 / 0/52` | `0.166 / 0.897 / 0/52` | `0.114 / 0.987 / 0/52` | **`0.070 / 0.896 / 0/52`** |
| **Độ trễ tính toán (1 nhân CPU)** | `0.0284 ms` | `0.0318 ms` | `0.0329 ms` | `2.4783 ms` | `0.0011 ms` | **`0.0517 ms`** *(ONNX, nhanh hơn NMPC `48×`)* |

### 2. Nghiên cứu Triệt tiêu (Ablation Study — Buckingham-$\Pi$ + RMA & 4 Tầng Enhancer)

![Biểu đồ Ablation Khoa học](assets/ablation_study_summary.png)

#### A. Ablation Gap-1 (Train thật từ đầu trên cùng curriculum `13` Quỹ đạo × `4` Cỡ xe)
Tái lập bằng `scripts/train_ablation_baselines.py`:

| Biến thể | Tổng 13 `cte/L` | Seen 10 | Unseen 3 | `17 cm` | `40 cm` | `70 cm` | **`1.0 m` [0-shot]** | Góc đầu | `OOB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Law** (Tắt RL) | `0.1330` | `0.1399` | `0.1066` | `0.1326` | `0.1067` | `0.1682` | `0.1159` | `0.114` | `0/52` |
| **No-RMA (Thuần Buckingham-$\Pi$)** *(tắt 72D history)* | `0.0576` | `0.0627` | `0.0354` | `0.0984` | `0.0435` | `0.0297` | `0.0285` | `0.149` | `0/52` |
| **No-Buckingham (RMA tọa độ thô)** *(m, m/s, rad/s)* | `0.0481` | `0.0480` | `0.0486` | `0.0681` | `0.0444` | `0.0282` | `0.0435` | `0.115` | `1/52` |
| **`anyAGV v0.2.0` Full** (`Buck-Pi + RMA 1D-CNN`) | **`0.0347`** | **`0.0365`** | **`0.0281`** | **`0.0457`** | **`0.0278`** | `0.0386` | **`0.0218`** (`21.8 mm`) | **`0.070`** | **`0/52`** |

- **Kết luận khoa học:** Thuần Buckingham-$\Pi$ (`No-RMA`) bị hụt mạnh khi nhiễu trượt/tải/blackout phá vỡ tương đồng thứ nguyên (`17 cm` vọt `0.0984 L`, `Head = 0.149`). Ngược lại, thuần RMA tọa độ thô (`No-Buckingham`) mất khả năng ngoại suy xuyên cỡ & quỹ đạo mới (`1.0 m` sai số tăng gấp đôi lên `0.0435 L`, Unseen `0.0486 L` và dính `1/52 OOB`). Kết hợp cả hai đạt **`0.0218 L` (`21.8 mm`)** zero-shot trên AGV `160 kg` với **`0/52 OOB`**.

#### B. Ablation 4 Tầng Parallel Enhancer (trên nền `anyAGV v0.2.0`, 15 s Stress)

| Biến thể (`OOB = 0/52` toàn bộ) | Tổng 13 `cte/L` | Seen 10 `cte/L` | Unseen 3 Zero-Shot `cte/L` | Góc đầu (`head`) |
| :--- | :---: | :---: | :---: | :---: |
| `v0.2.0` Base + ONNX | `0.0347` | `0.0365` | `0.0281` | `0.070` |
| `+SpatialILC` *(học lặp quỹ đạo kín)* | `0.0351` | `0.0370` | `0.0283` | `0.072` |
| `+GainCal` *(hiệu chỉnh độ lợi lái)* | `0.0370` | `0.0396` | **`0.0269`** | `0.071` |
| `+AdaptiveEMA` *(lọc thích nghi độ cong)* | **`0.0346`** | **`0.0364`** | `0.0279` | **`0.070`** |
| `+AntiStiction` *(chống khựng bánh trong)* | `0.0350` | `0.0369` | `0.0281` | `0.073` |
| `Full +4L Enhancer` | `0.0434` | `0.0472` | `0.0272` | `0.082` |

### 3. Đồ thị Quỹ đạo, `x(t)/y(t)` & CTE theo Thời gian (Chuẩn MATLAB / Simulink)

![Tổng hợp quỹ đạo đa dạng & chưa từng thấy](assets/stage2_v2_unseen_diverse_summary.png)
![Tổng hợp hình số 8 Stage 2](assets/stage2_4size_eight_summary.png)
![Tổng hợp đa quỹ đạo Stage 2](assets/stage2_4size_multi_traj_summary.png)

### 4. Kiểm chứng ONNX Runtime (`models/anyagv_stage2_3m.onnx`)

- **Giao diện:** `raw_obs` (`116D` float32, đã gộp `VecNormalize` + `1D-CNN` + `Actor` + kẹp `[-1, 1]`) → `residual_action` (`2D` float32)
- **Dung lượng:** `339.1 KB` (chi tiết tại [`models/README_MODELS.md`](models/README_MODELS.md))
- **Độ lệch `max |SB3 - ORT|`:** **`5.36e-07`** (`< 1e-5`)
- **Độ trễ CPU đơn luồng:** **`0.0517 ms/step`** (**`19.34 kHz`**, nhanh hơn `NMPC H=8` **48 lần**)

---

## Cấu trúc Thư mục

```text
anyAGV/
├── .github/workflows/       # CI đa hệ điều hành (lint/hygiene, pytest matrix, ONNX 4-size smoke)
├── assets/                  # Demo GIF 2×2, ảnh 4×4 quỹ đạo/x(t)/y(t)/CTE & biểu đồ Benchmark/Ablation
├── configs/
│   ├── robots/              # Cấu hình mẫu: mini_robot_17cm.yaml, agv_40cm.yaml, heavy_70cm.yaml
│   └── train_universal.yaml # Curriculum DR đa kích thước 3 giai đoạn
├── anyagv/
│   ├── robot_spec.py        # RobotSpec & hệ chuẩn hóa không thứ nguyên Buckingham-Pi
│   ├── trajectories.py      # 13 họ quỹ đạo giải tích & thủ tục tự co giãn theo sân
│   ├── control/             # PhysicsBaseCore, Classical Baselines (Kanayama/BS/SMC/NMPC), AegisCBF, ParallelEnhancer, ONNX
│   ├── envs/                # MultiScaleDiffDrivePlant (mass/Iz/CoM/dốc/trượt) & AnyAGVEnv (116D/144D)
│   ├── hardware/            # Auto-ID khởi động 3–5s & bộ điều khiển bánh xe IMC PI+FF
│   └── training/            # RMA Asymmetric PPO, trainer kiểm duyệt theo chặng, eval 13 quỹ đạo, export ONNX
├── models/                  # Các file ONNX phát hành (~339 KB) & bảng mô tả model
├── scripts/                 # Script Benchmark kinh điển + Ablation, train Ablation, và render video/GIF MATLAB
├── tests/                   # 31 unit test (Gate 0–3, audit Sim-to-Real, đồng bộ không gian s*, parity ONNX)
├── ARCHITECTURE.md          # Bản thiết kế kỹ thuật 5 tầng đầy đủ
├── CITATION.cff             # Metadata trích dẫn học thuật
├── LICENSE                  # Giấy phép MIT
├── pyproject.toml           # Cấu hình gói & pytest
└── requirements.txt         # Thư viện Python cốt lõi
```

---

## Cài đặt & Tái lập Benchmark

```bash
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt

# 1. Chạy toàn bộ 31 bài kiểm thử (Gate 0 Buckingham-Pi, Gate 1 CBF, Gate 3 Auto-ID, đồng bộ s*, ONNX parity)
pytest tests/ -v

# 2. Đánh giá 13 họ quỹ đạo (10 seen + 3 unseen zero-shot) trên 4 cỡ xe
python -m anyagv.training.eval_stage1 --stage stage2_payload_slip_stress --all-trajs --baseline --out outputs/baseline_13trajs.json

# 3. Tái lập toàn bộ Benchmark kinh điển (Kanayama/BS/SMC/NMPC) + Ablation Gap-1 + biểu đồ MATLAB
python scripts/train_ablation_baselines.py --mode both --stage1-steps 400000 --stage2-steps 800000
python scripts/eval_benchmarks_and_ablation.py --onnx models/anyagv_stage2_3m.onnx

# 4. Xuất video MP4, GIF & ảnh 4×4 chuẩn MATLAB/Simulink (tùy chọn: pip install opencv-python pillow)
python scripts/render_stage2_videos.py --onnx models/anyagv_stage2_3m.onnx
```

---

## Lộ trình `v0.3.0`

- **Stage 3 (`stage3_mm2m_refinement`):** Đưa toàn bộ `1.0 m` vào tập train, nâng dốc lên `6°`, trượt ngang `22%` và tinh chỉnh cập bến trên dốc đứng.
- **Tích hợp phần cứng (Nhóm B):** Mở rộng `AegisSafetyShield` cho vật cản động / vùng cấm, Watchdog + fallback khi quá hạn suy luận ONNX, và cầu nối ROS 2 / Serial / UDP.

---

## Giấy phép

Phát hành theo giấy phép [MIT License](LICENSE).
