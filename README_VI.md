# anyAGV (`v0.1.0`)

[![CI](https://github.com/justluan1/anyAGV/actions/workflows/ci.yml/badge.svg)](https://github.com/justluan1/anyAGV/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> Ngôn ngữ: [English](README.md) | **Tiếng Việt**

**Lõi Điều khiển Residual RL Vật lý Bất biến Tỷ lệ & Lá chắn An toàn Aegis CBF cho Mọi AGV Dẫn động Vi sai.**  
Phiên bản kế nhiệm tổng quát hóa từ [mobile_robot_tracking_rl](https://github.com/justluan1/mobile_robot_tracking_rl) (`v3.0`), thay thế toàn bộ hằng số gắn cứng của một robot đơn lẻ bằng **kiến trúc điều khiển & RL không thứ nguyên theo định lý Buckingham-$\Pi$**, cho phép **1 file ONNX duy nhất (`339 KB`)** chạy xuyên dải từ **mini-robot `17 cm` (`1 kg`) tới AGV công nghiệp `1.0 m` (`160 kg`, ngoại suy zero-shot)** dưới điều kiện sàn trơn, nhảy tải đột ngột giữa quỹ đạo, dốc `4°` và mất định vị `150–300 ms` — giữ **`OOB = 0.0%`**.

![Demo 4 cỡ xe Stage-2](assets/anyagv_stage2_demo.gif)

---

## Năng lực Cốt lõi (`v0.1.0`)

1. **Chuẩn hóa Không thứ nguyên Buckingham-$\Pi$ ([robot_spec.py](anyagv/robot_spec.py)):** Mọi quan sát, khoảng nhìn trước (`[0.35, 0.85, 1.50] * L`), độ cong ($\tilde{\kappa} = \kappa L$), hệ số điều khiển ($k_x, k_\psi \propto 1/T_c$, $k_y \propto 1/L^2$), giới hạn giật và biên CBF đều chuẩn hóa chặt theo đơn vị đặc trưng $(L, V, \Omega, T_c = L/V)$. Đã kiểm chứng tuyệt đối bằng **Gate 0 Scale-Invariance** (nhân `2.5×` & `4.0×` kích thước).
2. **Residual RL Điều độ Thẩm quyền trên Nền Vật lý ([physics_base.py](anyagv/control/physics_base.py), [rma_policy.py](anyagv/training/rma_policy.py)):**
   - **Physics Base Core (~65–70% lệnh nền):** Curvature Speed Governor + Midpoint Backstepping + Feedforward $d\kappa/ds$ + Delay-Matched DOB + chuyển mượt khi cập bến/quay tại chỗ.
   - **RMA Actor dùng Lịch sử (`116D → 2D`):** `44D` trạng thái không thứ nguyên hiện tại + chuỗi lịch sử `12 × 6` đi qua `1D-CNN` nén thành ngữ cảnh ẩn `16D` ($z_t$) để xử lý các yếu tố *phá vỡ tương đồng thứ nguyên* (nhảy tải, mảng sàn trơn, vùng chết ma sát, blackout). Huấn luyện với **Asymmetric Privileged Critic `144D`** (`28D` thông số vật lý thật chỉ dùng lúc train).
   - **Biên độ Residual theo Độ cong:** Mở mượt biên bù từ `±20%` trên đoạn thẳng lên `±35% v / ±40% ω` khi vào cua gắt ($R < L/2$).
3. **Lá chắn Giải tích `AegisSafetyShield` + Bộ Giới hạn Giật trong Vòng Train ([aegis_cbf.py](anyagv/control/aegis_cbf.py)):**
   - Predictive Cone CBF giải tích đóng `O(1)` (`< 0.02 ms/step`, 0% lỗi vô nghiệm QP), tự giảm gia tốc phanh khi phát hiện sàn trơn.
   - Chạy song hành **bộ giới hạn giật bậc 2 bảo vệ hàng hóa** ngay trong vòng train RL, kèm cơ chế **ưu tiên phanh khẩn CBF bypass giới hạn giật**, đảm bảo `0/32 OOB` trong bài test lao tường trên 32 cỡ xe ngẫu nhiên `L ∈ [0.14, 0.85] m`.
4. **Auto-ID Vòng trong Không cần Chỉnh PID & Bộ Nâng cấp Song song 4 Tầng ([auto_id.py](anyagv/hardware/auto_id.py), [parallel_enhancer.py](anyagv/control/parallel_enhancer.py)):**
   - Auto-ID khởi động `3–5 s` (quét deadzone, kiểm tra cực tính encoder, nhận dạng đáp ứng bước → tự tổng hợp IMC PI+FF; đạt Gate 3 trên dải biến thiên gain `4×` và trễ `3×`).
   - 4 tầng nâng cấp chuẩn hóa theo kích thước (không cần train lại): `SpatialILC → OnlineSteeringGainCalibrator → CurvatureAdaptiveEMA → InnerWheelAntiStiction`.

---

## Kiến trúc Hệ thống

```mermaid
flowchart LR
    SPEC["RobotSpec (L, V, Ω, T_c)<br/>Hệ Chuẩn hóa Buckingham-Π"] --> BASE["Tầng 2: Nền Vật lý Không thứ nguyên<br/>Midpoint Backstepping + dκ/ds FF + DOB"]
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

## Kết quả Đánh giá (1 File ONNX Duy nhất trên 4 Cỡ AGV: `17 cm → 1.0 m`)

Đánh giá tất định trên **4 cỡ xe × 5 quỹ đạo** (`circle`, `eight`, `butterfly`, `rounded_rect`, `open_point_to_point` = 20 episodes, `300` bước/ep), bật `AegisSafetyShield` + Jerk Limiter (`enable_enhancer=False` để đo thuần lõi Base + ONNX).

> **Ghi chú Ngoại suy Zero-Shot:** Stage 1 chỉ train dải `L ∈ [0.15, 0.70] m`, Stage 2 train dải `L ∈ [0.14, 0.85] m`. Toàn bộ số liệu trên AGV **`1.0 m` (`160 kg`)** đều là **ngoại suy zero-shot** hoàn toàn ngoài dải kích thước huấn luyện.

### 1. Bộ Stress Sim-to-Real Stage 2 (`stage2_payload_slip_stress`)
*Bao gồm `mass ∈ [0.70, 2.10]×`, `inertia ∈ [0.65, 2.40]×`, `lat_slip ≤ 16%`, `deadzone ≤ 10%`, `CoM ∈ ±0.12 L`, dốc `≤ 4°`, `odom_slip_blend ≤ 70%`, trễ `cam ∈ [0, 2]` / `cmd ∈ [0, 1]`, jitter `10%`, blackout liên tiếp `30%` (`150–300 ms`), nhảy tải giữa đường `50%`, và mảng sàn trơn `50%`.*

| Policy / Checkpoint | Tổng `cte/L` (RMSE) | Giảm vs Base | Sai số góc đầu | `OOB` | Bão hòa (`\|a\|>0.9`) | Hồi quy Nominal `cte/L` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Law thuần** (`act=[0,0]`) | `0.1070` | — | `0.1595 rad` | `0.0%` | `0.0%` | `0.0776` |
| **Stage 1 ONNX** (`anyagv_stage1_1m.onnx`, zero-shot) | `0.0339` | `-68.3%` | `0.0986 rad` | `0.0%` | `34.5%` | **`0.0194`** |
| **Stage 2 ONNX** (`anyagv_stage2_3m.onnx`, mặc định) | **`0.0275`** | **`-74.3%`** | **`0.0637 rad`** | **`0.0%`** | **`27.8%`** | `0.0226` (`head 0.0512`) |

### 2. Chi tiết từng cỡ AGV (`anyagv_stage2_3m.onnx` trên Stage 2 Stress)

| Cỡ AGV (`L`, Khối lượng) | Base Law `cte/L` | **Stage 2 ONNX `cte/L`** | Giảm sai số | RMSE Vật lý | Góc đầu (`head`) | Bão hòa (`sat`) | `OOB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`17 cm`** (`0.171 m`, `1 kg`) | `0.0870` | **`0.0233`** | **`-73.2%`** | `4.0 mm` | `0.070 rad` | `26.4%` | `0.0%` |
| **`40 cm`** (`0.400 m`, `18 kg`) | `0.0872` | **`0.0288`** | **`-67.0%`** | `11.5 mm` | `0.064 rad` | `29.8%` | `0.0%` |
| **`70 cm`** (`0.700 m`, `75 kg`) | `0.1290` | **`0.0347`** | **`-73.1%`** | `24.3 mm` | `0.074 rad` | `31.2%` | `0.0%` |
| **`1.0 m`** (`1.000 m`, `160 kg`, **zero-shot**) | `0.1184` | **`0.0212`** | **`-82.1%`** | `21.2 mm` | `0.049 rad` | `23.8%` | `0.0%` |

### 3. Ảnh Quỹ đạo & Biểu đồ Sai số CTE theo Thời gian (Stage 2 Stress)

![Tổng hợp hình số 8 Stage 2](assets/stage2_4size_eight_summary.png)
![Tổng hợp đa quỹ đạo Stage 2](assets/stage2_4size_multi_traj_summary.png)

### 4. Kiểm chứng ONNX Runtime (`models/anyagv_stage2_3m.onnx`)

- **Giao diện:** `raw_obs` (`116D` float32, đã gộp `VecNormalize` + `1D-CNN` + `Actor` + kẹp `[-1, 1]`) → `residual_action` (`2D` float32)
- **Dung lượng:** `339.1 KB` (chi tiết tại [`models/README_MODELS.md`](models/README_MODELS.md))
- **Độ lệch `max |SB3 - ORT|`:** **`5.96e-07`** (`< 1e-5`)
- **Độ trễ CPU đơn luồng:** **`0.0489 ms/step`** (**`20.45 kHz`**)

---

## Cấu trúc Thư mục

```text
anyAGV/
├── .github/workflows/       # CI đa hệ điều hành (lint/hygiene, pytest matrix, ONNX 4-size smoke)
├── assets/                  # Demo GIF 2×2 & ảnh tổng hợp quỹ đạo/CTE Stage 2
├── configs/
│   ├── robots/              # Cấu hình mẫu: mini_robot_17cm.yaml, agv_40cm.yaml, heavy_70cm.yaml
│   └── train_universal.yaml # Curriculum DR đa kích thước 3 giai đoạn
├── anyagv/
│   ├── robot_spec.py        # RobotSpec & hệ chuẩn hóa không thứ nguyên Buckingham-Pi
│   ├── trajectories.py      # Bộ sinh quỹ đạo giải tích & thủ tục tự co giãn theo sân
│   ├── control/             # PhysicsBaseCore, AegisSafetyShield (CBF+Jerk), ParallelEnhancer, OnnxController
│   ├── envs/                # MultiScaleDiffDrivePlant (mass/Iz/CoM/dốc/trượt) & AnyAGVEnv (116D/144D)
│   ├── hardware/            # Auto-ID khởi động 3–5s & bộ điều khiển bánh xe IMC PI+FF
│   └── training/            # RMA Asymmetric PPO, trainer kiểm duyệt theo chặng, eval 4 cỡ, export ONNX
├── models/                  # Các file ONNX phát hành (~339 KB) & bảng mô tả model
├── scripts/                 # Script xuất video MP4 & ảnh tổng hợp so sánh 4 cỡ xe
├── tests/                   # 30 unit test (Gate 0–3, audit Sim-to-Real, chuyển stage, parity ONNX)
├── ARCHITECTURE.md          # Bản thiết kế kỹ thuật 5 tầng đầy đủ
├── CITATION.cff             # Metadata trích dẫn học thuật
├── LICENSE                  # Giấy phép MIT
├── pyproject.toml           # Cấu hình gói & pytest
└── requirements.txt         # Thư viện Python cốt lõi
```

---

## Cài đặt & Lệnh Chạy Nhanh

```bash
conda create -n rl_control python=3.11 -y
conda activate rl_control
pip install -r requirements.txt

# 1. Chạy toàn bộ 30 bài kiểm thử (Gate 0 Buckingham-Pi, Gate 1 CBF, Gate 3 Auto-ID, ONNX parity)
pytest tests/ -v

# 2. Đánh giá Zero-Residual Baseline trên DR Stage 2
python -m anyagv.training.eval_stage1 --stage stage2_payload_slip_stress --baseline --out outputs/baseline_s2.json

# 3. Huấn luyện Stage 2 kiểm duyệt theo chặng (Critic Warmup + Dual Regression Eval)
python -m anyagv.training.train_ppo \
  --stage stage2_payload_slip_stress \
  --regression-stage stage1_nominal_multiscale \
  --resume outputs/stage1_gated/ckpt_1007k \
  --run-dir outputs/stage2_gated \
  --chunk-steps 500000 --total-target-steps 3000000 \
  --n-envs 16 --lr 1e-4 --critic-warmup 100000 --w-act-l2 0.025 \
  --export-onnx models/anyagv_stage2_3m.onnx

# 4. Xuất video MP4 & ảnh tổng hợp 2×2 (tùy chọn: pip install opencv-python pillow)
python scripts/render_stage2_videos.py --onnx models/anyagv_stage2_3m.onnx
```

---

## Hạn chế hiện tại & Lộ trình `v0.2.0`

- **Cập bến trong vùng chết ma sát (`v0.1.0`):** Dưới phạt `w_act_l2` kết hợp vùng chết động cơ lớn (`≤ 10%`), bài toán `open_point_to_point` có thể dừng êm sớm nhẹ (`0.29–0.35 L` so với ngưỡng `0.25 L`) ở cỡ `40 cm` & `1.0 m` (`dock = 50%` Stress / `75%` Nominal; Stage 1 đạt `100%`). Dự kiến xử lý dứt điểm ở `v0.2.0` bằng cách tắt `w_act_l2` trong vùng docking (`dist < 0.8 L`).
- **Stage 3 (`stage3_mm2m_refinement`):** Mở rộng dải train tới `1.0 m`, dốc `6°`, trượt ngang `22%` và tinh chỉnh `MM2M`.
- **Tích hợp phần cứng (Nhóm B):** Mở rộng `AegisSafetyShield` cho vật cản động / vùng cấm, Watchdog + fallback khi quá hạn suy luận ONNX, và cầu nối ROS 2 / Serial / UDP.

---

## Giấy phép

Phát hành theo giấy phép [MIT License](LICENSE).
