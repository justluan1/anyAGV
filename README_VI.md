# anyAGV (`v0.3.0`)

[![CI](https://github.com/justluan1/anyAGV/actions/workflows/ci.yml/badge.svg)](https://github.com/justluan1/anyAGV/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> Ngôn ngữ: [English](README.md) | **Tiếng Việt**

> **Câu hỏi cốt lõi:** *Làm sao để một model duy nhất (`339 KB`) chạy thẳng từ robot `1 kg` (`17 cm`) sang AGV `160 kg` (`1.0 m`, zero-shot) — không train lại, không tune PID tay và không vỡ an toàn?*

**Lõi Điều khiển Residual RL Vật lý Bất biến Tỷ lệ & Lá chắn An toàn Aegis CBF cho Mọi AGV Dẫn động Vi sai.**  
Phiên bản kế nhiệm tổng quát hóa từ [SafeServo](https://github.com/justluan1/SafeServo) (`v3.0`, trước đây là `mobile_robot_tracking_rl`), thay thế toàn bộ hằng số gắn cứng của một robot đơn lẻ bằng **kiến trúc điều khiển & RL không thứ nguyên theo định lý Buckingham-$\Pi$**, cho phép **1 file ONNX duy nhất (`339 KB`)** chạy xuyên dải từ **mini-robot `17 cm` (`1 kg`) tới AGV công nghiệp `1.0 m` (`160 kg`, ngoại suy zero-shot)** trên **13 họ quỹ đạo (gồm 3 họ chưa từng thấy khi train)** dưới điều kiện sàn trơn, nhảy tải đột ngột, dốc `4°` và mất định vị `150–300 ms` — giữ **`0/104 OOB`** trên cả 2 bộ seed Stress độc lập (`base_seed=2026` & `3000`).

![Demo 4 cỡ xe Stage-2](assets/anyagv_stage2_demo.gif)

---

## Điểm mới của `v0.3.0` (Visual-Inertial Slip DOB, Hàm thưởng Bù trượt & Bộ hình IEEE `220 dpi`)

1. **Visual-Inertial Slip DOB & Tích phân CTE chống windup ([physics_base.py](anyagv/control/physics_base.py)):**
   - Hòa trộn vận tốc góc thị giác `d(θ_obs)/dt` đã lọc gai vào bộ quan sát nhiễu DOB chuẩn Buckingham-$\Pi$ (100% không dùng privileged data), phát hiện trượt ngang mù encoder và cắt sai số **Base Law thuần `-33.6%`** (`0.1330 L → 0.0883 L`, vượt cả `Adaptive SMC` `0.1138 L` ngay cả khi chưa bật RL).
   - Bổ sung tích phân CTE có kẹp biên (`ki_ey`) và tách riêng phanh lùi giữ dốc tại đích (`dist_fade`) khỏi hệ số tắt residual (`min(dist_goal, s_rem)`).
2. **Hàm thưởng khung đất không phạt bù trượt & Vá sốc khởi động ([universal_env.py](anyagv/envs/universal_env.py), [onnx_controller.py](anyagv/control/onnx_controller.py)):**
   - Đổi `cost_wheel` từ tốc độ bánh động học sang vận tốc khung đất `(v_long, w_true)`, thêm hạt nhân chính xác đa tầng (`σ = 0.020 / 0.065 L`) và góc hướng tinh (`σ_θ = 0.085 rad`).
   - Vá triệt để lỗi khởi động `t=0`: làm ấm lịch sử, đồng bộ `core.prev_cmd = (v0, w0)`, và giữ `w_nom_filt` ở 2 bước đầu (`len(w_cmd_delay_q) < 2`), đạt **`0/104 OOB`** (`seed=2026`: **`0.0211 L`**, Unseen **`0.0198 L`**, `Head 0.056 rad`; `seed=3000`: **`0.0352 L`**, Unseen **`0.0254 L`**, `1.0 m [0-shot] 0.0170 L`).
3. **Bộ hình chuẩn MATLAB / Simulink / IEEE (`220 dpi`) ([plot_publication_figures.py](scripts/plot_publication_figures.py)):**
   - Thiết kế lại toàn bộ đồ thị với khung 2D auto-zoom sát quỹ đạo, vòng chưa đi màu xám nhạt + đường tham chiếu đứt đen trên cùng (`zorder=6`), thanh legend ngang hợp nhất, gộp nền nhiễu liên tục, và thêm **ma trận heatmap `13 quỹ đạo × 6 bộ điều khiển`**.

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

### Công thức Toán học Cốt lõi

1. **Hệ chuẩn hóa không thứ nguyên Buckingham-Π (`robot_spec.py`):**

```math
L = L_{\text{track}}, \quad V = v_{\max}, \quad T_c = \frac{L}{V}, \quad \Omega = \min\!\left(\omega_{\max},\; \frac{2V}{L}\right)
```

```math
\tilde{e}_x = \frac{e_x}{L}, \quad \tilde{e}_y = \frac{e_y}{L}, \quad \tilde{\kappa} = \kappa L, \quad \tilde{\tau}_m = \frac{\tau_m}{T_c}, \quad \tilde{v} = \frac{v}{V}, \quad \tilde{\omega} = \frac{\omega}{\Omega}
```

   *Bất biến then chốt:* $|\tilde{\kappa}| = 2$ luôn tương ứng điểm quay quanh bánh trong ($v_{\text{in}} = 0$), bất kể cỡ xe (`17 cm` hay `1.0 m`), với $L_{\text{track}}$ là `axle_track_m`.

2. **Visual-Inertial Delay-Matched Slip DOB (`physics_base.py`):**

```math
\omega_{\text{meas}} = (1 - \beta)\,\omega_{\text{odom}} + \beta\,\omega_{\text{cam,LPF}}, \qquad \hat{d}_\omega \leftarrow \mathrm{clip}\!\left(\hat{d}_\omega + \gamma_{\text{dob}}\big(k_{\text{dob}}(\omega_{\text{meas}} - \hat{\omega}_{\text{nom}}) - \hat{d}_\omega\big),\; \pm 0.28\,\Omega\right)
```

   Hòa trộn vận tốc góc thị giác đã lọc gai $\omega_{\text{cam}} = \mathrm{wrap}(\Delta\theta_{\text{obs}})/\Delta t$ với encoder để phát hiện trượt ngang mù encoder (không dùng privileged data).

3. **Hàm rào chắn giải tích Aegis Braking-Cone CBF (`aegis_cbf.py`):**

```math
d_{\text{safe}}(v) = m_{\text{wall}} + \frac{v^2}{2\,a_{\text{brake,eff}}}, \qquad v_{\text{lim}}(d_{\text{cl}}) = \sqrt{2\,(0.667\,a_{\text{brake,eff}})\,\max\!\left(0,\; d_{\text{cl}} - m_{\text{wall}} - p_{\text{pad}}\right)}
```

   tự động giảm gia tốc phanh $a_{\text{brake,eff}}$ trên sàn trơn, chiếu nghiệm đóng `O(1)` (không dùng QP solver, `< 0.02 ms/step`, `0/104 OOB`).

---

## Bộ Benchmark & Ablation (`13` Quỹ đạo × `4` Cỡ xe = `52` Episodes Stage-2 Stress)

Tái lập hoàn toàn bằng `python scripts/eval_benchmarks_and_ablation.py`. Mọi bộ điều khiển chạy trên **cùng bộ seed Stage-2 Heavy Stress** (`mass ∈ [0.70, 2.10]×`, `inertia ∈ [0.65, 2.40]×`, `lat_slip ≤ 16%`, `deadzone ≤ 10%`, `CoM ∈ ±0.12 L`, dốc `≤ 4°`, `odom_slip_blend ≤ 70%`, trễ `cam/cmd` + `10%` jitter, `30%` blackout `150–300 ms`, `50%` nhảy tải, `50%` mảng sàn trơn) cùng lá chắn `AegisSafetyShield` & Jerk Limiter bậc 2.

> **Kiểm chứng Zero-Shot kép:** Tập train chỉ dùng `L ∈ [0.14, 0.85] m` trên `10` họ quỹ đạo. Cả **AGV công nghiệp `1.0 m` (`160 kg`)** lẫn **`3` quỹ đạo đánh dấu `*` (`rose3`, `lissajous_2_3`, `star_petal`)** đều là kiểm thử **zero-shot chưa từng thấy**.

### 1. Bộ điều khiển Kinh điển vs `anyAGV v0.3.0` (RMSE / Max tính theo bội số của `L`, `base_seed=3000`)

![So sánh bộ điều khiển kinh điển vs anyAGV v0.3.0](assets/benchmark_classical_vs_anyagv.png)
![Ma trận Heatmap 13 quỹ đạo](assets/benchmark_per_trajectory_heatmap.png)

| Quỹ đạo (`*` = Chưa từng thấy) | `Kanayama` | `Backstepping` | `Adaptive SMC` | `NMPC (H=8)` | `Base Law` | **`anyAGV v0.3.0`** |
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
| **10 Quỹ đạo đã train (RMSE)** | `0.1982 L` | `0.1805 L` | `0.1190 L` | `0.1304 L` | `0.0902 L` | **`0.0376 L`** (`-58.3%` vs Base VisDOB) |
| **3 Quỹ đạo Zero-Shot (RMSE)** | `0.1577 L` | `0.1399 L` | `0.0944 L` | `0.1608 L` | `0.0813 L` | **`0.0254 L`** (`-68.8%` vs Base VisDOB) |
| **Tổng 13 Quỹ đạo (RMSE)** | `0.1896 L` | `0.1720 L` | `0.1138 L` | `0.1380 L` | `0.0883 L` | **`0.0352 L`** (`thấp hơn 3.2×–5.4×`) |
| **Góc đầu / Tốc độ / OOB** | `0.130 / 0.971 / 0/52` | `0.100 / 0.983 / 0/52` | `0.146 / 1.184 / 0/52` | `0.130 / 0.898 / 0/52` | `0.116 / 0.985 / 0/52` | **`0.063 / 0.815 / 0/52`** |
| **Độ trễ tính toán (1 nhân CPU)** | `0.0301 ms` | `0.0334 ms` | `0.0333 ms` | `2.4058 ms` | `0.0011 ms` | **`0.0561 ms`** *(ONNX thuần; `0.1264 ms` e2e)* |

> **Kiểm chứng kép 2 bộ seed (`0/104 OOB`):** Trên tập seed độc lập `base_seed=2026` (52 kịch bản Stress), `anyAGV v0.3.0` đạt **`0.0211 L` tổng 13 quỹ đạo**, **`0.0198 L` Unseen Zero-Shot**, **`0.056 rad` góc đầu**, và **`0.0153–0.0160 L`** trên Stage-1 Nominal. Trên `seed=3000`, `12/13` quỹ đạo liên tục đạt **`0.0129–0.0363 L`** (**`4.0×–5.8×`** tốt hơn bộ điều khiển kinh điển mạnh nhất), chỉ có 1 tập `17 cm open_point_to_point` đậu tĩnh trên dốc xuôi `3.3°` kéo trung bình cột `open_point_to_point`.

### 2. Nghiên cứu Triệt tiêu (Ablation Study — Buckingham-$\Pi$ + RMA & 4 Tầng Enhancer)

![Biểu đồ Ablation Khoa học](assets/ablation_study_summary.png)

#### A. Ablation Gap-1 (Train thật từ đầu trên cùng curriculum `13` Quỹ đạo × `4` Cỡ xe, `base_seed=3000`)
Tái lập bằng `scripts/train_ablation_baselines.py`:

| Biến thể | Tổng 13 `cte/L` | Seen 10 | Unseen 3 | `17 cm` | `40 cm` | `70 cm` | **`1.0 m` [0-shot]** | Góc đầu | `OOB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Law** (`v0.3.0` VisDOB + IntCTE) | `0.0883` | `0.0902` | `0.0813` | `0.1061` | `0.0786` | `0.0839` | `0.0817` | `0.116` | `0/52` |
| **No-RMA (Thuần Buckingham-$\Pi$)** *(tắt 72D history)* | `0.0426` | `0.0434` | `0.0402` | **`0.0518`** | `0.0487` | `0.0381` | `0.0277` | `0.090` | `0/52` |
| **No-Buckingham (RMA tọa độ thô)** *(m, m/s, rad/s)* | `0.0526` | `0.0537` | `0.0490` | `0.0792` | `0.0422` | `0.0309` | `0.0455` | `0.100` | `0/52` |
| **`anyAGV v0.3.0` Full** (`Buck-Pi + RMA 1D-CNN`) | **`0.0352`** | **`0.0376`** | **`0.0254`** | `0.0574` | **`0.0311`** | **`0.0201`** | **`0.0170`** (`17.0 mm`) | **`0.063`** | **`0/52`** |

- **Kết luận khoa học:** Kết hợp Buckingham-$\Pi$ với 1D-CNN RMA đạt **`0.0170 L` (`17.0 mm`)** zero-shot trên AGV `1.0 m` (`160 kg`, tốt hơn **2.7×** so với `No-Buckingham` `0.0455 L` và **1.6×** so với `No-RMA` `0.0277 L`) và kéo sai số 3 quỹ đạo mới chưa thấy về **`0.0254 L`** (`seed=3000`) / **`0.0198 L`** (`seed=2026`).

#### B. Ablation 4 Tầng Parallel Enhancer (trên nền `anyAGV v0.3.0`, 15 s Stress)

| Biến thể (`OOB = 0/52` toàn bộ) | Tổng 13 `cte/L` | Seen 10 `cte/L` | Unseen 3 Zero-Shot `cte/L` | Góc đầu (`head`) |
| :--- | :---: | :---: | :---: | :---: |
| `v0.3.0` Base + ONNX | **`0.0352`** | `0.0376` | **`0.0254`** | `0.063` |
| `+SpatialILC` *(học lặp quỹ đạo kín)* | **`0.0352`** | `0.0376` | **`0.0254`** | `0.063` |
| `+GainCal` *(hiệu chỉnh độ lợi lái)* | `0.0365` | `0.0390` | `0.0263` | `0.063` |
| `+AdaptiveEMA` *(lọc thích nghi độ cong)* | `0.0359` | `0.0380` | `0.0279` | **`0.061`** |
| `+AntiStiction` *(chống khựng bánh trong)* | `0.0354` | `0.0379` | `0.0255` | `0.063` |
| `Full +4L Enhancer` | `0.0356` | **`0.0373`** | `0.0288` | `0.064` |

### 3. Phân rã sai số theo Chế độ Nhiễu & Kiểm chứng Kép (`104` Kịch bản Stress)

![Phân rã sai số đa seed và chế độ nhiễu](assets/fig_size_and_regime_breakdown.png)

| Biến thể (`base_seed=2026`, `52` Stress eps) | Đường thẳng sạch | Cua sạch | Mất camera | Mảng sàn trơn | Nhảy tải | Trễ cao (`100 ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Round 1` *(Chưa có VisDOB)* | `1.66% L` | `2.43% L` | `2.78% L` | `3.04% L` | `3.21% L` | `3.35% L` |
| `Round 3` *(Trước vá hill-hold)* | **`1.55% L`** | `2.13% L` | `2.63% L` | `2.72% L` | `2.74% L` | `2.85% L` |
| **`anyAGV v0.3.0 Final`** *(Live)* | `1.76% L` | **`1.95% L`** | **`2.22% L`** | **`2.53% L`** | **`2.20% L`** | **`1.80% L`** |

### 4. Đồ thị Quỹ đạo, `x(t)/y(t)` & CTE theo Thời gian (Chuẩn MATLAB / Simulink, `220 dpi`)

![Tổng hợp quỹ đạo đa dạng & chưa từng thấy](assets/stage2_v2_unseen_diverse_summary.png)
![Tổng hợp hình số 8 Stage 2](assets/stage2_4size_eight_summary.png)
![Tổng hợp đa quỹ đạo Stage 2](assets/stage2_4size_multi_traj_summary.png)

### 5. Kiểm chứng ONNX Runtime (`models/anyagv_stage2_3m.onnx`)

- **Giao diện:** `raw_obs` (`116D` float32, đã gộp `VecNormalize` + `1D-CNN` + `Actor` + kẹp `[-1, 1]`) → `residual_action` (`2D` float32)
- **Dung lượng:** `339.1 KB` (chi tiết tại [`models/README_MODELS.md`](models/README_MODELS.md))
- **Độ lệch `max |SB3 - ORT|`:** **`7.75e-07`** (`< 1e-5`)
- **Độ trễ CPU đơn luồng:** **`0.0561 ms/step`** ONNX thuần (**`17.83 kHz`**, nhanh hơn `NMPC H=8` **43 lần**; `0.1264 ms/step` toàn vòng Python)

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

# 3. Tái lập toàn bộ Benchmark kinh điển (Kanayama/BS/SMC/NMPC) + Ablation Gap-1 (~2 phút CPU)
python scripts/eval_benchmarks_and_ablation.py --onnx models/anyagv_stage2_3m.onnx
# (Tùy chọn: train lại từ đầu 2 biến thể Ablation Gap-1)
python scripts/train_ablation_baselines.py --mode both --stage1-steps 400000 --stage2-steps 800000

# 4. Xuất toàn bộ đồ thị 220 dpi chuẩn IEEE/MATLAB (poster 4x4, Pareto, Ablation, Heatmap)
python scripts/plot_publication_figures.py --onnx models/anyagv_stage2_3m.onnx

# 5. Xuất video MP4 & GIF chuẩn MATLAB/Simulink (tùy chọn: pip install opencv-python pillow)
python scripts/render_stage2_videos.py --onnx models/anyagv_stage2_3m.onnx
```

---

## Lộ trình `v0.4.0`

- **Train mới Stage-1 → Stage-2 trên lõi `v0.3.0` VisDOB:** Huấn luyện lại từ đầu trên lõi Visual-Inertial DOB + đồng bộ `prev_cmd` để đưa tốc độ bám về `≥ 0.90 × v_gov` mà vẫn giữ `< 0.020 L` CTE.
- **Stage 3 (`stage3_mm2m_refinement`):** Đưa toàn bộ `1.0 m` vào tập train, nâng dốc lên `6°`, trượt ngang `22%` và tối ưu giữ dốc khi cập bến.
- **Tích hợp phần cứng (Nhóm B):** Mở rộng `AegisSafetyShield` cho vật cản động / vùng cấm, Watchdog + fallback khi quá hạn suy luận ONNX, và cầu nối ROS 2 / Serial / UDP.

---

## Giấy phép

Phát hành theo giấy phép [MIT License](LICENSE).
