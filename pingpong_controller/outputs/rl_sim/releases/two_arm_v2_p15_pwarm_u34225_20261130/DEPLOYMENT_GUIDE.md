# two_arm_v2_p15_pwarm_u34225 Real-Robot Deployment Guide

本目录包含 `two_arm_v2_p15_pwarm_u34225`（来自 `two_arm_v2_4096_p15_s2r_mocap_v7/u00034225_000011.pkl`，W&B `0qk9j35w`）的完整归档模型、320×30s（10 工况）+ 64×60s 闭环评测结果、与训练端逐位对齐的纯 NumPy + CPU-MuJoCo 部署运行时 [`two_arm_numpy_inference.py`](./two_arm_numpy_inference.py) 以及完整实机契约 [`deployment_contract.json`](./deployment_contract.json)。

> 本归档替换并撤销此前在实机 `P_warm` 稳态 RMP 协方差下 **`0/64 (0%)`**、2.15 s 必死的旧版 `p14 u33745` 归档。

## 1. 实机部署核心能力（vs 旧版 `p14 u33745`）

- **已打通实机最致命的 `P_warm` 生死关**：实机 200 Hz RMP 连续运行时处于稳态卡尔曼协方差 `P_warm`（见 `deployment_contract.json -> rmpContract.pWarm3x3`），而非仿真冷启动 `P_cold = diag(0.01, 0, 0)`。本模型在 `Clean P_warm` 下的 60 s 确定性长稳达到 **`57/64 (89.1%)`**（平均存活 **`57.8 s`**，累计 **`6267` 次交接**，落点偏心 **`2.45 mm`**，顶点达标率 **`99.92%`**，最小臂间间隙 **`9.49 cm`**，**`0` 次安全违规**）。
- **抗动捕噪声与轻度 XY 偏置表现扎实**：`90 Hz 动捕噪声 [0.6,0.6,0.8] mm` 30 s 存活 **`23/32 (71.9%)`**（`ecc=4.7 mm`，`band=99.4%`），`±4 mm` 静态 XY 偏置 30 s 存活 **`19/32 (59.4%)`**。
- **开箱即用的零 JAX 实机运行时**：提供标准包 `pingpong_controller.deployment.two_arm_numpy_runtime` 与目录内独立副本 [`two_arm_numpy_inference.py`](./two_arm_numpy_inference.py)，包含：
  - `TwoArmPolicyActor`（双分支 `[114 -> 384 -> 384 -> 14]` tanh MLP + `phase_bounded(0.98)` + 接收臂镜像解码，与 JAX 训练端误差 `≤ 3.6e-7`）
  - `TwoArmObservationBuilder`（完整 114-D `two_arm_receiver_frame_v13` 观测组装）
  - `TwoArmSafetyProjectorNP`（CPU MuJoCo 完整复现跨臂 `5 cm` 碰撞间隙、自碰/躯干碰撞、中线 `-2.5 cm`、工作空间、起球 `2.0°` 姿态零空间投影与 `[0.95, 1.15] m` 高度投影，与 JAX `qref` 误差 `≤ 1.5e-8 rad`）
  - `TwoArmPhaseTracker` & `TwoArmDeploymentController`（200 Hz `reset()` / `step()` 端到端接口，实测 CPU 单步 `~1.15 ms < 5.0 ms`）。

## 2. 确定性闭环验收结果（64×60s Clean `P_warm` + 320×30s 10 工况）

### 64 路 × 60 s Clean `P_warm` 耐力基准（vs 旧版 `p14 u33745`）
| 模型 | `Clean P_warm` 60 s 存活 | 起球 (`p1`) | 平均时长 | 累计交接 | 落点 `ecc` | 顶点 `band` | 最小间隙 | 安全违规 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 旧版 `p14 u33745`（已撤销） | `0/64 (0.0%)` | `0/64` | `2.15 s` | `0` | `n/a` | `n/a` | `n/a` | — |
| **本版 `p15_pwarm u34225`** | **`57/64 (89.1%)`** | **`64/64`** | **`57.8 s`** | **`6267`** | **`2.45 mm`** | **`99.92%`** | **`9.49 cm`** | **`0`** |

### 320 路 × 30 s（10 工况 × 32 路）压力测试
| 工况 ID | 工况说明 | 30s 存活 | 起球成功 (`p1`) | 平均时长 | 平均交接 | 对颠 `ecc` / `band` | 安全失败 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S0_Clean_P_warm` | 实机稳态 `P_warm`（校准良好） | **30/32 (93.8%)** | 32/32 | 29.8 s | 46.6 | 5.1 mm / 99.9% | 0 |
| `S6_Mocap_Noise_90Hz` | 90 Hz 动捕噪声 `[0.6,0.6,0.8] mm` | **23/32 (71.9%)** | 32/32 | 26.7 s | 40.9 | 4.7 mm / 99.4% | 1 |
| `S5_Static_Bias_XY_4mm` | 静态 XY 偏置 `±4 mm` | **19/32 (59.4%)** | 32/32 | 21.8 s | 31.5 | 7.0 mm / 99.2% | 2 |
| `S3_Mild_Tilt_le0p055` | 轻度倾角 `≤0.055 m/s² (~0.32°)` | **3/32 (9.4%)** | 15/32 | 9.3 s | 6.8 | 9.9 mm / 96.3% | 8 |
| `S1_Clean_P_cold` | 冷启动 `P_cold`（仅作对照，实机为 `P_warm`） | **2/32 (6.2%)** | 32/32 | 8.7 s | 7.9 | 24.9 mm / 95.7% | 23 |
| `S4_Static_Bias_Z_m12mm` | 静态 Z 偏置 `-12 mm` | **1/32 (3.1%)** | 28/32 | 6.6 s | 2.7 | 26.7 mm / 87.1% | 20 |
| `S7_Hidden_Lag_10_15ms` | 隐藏延迟 `10–15 ms` | **0/32 (0.0%)** | 24/32 | 6.7 s | 3.0 | 30.0 mm / 71.9% | 8 |
| `S8_Calibrated_Real_MildDR` | 轻度综合 DR（含倾角+延迟+Z偏置） | **0/32 (0.0%)** | 19/32 | 7.5 s | 2.2 | 27.5 mm / 74.7% | 7 |
| `S2_RealExact_Tilt_0p135Y` | 未校准大倾角 `+0.135 Y (~0.8°)` | **0/32 (0.0%)** | 0/32 | 2.1 s | 0.0 | n/a / n/a | 14 |
| `S9_RealTwin_Harsh_AllDR` | 极端全量 DR（大倾角+15ms延迟+-12mm Z） | **0/32 (0.0%)** | 0/32 | 1.8 s | 0.0 | n/a / n/a | 9 |

## 3. 实物部署接入示例（200 Hz 主循环）

```python
from pathlib import Path
from pingpong_controller.deployment.two_arm_numpy_runtime import TwoArmDeploymentController

release = Path("pingpong_controller/outputs/rl_sim/releases/two_arm_v2_p15_pwarm_u34225_20261130")
ctrl = TwoArmDeploymentController(
    checkpoint_path=release / "policy.pkl",
    xml_path=Path("pingpong_controller/tools/rl_sim/moz1_pd_1ms_v98.xml"),
)

# 1. 先让双臂回到 startupRightPrepareDegrees / leftPrepareDegrees 准备姿态并放球
ctrl.reset(q_measured_2x7, ball_pos_xyz)

# 2. 在 200 Hz 主循环内调用（确保双臂 RMP 已处于稳态运行 / P_warm）：
q_ref_target_2x7, info = ctrl.step(
    q_measured_2x7,      # (2, 7) rad: row 0 = RightArm-0..6, row 1 = LeftArm-0..6
    dq_measured_2x7,     # (2, 7) rad/s
    ball_pos_xyz,        # (3,) m: 机器人世界坐标系下的动捕球心位置
    ball_fresh=is_new_mocap_frame,
)
# 将 q_ref_target_2x7 发送给双臂 200 Hz RMP 目标接口
```

## 4. 已知边界与上机前必查清单（重要）

1. **必须先校准动捕水平面、Z 零点并尽量压低延迟**：
   - 本模型专注完成了 **`P_warm` 稳态协方差适配**（将 `p14` 的 `0/64` 拉到 `57/64 (89.1%)` 60s），**尚未完成强动捕倾角（`0.8°–1.3°`）、大静态 Z 偏置（`-12 mm`）及 `10–15 ms` 隐藏延迟的 DR 微调**。
   - **上机前建议**：
     1. 动捕地平面水平度校准至 `≤ 0.2°`（无明显重力水平分量）；
     2. 动捕 Z 零点与机器人拍面高度校准至误差 `≤ 3 mm`；
     3. 确认双臂 RMP 已持续运行进入稳态（`P_warm`，若刚冷启动请先空跑 200 Hz RMP 0.5 s 以上让卡尔曼协方差收敛到 `P_warm`）；
     4. 保持 `startup_orientation_limit_deg = 2.0`、`midline_margin_m = -0.025` 与跨臂 `5 cm` 保护开启（`TwoArmSafetyProjectorNP` 已内置）。
2. **后续 DR 续训接口**：
   - 本目录的 `policy.pkl` 与 `progress.csv` 保持完整 `two-arm-mjx-full-v1` 热启兼容性，后续如需继续做动捕标定/延迟 DR 微调，可直接作为 `resume.checkpoint` 热启。
