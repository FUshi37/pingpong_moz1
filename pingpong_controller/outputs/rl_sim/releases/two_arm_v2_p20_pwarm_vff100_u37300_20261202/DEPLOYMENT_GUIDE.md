# two_arm_v2_p20_pwarm_vff100_u37300 Real-Robot Deployment Guide

本目录包含修复**真机伺服速度前馈（`+(Kv/Kp)*qd_ref`, `vff=1.00`）训练植物根因**后的正式实机发布模型 `two_arm_v2_p20_pwarm_vff100_u37300`（来源 `two_arm_v2_4096_p20_pwarm_vff100_final/u00037300_000003.pkl`）、全套真机满前馈 `320×30s + 64×60s` 评测报告、零 JAX 纯 NumPy + CPU-MuJoCo 独立运行时 [`two_arm_numpy_inference.py`](./two_arm_numpy_inference.py) 以及完整实机契约 [`deployment_contract.json`](./deployment_contract.json)。

> **为什么必须升级至本版本（取代旧版 `p15 u34225`）**：旧版 `u34225` 训练时环境丢弃了 RMP 输出速度 `qd_hist`，导致 MuJoCo `<position kp kv>` 缺少 `+(Kv/Kp)*qd_ref`（`Kv/Kp = 52–122 ms`），虚拟臂比真机慢 `40–45 ms`、拍速低 `31%`。在真机满前馈（`vff=1.00`）植物下，旧版 `u34225` 在零误差理想条件下亦 **`0/64 (0.0%)`**、约 `1.6–2.3 s`（`phase=0`、`0` 交接）必败；本版在修复训练植物（提交 `4efc173`）后经 `vff: 0.20 → 0.40 → 0.60 → 0.80 → 1.00` 课程渐进适配与精调，在真机满前馈 + `P_warm` 植物下全面达标。

## 1. 核心验收成绩（真机满前馈 `vff=1.00` + `P_warm=1.0`）

### A. 64 路 × 60 s Clean `P_warm` 确定性耐力基准（`vff=1.00`）
| 模型 | 60 s 存活 | 起球 (`p1`) | 平均时长 | 累计交接 | 落点 `ecc` | 顶点 `band` | 最小间隙 | 安全违规 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 旧版 `p15 u34225`（缺前馈植物训练） | `0/64 (0.0%)` | `0/64` | `1.6 s` | `0` | `n/a` | `n/a` | `21.55 cm` | `64` |
| **本版 `p20_vff100 u37300`** | **`59/64 (92.2%)`** | **`64/64`** | **`58.8 s`** | **`6245` (97.6/路)** | **`12.07 mm`** | **`97.39%`** | **`9.10 cm`** | `5` (`fc=5` 边界) |

### B. 零 JAX 纯 NumPy 控制器 + Float64 CPU MuJoCo（`vc=True, P_warm`）闭环验证
- **单种子 Clean 60 s**：**`60.00 / 60.00 s` 满时长存活**，`4.805 s` 稳定起球切入双臂对颠，累计 **`97` 次交接**，双臂最小间隙 **`11.02 cm`**，纯 NumPy 与 JAX 策略动作最大误差 **`6.56e-7`**，单步 CPU 耗时中位数 **`0.87 ms`** / `p99 = 1.45 ms`（远小于 200 Hz 周期 `5.0 ms`）。
- **8 组随机放球偏置（`±3 mm`）+ 90 Hz 动捕噪声（`[0.6, 0.6, 0.8] mm`）× 30 s**：**`8/8 (100.0%)` 全部满时长存活**（平均 `30.00 s`、平均 **`46.4` 次交接**、最小间隙 **`9.88 cm`**）。
- **同环境旧版 `u34225` 对照**：`2.33 s` 落球（`phase=0, 0` 次交接，`x = -0.366 m`），精确复现真机失败现象。

### C. 320 路 × 30 s（10 工况 × 32 路，`vff=1.00`）压力测试
| 工况 ID | 工况说明 | 30 s 存活 | 起球成功 (`p1`) | 平均时长 | 平均交接 | 对颠 `ecc` / `band` | 安全失败 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S0_Clean_P_warm` | 实机稳态 `P_warm` + 满前馈（校准良好） | **32/32 (100.0%)** | 32/32 | 30.0 s | 46.0 | 11.3 mm / 98.0% | 0 |
| `S5_Static_Bias_XY_4mm` | 静态 XY 偏置 `±4 mm` | **30/32 (93.8%)** | 32/32 | 29.3 s | 44.8 | 12.2 mm / 97.8% | 2 |
| `S6_Mocap_Noise_90Hz` | 90 Hz 动捕噪声 `[0.6,0.6,0.8] mm` | **28/32 (87.5%)** | 32/32 | 29.0 s | 44.3 | 12.1 mm / 97.6% | 4 |
| `S3_Mild_Tilt_le0p055` | 轻度倾角 `≤0.055 m/s² (~0.32°)` | **20/32 (62.5%)** | 28/32 | 22.3 s | 29.6 | 12.1 mm / 96.0% | 8 |
| `S8_Calibrated_Real_MildDR` | 轻度综合 DR（含倾角+延迟+Z偏置） | **9/32 (28.1%)** | 32/32 | 16.0 s | 20.9 | 15.1 mm / 94.9% | 22 |
| `S7_Hidden_Lag_10_15ms` | 隐藏延迟 `10–15 ms` | **8/32 (25.0%)** | 32/32 | 14.3 s | 17.5 | 19.5 mm / 83.6% | 20 |
| `S4_Static_Bias_Z_m12mm` | 静态 Z 偏置 `-12 mm` | **1/32 (3.1%)** | 11/32 | 10.8 s | 5.5 | 9.2 mm / 100.0% | 16 |
| `S1_Clean_P_cold` | 冷启动 `P_cold`（仅作对照，实机为 `P_warm`） | **0/32 (0.0%)** | 0/32 | 1.1 s | 0.0 | n/a / n/a | 0 |
| `S2_RealExact_Tilt_0p135Y` | 未校准大倾角 `+0.135 Y (~0.8°)` | **0/32 (0.0%)** | 0/32 | 1.3 s | 0.0 | n/a / n/a | 32 |
| `S9_RealTwin_Harsh_AllDR` | 极端全量 DR（大倾角+15ms延迟+-12mm Z） | **0/32 (0.0%)** | 0/32 | 2.5 s | 0.0 | n/a / n/a | 29 |

## 2. 实物部署接入说明（200 Hz 主循环）

实机底层伺服原生追踪 RMP 的 `(q_ref, qd_ref)`，**实机推理接口与 `u34225` 完全一致，无需改动底层伺服或 RMP 接线**，只需替换模型路径为本目录的 `policy.pkl`：

```python
from pathlib import Path
from pingpong_controller.deployment.two_arm_numpy_runtime import TwoArmDeploymentController

release = Path("pingpong_controller/outputs/rl_sim/releases/two_arm_v2_p20_pwarm_vff100_u37300_20261202")
ctrl = TwoArmDeploymentController(
    checkpoint_path=release / "policy.pkl",
    xml_path=Path("pingpong_controller/tools/rl_sim/moz1_pd_1ms_v98.xml"),
)

# 1. 双臂回到 startupRightPrepareDegrees / leftPrepareDegrees 准备姿态并放球
ctrl.reset(q_measured_2x7, ball_pos_xyz)

# 2. 在 200 Hz 主循环中运行（确认双臂 RMP 已进入稳态 P_warm）：
q_ref_target_2x7, info = ctrl.step(
    q_measured_2x7,      # (2, 7) rad: row 0 = RightArm-0..6, row 1 = LeftArm-0..6
    dq_measured_2x7,     # (2, 7) rad/s
    ball_pos_xyz,        # (3,) m: 机器人世界坐标系动捕球心位置
    ball_fresh=is_new_mocap_frame,
)
# 将 q_ref_target_2x7 直接发送给双臂 200 Hz RMP 目标接口
```

## 3. 上机前必查清单与已知边界

1. **动捕与 RMP 标定要求**：
   - 动捕水平度校准至 `≤ 0.3°`（本版在 `≤ 0.32°` 轻度倾角下已有 `62.5%` 30 s 存活，但在 `0.8°` 未校准大倾角下仍会失稳）；
   - 动捕 Z 零点与机器人拍面高度校准至误差 `≤ 3 mm`（避免 `-12 mm` 大静态 Z 偏置）；
   - 放球前保持 200 Hz RMP 空跑 `≥ 0.5 s` 使卡尔曼协方差收敛至 `P_warm`；
   - 保持 `TwoArmSafetyProjectorNP` 内置的跨臂 `5 cm` 间隙保护、中线 `-2.5 cm`、工作空间边界与起球 `2.0°` 姿态限制开启。
2. **后续 DR 续训兼容**：
   - 本目录 `policy.pkl` 与 `progress.csv`（完整 `1..37300` 因果前缀）保留完整 `two-arm-mjx-full-v1` 热启兼容性，如实机采集到残余倾角/延迟分布，可直接作为 `resume.checkpoint` 在 `vff=1.00` 下继续微调。
