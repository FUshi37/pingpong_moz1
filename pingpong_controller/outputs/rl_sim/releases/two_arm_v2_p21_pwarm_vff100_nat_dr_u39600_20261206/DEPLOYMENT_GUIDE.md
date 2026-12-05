# two_arm_v2_p21_pwarm_vff100_nat_dr_u39600 Real-Robot Deployment Guide

本目录包含面向 Dec 3 实机上机失败根因与自然起球问题全面重构并验证通过的正式双臂发布模型 `two_arm_v2_p21_pwarm_vff100_nat_dr_u39600`（来源 `two_arm_v2_4096_p21c_r5_full_polish/u00039600_000004.pkl`）、全套 `416×30s + 64×60s + Zero-JAX Float64 CPU MuJoCo` 评测报告、独立纯 NumPy 运行时 [`two_arm_numpy_inference.py`](./two_arm_numpy_inference.py) 与完整契约 [`deployment_contract.json`](./deployment_contract.json)。

## 1. 相对 `u37300` 的五大核心修复

1. **V325 风格零下压自然起球（彻底重建 Branch 0）**：
   - 将 `startup_reference_z_min_m` 从 `0.95 m` 提高至 `1.000 m`，并在首击 `flight_id == 0` 施加 `startup_prelaunch_dip_cost_per_s`；
   - 首击前下压从 `u37300` 的 `-41.1 mm`（实机）/ `-37.6 mm`（仿真）降至 **`-0.05 mm`**（与 V325 实机 `165536` 的 `-0.1 mm` 持平）；
   - 前 3 击 XY 最大漂移仅 **`11.2 mm`**（优于 V325 实机 `13.5–17.6 mm`），关节角速度 RMS **`44.8°/s`**（优于 V325 `54°/s`），最大倾角从 `7.48°` 甩腕降至 **`2.97°`**，顶点爬坡 **`[1.148, 1.285, 1.350, 1.430, 1.420] m`** 单调丝滑。
2. **释放起球抗偏斜姿态权限（消除 `2.0°` CBF 依赖）**：
   - 将 `startup_orientation_limit_deg` 从 `2.0°` 提升至 `5.0°`（对齐 V321/V325 `u7447`），彻底摆脱旧版 Branch 0 依赖 `2.0°` CBF 强截的隐患，纯 NumPy 单步耗时中位数从 `1.18 ms` 降至 **`0.74 ms`**。
3. **物理球拍胶皮安装/腕零偏斜 DR（`±2.2°`，FK 保持标称不泄露）**：
   - 通过 `_world_tilt_geom_quat` 对左右拍碰撞体 `geom_quat` 独立施加世界系法向偏斜（`site_xmat` 控制器 FK 零变化），精准覆盖 Dec 3 实测 `(-1.5°..-2.0° X, -1.0° Y)` 拍面偏斜；
   - `S10_PaddleTilt_m2X_m1Y` 从 `u37300` 的 **`0.0%` (`1.30 s`)** 跃升至 **`100.0%` (`30.00 s`, `48.3` 交接, `8.6 mm` 偏心)**。
4. **Dec 3 全量实机环境 DR（重力倾斜 + 高弹 COR + Z 偏置 + 隐式延迟 + 动捕噪声 + RMP 参数漂移）**：
   - 覆盖 `g_xy <= 0.22 m/s²`（含实测 `(+0.11, +0.17, -9.70)`）、高弹阻尼 `[0.130, 0.245]`（`COR 0.52–0.70`）、`Z ∈ [-16, +6] mm`、`0–15 ms` 隐式延迟与 `P_warm/P_cold` 协方差。
5. **保留并大幅提升双臂稳态精度**：
   - `S0_Clean_Pwarm` 64 路 × 60 s 达到 **`100.0%` (64/64)**、**`104.0` 次交接**、**`3.97 mm` 亚 4 毫米偏心**（较 `u37300` 的 `11.9 mm` 提升近 3 倍）。

## 2. 完整 13 场景 × 32 路 × 30 s 确定性压测对比（`vff = 1.00, P_warm`）

| 场景 ID | 工况描述 | 旧版 `u37300` | **本版 `u39600`** | `Ph1%` | 平均交接 | `ecc` / `band` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `S0_Clean_Pwarm` | 理想稳态 `P_warm` + 满前馈 | 96.9% (29.6s) | **100.0%** (30.00s) | 100% | 48.9 | 4.1 mm / 42.7% |
| `S1_Clean_Pcold` | 冷启动 `P_cold` | 0.0% (1.1s) | **100.0%** (30.00s) | 100% | 47.0 | 4.6 mm / 47.9% |
| `S2_Tilt_0.8deg_Y` | 大重力倾角 `+0.135 Y (~0.8°)` | 0.0% (1.3s) | **100.0%** (30.00s) | 100% | 48.4 | 4.6 mm / 39.7% |
| `S3_Tilt_Mild_0.3deg` | 轻度全向倾角 `≤0.32°` | 68.8% (24.4s) | **100.0%** (30.00s) | 100% | 48.8 | 4.7 mm / 45.1% |
| `S4_BiasZ_m12mm` | 静态 Z 偏置 `-12 mm` | 0.0% (10.3s) | **100.0%** (30.00s) | 100% | 48.2 | 5.7 mm / 53.5% |
| `S5_BiasXY_4mm` | 静态 XY 偏置 `±4 mm` | 96.9% (29.9s) | **100.0%** (30.00s) | 100% | 48.8 | 5.2 mm / 42.6% |
| `S6_MocapNoise` | 90 Hz 动捕噪声 `[0.6,0.6,0.8] mm` | 93.8% (29.8s) | **100.0%** (30.00s) | 100% | 48.9 | 4.4 mm / 44.7% |
| `S7_HiddenLag_10_15ms` | 隐式延迟 `10–15 ms` | 21.9% (13.6s) | **100.0%** (30.00s) | 100% | 48.3 | 6.8 mm / 40.0% |
| `S8_Mild_AllDR` | 轻度综合 DR | 43.8% (21.7s) | **100.0%** (30.00s) | 100% | 47.9 | 6.2 mm / 45.2% |
| `S9_OldRealTwin_NoTilt` | 旧 RealTwin 综合 DR（无拍斜） | 0.0% (1.8s) | **93.8%** (28.71s) | 100% | 44.7 | 10.7 mm / 52.3% |
| `S10_PaddleTilt_m2X_m1Y` | 物理拍面偏斜 `-2.0°X/-1.0°Y`（标称 FK） | 0.0% (1.3s) | **100.0%** (30.00s) | 100% | 48.3 | 8.6 mm / 48.8% |
| `S11_HighCOR_067` | 高弹橡胶 `COR=0.67 (damp=0.145)` | 0.0% (3.0s) | **68.8%** (22.36s) | 100% | 32.3 | 13.2 mm / 86.9% |
| `S12_Dec03_RealTwin_All` | **Dec 3 实测全项组合（拍斜+重力+Z-11mm+10ms+COR0.65）** | 0.0% (3.0s) | **96.9%** (29.82s) | 100% | 45.2 | 10.8 mm / 87.6% |

## 3. 64×60s 耐久基准与零-JAX Float64 CPU MuJoCo 闭环终验

- **GPU 64 路 × 60 s 耐久**：
  - `Clean_Pwarm_60s`：**`100.0%` (64/64)**，`60.00 s`，`104.0` 次交接，**`3.97 mm`** 偏心，最小间距 `143.7 mm`。
  - `Dec03_RealTwin_60s`：**`87.5%` (56/64)**，`100%` Phase 1，平均 **`56.76 s`**，**`92.3` 次交接**，`11.05 mm` 偏心，`86.9%` 高度带，最小间距 `91.7 mm`。
- **零-JAX `TwoArmDeploymentController` + Float64 CPU MuJoCo (`vc=True, P_warm`)**：
  - 动作精度一致：`max |NumPy - JAX| = 4.47e-7`，单步中位耗时 **`0.74 ms`**（200 Hz 周期 `5.0 ms`）。
  - `Clean_Pwarm_60s`：**`60.00 / 60s` 存活**，`104` 次交接，`cl_min = 15.61 cm`，`dip = -0.05 mm`。
  - `Dec03_RealTwin_30s (-1.8°X/-1.0°Y)`：**`30.00 / 30s` 存活**，`44` 次交接，`cl_min = 15.71 cm`，`dip = -0.05 mm`（同工况旧版 `u37300` 在 `3.07 s` 掉球、`0` 交接、`-39.51 mm` 蹲拍）。
  - `Dec03_Tilt2deg_30s (-2.0°X/-1.0°Y)`：**`30.00 / 30s` 存活**，`44` 次交接，`cl_min = 15.23 cm`，`dip = -0.05 mm`。

## 4. 实物部署接入说明（200 Hz 主循环）

`TwoArmDeploymentController` 会自动从 `policy.pkl["training_config"]["control"]` 读取 `startup_reference_z_min_m = 1.000`、`startup_orientation_limit_deg = 5.0` 和 `pd_velocity_feedforward = true`，**实机代码无需任何接口改动**，仅需将模型路径指向本目录的 `policy.pkl`：

```python
from pathlib import Path
from pingpong_controller.deployment.two_arm_numpy_runtime import TwoArmDeploymentController

release = Path("pingpong_controller/outputs/rl_sim/releases/two_arm_v2_p21_pwarm_vff100_nat_dr_u39600_20261206")
ctrl = TwoArmDeploymentController(
    checkpoint_path=release / "policy.pkl",
    xml_path=Path("pingpong_controller/tools/rl_sim/moz1_pd_1ms_v98.xml"),
)
ctrl.reset(q_measured_2x7, ball_pos_xyz)
q_ref_target_2x7, info = ctrl.step(q_measured_2x7, dq_measured_2x7, ball_pos_xyz, ball_fresh=is_new_mocap_frame)
```
