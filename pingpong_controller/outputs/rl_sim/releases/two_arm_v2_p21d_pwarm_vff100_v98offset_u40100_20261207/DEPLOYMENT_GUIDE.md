# two_arm_v2_p21d_pwarm_vff100_v98offset_u40100 Real-Robot Deployment Guide

本目录包含在 V321/V325 对齐的 **V98 `real11` 1 ms 碰撞面法向高度（`geom_pos.z = 0.0095 m`，顶面 `0.0105 m`）** 下完成 `R5_FULL` 微调并通过全项验收的双臂正式发布模型 `two_arm_v2_p21d_pwarm_vff100_v98offset_u40100`（来源 `two_arm_v2_4096_p21d_v98_offset_polish/u00040100_000003.pkl`）、全套 `416×30s + 64×60s + Zero-JAX Float64 CPU MuJoCo` 评测报告、独立纯 NumPy 运行时 [`two_arm_numpy_inference.py`](./two_arm_numpy_inference.py) 与完整契约 [`deployment_contract.json`](./deployment_contract.json)。

## 1. 本版核心更新（相对 `u39600`）

1. **与 V321/V325 严格对齐的 V98 碰撞面法向偏置（commit `064dbb3`）**：
   - 新增 `training.physics.racket_contact_geom_offset_m = 0.0025`，在 `MjModel` 编译后仅将左右胶皮碰撞网格 `racket_rubber_fore` / `left_racket_rubber_fore` 沿拍面法向抬升至 `0.0095 m`（与 V321/V325 的 `0.0065 + 0.003 = 0.0095 m` 误差 `0.000 mm`）；
   - 严格保留 `right_racket` / `left_racket` 质量惯量与 `right_ee_site` / `left_ee_site` (`0.0070 m`)、实机 FK 接口完全不变；起球放球与接触滞回同步对齐 `geom_xpos`。
2. **全 13 场景（`416 / 416`）与 64×60s 耐久双双达成 `100.0%` 满存活**：
   - `S11_HighCOR_067`：`62.5%` → **`100.0%`**（`Ecc 14.6 → 10.2 mm`）；
   - `S12_Dec03_RealTwin_All`（32×30s）：`90.6%` → **`100.0%`**（`Ecc 11.3 → 9.7 mm`）；
   - `Dec03_RealTwin_64x60s`（64 路 × 60 s）：由 `u39600` 的 `87.5% (56/64)` 跃升至 **`100.0% (64/64)`**，平均 **`100.1`** 次对颠，最小臂间安全间隙提升至 **`111.9 mm`**。
3. **起球进一步收紧且保持零下压**：
   - 首击下压保持 **`-0.05 mm`**，前 3 击 XY 漂移进一步收紧至 **`10.6 mm`**，Phase 0 全程最大 XY 漂移从 `40.6 mm` 降至 **`35.7 mm`**，关节角速度 RMS 降至 **`42.2°/s`**。

## 2. 完整 13 场景 × 32 路 × 30 s 确定性压测对比（新 V98 `0.0095 m` 碰撞面）

| 场景 ID | 工况描述 | `u39600` Zero-shot | **本版 `u40100`** | `Ph1%` | 平均交接 | `ecc` / `band` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `S0_Clean_Pwarm` | 理想稳态 `P_warm` + 满前馈 | 100.0% (30.00s) | **100.0%** (30.00s) | 100% | 50.0 | 4.5 mm / 33.3% |
| `S1_Clean_Pcold` | 冷启动 `P_cold` | 100.0% (30.00s) | **100.0%** (30.00s) | 100% | 48.2 | 4.8 mm / 35.0% |
| `S2_Tilt_0.8deg_Y` | 大重力倾角 `+0.135 Y (~0.8°)` | 100.0% (30.00s) | **100.0%** (30.00s) | 100% | 50.0 | 3.2 mm / 27.8% |
| `S3_Tilt_Mild_0.3deg` | 轻度全向倾角 `≤0.32°` | 100.0% (30.00s) | **100.0%** (30.00s) | 100% | 49.8 | 4.8 mm / 34.0% |
| `S4_BiasZ_m12mm` | 静态 Z 偏置 `-12 mm` | 100.0% (30.00s) | **100.0%** (30.00s) | 100% | 49.1 | 7.0 mm / 49.0% |
| `S5_BiasXY_4mm` | 静态 XY 偏置 `±4 mm` | 100.0% (30.00s) | **100.0%** (30.00s) | 100% | 50.0 | 5.3 mm / 33.6% |
| `S6_MocapNoise` | 90 Hz 动捕噪声 `[0.6,0.6,0.8] mm` | 100.0% (30.00s) | **100.0%** (30.00s) | 100% | 50.0 | 4.7 mm / 34.6% |
| `S7_HiddenLag_10_15ms` | 隐式延迟 `10–15 ms` | 100.0% (30.00s) | **100.0%** (30.00s) | 100% | 49.8 | 7.6 mm / 26.7% |
| `S8_Mild_AllDR` | 轻度综合 DR | 100.0% (30.00s) | **100.0%** (30.00s) | 100% | 49.4 | 6.8 mm / 36.1% |
| `S9_OldRealTwin_NoTilt` | 旧 RealTwin 综合 DR（无拍斜） | 100.0% (30.00s) | **100.0%** (30.00s) | 100% | 48.0 | 10.9 mm / 41.9% |
| `S10_PaddleTilt_m2X_m1Y` | 物理拍面偏斜 `-2.0°X/-1.0°Y`（标称 FK） | 100.0% (30.00s) | **100.0%** (30.00s) | 100% | 49.2 | 7.0 mm / 40.7% |
| `S11_HighCOR_067` | 高弹橡胶 `COR=0.67 (damp=0.145)` | 62.5% (21.28s) | **100.0%** (30.00s) | 100% | 47.0 | 10.2 mm / 78.2% |
| `S12_Dec03_RealTwin_All` | **Dec 3 实测全项组合（拍斜+重力+Z-11mm+10ms+COR0.65）** | 90.6% (29.42s) | **100.0%** (30.00s) | 100% | 46.4 | 9.7 mm / 82.8% |

## 3. 64×60s 耐久基准与零-JAX Float64 CPU MuJoCo 闭环终验

- **GPU 64 路 × 60 s 耐久**：
  - `Clean_Pwarm_64x60s`：**`100.0%` (64/64)**，`60.00 s`，`106.8` 次交接，**`4.32 mm`** 偏心，最小间距 **`172.5 mm`**。
  - `Dec03_RealTwin_64x60s`：**`100.0%` (64/64)**，`60.00 s`，**`100.1`** 次交接，`10.08 mm` 偏心，`80.7%` 高度带，最小间距 **`111.9 mm`**。
- **零-JAX `TwoArmDeploymentController` + Float64 CPU MuJoCo (`vc=True, P_warm`, V98 `0.0095 m`)**：
  - 动作精度一致：`max |NumPy - JAX| = 9.835e-07`，单步中位耗时 **`0.73 ms`**（200 Hz 周期 `5.0 ms`）。
  - `Clean_Pwarm_60s`：**`60.00 / 60s` 存活**，`103` 次交接，`cl_min = 17.69 cm`，`dip = -0.05 mm`。
  - `Dec03_RealTwin_30s (-1.8°X/-1.0°Y)`：**`30.00 / 30s` 存活**，`47` 次交接，`cl_min = 18.69 cm`，`dip = -0.05 mm`。
  - `Dec03_Tilt2deg_30s (-2.0°X/-1.0°Y)`：**`30.00 / 30s` 存活**，`47` 次交接，`cl_min = 18.43 cm`，`dip = -0.05 mm`。

## 4. 实物部署接入说明（200 Hz 主循环）

`TwoArmDeploymentController` 实机部署接口保持 **100% 兼容，无需任何代码改动**，直接将模型路径指向本目录的 `policy.pkl` 即可：

```python
from pathlib import Path
from pingpong_controller.deployment.two_arm_numpy_runtime import TwoArmDeploymentController

release = Path("pingpong_controller/outputs/rl_sim/releases/two_arm_v2_p21d_pwarm_vff100_v98offset_u40100_20261207")
ctrl = TwoArmDeploymentController(
    checkpoint_path=release / "policy.pkl",
    xml_path=Path("pingpong_controller/tools/rl_sim/moz1_pd_1ms_v98.xml"),
)
ctrl.reset(q_measured_2x7, ball_pos_xyz)
q_ref_target_2x7, info = ctrl.step(q_measured_2x7, dq_measured_2x7, ball_pos_xyz, ball_fresh=is_new_mocap_frame)
```
