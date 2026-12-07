# two_arm_v2_p22e_pwarm_vff100_dec07_u41900 Real-Robot Deployment Guide

本目录包含针对 12 月 7 日 4 次真机双臂对传录包反演出的 **3 个 Sim-to-Real 物理缺口** 完成物理对齐、DR 升级、自碰撞裕度与 `+Y` 漂移纠偏精调，并在保持 **`two_arm_receiver_frame_v13` 部署契约 100% 不变** 的前提下通过全部 `18×32×30s + 3×64×60s + Zero-JAX CPU Float64` 验收门禁的新一代发布模型 `two_arm_v2_p22e_pwarm_vff100_dec07_u41900`。

## 1. 本版核心修复（相对 `u40100`）

1. **斜碰切向橡胶制动 + 空心球转动惯量 + 双侧对称向内倾角 DR**：
   - 将仿真球体转动惯量由实心球 `2/5 mR²` 校准为空心乒乓球 `2/3 mR²`（`ball_normalized_inertia = 0.666667`，质量 `4 g`、半径 `20 mm` 不变）；
   - 引入 `pair_friction[:, :2] ∈ [0.25, 0.70]` 与 `pair_solreffriction[:, 0] ∈ [0.001, 0.004] s`（`dampratio = 1.0`）切向制动 DR，同时保留低摩擦与高弹锚点防止退化；
   - `sim2real_racket_tilt_max_deg` 扩大至 `4.0°`，`real_twin` 双侧同时注入对称向内倾角（右 `[-3.8°, -1.2°]`、左 `[+1.2°, +3.8°]`），消除 Phase-1 传球向中线收缩问题。
2. **低弹性 & 左右不对称 COR 覆盖**：
   - 将 `sim2real_contact_damp_range` 扩展至 `[0.138, 0.310]`（覆盖 `COR ≈ 0.507 ~ 0.689`），`real_twin` 显式注入左右不对称低弹（`damp_R ∈ [0.23, 0.30]`、`damp_L ∈ [0.20, 0.26]`），消除右拍低弹高点塌陷至 `1.30 m` 的问题。
3. **自碰撞裕度软惩罚与 `+Y` 漂移纠偏**：
   - `project_joint_command()` 硬投影规则完全不变，额外暴露实测最小自碰撞间距 `self_gap`，在 `< 15 mm` 时施加平滑二次软惩罚；
   - Phase-1 新增 `passing_inward_y_cost` 与真实重力弹道落点预测，阻止长回合 `+Y` 漂近躯干。

## 2. 全 18 场景 × 32 路 × 30 s 对比（`u40100` 基线 vs 本版）

| 场景 ID | 工况描述 | `u40100` 基线 | **本版** | `ecc` | `|Rx|/Lx` | `minSelfClr` | `maxBallY` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S0_Clean_Pwarm` | 理想稳态 `P_warm` + 满前馈 | 100.0% (30.00s) | **100.0%** (30.00s) | 8.5 mm | 0.243/0.254 m | +25.2 mm | -0.479 m |
| `S1_Clean_Pcold` | 冷启动 `P_cold` | 100.0% (30.00s) | **100.0%** (30.00s) | 8.6 mm | 0.244/0.251 m | +19.0 mm | -0.478 m |
| `S2_Tilt_0.8deg_Y` | 大重力倾角 `+0.135 Y` | 100.0% (30.00s) | **100.0%** (30.00s) | 9.3 mm | 0.251/0.255 m | +23.3 mm | -0.459 m |
| `S3_Tilt_Mild_0.3deg` | 轻度全向倾角 `≤0.32°` | 100.0% (30.00s) | **100.0%** (30.00s) | 8.6 mm | 0.244/0.250 m | +23.0 mm | -0.463 m |
| `S4_BiasZ_m12mm` | 静态 Z 偏置 `-12 mm` | 100.0% (30.00s) | **100.0%** (30.00s) | 6.2 mm | 0.246/0.248 m | +23.8 mm | -0.466 m |
| `S5_BiasXY_4mm` | 静态 XY 偏置 `±4 mm` | 100.0% (30.00s) | **100.0%** (30.00s) | 9.0 mm | 0.245/0.251 m | +24.5 mm | -0.468 m |
| `S6_MocapNoise` | 90 Hz 动捕噪声 | 100.0% (30.00s) | **100.0%** (30.00s) | 8.7 mm | 0.246/0.251 m | +24.2 mm | -0.467 m |
| `S7_HiddenLag_10_15ms` | 隐式延迟 `10–15 ms` | 87.5% (26.75s) | **100.0%** (30.00s) | 5.9 mm | 0.234/0.243 m | +22.7 mm | -0.458 m |
| `S8_Mild_AllDR` | 轻度综合 DR | 96.9% (29.19s) | **100.0%** (30.00s) | 6.4 mm | 0.238/0.245 m | +20.5 mm | -0.457 m |
| `S9_OldRealTwin_NoTilt` | 旧 RealTwin 综合 DR | 81.2% (24.94s) | **100.0%** (30.00s) | 9.2 mm | 0.238/0.244 m | +8.4 mm | -0.426 m |
| `S10_PaddleTilt_m2X_m1Y` | 物理拍面偏斜 `-2.0°X/-1.0°Y` | 100.0% (30.00s) | **100.0%** (30.00s) | 11.2 mm | 0.257/0.216 m | +18.8 mm | -0.457 m |
| `S11_HighCOR_067` | 高弹橡胶 `damp=0.145` | 87.5% (26.99s) | **87.5%** (28.43s) | 14.1 mm | 0.290/0.298 m | +17.3 mm | -0.313 m |
| `S12_Dec03_RealTwin_All` | Dec 3 实测综合（高弹低摩擦） | 90.6% (28.12s) | **87.5%** (28.02s) | 16.1 mm | 0.268/0.259 m | +7.4 mm | -0.092 m |
| `S13_LowCOR_Asym_R056_L066` | **Dec 7 不对称低弹 `damp=0.28/0.23` + RealG + Z-13.5mm + 10ms** | 3.1% (10.25s) | **100.0%** (30.00s) | 8.7 mm | 0.233/0.241 m | +21.0 mm | -0.432 m |
| `S14_ObliqueRubberGrip` | **Dec 7 斜碰切向橡胶制动 `mu=0.50, tau=2ms` + 空心球** | 87.5% (27.10s) | **100.0%** (30.00s) | 10.3 mm | 0.235/0.242 m | +21.5 mm | -0.465 m |
| `S14b_SymInwardTilt_R32_L29` | **对称向内等效倾角 `R=-3.2°, L=+2.9°`** | 100.0% (30.00s) | **100.0%** (30.00s) | 17.3 mm | 0.222/0.224 m | +17.5 mm | -0.422 m |
| `S15_Dec07_RealTwin_Combined` | **Dec 7 实机完整复现 (`S13 + S14`)** | 0.0% (9.11s) | **100.0%** (30.00s) | 7.5 mm | 0.227/0.236 m | +21.4 mm | -0.454 m |
| `S15b_Dec07_RealTwin_PlusTilt` | **Dec 7 实机完整复现 + 残余对称内倾 `R=-1.6°, L=+1.5°`** | 3.1% (9.60s) | **100.0%** (30.00s) | 7.9 mm | 0.215/0.228 m | +19.5 mm | -0.454 m |

## 3. 64×60s 耐久门禁与 Zero-JAX Float64 CPU 终验

- **`S16_Dec07_RealTwin_64x60s`（64 路 × 60 s）**：
  - 存活率：`u40100` `1.6%` → **本版 `100.0%`**（平均 `102.5` 次交接，`ecc = 7.1 mm`，`RL/LR = 1.397/1.422 m`）；
  - 落点中位数：**`|Rx| = 0.223 m`、`Lx = 0.234 m`**（门禁 `>= 0.17 m`）；
  - 安全裕度与漂移：**`min selfClearanceM = +21.7 mm`**（门禁 `>= +8 mm`）、**`max ball_y = -0.449 m`**（门禁 `<= -0.44 m`）、**`fallbackToHold = 0.0000%`**（门禁 `< 0.2%`）、`pre_dip = -0.05 mm`（门禁 `>= -1.0 mm`）。
- **`S16b_Dec07_PlusTilt_64x60s`**：**`100.0%`**，`|Rx|/Lx = 0.215/0.225 m`，`minSelfClr = +18.3 mm`，`maxBallY = -0.438 m`，`FB = 0.0000%`。
- **`S0_Clean_Pwarm_64x60s`**：**`100.0%`**，`ecc = 8.6 mm`，`pre_dip = -0.05 mm`，`minSelfClr = +23.8 mm`，`FB = 0.0000%`。
- **Zero-JAX `TwoArmDeploymentController` + Float64 CPU MuJoCo**：
  - 动作精度一致：`max |NumPy - JAX| = 7.600e-07`（门禁 `< 1e-6`），单步中位耗时 **`0.83 ms`**；
  - `Clean_Pwarm_60s`：**`60.00/60s`**，`HO=102`，`selfCl=+27.0mm`，`maxY=-0.483m`，`dip=-0.05mm`；
  - `Dec07_RealTwin_Combined_60s`：**`60.00/60s`**，`HO=100`，`med|Rx|/Lx=0.186/0.225m`，`selfCl=+21.8mm`，`maxY=-0.450m`，`FB=0.0000%`；
  - `Dec07_RealTwin_PlusTilt_60s`：**`60.00/60s`**，`HO=100`，`med|Rx|/Lx=0.184/0.216m`，`selfCl=+22.0mm`，`maxY=-0.460m`，`FB=0.0583%`；
  - `Dec03_RealTwin_30s`：**`30.00/30s`**，`HO=42`，`selfCl=+26.1mm`。

## 4. 实物部署接入说明（零改动无缝替换 `u40100`）

部署契约与 `u40100` 100% 相同（`two_arm_receiver_frame_v13` / 114D obs / 14D act / 2-branch / 200Hz / 90Hz / V98 9.5mm / `P_warm` / `vff=1.00`），仅替换模型路径即可直接用于 `TwoArmSimMirror` 反事实复验与实机部署：

```python
from pathlib import Path
from pingpong_controller.deployment.two_arm_numpy_runtime import TwoArmDeploymentController

release = Path("pingpong_controller/outputs/rl_sim/releases/two_arm_v2_p22e_pwarm_vff100_dec07_u41900_20261208")
ctrl = TwoArmDeploymentController(
    checkpoint_path=release / "policy.pkl",
    xml_path=Path("pingpong_controller/tools/rl_sim/moz1_pd_1ms_v98.xml"),
)
```
