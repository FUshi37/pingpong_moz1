# 机器人颠球任务中相机感知缺陷分析与切换动捕（Mocap）技术报告

> [!IMPORTANT]
> **核心结论**：本报告基于本机留存的 **179 组真机实测录包**（110 组相机单源录包 + 69 组相机-动捕双传感器同步录包）、250 帧真实单目 RGB 标注数据、视觉检测与手眼标定源码以及历次真机根因审计报告完成定量核查。数据不仅完全证实并量化了两代相机方案的已知缺陷，还揭示了 **6 类更深层的系统级缺陷**。决定性证据来自 **同策略、同真机严格 A/B 对照（M04 V172）**：在不改模型与控制栈、仅切换球感知源的条件下，**D455 相机连颠上限 `<10` 次（最长仅维持 2.15 s）**，而**光学动捕立即跃升至 180–189 次（最长 100.72 s）**，后续 M11 模型在动捕下进一步达到 **339 次（176.86 s）与 1,260 次（主动停止）**。切换动捕是将“感知失效”与“动力学/控制/碰撞 Sim2Real”彻底解耦的必然选择。

---

## 一、执行摘要：三代感知方案核心指标总览

下表汇总了本机实证数据中三代感知方案的关键物理与闭环控制指标对比：

| 对比维度 | 第一代：D455 单目 RGB + YOLO + 相似三角形（2026-05～07） | 第二代：反光球 + D455 IR + 双目深度（2026-08～11） | 第三代：外部光学动捕 Mocap（2026-10 至今） |
| :--- | :--- | :--- | :--- |
| **有效采样频率** | **60 Hz**（帧间隔 16.67 ms） | 60 Hz → **90 Hz**（帧间隔 11.11 ms） | **118–125 Hz**（帧间隔 8.0 ms） |
| **曝光与光照敏感性** | **极敏感**：短曝光变暗致 HSV/YOLO 失效，长曝光产生致命运动拖影 | **不敏感**：主动 IR 补光 + 反光球阈值分割摆脱可见光依赖 | **基本免疫**：专用红外频闪 + 多视角被动反光球追踪 |
| **核心测距机理** | 单目像素半径相似三角形反推深度 | D455 双目立体匹配 + 几何半径回退 + 高空抛物线预测 | 多相机三角测量（全局空间覆盖） |
| **策略期观测年龄（P50 / P95）** | >20 ms（叠加去畸变、YOLO 推理与滤波相位滞后） | **16.3–18.5 ms / 22.8–31.7 ms**（且含 ~7 ms 未标定固定延迟） | **6.7–9.6 ms / 10.6–15.4 ms** |
| **空间位置精度 / 噪声** | 典型 600 mm 处 **1 px 半径误差 = 43.3 mm 深度误差** | 去偏去延迟噪声 P95 **8.4–16.6 mm**；同刻闭环 P95 **20.4–45.6 mm**；强时间自相关 AR(1)（ρ 达 0.935） | 自由飞行抛物线拟合 RMS 中位 **0.218–0.24 mm**；静止 Z 标准差 **0.020 mm**；二阶抖动 MAD **0.047–0.058 mm** |
| **策略执行期失效率** | 频繁因拖影、遮挡、暗光丢检 | **24.1%–25.2%**（`record_new8/9`）；算法极致优化后仍 **8.7%–12.2%**（`probe_1028`/`V325`），近距 `<350 mm` 仍高达 **61.9%–100%** | **0.00%–0.13%**（176.86 s 连续颠球全程 36,455 / 36,455 帧 **100.00%** 有效） |
| **连续失锁突发时长（P50 / P95 / Max）** | 常见数百毫秒级丢球 | 相机时代 `record_new3–6` 单次最大失锁中位 **260–355 ms**（最长 **1,325 ms**）；`probe_1028` 仍发生 **242 次突发**（P50 **87.5 ms**，P95 **199.7 ms**） | 健康运行全程 **0 ms**（仅极少数场次存在偶发时钟重同步或 UDP 停更） |
| **有效工作空间** | 受单目视锥与背景橙色干扰限制 | 极窄有效盒：`x∈[-0.25, 0.25], y∈[-0.50, -0.20], z∈[1.00, 1.47] m`，甜区仅 **400–500 mm** 深度壳层 | 覆盖整套机械臂与未来移动底盘工作空间，无近距盲区 |
| **真机连颠战绩** | 未实现稳定连续颠球 | `record_new3–5`（65 组）：中位 **1–3 次**、最大 **13 次**；同模型 **M04 V172 + 相机 `<10` 次**（0 / 5 接触） | **同模型 M04 V172 + 动捕 180–189 次（100.72 s）**；M11 V319 **339 次（176.86 s）**；后续 **1,260 次（主动停止）** |

```mermaid
flowchart LR
    P1["第一代 (2026-05~07)\nD455 单目 RGB 60Hz\nYOLO11s-seg + 相似三角形"]
    P2A["第二代前期 (2026-08~09)\n反光球 IR + 双目深度 60->90Hz\nadaptive + 高空遮挡预测\n(record_new ~ record_new6)"]
    P2B["第二代极致修补 (2026-10)\nsynchronizedDepth + partial_sphere\n+ ir_sphere_surface\n(probe_1028 / V325)"]
    P3["第三代 (2026-10 至今)\n外部光学动捕 Mocap 125Hz\n0.24mm 精度 + 全工作空间\n(M04 V172 -> M11 V319)"]

    P1 -- "解决曝光敏感/拖影/60Hz\n但引入近距深度悬崖与反光涂层改重" --> P2A
    P2A -- "压低中距噪声与失效率\n但 <350mm 仍失效 62%~79%\n同模型 V172 仍 <10 次" --> P2B
    P2B -- "彻底解耦感知瓶颈\n同模型 V172 跃升至 189 次\nM11 达 339~1,260 次" --> P3
```

---

## 二、实证数据资产盘点

为确保每一条结论均有可复核的定量依据，本次审计全面扫描并统计了项目留存的原始代码、标定文件、标注数据集、真机录包与历史审计报告：

1. **第一代单目 RGB 代码与数据**：
   - 检测管线源码：[ball_detector.py](../../pingpong_controller/ball_detector.py)（1,637 行）、[pingpong_node.py](../../pingpong_controller/pingpong_node.py) 与 [yolo_collector.py](../../pingpong_controller/tools/vision_refine/yolo_collector.py)。
   - 实拍标注与微调日志：[yoloreal.ndjson](../../pingpong_controller/data/vision_refine/yoloreal.ndjson)（250 帧 `848×480` 实拍图：200 训练 / 50 验证）、[args.yaml](../../pingpong_controller/outputs/vision_refine/runs/yoloreal_finetune/args.yaml) 与 [results.csv](../../pingpong_controller/outputs/vision_refine/runs/yoloreal_finetune/results.csv)。
   - 眼在手外手眼标定结果：[eye_hand_result_848_undistorted.json](../../pingpong_controller/outputs/vision_calib/eye_hand_result_848_undistorted.json) 与 [eye_hand_result_1280_undistorted.json](../../pingpong_controller/outputs/vision_calib/eye_hand_result_1280_undistorted.json)。
2. **第二代相机单源真机录包（共 110 组，31.7 万条控制采样，位于本地归档 `pingpong_controller/outputs/rl_real/`）**：
   - `record_new`（5 组，60 Hz `sensor`）、`record_new2`（13 组，90 Hz `sensor`）、`record_new3`（16 组，90 Hz `sensor` + 遮挡预测）、`record_new4`（26 组，90 Hz `sensor/adaptive`）、`record_new5`（23 组，90/60 Hz `adaptive` + 引入 `sensorSurfaceToCenterDepth`）、`record_new6`（16 组，90 Hz `adaptive` + `s2c`）、`ball&racket`（11 组静态/碰拍探针）。
3. **相机-动捕双传感器同步真机录包（共 69 组含 `ball_sensor_samples.jsonl.zst`，51.0 万条同步采样，其中 27.0 万条处于策略执行态）**：
   - `record_new8`（17 组中 13 组双传感器，含 1 组相机控 + 16 组动捕控，2026-10-14，M04 V172）。
   - `record_new9`（34 组全双传感器，含 1 组相机控 + 33 组动捕控，2026-10-15，M04 V172）。
   - `probe_recording_20261028_005614`（1 组，176.855 s / 335–339 连颠，M11 V319，启用 `synchronizedDepth=true` + `partial_sphere` + `ir_sphere_surface`）。
   - `V325`（11 组，含 10 组对比报告）与 `V325u416`（11 组，2026-11，最新相机流水线并行录包）。

---

## 三、第一代方案深度剖析：RealSense D455 单目 RGB + YOLO + 相似三角形测距

单目 RGB 方案存在的“无硬件深度、相似三角形测距不准、60 Hz 频率低、拖影严重、对曝光时间高度敏感、难以准确检测”等问题全部在源码与实拍数据中得到严格印证，且在物理层面构成了一个**无解的误差耦合闭环**。

![第一代单目RGB拖影、相似三角形误差放大与曝光两难](figures/fig1_monocular_rgb_defects.png)

### 3.1 相似三角形测距的平方级误差放大机制

在 [ball_detector.py](../../pingpong_controller/ball_detector.py) 中，单目 RGB 通过分割掩膜的最小外接圆半径 $r$（单位 px）结合已知乒乓球物理直径 $D = 40\text{ mm}$（半径 $R = 20\text{ mm}$）反推深度：

$$
Z = \frac{f \cdot D}{2r} = \frac{f \cdot R}{r}, \qquad \left|\frac{\partial Z}{\partial r}\right| = \frac{f \cdot R}{r^2} = \frac{Z^2}{f \cdot R}
$$

深度误差对像素半径误差的灵敏度与距离的**平方**成正比。代入标定内参（`848×480` 下 `fx = 415.39 px`，`1280×720` 下 `fx = 626.99 px`），量化敏感度如下：

| 球到相机深度 `Z` | `848×480` 理想球半径 | **`848×480` 1 px 半径误差 → 深度误差** | **`848×480` 2 px 半径误差 → 深度误差** | `1280×720` 1 px 半径误差 → 深度误差 | `v=2.5 m/s` 下 5 ms / 10 ms / 16.7 ms 拖影长度 (`848×480`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **300 mm** | 27.69 px | 10.83 mm | 21.67 mm | 7.18 mm | 17.3 / 34.6 / **57.7 px**（球径 55.4 px） |
| **400 mm** | 20.77 px | 19.26 mm | 38.52 mm | 12.76 mm | 13.0 / 26.0 / **43.3 px**（球径 41.5 px） |
| **500 mm** | 16.62 px | **30.09 mm** | **60.18 mm** | 19.94 mm | 10.4 / 20.8 / **34.6 px**（球径 33.2 px） |
| **600 mm**（典型击球位） | 13.85 px | **43.33 mm** | **86.67 mm** | **28.71 mm** | 8.7 / 17.3 / **28.9 px**（球径 27.7 px） |
| **800 mm** | 10.38 px | **77.04 mm** | **154.07 mm** | 51.04 mm | 6.5 / 13.0 / **21.6 px**（球径 20.8 px） |
| **1000 mm** | 8.31 px | **120.37 mm** | **240.74 mm** | 79.75 mm | 5.2 / 10.4 / **17.3 px**（球径 16.6 px） |

> [!WARNING]
> 在颠球最关键的击球高度（`Z ≈ 550–650 mm`），单目 RGB 只要在球体轮廓上出现 **1 个像素的半径估计偏差**，就会直接造成 **43 mm 以上的深度误差**（超过整个乒乓球直径 40 mm）；出现 2 px 偏差即高达 **87 mm**，足以让机器人完全拍空或剧烈误击。

### 3.2 60 Hz 帧率瓶颈与“曝光时间—运动拖影—信噪比”死锁

1. **真实拖影证据**：分析 [yoloreal.ndjson](../../pingpong_controller/data/vision_refine/yoloreal.ndjson) 全部 250 帧实拍标注，8.0% 的样本长宽比 `> 1.3`，最严重样本 `frame_0218_20260501_130148.jpg`（上图 Panel A）球体已完全拉成 `22×38 px` 的橙色彗星状（长宽比 **1.73**），`frame_0238` 亦达 `22×34 px`（长宽比 **1.55**）。
2. **物理死锁**：颠球过程中球速常见 `2.0–3.0 m/s`。如上图 Panel C 所示，在 `v = 2.5 m/s`、`Z = 400–600 mm` 时，60 Hz 满帧曝光（16.7 ms）拖影长度达 **28.9–43.3 px**，已超过球体自身直径；即使压缩至 10 ms 曝光，拖影仍有 **17.3–26.0 px**，严重破坏外接圆半径（导致 `minEnclosingCircle` 高估半径 → 相似三角形严重低估深度）。而一旦把曝光压短至 `1–3 ms` 以消除拖影，普通室内照明下 RGB 图像迅速变暗、噪声激增，直接击穿 [ball_detector.py](../../pingpong_controller/ball_detector.py) 中硬编码的橙色 HSV 校验（`H∈[5, 30], S≥50, V≥50, color_match_threshold=0.3`）与 YOLO 分割置信度门限（`conf=0.5`）。
3. **60 Hz 采样不足**：16.67 ms 的帧间隔下，高速球每帧飞行约 **42 mm**，且在高速上升/回弹拐点处采样极其稀疏，极易漏掉关键运动学变化。

### 3.3 YOLO 分割掩膜量化、背景干扰与叠加滤波的相位灾难

- **`mask_ratio=4` 掩膜量化先天偏差**：[args.yaml](../../pingpong_controller/outputs/vision_refine/runs/yoloreal_finetune/args.yaml) 显示微调的 `yolo11s-seg` 在 `848` 输入尺寸下使用 `mask_ratio=4`（即分割掩膜仅在 1/4 分辨率原型上生成再上采样），尽管验证集 `mAP50(M)=0.995` 看似很高，但 `mAP50-95(M)=0.829–0.853`，在半径仅 `10–14 px` 的小球上，1/4 分辨率掩膜本身就会引入 **1–2 px 边缘量化抖动**——经相似三角形平方放大后便是 **40–87 mm 的深度跳变**。
- **杂乱背景与启发式滤波的副作用**：从 `frame_0218` 实拍图可见，实验室背景中存在大量肤色（人手）、牛皮纸箱、木柜与红色灭火器，与橙色球在 HSV 空间高度重叠；[ball_detector.py](../../pingpong_controller/ball_detector.py) 为抑制噪声与拖影，被迫叠加了启发式拖影判据（`aspect>1.6 & circularity<0.65`）、One Euro Filter（`min_cutoff=1.5/0.8`）、EMA（`alpha=0.4`）与 6D 卡尔曼，叠加 `cv2.remap` 去畸变与 YOLO 推理耗时后，输出位置产生剧烈相位滞后与瞬态过冲。
- **手眼标定残差基底**：[eye_hand_result_848_undistorted.json](../../pingpong_controller/outputs/vision_calib/eye_hand_result_848_undistorted.json)（70 组采样，安装于 `waist03` 上方、光轴俯仰倾角 50.33°）显示，仅静态手眼标定本身就有平移残差均值 **4.14 mm**（最大 **8.62 mm**）、旋转残差均值 **0.55°**（最大 **1.24°**），在 0.6 m 物距下仅旋转残差即可放大为 `5.8–13.0 mm` 的位置误差。

---

## 四、第二代方案深度剖析：反光球 + IR 红外反光 + 双目深度（60→90 Hz）

面对第一代方案的死局，团队改用**反光涂层乒乓球 + D455 红外反光阈值分割（`threshold=150, yolo=false, colorFilter=false`）+ 双目立体深度（`depthMode: sensor -> adaptive`）**，并将帧率由 60 Hz 提升至 **90 Hz**（11.11 ms 帧间隔），处理耗时大幅降至 `1.7–4.3 ms`，且彻底摆脱了对可见光曝光时间和室内杂乱背景色的敏感性。

然而，横跨 `record_new`～`record_new6`（110 组）及 `record_new8/9`、`probe_20261028`、`V325`、`V325u416`（69 组双传感器同步）的深度量化审计表明：**第二代方案虽然显著优于单目 RGB，但在高速颠球任务下依然暴露出 7 大难以根治的物理与系统性缺陷。**

![第二代IR+双目深度近距悬崖、有效帧误差与被拒主因](figures/fig2_ir_depth_nearfield_cliff.png)

### 4.1 缺陷一：近距双目深度悬崖（`<350 mm`）与背景穿透尖峰（高达 2,550 mm）

将双传感器同步数据严格过滤到**策略执行期（`policyExecuted == True` 且 `z ≥ 0.85 m`，剔除落地球干扰）**，按动捕真值投影到相机光轴的真实物距分桶统计，结果揭示了极其陡峭的近距物理悬崖：

| 真实球-相机深度区间 | `record_new9`（10-15，14.7 万策略行）<br>总失效率 / 视场内失效率 / 深度被拒率 | `record_new9`<br>有效帧 3D 误差 P50 / P95 / Max（深度偏差 P50） | `probe_1028`（10-28，升级版，3.5 万策略行）<br>总失效率 / 视场内失效率 / 深度被拒率 | `V325`（11 月，1.7 万策略行）<br>总失效率 / 视场内失效率 / 深度被拒率 |
| :--- | :---: | :---: | :---: | :---: |
| **`<250 mm`**（极近高点） | **100.0%** / **100.0%** / **88.9%** | 无有效帧 | — | — |
| **`250–300 mm`**（高点近距） | **99.8%** / **99.8%** / **76.3%** | **60.4 / 63.6 / 64.0 mm**（深度偏 **+55.4 mm**） | — | **100.0%** / **100.0%** / 6.1% |
| **`300–350 mm`**（近距临界） | **75.4%** / **67.9%** / **27.0%** | 18.8 / **39.3 / 82.1 mm**（深度 P95 **+28.1 mm**） | **79.4%** / **75.4%** / **11.4%** | **61.9%** / **56.6%** / **26.3%** |
| **`350–400 mm`**（过渡区） | **26.4%** / **23.4%** / 5.5% | 17.0 / 22.0 / 27.1 mm（-6.6 mm） | 2.5% / 0.2% / 0.0% | 0.7% / 0.7% / 0.0% |
| **`400–500 mm`**（唯一甜区） | **2.7%** / **2.7%** / 0.5% | 19.1 / 24.8 / 39.4 mm（-9.0 mm） | 0.5% / 0.5% / 0.5% | 0.5% / 0.5% / 0.0% |
| **`500–650 mm`**（低位击球） | **9.2%** / **9.2%** / 1.2% | 19.7 / 28.0 / 61.5 mm（-9.0 mm） | 0.4% / 0.4% / 0.3% | 1.0% / 1.0% / 0.4% |

**关键机理与深层发现**：
1. **硬件物理悬崖无法被软件算法绕过**：对比 10 月 15 日的 `record_new9`（`synchronizedDepth=false`）与 10 月 28 日之后升级了**同步深度 + 半球拟合（`partial_sphere`）+ 红外球面拟合（`ir_sphere_surface`）**的 `probe_1028` / `V325`，工程团队已经把中距 `350–650 mm` 的失效率从 `9%–26%` 压到了 `0.4%–2.5%`，堪称把 D455 榨到了极限；**但 `<350 mm` 近距失效率依然高悬在 `61.9%–79.4%`（即使球严格在视场内仍失效 `56.6%–75.4%`）**，球高 `z ≥ 1.45 m` 失效率仍为 **99%–100%**。其根源在于 D455 95 mm 宽基线的近距视差超限（官方推荐最小深度在 ~0.4–0.6 m 附近，近距有效双目区域急剧坍缩），同时近距反光球导致 IR 过曝泛光与 `near_field_scale_stall`（实测触发率在 `300–350 mm` 达 `2.6%–3.5%`）。
2. **背景深度穿透尖峰（>1,000 mm～2,550 mm）**：如 Fig 2 Panel C 所示，在 69 组双传感器录包累计的深度拒绝事件中，**`sensor_over_1000mm`（8,753 次）**高居第一。当球靠近相机或处于高速运动边缘时，D455 双目立体匹配丢失小球前景、直接穿透读取到后方桌面/墙面深度。下图为真机录包 `record_new9/probe_recording_20261015_200722/analysis/camera_sensor_depth_curve.png` 的直接记录：球在 `t ≈ 2.2 s` 颠起瞬间，双目传感器深度从 ~470 mm 垂直飙升至 **2,550 mm**，直接导致整次颠球中断。

![真机录包 20261015_200722 D455 双目深度飙升至 2550 mm 实测曲线](figures/fig_orig_d455_depth_spike_200722.png)

### 4.2 缺陷二：目标检测失败账本与几何回退失真

即便换用反光球 + IR 分割，目标检测失败依然高频发生。从 `record_new5/6`、`record_new8/9`、`probe_1028` 与 `V325` 的运行日志可直接拆解出两类连环失效：

1. **IR 轮廓检测高频被拒（`ir_detection_lost` 居异常状态首位）**：
   - 在 `record_new5/6` 中，`obs_states` 里 `detection_loss (ir_detection_lost)` 分别高达 **11,367 帧**与 **10,925 帧**（几乎与正常 `tracking` 帧数持平）。
   - 仅在 `probe_1028` 单次 177 秒颠球中，红外候选轮廓就触发了 **`ir_reject_radius` 12,412 次、`ir_reject_aspect` 7,105 次、`ir_reject_image_edge` 6,115 次、`ir_reject_area` 4,373 次、`ir_reject_roi_edge` 4,244 次**（在 `V325` 11 组中 `ir_reject_radius` 更高达 183,916 次、`ir_reject_aspect` 109,873 次）。这源于：(a) 高点贴近图像上边缘导致球轮廓被截断；(b) 高速运动或强反光下 IR 亮斑泛光拉长（aspect/radius 越界）；(c) 拍面边缘、机械臂金属反光与球亮斑竞争筛选。
2. **几何半径回退（`adaptive_geometry_fallback`）存在系统性尺度冲突**：
   - 当双目深度被拒时，`adaptive` 模式被迫回退到 IR 像素半径相似三角形测距。但实测日志显示，IR 反光泛光叠加形态学膨胀（`dilate_iterations=9`）会系统性放大表观像素半径（如静止状态下 `radius = 17.05 px` vs 真实投影 `13.68 px`），导致在 `500–650 mm` 甜区 `geom_depth_mm - sensor_depth_mm` 中位偏差高达 **`-30.9 mm`（`record_new3`）→ `-53.9 mm`（`record_new5`）→ `-71.2 mm`（`record_new6`）**，静止即可差出 **~110 mm**，飞行中更在 `410–820 mm` 间剧烈震荡。因此“双目深度失效 → 回退几何深度”非但无法无缝兜底，反而引入了与传感器深度高达几十毫米的跳变断层。

### 4.3 缺陷三：未标定固定传感延迟、2× 闭环年龄与动态误差放大（深层发现）

查看 177 秒完美连颠录包 `probe_recording_20261028_005614/analysis/ball_sensor_position_difference.png`，可以看到一个极反常的现象：**即便在 10 月 28 日的最新版相机流水线下，相机减动捕的 `Delta Z` 在整个 177 秒内都呈现出极其规整的 ±20 mm 高频振荡包络**。

![probe_20261028 177秒连颠中相机与动捕位置差呈现 ±20 mm 周期振荡](figures/fig_orig_cam_mocap_diff_20261028.png)

我们对 `probe_20261028`（12,625 个策略期唯一相机帧）进行了 ROS 统一时钟下的时间偏移扫描（`cam(t)` 对比 `mocap(t + dt)`），彻底解开了这一振荡的物理根源（详见下文 Fig 3 Panel A）：

- **在 `dt = 0.0 ms`（直接用 ROS 同步时间戳对齐）**：`Delta Z` 与球竖直速度 `v_z` 的皮尔逊相关系数高达 **`r = +0.9276`**，`std_mm = [2.35, 1.59, 11.06] mm`，`posRMSE = 11.93 mm`，`norm P95 = 20.77 mm`（高速 `≥2.0 m/s` 时 P95 飙升至 `23.5 mm`）。
- **当引入 `dt* = +7.0 ms` 时间偏移后**：`corr(err_Z, v_z)` 瞬间归零（`-0.0423`），Z 轴误差标准差从 **`11.06 mm` 暴跌至 `3.72 mm`**，`posRMSE` 降至 `5.77 mm`；在 `V325` 和 `V325u416` 中同样检出 `+2.0～+4.0 ms` 的未标定时间偏移（`r = +0.55～+0.57`）。正如 `ball_sensor_comparison_report.json` 中所警示：`Device-to-ROS synchronization does not calibrate fixed sensor latency`。
- **真实闭环控制中延迟翻倍**：在实际 200 Hz 控制循环内，策略无法“事后插值”，只能读取当前最新到达的球观测。实测表明：
  - **相机策略期观测年龄（`measurementAgeS`）**：P50 **`16.36–18.49 ms`**，P95 **`22.78–31.67 ms`**（含 90 Hz 采样保持 0–11.1 ms + `capture_to_result` 8.1–10.8 ms + 处理/传输抖动）。
  - **动捕策略期观测年龄**：P50 **`6.71–9.55 ms`**，P95 **`10.59–15.43 ms`**。
  - 这额外的 **~10 ms 闭环延迟**与 90 Hz 零阶保持叠加，使策略在同一控制时刻实际接收到的**同刻闭环位置误差**在 `record_new8/9` 中达到 **P50 `18.9–19.4 mm`、P95 `42.9–45.6 mm`、P99 `54.5–77.2 mm`**；即便在 10 月 28 日升级版流水线（`probe_1028`）上，同刻误差仍达 **P95 `20.36 mm`、P99 `31.50 mm`、Max `95.2 mm`**。

### 4.4 缺陷四：高基底噪声 + 强时间自相关 AR(1) 色噪声击穿 RL 策略

即便用事后最优时间偏移 `dt*` 完全消除固定延迟，并减去全局常值偏置，D455 相机剩余的**不可约空间噪声**在 `probe_1028` 上仍有 `std = [2.32, 1.50, 3.72] mm`（去偏去延迟 3D 误差 **P95 = `8.39 mm`**，`record_new8/9` 更达 **`16.6–17.0 mm`**），而同期动捕自由飞行抛物线拟合残差 RMS 中位仅 **`0.218–0.24 mm`**——**相机空间噪声仍是动捕的 35～70 倍**。

更具破坏性的是噪声的时间相关性。根据 [TRAINING_CURRICULA.md](../../TRAINING_CURRICULA.md#L13700-L13745)（V254）与本地模块 `pingpong_controller/tools/rl_sim/fixed_plane_v254_camera_noise.py` 对真机 `camera v1.5 minus mocap` 干净残差的拟合，90 Hz 下 D455 误差并非易于滤除的白噪声，而是强自相关的 **AR(1) 慢漂移色噪声**：
- 平稳标准差：`σ = [1.451, 1.418, 2.970] mm`
- 相邻帧一阶自相关系数：**`ρ = [0.935, 0.907, 0.790]`**（对应新息 std `[0.514, 0.598, 1.823] mm`）

这种慢漂移误差在相邻几帧内表现为“虚假的平滑横向速度或偏移”，直接毒化速度估计与策略决策：
- 本地审计 `pingpong_controller/outputs/rl_sim/real_fresh_timestamp_window_audit_20260810/REPORT.md` 证实，真实相机新鲜两帧差分速度与估计器输出的中位偏差达 **`0.118 m/s`**（P95 高达 **`0.656 m/s`**）。
- 本地复盘 `pingpong_controller/tools/rl_sim/POST_COMMIT_EXPERIMENT_RETROSPECTIVE_20260809.md`（V51 压力测试）表明，RL 策略在仅 **`0.03 m/s`** 的相关横向速度噪声下就会发生稳定性崩塌——实测相机速度噪声超出策略稳定阈值的 **4～20 倍**。

### 4.5 缺陷五：高空遮挡盲飞与重捕获跳变冲击

由于球每次弹起至顶点（`z ≈ 1.35–1.50 m`）都会撞进 D455 的 `<350 mm` 近距悬崖或冲出视场上沿，系统被迫引入抛物线空气阻力遮挡预测器（`highBallOcclusionPrediction`）。但真机数据证明，该补丁带来了严重的次生灾害：

1. **超高比例盲飞**：跨批次策略执行期的统计显示，相机原始有效率从 `record_new2` 的 `92.9%` 持续恶化至 `record_new3`（`82.5%`）、`record_new4`（`76.8%`）、`record_new5`（`76.1%`），到 `record_new6` 时仅剩 **`65.6%`**，**37.9%** 的策略步完全在遮挡预测器下盲飞；单次运行最长连续原始失锁中位达 **`260–355 ms`**（最长 **1,325 ms**）。即便在 10 月 28 日升级版相机流水线的 `probe_1028` 中，177 秒内依然发生了 **242 次失锁突发**（中位 **87.5 ms**，P95 **199.7 ms**，最长 **245.0 ms**），几乎每次高弹都伴随约 0.1–0.2 秒的失明期。
2. **重捕获瞬间的“位置-动作”双重电击**：[RECORD_NEW3_5_REAL_FAILURE_ROOT_CAUSE_REPORT.md](../../pingpong_controller/outputs/rl_sim/record_new3_5_real_failure_rootcause_20260813/RECORD_NEW3_5_REAL_FAILURE_ROOT_CAUSE_REPORT.md) 对 49 个第 1→2 次击球周期的审计显示：**55.1%** 的周期触发了遮挡预测，**53.1%** 出现重捕获事件；当球重新落回相机视野时，测量值与预测轨迹之间的**位置跳变 P50 / P90 高达 `30 mm / 85 mm`**，直接诱发策略输出**动作跳变 P50 / P90 达 `0.135 / 0.923`**（接近 `[-1, +1]` 满量程剧变），极易在接球前夕把球拍甩偏。

### 4.6 缺陷六：静态几何偏差（`sensorSurfaceToCenterDepth` 穿模）与跨场次漂移

深度相机的“球表面深度 → 球心深度”几何换算与手眼外参漂移同样严重破坏球拍接触高度标定：

- **静止放球穿模**：根据本地审计 `pingpong_controller/outputs/rl_real/record_new3_5_initial_geometry_audit_20260830/INITIAL_BALL_RACKET_AND_MJX_SINK_AUDIT_ZH.md`（见下图），在 `record_new3/4/5` 的 53 组有效静止放球录包中，**45/53 组**测得球心到拍面的法向距离 `<22 mm`（小于物理贴合距离），**30/53 组**竟 `<20 mm`（球心沉入 20 mm 球半径内部）；在开启 `sensorSurfaceToCenterDepth` 的 12 组 `record_new5` 数据中，中位法向距从 `20.45 mm` 骤降至 **`11.48 mm`**（12/12 全部 `<22 mm`）；定点标定探针 `probe_recording_20260829_141442` 实测静止 3D 绝对误差高达 **`18.543 mm`**（法向偏差 **`-13.568 mm`**）。
- **跨场次系统偏置剧烈漂移**：双传感器精算显示，相机相对动捕的常值偏置在不同日期间漂移幅度惊人：
  - `record_new8`（10-14）：`[+1.76, -2.92, +14.12] mm`
  - `record_new9`（10-15）：`[+1.79, -3.53, +15.02] mm`
  - `probe_20261028`（10-28）：`[-2.72, -1.66, +1.31] mm`
  - `V325` / `V325u416`（11 月）：`[-3.48, +3.97, -7.93] mm` / `[-4.55, +4.14, -9.13] mm`
  - 仅 Z 轴系统偏置跨场次就漂移了 **24 mm 以上**，这对击球高度容差仅厘米级的颠球策略构成巨大冲击。

![历史 record_new3-5 静止初始法向距离审计：s2c 开启后中位沉降至 11.48 mm](figures/fig_orig_initial_normal_dist.png)

### 4.7 缺陷七：物理与任务级副作用——狭小视锥绑架控制、涂层改重与碰撞/自旋盲区

1. **窄视场强迫控制妥协**：D455 有效覆盖箱仅 `x∈[-0.25, 0.25] m, y∈[-0.50, -0.20] m, z∈[1.00, 1.47] m`。为不丢球，早期 RL 课程（如 V16–V97）被迫加入大量“视场居中奖励、压低最高点至 `0.23 m`、缺失年龄观测、视野边界惩罚”等复杂课程约束（见 [d455_two_phase_training.md](../../pingpong_controller/tools/rl_sim/d455_two_phase_training.md) 与本地报告 `pingpong_controller/tools/rl_sim/gpu0_gpu1_plateau_missing_age_report_20260727.md`），使“看清球”与“把球颠稳”互相掣肘。
2. **反光涂层改变球体物理属性**：为提升 IR 反射率给乒乓球加涂反光层，使球质量从标准 `2.7 g` 增至 **`3.7–4.0 g`**，改变了惯量、空气阻力比与碰撞弹性，迫使仿真器与课程体系反复重做重球适配。
3. **对 ~3 ms 碰撞过程与自旋完全失明**：本地技术方案 `pingpong_controller/tools/rl_2real/FIXED_CONTACT_PLANE_VISION_ROBUST_JUGGLING_TECHNICAL_PLAN.md`（V39/V47 审计）指出，球拍真实接触持续仅 **~3 ms**，90 Hz 相机在 `±5 ms` 接触窗口内至多捕获 1–2 帧，无法分辨接触瞬态、偏心碰撞力矩及球体旋转。

---

## 五、相机 vs 动捕同场同步实测与同策略 A/B 决胜证据

![未标定延迟拆解、闭环感知对比与真机连颠跃升](figures/fig3_camera_vs_mocap_decisive_ab.png)

### 5.1 69 组双传感器同步录包全景对比

下表为 5 大批次双传感器同步录包在**策略执行态（`policyExecuted == True`）**下的实测对比：

| 录包批次（日期 / 相机版本） | 策略行总数 | 相机失效率（\|动捕有效） | 相机视场内失效率 | 动捕失效率（\|相机有效） | 相机 / 动捕年龄 P50 (ms) | 同刻闭环误差 P50 / P95 (mm) | 相机去偏去延迟噪声 P95 (mm) | 相机单次失锁突发 P50 / P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`record_new8`**（10-14，同步深度关） | 64,359 | **24.07%** | 18.12% | **0.13%** | 16.43 / **7.65** | 18.88 / **42.93** | 17.00 | 25.0 / **210.0**（1,067 次） |
| **`record_new9`**（10-15，同步深度关） | 146,764 | **25.19%** | 19.51% | **0.01%** | 16.99 / **8.47** | 19.44 / **45.57** | 16.61 | 20.0 / **220.0**（2,531 次） |
| **`probe_20261028`**（10-28，同步+半圆） | 35,372 | **12.18%** | 6.82% | **0.00%** | 16.36 / **9.55** | 6.79 / **20.36** | 8.39 | **87.5 / 199.7**（242 次） |
| **`V325`**（11 月，最新相机流水线） | 17,478 | **9.70%** | 7.03% | **0.00%** | 18.49 / **6.91** | 12.54 / **34.29** | 8.50 | **95.0 / 220.0**（86 次） |
| **`V325u416`**（11 月，最新相机流水线） | 5,973 | **8.69%** | 3.50% | **0.00%** | 16.26 / **6.71** | 12.80 / **29.69** | 8.68 | **87.5 / 259.8**（28 次） |

### 5.2 决定性因果证据：同策略、同真机 M04 V172 严格 A/B 对照

2026 年 10 月 14–15 日的 `record_new8` 与 `record_new9` 实验构成了最干净的控制变量验证——**同一台真机、同一套 RMP 控制边界、完全相同的 `fplc_gpu1_v172` 策略权重**，仅切换 `ballSource`：

| 对照组 | 录包场次 | 策略持续时间 | 真机连续颠球战绩 | 策略期相机有效率 | 策略期动捕有效率 | 核心现象与证据来源 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **M04 V172 + D455 相机** | 2 组（`20261014_223255`、`20261015_200722`） | **0.54 s / 2.15 s** | **`<10` 次**（0 / 5 接触即失败） | 58.3% / 92.1%（整包仅 27.9% / 46.7%） | 29.6% / **100.0%** | `200722` 在 2.2 s 处双目深度暴冲 2,550 mm 随即断帧丢球（见下图） |
| **M04 V172 + 光学动捕** | 49 组（45 组含双传感器同步） | 中位 **10.52 s**，最长 **95.22 s** (`record_new8`) / **100.72 s** (`record_new9`) | 累计 **2,013+ 次候选弹跳**，单次最高 **180–189 次** | 同轨迹并行录得中位仅 **77.4%**（最长达标场仅 73.3%） | 中位 **100.0%** | `outputs/rl_real/record_new8_mocap_audit_20261015_r1/REPORT_ZH.txt`、`record_new8_new9_mocap_y_recovery_audit_20261016_r1/REPORT_ZH.txt` |
| **后续 M11 V319 + 光学动捕** | `probe_recording_20261028_005614` 及后续测试 | **176.855 s**（及更长主动停止运行） | **335–339 次**（录包实证）；后续达 **1,260 次（主动停止）** | 同轨迹并行录得 **88.1%**（242 次 87–245 ms 断帧） | **100.00%**（36,455 / 36,455 全程零断帧） | [FPLC_LEDGER](../../pingpong_controller/tools/rl_2real/FPLC_TRAINING_AND_EVALUATION_LEDGER_20261026.md)、`outputs/rl_real/m11_real2sim_gap_20261030_r1/REPORT_CN.txt` |

下图直接展示了同策略相机组 `record_new9/20261015_200722` 中相机与动捕的位置曲线对照：动捕（橙线）全程 100% 连续平滑，而相机（蓝线）在球起跳的瞬间反复失锁断档，并在第 2 秒出现深度跳变后彻底失败；而仅仅 8 分钟后同一模型切换动捕（`20261015_201540`），便直接连颠 **97.52 秒（178+ 次）**。

![record_new9/200722 相机与动捕同场对比：动捕 100% 连续，相机反复断帧并在 2.2s 失败](figures/fig_orig_cam_vs_mocap_200722.png)

---

## 六、为什么必须切换为动捕——系统归因、历史澄清与客观边界

### 6.1 客观澄清：早期失败的混杂因素 vs 后期感知的决定性瓶颈

为保持严谨的工程复盘，必须区分两个历史阶段：
1. **早期阶段（2026-08 `record_new3–5`）是“双重叠加失效”**：据 [RECORD_NEW3_5_REAL_FAILURE_ROOT_CAUSE_REPORT.md](../../pingpong_controller/outputs/rl_sim/record_new3_5_real_failure_rootcause_20260813/RECORD_NEW3_5_REAL_FAILURE_ROOT_CAUSE_REPORT.md) 记载，当时真机中位仅 1–3 次（最大 13 次）并非相机单方面原因，机械臂执行器动力学失配（含 `dq_adapter` 与逆补偿问题）同样是头号杀手。
2. **后期阶段（2026-10 M04 V172）证明“相机本身就是硬天花板”**：当团队用 RMP + FPLC 架构彻底打通机械臂控制与物理动力学链路后，**同一个已经具备 180+ 次连续颠球能力的策略，一旦接回 D455 相机仍然被死死锁死在 `<10` 次**。哪怕团队在 10 月下旬继续给相机打上 `synchronizedDepth`、`partial_sphere`、`ir_sphere_surface` 等重型算法补丁，近距 `<350 mm` 的 `62%–79%` 失效率、每次高弹 `87–245 ms` 的盲飞突发、`~17 ms` 闭环年龄以及 `35×–70×` 于动捕的相关空间噪声依然无法消除。

### 6.2 切换动捕的四大战略收益

1. **科研与工程解耦**：在动态高灵敏度闭环任务中，必须先获得**近似无失真的状态真值**（0.22–0.24 mm 精度、~0% 丢帧、~7–9 ms 低延迟），才能真正定位并迭代解决控制策略结构（FPLC）、4.0 g 质量缓存、球拍接触动力学和碰撞残差等物理层 Sim2Real 问题——M11 达到 339 次与 1,260 次连颠正是解耦后的直接红利。
2. **释放完整控制自由度**：彻底摆脱 D455 仅 `0.5 m × 0.3 m × 0.47 m` 的狭小视锥和 `400–500 mm` 甜区，无需再用牺牲控制稳定性的“视野居中/压低高度”奖励去迁就相机，直接为更大动态范围的定点/变高颠球以及后续**移动底盘全身协调颠球**（本地研究文档 `pingpong_controller/outputs/research/RSS2027_移动颠球研究设计与投稿审阅报告_20261126.md`）奠定基础。
3. **数据资产价值**：双传感器同步架构在动捕控球的同时记录了 D455 相机原始观测，反向生成了最宝贵的 `camera-vs-mocap` 误差标定与真实噪声分布资产（如 V254 AR(1) 噪声模型）。
4. **大幅降低调参内耗**：无需再为遮挡预测器阈值、重捕获门控、深度回退冲突、曝光/反光阈值耗费大量真机机时。

### 6.3 客观审视：动捕方案现存的局限与未来重返机载视觉的技术条件

> [!NOTE]
> 动捕虽彻底打破了消费级相机的瓶颈，但实测审计同样客观记录了动捕自身的边界，不可盲目神化：
> 1. **偶发系统级断流与时钟同步异常**：在 `record_new8+9` 的 49 组动捕运行中，仍有 1 次因 `ball_clock_not_ready (warming_up)`、1 次因 `ball state invalid` 导致停机；`probe_20261028` 在第 176.86 s 结束也是因为动捕超过 0.35 s 未更新位置。
> 2. **未观测物理量与标定残差**：单反光球标记点仍无法直接测量球自旋；存在约 `10–15 mm` 级别的球心/标记点到拍面物理几何偏置需独立复核；本地审计 `m11_actual_runtime_audit_20261030_r1/CALIBRATION_REPORT_CN.txt` 与 `m11_collision_replay_20261030_r5/TIMESTAMP_BOUNDARY_CN.txt` 指出，记录坐标系名义重力轴存在约 `0.7°–1.74°` 倾角，且曝光时刻与机械臂关节采样时刻仍未做独立硬件级同步标定。
> 3. **部署便携性受限**：动捕依赖外部多相机场地，无法脱离动捕房独立部署。

**面向未来的启示**：若后续科研或产品化阶段需要**重新回归无动捕的机载视觉颠球**，本报告的数据明确指出了不能再走“单目 RGB 60 Hz”或“近距受限的消费级 90 Hz 双目深度相机”老路，而必须从硬件与架构源头同时突破：
- **硬件选型**：采用**全局快门高速双目相机（≥240–500 Hz，硬触发同步曝光）**或**事件相机（Event Camera）+ 高速帧相机融合**，消除 10–17 ms 级采样延迟与运动拖影；
- **几何布局**：重新设计相机安装位姿与基线，确保整个颠球轨迹（含高点 1.5–1.6 m）始终处于双目有效视差与视野中心，彻底避开 `<350 mm` 近距悬崖；
- **算法与训练范式**：基于已积累的动捕真值与高精度物理策略，采用**动捕教师策略 → 视觉学生策略（Teacher-Student / DAgger）**或以多帧物理一致性估计器直接建模真实相关噪声与固定延迟，而非在无真值条件下靠启发式视觉滤波硬扛。

---

## 附录：核心证据与源码索引

### 1. 仓库内版本化文件（可直接跳转）
- 单目 RGB + YOLO + 相似三角形检测器源码：[ball_detector.py](../../pingpong_controller/ball_detector.py)
- ROS 2 主控制节点（默认 60 Hz RGB / 200 Hz 控制）：[pingpong_node.py](../../pingpong_controller/pingpong_node.py)
- 实拍 RGB 采集与微调配置：[yolo_collector.py](../../pingpong_controller/tools/vision_refine/yolo_collector.py)、[yoloreal.ndjson](../../pingpong_controller/data/vision_refine/yoloreal.ndjson)、[args.yaml](../../pingpong_controller/outputs/vision_refine/runs/yoloreal_finetune/args.yaml)、[results.csv](../../pingpong_controller/outputs/vision_refine/runs/yoloreal_finetune/results.csv)
- 眼在手外手眼标定结果：[eye_hand_result_848_undistorted.json](../../pingpong_controller/outputs/vision_calib/eye_hand_result_848_undistorted.json)、[eye_hand_result_1280_undistorted.json](../../pingpong_controller/outputs/vision_calib/eye_hand_result_1280_undistorted.json)
- `record_new3–5` 真机失败根因与遮挡重捕获审计：[RECORD_NEW3_5_REAL_FAILURE_ROOT_CAUSE_REPORT.md](../../pingpong_controller/outputs/rl_sim/record_new3_5_real_failure_rootcause_20260813/RECORD_NEW3_5_REAL_FAILURE_ROOT_CAUSE_REPORT.md)
- D455 双阶段视野约束训练说明：[d455_two_phase_training.md](../../pingpong_controller/tools/rl_sim/d455_two_phase_training.md)
- V254 真机实测相机减动捕 AR(1) 噪声登记：[TRAINING_CURRICULA.md](../../TRAINING_CURRICULA.md#L13700-L13745)
- FPLC 训练与真机评测总账本（V172 `<10` vs `~180`、M11 战绩）：[FPLC_TRAINING_AND_EVALUATION_LEDGER_20261026.md](../../pingpong_controller/tools/rl_2real/FPLC_TRAINING_AND_EVALUATION_LEDGER_20261026.md)

### 2. 本地真机录包与未入库大文件归档路径（遵循 `.gitignore` 规则，保留于工作站本地）
- 静止初始球-拍几何与 `sensorSurfaceToCenterDepth` 沉降审计：`pingpong_controller/outputs/rl_real/record_new3_5_initial_geometry_audit_20260830/INITIAL_BALL_RACKET_AND_MJX_SINK_AUDIT_ZH.md`
- 真实新鲜时间戳速度噪声审计：`pingpong_controller/outputs/rl_sim/real_fresh_timestamp_window_audit_20260810/REPORT.md`
- V51 速度噪声敏感度复盘：`pingpong_controller/tools/rl_sim/POST_COMMIT_EXPERIMENT_RETROSPECTIVE_20260809.md`
- 视觉鲁棒固定平面技术方案与 V254 噪声模型：`pingpong_controller/tools/rl_2real/FIXED_CONTACT_PLANE_VISION_ROBUST_JUGGLING_TECHNICAL_PLAN.md`、`pingpong_controller/tools/rl_sim/fixed_plane_v254_camera_noise.py`
- `record_new8` / `record_new9`（M04 V172 相机 vs 动捕）审计：`pingpong_controller/outputs/rl_real/record_new8_mocap_audit_20261015_r1/REPORT_ZH.txt`、`pingpong_controller/outputs/rl_real/record_new8_new9_mocap_y_recovery_audit_20261016_r1/REPORT_ZH.txt`
- `probe_recording_20261028_005614` 双传感器比对与 M11 真机审计：`pingpong_controller/outputs/rl_real/probe_recording_20261028_005614/analysis/ball_sensor_comparison_report.json`、`pingpong_controller/outputs/rl_real/m11_real2sim_gap_20261030_r1/REPORT_CN.txt`
- 动捕坐标标定与时间边界客观审计：`pingpong_controller/outputs/rl_real/m11_actual_runtime_audit_20261030_r1/CALIBRATION_REPORT_CN.txt`、`pingpong_controller/outputs/rl_real/m11_collision_replay_20261030_r5/TIMESTAMP_BOUNDARY_CN.txt`
