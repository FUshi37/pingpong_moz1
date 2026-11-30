# 训练课程索引

新实验使用 [统一训练流程](docs/training.md) 和 `configs/training/versions/*.toml`，按公共默认、任务、大版本、CLI 的固定层级解析。
配置中的 `profile` 标识课程语义；`runtime.cuda_visible_devices` 只选择硬件，不能作为课程版本名。

后续架构从零设计，V324 等历史模型仅作参考；[当前任务](docs/training.md#当前工作范围)聚焦训练规范与仓库整理，不恢复旧版本训练实现。

## 已归档模型

| 归档系列 | 契约与证据入口 | 当前源码范围 |
| --- | --- | --- |
| FPLC V151 / V152、V161 / V172 | [FPLC 迁移合同](pingpong_controller/tools/rl_2real/FPLC_REAL_ROBOT_MIGRATION_REPORT.md)、[clean 验收](pingpong_controller/tools/rl_2real/FPLC_CLEAN_STAGE_ACCEPTANCE_20261010.json) | 旧活动课程实现已清理；模型与合同保留，源码从 Git 历史追溯 |
| FPLC V220 / V223 / V224 / V274 / V319 | [模型版本与课程](pingpong_controller/tools/rl_2real/FPLC_MODEL_VERSIONS_AND_CURRICULA_20261026.md)、[模型记录](pingpong_controller/tools/rl_2real/FPLC_TRAINING_AND_EVALUATION_LEDGER_20261026.md) | 权重/合同归档不代表完整训练实现已入库；逐项核对 |
| FPLC V321 / V322 / V323 / V324 | [模型记录](pingpong_controller/tools/rl_2real/FPLC_TRAINING_AND_EVALUATION_LEDGER_20261026.md)、[V321 合同](pingpong_controller/tools/rl_2real/FPLC_V321_S4_U2097_DEPLOYMENT_20261029.md) | 部分训练实现缺失；V322 execution 快照是证据，不能直接当作可运行入口 |
| GPU0 QVEL V14 / V85 / V97 | [V14 合同](pingpong_controller/tools/rl_2real/GPU0_QVEL_V14_HEAVY_BALL_REAL_ROBOT_DEPLOYMENT.md)、[V85 合同](pingpong_controller/tools/rl_2real/GPU0_QVEL_REAL_RMP_GUIDE.md)、[V97 增量](pingpong_controller/tools/rl_2real/GPU0_V97_REAL_ROBOT_MODEL_DELTA.md) | 保留动作、观测与实机参考实现 |
| GPU1 QACC V153 | [部署合同](pingpong_controller/tools/rl_2real/GPU1_V153_REAL_ROBOT_DEPLOYMENT.md)、[冻结训练实现](pingpong_controller/tools/rl_sim/releases/gpu1_v153/README.md) | 独立冻结版本，以其校验器认证 |

原来的 23477 行逐次运行记录保存在整理前提交 `a1c25be2566e82faee55431e73a0861c6adba2f8`，按需提取：

```bash
git show a1c25be:TRAINING_CURRICULA.md > /tmp/training-curricula-history.md
```

历史“用户授权”“进程仍在运行”等文字是当时的记录，不是本次运行指令或当前进程状态。
课程定义以对应源码快照、解析后配置与模型合同为准。新实验不再向这个索引追加逐轮日志。
