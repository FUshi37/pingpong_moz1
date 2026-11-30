# Moz1 乒乓球感知、训练与控制

仓库包含视觉感知、模型部署、ROS 2 控制、可复用数值/控制模块和统一训练编排。当前可运行的静态审查入口是：

```bash
python3 -m pingpong_controller.training audit
python3 -m pingpong_controller.training resolve --config configs/training/versions/v1.toml
```

旧训练入口、历史课程与环境已清理。双臂任务现已接入 MJX/PPO 后端和统一入口；`resolve` 只解析“公共默认 → 任务 → 大版本 → CLI 显式覆盖”，无需数值库即可输出完整配置、来源及指纹。历史 `versions/v1.toml` 仍是流程示例。

双臂互传以 V321 为控制与物理参考：右臂自主起球并稳定后开始左右严格交替，最终目标为连续互传 300 秒。配置为 [two_arm_v1.toml](configs/training/versions/two_arm_v1.toml)，奖励和计时见 [训练说明](docs/training.md#已确认的双臂互传设计)，字段见 [双臂接口](docs/architecture.md#双臂策略与控制接口)。代码可训练不代表已收敛或获得实机资格。

```bash
python -m pingpong_controller.training run --config configs/training/versions/two_arm_v1.toml
```

实际训练要求匹配依赖的 CUDA Python 环境和 W&B 在线登录。当前版本显式使用 4096 环境、256 步 rollout、65536 minibatch、4 epoch；版本配置明确更新预算，预算耗尽保存 latest，仍属于未完成的 V1。

- [训练操作与输出契约](docs/training.md)：环境、配置、续训、评测、报告。
- [架构与扩展规则](docs/architecture.md)：各层职责和新课程/后端的接入方式。
- [课程与模型索引](TRAINING_CURRICULA.md)：历史模型契约入口。

运行编排和流程测试只需要 Python 3.11+。数值训练需要单独安装环境：CPU 使用 `requirements-rl-sim-cpu.txt`，CUDA 使用 `requirements-rl-sim.txt`。`requirements.txt` 是机器人/视觉运行环境；ROS 2 及 `mc_core_interface` 由工作空间提供。

后端映射保留历史 MJX 格式名以识别旧元数据，不代表对应训练器仍存在。视觉数据工具继续独立保留；双臂后端复用同一训练生命周期。

部分历史模型缺少训练源码或输入数据，不能据归档权重认定可以精确续训。静态检查和流程测试不能替代真实训练验证。

```text
configs/training/             defaults.toml、tasks/ 与 versions/ 配置
docs/                       训练规范与架构规则
pingpong_controller/
  training/                  入口、生命周期、日志、课程进阶和源码快照
  algorithms/                PPO/GAE、Adam 与检查点状态
  control/                   控制、延迟补偿、RMP 与安全限幅
  deployment/                策略推理与历史模型适配
  simulation/                物理模型、标定参数与 MJX 执行原语
  tools/                     手工工具、历史模型合同及冻结参考
  data/, models/, outputs/   原始输入、资源与历史模型/证据
  pingpong_node.py           ROS 2 接入
test/                       保留的关键测试
runs/                       新实验产物，Git 忽略
```

流程验证：

```bash
python3 -m unittest discover -s test -p 'test_training_*.py' -v
python3 -m pingpong_controller.training audit
```

已有数值/部署测试使用 `python3 -m pytest test`；其 NumPy/JAX/MuJoCo 依赖必须存在。`pytest.ini` 将测试发现限制到 `test/`，避免执行相机、机械臂或交互演示脚本。测试只覆盖关键方法，规则见 [训练规范](docs/training.md#检查与适用范围)。

实机 MJX 模型检查的当前入口为 `python3 -m pingpong_controller.deployment.mjx_policy_controller`。后续任务实现放入独立 `tasks/`，当前不创建空目录。
