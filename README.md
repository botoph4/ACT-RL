# ACT-RL

研究把强化学习（RL）接入 Action Chunking Transformer（ACT）训练与推理的可行性，目标是：

1. 用 RL 提升生成动作的时间平滑度与任务执行速度；
2. 在推理时输出一个 0–1 的 `progress`（任务完成度）状态标志；
3. 用 `progress` 标志把多个子任务串成长程任务。

当前仓库是研究脚手架与设计文档，不承诺可训练的最终模型。请先阅读：

- [可行性分析](docs/feasibility.md)
- [技术设计](docs/design.md)
- [实验计划](docs/experiments.md)
- [训练与推理配置](configs/act_rl.yaml)
- [RECAP + GRPO 扩展配置](configs/recap_grpo.yaml)
- [仿真验证结果](docs/verification.md)
- [Franka MuJoCo 与 LeRobot 0.7 集成](docs/franka_lerobot.md)
- [ACT 训练时动作前缀条件（方案二）](docs/prefix_conditioning.md)
- [RECAP + GRPO 训练扩展](docs/recap_grpo.md)
- [技术路线总结](docs/技术路线总结.md)

## 运行

```bash
python3 run_experiment.py
```

脚本会完成演示数据生成、ACT 行为克隆、progress 头训练、chunk-level RL 后训练与评测，并把指标写入 `results/metrics.json`，图像写入 `results/`。

Franka + LeRobot 0.7 入口需要 LeRobot 的 uv 环境（详见 [Franka 文档](docs/franka_lerobot.md)）：

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /path/to/lerobot-v0.7 --with mujoco \
  python run_franka_lerobot_rl.py
```

查看指标、用 `lerobot-eval` 导出视频、或打开实时 MuJoCo 查看器：

```bash
python3 -m json.tool results_franka_lerobot_rl/metrics.json
uv run --project /path/to/lerobot-v0.7 --with mujoco mjpython view_franka_lerobot_rl.py --policy rl
```

macOS 上原生 MuJoCo 查看器需要 `mjpython`；用普通 `python` 运行会自动回退到
OpenCV 窗口。

完整命令见 [docs/franka_lerobot.md](docs/franka_lerobot.md#查看训练结果与仿真可视化)。

## 目录结构

```text
ACT-RL/
  README.md
  docs/
    feasibility.md     # 方案可行性、风险与边界
    design.md          # 网络结构、奖励、进度头、长程任务状态机
    experiments.md     # 分阶段实验与验收指标
    franka_lerobot.md  # Franka MuJoCo 与 LeRobot 0.7 集成
  configs/
    act_rl.yaml        # 训练、RL、进度头的可读配置草案
  src/
    README.md          # 代码模块规划与已实现模块
    env.py             # 二维质点任务与合成演示数据
    act_model.py       # ACT CVAE + progress 头
    rl.py              # chunk-level PPO（actor/env 可插拔）
    recap_grpo.py      # RECAP 优势条件 + GRPO 组相对动作块精修
    franka_pick_env.py # Franka MuJoCo 环境、演示生成与向量化环境
    franka_gym.py      # Franka 的 Gymnasium 包装
    lerobot_act.py     # LeRobot 0.7 ACT 配置、BC 训练与 RL chunk actor
    act_prefix.py      # PrefixACTVAE：训练时动作前缀条件
    prefix_rl.py       # 前缀条件的高斯 chunk actor 与 suffix-only PPO
  run_experiment.py      # 二维质点端到端实验
  run_franka.py          # Franka 抓取实验（项目内 ACT）
  run_franka_lerobot.py  # Franka + LeRobot 0.7 原生 ACT
  run_franka_lerobot_rl.py # Franka + LeRobot ACT + progress 头 + chunk-level RL
  run_franka_prefix.py   # Franka 前缀条件 ACT 的三种执行模式对比
  run_franka_prefix_rl.py # Franka 前缀条件 RL（WIP）
  run_franka_act_rl.py     # Franka + 项目内 ACT + chunk-level PPO 对照
  run_recap_grpo.py        # 点质量环境 RECAP + GRPO 端到端入口
  run_franka_recap_grpo.py # Franka ACT + RECAP + GRPO
  run_prefix_demo.py     # 训练时动作前缀条件的最小验证
  run_prefix_rollout.py  # 异步前缀执行 vs 同步 vs naive async
  run_prefix_rl.py       # 前缀条件 clipped PPO + GAE 后训练
  run_prefix_sweep.py    # 行为先验权重 0.1–1.0 扫描
  run_prefix_speed_sweep.py # 固定行为先验、扫 speed_weight
  run_prefix_final.py    # 多种子稳定评估
  run_prefix_pposweep.py # PPO 速度项多种子扫描
  test_prefix_rl.py      # 前缀条件 RL 的数值冒烟测试
  test_recap_grpo.py     # RECAP 优势、GRPO 组更新与联合训练步测试
  test_prefix_lerobot.py # LeRobot ACT 前缀注入验证
  export_franka_lerobot_checkpoint.py # 导出 LeRobot 格式 checkpoint（供 lerobot-eval）
  view_franka_lerobot_rl.py # 实时 MuJoCo 查看器
  view_franka_recap_grpo.py # Franka RECAP+GRPO MuJoCo 查看器
  integrations/
    franka_envhub/env.py   # 本地 EnvHub：把 Franka 环境接入 lerobot-eval
    lerobot_policy_franka_act/ # franka_act 策略插件（带 ±max_deviation 约束）
  results/                 # 二维实验输出
  results_franka/          # 项目内 ACT 的 Franka 输出
  results_franka_lerobot/  # LeRobot ACT 的 Franka 输出
  results_franka_lerobot_rl/ # LeRobot ACT-RL 的 Franka 输出
  results_franka_act_rl/   # 项目内 ACT-RL 的 Franka 输出
  results_recap_grpo/      # 二维 RECAP + GRPO 输出与消融
```

## 关键结论

- ACT 本质是条件 VAE + Transformer 的 action chunking 行为克隆；原始 CVAE latent 不适合直接接 PPO。
- 推荐把 RL 后训练放在 chunk 级别：每 `c` 步作为一次决策，奖励在 chunk 内求和，损失只在 chunk 边界计算。
- `progress` 头应由示范轨迹的真实完成度监督，不能只靠 RL 稀疏成功信号学到稳定的 0–1 输出。
- 平滑度、执行速度和进度三个目标需要分别定义、分别消融，不能用一个奖励把它们混在一起。
- 在位置控制的 Franka 任务里，命令动作差分不是可靠的平滑度指标：RL 会学会一步跳到目标并保持。
  需要同时报告关节速度/加速度，并优先用关节空间物理量定义平滑奖励。
- 抓取任务的 success 必须检查真实夹持（双侧指尖垫接触、方块居中、开口与物体宽度匹配）和抬升；
  只用“末端距离 + 手指闭合”会把压住物体侧面、夹爪闭合在空中的情况判为成功。
- 演示数据与评测都需要随机化方块位置；固定单一位置会高估成功率。BC 对方块位置分布敏感：
  低 x 区域明显更难，范围需要与数据量/模型容量匹配；报告时固定种子并做多种子评估。
- 同一 RL 配方下，项目内 ACT 提速更多（约 −4%）但平滑度/progress 代价更大；LeRobot ACT-RL
  更平衡（约 −3%，平滑度基本不变）。冻结参考策略后再 deepcopy 会保留 `requires_grad=False`，
  构建 actor 后需显式重新启用梯度。
- RECAP 与 GRPO 采用两条独立信号路径：RECAP 使用价值/优势条件消费混合质量数据，GRPO
  只对随机动作块的组内相对回报做裁剪更新。两者共享 chunk MDP 与冻结 ACT 行为先验。
- 修复回放/价值/组采样后，二维任务上 RECAP 主要贡献速度、GRPO 主要贡献平滑；两者组合并在
  部署时限制在 BC 均值 ±0.1，可在成功率 1.0 下把步数降低约 4.4%、每步 jerk 降低约 15%，
  总 jerk 降低约 19%。优势条件本身在当前设置下没有额外部署收益。
