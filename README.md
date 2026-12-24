# ACT-RL

研究把强化学习（RL）接入 Action Chunking Transformer（ACT）训练与推理的可行性，目标是：

1. 用 RL 提升生成动作的时间平滑度与任务执行速度；
2. 在推理时输出一个 0–1 的 `progress`（任务完成度）状态标志；
3. 用 `progress` 标志把多个子任务串成长程任务。

当前仓库包含可训练研究脚手架与本地仿真验证结果；结果只对应文中指定的仿真配置和评测集，
不等同于真机部署能力。请先阅读：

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
- [新任务：Franka 三色方块堆叠](docs/task_stack_blocks.md)
- [Franka 腕部相机 + LeRobot 0.7 数据 + ACT-RL](docs/stack_lerobot_act_rl.md)
- [300-episode yaw 随机化与多方法基准](docs/stack_300_benchmark.md)
- [yaw 对齐抓取修复与复训结果](docs/stack_yaw_alignment_fix.md)
- [真实接触对中夹取改造与接触版结果](docs/stack_contact_grasp.md)

## 运行

```bash
python3 scripts/run_experiment.py
```

脚本会完成演示数据生成、ACT 行为克隆、progress 头训练、chunk-level RL 后训练与评测，并把指标写入 `results/pointmass/baseline/metrics.json`，图像写入 `results/pointmass/baseline/`。

Franka + LeRobot 0.7 入口需要 LeRobot 的 uv 环境（详见 [Franka 文档](docs/franka_lerobot.md)）：

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /path/to/lerobot-v0.7 --with mujoco \
  python scripts/run_franka_lerobot_rl.py
```

查看指标、用 `lerobot-eval` 导出视频、或打开实时 MuJoCo 查看器：

```bash
python3 -m json.tool results/franka/lerobot_rl/metrics.json
uv run --project /path/to/lerobot-v0.7 --with mujoco mjpython scripts/view_franka_lerobot_rl.py --policy rl
```

macOS 上原生 MuJoCo 查看器需要 `mjpython`；用普通 `python` 运行会自动回退到
OpenCV 窗口。

完整命令见 [docs/franka_lerobot.md](docs/franka_lerobot.md#查看训练结果与仿真可视化)。

## Franka 三色方块堆叠

脚本生成的 pick-and-place 示教可以直接在 MuJoCo 中回放，不需要训练 checkpoint：

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  mjpython scripts/view_franka_stack_demos.py --episodes 2
```

`--episodes` 是回放数量，`--seed` 控制初始布局，`--fps` 默认 40。无窗口验证：

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/view_franka_stack_demos.py --headless --episodes 2
```

当前脚本示教每局都执行完整的绿→红→蓝堆叠；随机槽位与抖动配置下实测 20/20 成功，
且抓取/放置全过程保持法兰竖直向下。LeRobot 0.7 腕部相机数据集与 ACT-RL 训练：

LeRobot 腕部相机 stack 路线现默认使用 `chunk_size=16`、`exec_horizon=8`，并在
推理端启用 4 步重叠融合、已提交 prefix conditioning 和关节因果低通。设计、训练
目标和开关见 [16/8 分块与前缀平滑](docs/chunk16_prefix_smoothing.md)。
任务完成判定可由独立双相机裁判员完成，输入不包含机器人或仿真状态，达到有序
`1.0` 阶段后停止 policy 推理；标签格式和接入方式见
[纯视觉任务裁判员](docs/visual_referee.md)。
带六维腕部力、contact/lift_ready 事件标签和近景第三视角的数据采集、力 TCN
裁判员及自动抬起接入见 [六维力接触裁判员](docs/wrench_contact_referee.md)。
无接触双视角 ACT 的闭环 DAgger、专家纠正与 100 局盲测结果见
[双视角无接触 ACT 的闭环 DAgger](docs/franka_stack_dagger.md)。
在浏览器中手动指定绿/红/蓝方块初始 `x/y/yaw` 并点击 Run 启动 ACT 推理，见
[手动场景网页 UI](docs/franka_stack_dagger.md#手动摆放并运行网页-ui)。
宽工作空间位置、随机颜色空间排列以及无显式顺序条件的 ACT 混合训练见
[宽工作空间与随机颜色排列](docs/franka_random_positions.md)。

```bash
# 1. 采集完整示教（40 Hz，关节角 + 腕部相机 + progress）
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/record_franka_stack_lerobot.py \
  --episodes 300 --image-size 128 --randomize --randomize-yaw \
  --grasp-mode kinematic \
  --output results/franka/stack_lerobot_300_yaw_aligned/dataset

# 2. 训练 BC
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/run_franka_stack_lerobot_rl.py \
  --dataset results/franka/stack_lerobot_300_yaw_aligned/dataset \
  --output results/franka/stack_lerobot_300_yaw_aligned/bc \
  --grasp-mode kinematic \
  --rl-iterations 0

# 3. 统一比较 PPO / RECAP / GRPO / RECAP+GRPO
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/benchmark_franka_stack_lerobot.py \
  --dataset results/franka/stack_lerobot_300_yaw_aligned/dataset \
  --bc-checkpoint results/franka/stack_lerobot_300_yaw_aligned/bc_critical6/checkpoint.pt \
  --output results/franka/stack_lerobot_300_yaw_aligned/benchmark_critical_sel32 \
  --grasp-mode kinematic

# 4. 用 MuJoCo 原生 viewer 查看修正版 RECAP clamp 推理
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  mjpython scripts/view_franka_stack_lerobot_rl.py \
  --checkpoint results/franka/stack_lerobot_300_yaw_aligned/benchmark_critical_sel32/recap/checkpoint.pt \
  --policy act_rl --episodes 3
```

完整数据字段、训练奖励、评估结果和限制见
[腕部相机 ACT-RL 文档](docs/stack_lerobot_act_rl.md)。真实接触夹取版本的改造和实测负结果见
[真实接触对中夹取改造](docs/stack_contact_grasp.md)。

## Franka RECAP+GRPO：长时间训练与推理查看

训练和查看是两个独立步骤。`view_franka_recap_grpo.py` 的 `--episodes` 只是推理回放的
episode 数，不会训练；训练由 `run_franka_recap_grpo.py --iterations ...` 完成。

### 训练 10,000 次迭代

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL

# 先备份当前模型和指标
cp results/franka/recap_grpo/checkpoint.pt \
   results/franka/recap_grpo/checkpoint_before_10000.pt
cp results/franka/recap_grpo/metrics.json \
   results/franka/recap_grpo/metrics_before_10000.json

# 后台训练，日志写入 train_10000.log
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
nohup uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/run_franka_recap_grpo.py \
  --iterations 10000 \
  --eval-episodes 100 \
  > results/franka/recap_grpo/train_10000.log 2>&1 &
```

查看进度与最终结果：

```bash
tail -f results/franka/recap_grpo/train_10000.log
python3 -m json.tool results/franka/recap_grpo/metrics.json
```

按 1000 次约 13 分钟、再加 BC 训练和最终评测估算，10,000 次大约需要 **2–2.5 小时**。
前 `--critic-warmup 10` 轮只训练 critic；如果要正好 10,000 次 RECAP+GRPO 更新，把
`--iterations` 设为 `10010`。

### 如果“10,000 组”指的是 10,000 个 GRPO group

每轮收集 `--n-envs` 个 group（默认 24），所以：

```bash
# 默认 24 个环境：(427 - 10) × 24 = 10,008 个 group
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/run_franka_recap_grpo.py --iterations 427 --eval-episodes 100

# 要正好 10,000 个 group：20 个环境 × 500 轮（加 10 轮 warmup）
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/run_franka_recap_grpo.py --iterations 510 --n-envs 20 --eval-episodes 100
```

计数公式：`group 数 = (iterations - critic_warmup) × n_envs`。这个规模约几分钟，
和 10,000 次迭代不是一回事。

### 在线监控（TensorBoard）

当前训练脚本本身只打印文本日志。已有日志可以用 `monitor_recap_grpo.py` 桥接到
TensorBoard，支持从日志开头回填并持续 tail 新行；不需要重启训练。

终端 1（桥接日志；`--total` 用于计算 ETA）：

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with tensorboard \
  python scripts/monitor_recap_grpo.py \
  --log results/franka/recap_grpo/train_5000.log \
  --logdir results/franka/recap_grpo/tensorboard \
  --total 5000
```

终端 2（Web UI）：

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 \
  --with tensorboard --with 'setuptools<81' \
  tensorboard --logdir results/franka/recap_grpo/tensorboard \
  --port 6006 --host 127.0.0.1
```

打开 <http://localhost:6006>。当前会看到 `train/mean_reward`、`train/value_loss`、
`train/recap_action_loss`、`train/grpo_policy_loss`、`time/elapsed_s`、`time/eta_s`。

说明：

- TensorBoard 2.20 仍使用 `pkg_resources`，而最新 setuptools（≥81）已移除它，所以启动
  TensorBoard 时要加 `--with 'setuptools<81'`。
- 日志桥接只能拿到脚本每 5 次迭代打印的字段（没有训练期 success 率）。以后训练可以直接让
  脚本写 TensorBoard，精度更高、每次迭代都有 success/episodes：

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 \
  --with mujoco --with tensorboard --with 'setuptools<81' \
  python scripts/run_franka_recap_grpo.py --iterations 5000 --eval-episodes 100 \
  --tensorboard-dir results/franka/recap_grpo/tensorboard_native
```

  然后用同样的 `tensorboard --logdir results/franka/recap_grpo/tensorboard_native` 查看。
- 如果只想在终端看进度，`tail -f results/franka/recap_grpo/train_5000.log` 也可以。

### 训练完成后查看推理

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL

# 可视化看 5 个 episode（每个 episode 随机换方块位置）
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  mjpython scripts/view_franka_recap_grpo.py --policy rl --episodes 5

# 不弹窗，统计 1000 次推理的成功率和平均步数
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/view_franka_recap_grpo.py --policy rl --headless --episodes 1000

# 对比基线 BC
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/view_franka_recap_grpo.py --policy baseline --headless --episodes 1000
```

说明：

- 不要在 GUI 里跑 `--episodes 1000`（会看很久）；统计用 `--headless`，可视化看 3–10 个即可。
- 查看器默认读取 `results/franka/recap_grpo/checkpoint.pt`，可用
  `--checkpoint results/franka/recap_grpo/checkpoint_before_1000.pt` 查看旧模型。
- 训练完成后 checkpoint 和 metrics 会覆盖默认路径，所以长时间训练前先备份。

## 目录结构

```text
ACT-RL/
  README.md
  docs/
    feasibility.md     # 方案可行性、风险与边界
    design.md          # 网络结构、奖励、进度头、长程任务状态机
    experiments.md     # 分阶段实验与验收指标
    franka_lerobot.md  # Franka MuJoCo 与 LeRobot 0.7 集成
    stack_lerobot_act_rl.md # 腕部相机 LeRobot 数据集与 RECAP+GRPO/PPO
  configs/
    act_rl.yaml        # 训练、RL、进度头的可读配置草案
  src/
    README.md          # 代码模块规划与已实现模块
    env.py             # 二维质点任务与合成演示数据
    act_model.py       # ACT CVAE + progress 头
    rl.py              # chunk-level PPO（actor/env 可插拔）
    recap_grpo.py      # RECAP 优势条件 + GRPO 组相对动作块精修
    franka_pick_env.py # Franka MuJoCo 环境、演示生成与向量化环境
    franka_stack_env.py # Franka 三色方块堆叠环境
    franka_stack_demos.py # 三色方块堆叠路径规划示教
    franka_gym.py      # Franka 的 Gymnasium 包装
    lerobot_act.py     # LeRobot 0.7 ACT 配置、BC 训练与 RL chunk actor
    lerobot_stack_act.py # 图像条件 ACT、progress 头、advantage-conditioned actor
    stack_rl.py        # 腕部相机向量环境与 chunk-level PPO
    stack_recap_grpo.py # 图像 replay、RECAP 条件化与 GRPO 同快照组更新
    lerobot_stack_eval.py # 统一评估与 checkpoint 加载
    act_prefix.py      # PrefixACTVAE：训练时动作前缀条件
    prefix_rl.py       # 前缀条件的高斯 chunk actor 与 suffix-only PPO
  scripts/
    run_experiment.py      # 二维质点端到端实验
    run_franka.py          # Franka 抓取实验（项目内 ACT）
    run_franka_lerobot.py  # Franka + LeRobot 0.7 原生 ACT
    run_franka_lerobot_rl.py # Franka + LeRobot ACT + progress 头 + chunk-level RL
    run_franka_prefix.py   # Franka 前缀条件 ACT 的三种执行模式对比
    run_franka_prefix_rl.py # Franka 前缀条件 RL
    run_franka_act_rl.py   # Franka + 项目内 ACT + chunk-level PPO 对照
    run_recap_grpo.py      # 点质量环境 RECAP + GRPO 端到端入口
    run_franka_recap_grpo.py # Franka ACT + RECAP + GRPO
    run_franka_stack.py      # Franka 三色方块 ACT + chunk-level PPO
    record_franka_stack_lerobot.py # 录制 LeRobot 0.7 腕部相机数据集
    run_franka_stack_lerobot_rl.py # LeRobot ACT + RECAP+GRPO/PPO 训练
    evaluate_franka_stack_lerobot_rl.py # 策略评估
    view_franka_stack_lerobot_rl.py # 世界视角 + 腕部相机推理查看
    test_stack_lerobot.py  # 腕部相机、数据集与 RECAP+GRPO 冒烟测试
    view_franka_stack_demos.py # 三色方块脚本示教实时查看器
    monitor_recap_grpo.py  # 把训练文本日志桥接到 TensorBoard
    run_prefix_demo.py     # 训练时动作前缀条件的最小验证
    run_prefix_rollout.py  # 异步前缀执行 vs 同步 vs naive async
    run_prefix_rl.py       # 前缀条件 clipped PPO + GAE 后训练
    run_prefix_sweep.py    # 行为先验权重扫描
    run_prefix_speed_sweep.py # 固定行为先验、扫 speed_weight
    run_prefix_final.py    # 多种子稳定评估
    run_prefix_pposweep.py # PPO 速度项多种子扫描
    test_prefix_rl.py      # 前缀条件 RL 的数值冒烟测试
    test_recap_grpo.py     # RECAP 优势、GRPO 组更新与联合训练步测试
    test_prefix_lerobot.py # LeRobot ACT 前缀注入验证
    export_franka_lerobot_checkpoint.py # 导出 LeRobot 格式 checkpoint
    view_franka_lerobot_rl.py # 实时 MuJoCo 查看器
    view_franka_recap_grpo.py # Franka RECAP+GRPO MuJoCo 查看器
    evaluate_recap_grpo.py # 加载 RECAP+GRPO checkpoint 评估部署变体
    plot_recap_grpo.py     # RECAP+GRPO 结果绘图
  integrations/
    franka_envhub/env.py   # 本地 EnvHub：把 Franka 环境接入 lerobot-eval
    lerobot_policy_franka_act/ # franka_act 策略插件（带 ±max_deviation 约束）
  results/
    pointmass/
      baseline/          # 二维基础实验输出
      prefix/            # 前缀条件实验输出
      recap_grpo/        # 二维 RECAP + GRPO 输出与消融
    franka/
      act/               # 项目内 ACT 的 Franka 输出
      act_rl/            # 项目内 ACT-RL 的 Franka 输出
      lerobot/           # LeRobot ACT 的 Franka 输出
      lerobot_rl/        # LeRobot ACT-RL 的 Franka 输出
      prefix/            # Franka 前缀条件实验输出
      recap_grpo/        # Franka RECAP+GRPO 输出与 checkpoint
      stack_lerobot/     # 三色方块腕部相机 LeRobot 数据、BC 与 RECAP+GRPO/PPO 结果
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
