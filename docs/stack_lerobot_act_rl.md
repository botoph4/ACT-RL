# Franka 三色方块：腕部相机、LeRobot 0.7 数据与 ACT-RL

300 条 yaw 随机化数据及 PPO / RECAP / GRPO / RECAP+GRPO 的统一基准见
[`stack_300_benchmark.md`](stack_300_benchmark.md)；固定夹爪朝向问题的修复、严格对齐
数据与最终 RECAP 结果见 [`stack_yaw_alignment_fix.md`](stack_yaw_alignment_fix.md)。
本页其余“当前结果”保留旧 20 条无 yaw 随机化数据的对比，用于说明基线管线。

本页对应当前三色方块堆叠实验：不做课程学习，每局都执行完整的
`绿 → 红 → 蓝` 全流程；采集关节角与腕部相机画面，按 LeRobot 0.7 数据集格式保存，
然后训练图像条件 ACT，并进行 RECAP+GRPO（默认）或 PPO 后处理。

## 1. 环境与完整示教

- 方块：三个 0.04 m 立方体（红、绿、蓝），目标是从下到上绿、红、蓝。
- 初始位置：每个 episode 随机排列三个槽位并加入小抖动；槽位仍限制在工作空间内。
- 控制：7 个关节位置目标 + 1 个夹爪命令，40 Hz（MuJoCo `dt=0.005 s`，`substeps=5`）。
- 夹取：运动学中心吸附，方块跟随夹爪几何中心；`action[7] < 0.02` 夹取，`>= 0.02` 释放。
- 姿态：全过程法兰竖直向下；抓取和放置的夹爪 yaw 根据方块目标 yaw 及方块 90° 对称性
  选择最近可达姿态。腕部只在安全高度旋转，下降、抬升和搬运保持已对齐姿态。
- 运动：抓取、抬升、横移、放置均为笛卡尔直线，IK 使用上一路点的 q seed 保持同一分支。
- 无课程学习：每个 episode 从第一块绿色开始，一直执行到第三块蓝色堆叠稳定。

与旧示教相比，当前生成器去掉了无意义的重复保持帧，并消除了下降阶段突然切换 IK 分支的
大跳变：

| 示教指标 | 旧版 | 当前版 |
| --- | ---: | ---: |
| 每局控制步数 | 约 406 | 约 229 |
| 最大单步关节目标跳变 | 1.88 rad | 0.134 rad |
| 相同观测对应冲突动作的分组 | 12 | 0 |

脚本示教在 20 个随机布局上实测 20/20 成功。

## 2. 腕部相机

相机挂在 Panda `hand` body 上，参数为：

```xml
<camera name="wrist" pos="0.055 0 0.035"
        quat="0.191519 0.680676 0.680676 0.191519" fovy="75"/>
```

视野同时包含左右夹指和夹爪下方的方块；抓取与放置阶段图像见
`results/franka/stack_lerobot/wrist_preview.png`。

仓库不提交被 `.gitignore` 忽略的 `mujoco_menagerie` 目录，因此
`src/franka_stack_env.py` 会在加载场景时检查 `wrist` 相机；如果本地 XML 没有该相机，
就通过 MuJoCo `MjSpec` 在运行时注入同一组参数。这样干净签出后也能复现相机与数据格式。

MuJoCo 的离屏 `Renderer` 在跨 episode 复用时可能保留内部场景状态，导致同一 seed 的图像
和动作出现细微差异。因此采集、评估和查看器都按 episode 创建/关闭独立 renderer。

## 3. LeRobot 0.7 数据集

数据用 `LeRobotDataset.create()` 创建，配置为 `fps=40`、`robot_type="franka"`、
`use_videos=True`。每帧由以下字段组成：

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `observation.state` | `(8,)` | 7 个机器人关节角 + 夹指当前开度 |
| `observation.environment_state` | `(19,)` | 夹爪 xyz (3) + 三方块 xyz (9) + 目标 xyz (3) + 抓取标志 (1) + 三方块 yaw (3) |
| `observation.images.wrist` | 视频 `(128,128,3)` | 夹爪末端腕部相机 RGB |
| `observation.progress` | `(1,)` | 完成度标签：0 / 0.3 / 0.6 / 1.0 |
| `action` | `(8,)` | 7 关节目标 + 夹爪命令（0=夹取，0.04=释放） |
| `task` | 字符串 | 三色堆叠任务描述 |

旧版 20 条数据集位于 `results/franka/stack_lerobot/dataset/`；当前 300 条 yaw 随机化数据集位于
`results/franka/stack_lerobot_300/dataset/`：

- 20 个全流程成功 episode；
- 4,627 帧，40 Hz；
- 视频由 H.264 编码，`LeRobotDataset` 重读得到 `(3,128,128)` 的 `[0,1]` 浮点图像；
- 帧图像在 `env.step(action)` 之前渲染，保证图像、关节观测与动作严格对齐。

复现采集：

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL
UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/record_franka_stack_lerobot.py \
  --episodes 300 --seed 0 --image-size 128 --randomize --randomize-yaw \
  --output results/franka/stack_lerobot_300/dataset
```

## 4. ACT 与 RL 后训练

### 4.1 ACT 行为克隆

- 直接使用 LeRobot 0.7 的 `ACTPolicy`：ResNet18 视觉骨干 + Transformer encoder/decoder + CVAE；
- 输入：`observation.state`、腕部图像、可选 `observation.environment_state`；
- 输出：8 步动作 chunk，实际执行前 6 步；
- 动作记录保持物理单位；训练时把夹爪 `[0,0.04]` 乘以 25 放大到 `[0,1]`，推理时反缩放并截断；
- 图像使用 ImageNet 均值/方差归一化；本地存在 ResNet18 缓存权重时自动使用，离线环境回退到随机初始化；
- 默认 30 epoch BC。最终 BC 模型在 16 个未见随机布局上成功率 100%。

`observation.environment_state` 是仿真器的特权信息。当前实验保留它以便在网络规模较小时
稳定学习逆运动学；若要把策略直接迁移到真机，应通过视觉/状态估计替换这个字段，或学习
仅使用关节与腕部相机的学生策略。

### 4.2 Progress 头

`WristProgressHead` 是小卷积网络 + MLP + sigmoid，输出 `[0,1]` 完成度。它使用与主策略
一致的腕部图像、关节状态和可选环境状态，不使用未来信息。当前数据集上的 MAE 约为 0.011，
BC 闭环 rollout 上的平均 MAE 约为 0.038，RECAP+GRPO 后约为 0.027。

### 4.3 Chunk-level PPO（可选对照）

使用 `--rl-algorithm ppo` 启用。

1. 将训练好的 BC ACT 深拷贝为高斯 chunk actor，每个 6 步 chunk 作为一次决策；
2. 冻结的 BC 模型作为行为先验，对 actor 均值施加逐元素硬约束：
   关节 ±0.006 rad，夹爪缩放空间 ±0.08（约 0.0032 m）；
3. Critic 只在 RL 训练期存在，输入为关节、仿真环境状态和真实 progress，不进入部署 checkpoint；
4. 奖励包含：
   - 每步时间成本（鼓励更快完成）；
   - 8 维命令 jerk（夹爪缩放到 `[0,1]`；也可用 `--reward-joint-jerk` 只惩罚 7 个机械臂关节），
     以及关节速度/加速度；
   - 阶段 progress 增量；
   - 三块堆叠成功奖励；
   - 偏离冻结 BC 均值的惩罚。
5. 先训练 Critic 多步，再用更新后的价值函数重新计算 GAE 优势，避免小批量下 PPO 被错误
   Critic 带偏；
6. 用 40 个 chunk（约 240 控制步，覆盖一整局）的长时域 rollout 计算 GAE；
7. 每个评估点计算成功、速度、平滑度和 progress 的联合指标，保存最佳 actor；训练退化时
   回滚到最佳检查点。

### 4.4 RECAP + GRPO（默认）

默认 `--rl-algorithm recap_grpo` 复用仓库原有 `src/recap_grpo.py` 的核心信号：
`classify_advantages`、`group_relative_advantages` 和 `grpo_surrogate_loss`，
再把它们接到腕部图像 ACT 上：

1. Actor 在 ACT encoder 的 latent 条件 token 上增加 3 类优势嵌入：
   负优势（0）、中性优势（1）、正优势（2）；嵌入零初始化，因此训练起点与 BC 一致；
2. LeRobot 数据集的有效动作 chunk 作为“中性优势”示教样本写入 replay（基准使用 8,000 条
   分层抽样样本），
   用于保持基础行为；
3. 普通 rollout 用中性优势类采样，经过训练期的特权 `StackCritic` 和 GAE 得到连续优势，
   再用 `classify_advantages` 划分负/中性/正类并写入图像感知 replay；
4. RECAP 更新在混合 replay 上同时优化：
   - 按存储优势类别的动作条件化模仿损失；
   - 中性优势条件均值对冻结 BC 参考的 behavior loss；
5. GRPO 更新从相同环境快照（`snapshot/restore`）采样 `group_size` 个候选 chunk。
   训练时会对每个环境组内做 relative advantage 标准化，并使用 clipped ratio
   objective；初始观测/腕部图像只渲染一次并共享给同组候选，避免环境重建造成差异；
6. Critic 先在 warmup 阶段充分拟合，再用更新后的 Critic 重算 GAE；
7. 评估和部署使用正优势类别（与仓库原 `run_franka_recap_grpo.py` 的推理方式一致）。
   checkpoint 同时保留冻结 BC 参考模型、ACT-RL actor 和 advantage embedding。

实现位置：

- `src/stack_recap_grpo.py`：图像感知 replay、RECAP 条件化更新、GRPO 同快照组采样；
- `src/franka_stack_env.py`：`snapshot()/restore()`，包含 MuJoCo state、抓取状态与控制器历史；
- `src/lerobot_stack_act.py`：ACT actor 的 advantage class embedding 与条件化 `mean/log_prob`。

当前正式 checkpoint 位于 `results/franka/stack_lerobot/rl_recap_grpo/checkpoint.pt`。

### 4.5 推理模式

- `act_rl`：安全 clamp 模式。推理时同时运行 actor 与冻结 BC 参考模型，把均值约束在 BC
  附近，稳定性最好，但需要两次前向；
- `act_rl_single_pass`：单前向模式。直接使用 actor 输出，不运行参考模型，适合低延迟部署。

## 5. 当前结果

以下 RECAP+GRPO 结果来自 `scripts/evaluate_franka_stack_lerobot_rl.py` 在 CPU 上对
16 个未见随机布局（seed 1000–1015）的确定性评估，完整 JSON 见
`results/franka/stack_lerobot/rl_recap_grpo/metrics.json`：

| 指标 | ACT BC | RECAP+GRPO（clamp，正优势） | RECAP+GRPO（单前向，正优势） |
| --- | ---: | ---: | ---: |
| 成功率 | 100% | 100% | 100% |
| 平均步数 | 196.06 | 197.06 | 198.69 |
| 关节命令 jerk（不含夹爪） | 0.04031 | **0.03546** | **0.03474** |
| 关节加速度均值 | 44.37 | **41.02** | **40.70** |
| progress MAE | 0.03831 | **0.02773** | **0.02660** |
| 推理吞吐（steps/s，参考） | 414 | 321 | 415 |

解读：

- RECAP+GRPO 保持 100% 完整堆叠成功率；
- 相比 BC，关节 jerk 降低约 12%–14%，关节加速度降低约 7.5%–8.3%，progress MAE
  降低约 28%–31%；
- 当前 RECAP+GRPO 配置的平均路径比 BC 长 1–2.6 步（约 0.5%–1.3%）。也就是说，这一版
  RECAP+GRPO 主要把优化收益放在平滑度和阶段完成度上，没有同时实现步数下降；速度优先
  的对照实验可以提高时间奖励，但未能在保持平滑度收益的同时把步数降到 BC 以下。
- clamp 版需要额外运行冻结参考模型，吞吐低于 BC；单前向版去掉参考前向，吞吐恢复到约
  415 steps/s，同时保持同样的成功率和平滑度收益。

保留的 chunk-level PPO 对照结果如下（`results/franka/stack_lerobot/rl/metrics.json`）：

| 指标 | ACT BC | ACT-RL（clamp） | ACT-RL（单前向） |
| --- | ---: | ---: | ---: |
| 成功率 | 100% | 100% | 100% |
| 平均步数 | 196.06 | 195.94 | 195.63 |
| 关节命令 jerk（不含夹爪） | 0.04031 | **0.03875** | 0.03935 |
| 关节加速度均值 | 44.37 | **43.03** | 43.44 |
| progress MAE | 0.03831 | **0.03624** | 0.03720 |
| 推理吞吐（steps/s，参考） | 423 | 330 | 421 |

PPO 对照中：

- 三种策略都保持 100% 完整堆叠成功率；
- clamp 版在平滑度和 progress 精度上最好，但双前向降低了推理吞吐；
- 单前向版去掉了参考模型开销，吞吐接近 BC，同时仍比 BC 更平滑、更快、progress 更准；
- 当前 RL 的步数提升较小（约 0.1–0.2%），而平滑度与 progress 改善更稳定。这个任务上
  BC 基线本身已经很快，RL 的主要收益是细化执行轨迹而不是大幅改变任务节奏。

## 6. 运行命令

### 训练

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL
UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/run_franka_stack_lerobot_rl.py \
  --dataset results/franka/stack_lerobot/dataset \
  --rl-algorithm recap_grpo
```

脚本默认使用 RECAP+GRPO，输出目录为 `results/franka/stack_lerobot/rl_recap_grpo`；
传入 `--rl-algorithm ppo` 可切换到 PPO，默认输出目录为 `results/franka/stack_lerobot/rl`。
脚本会自动优先选择 MPS，也可传 `--device cpu`。只做 BC/评估时传 `--rl-iterations 0`；
复用已有 BC/actor checkpoint 时使用 `--init-checkpoint` 和 `--init-actor-checkpoint`。
RECAP+GRPO 可用 `--no-recap` / `--no-grpo` 做单分支消融。
从已有 BC checkpoint 直接启动 RECAP+GRPO：

```bash
UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/run_franka_stack_lerobot_rl.py \
  --dataset results/franka/stack_lerobot/dataset \
  --init-checkpoint results/franka/stack_lerobot/bc/checkpoint.pt \
  --bc-epochs 0 --progress-epochs 0 \
  --rl-algorithm recap_grpo
```

### 评估

```bash
UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/evaluate_franka_stack_lerobot_rl.py \
  --checkpoint results/franka/stack_lerobot/rl_recap_grpo/checkpoint.pt \
  --policies act,act_rl,act_rl_single_pass \
  --episodes 16 --device cpu
```

### 可视化

```bash
UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  mjpython scripts/view_franka_stack_lerobot_rl.py \
  --checkpoint results/franka/stack_lerobot_300_yaw_aligned/benchmark_critical_sel32/recap/checkpoint.pt \
  --policy act_rl --episodes 3 --device cpu
```

脚本使用 MuJoCo 原生 passive viewer，叠加 policy、episode、步数、实际/预测 progress 和夹取状态。
`--viewer-camera world` 显示全局视角，`--viewer-camera wrist` 显示策略使用的腕部相机。
原生 viewer 右下角同时叠加实时腕部相机 RGB 画中画，默认192×192；可用
`--wrist-view-size 0` 关闭。

### 测试

```bash
UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/test_stack_lerobot.py
```

## 7. 结果文件

```text
results/franka/stack_lerobot/
  record_summary.json          # 数据集与相机采集摘要
  wrist_preview.png            # 抓取/放三个阶段腕部图像
  dataset/                     # LeRobot 0.7 正式数据集
  bc/
    checkpoint.pt              # 训练后的 BC ACT + progress 头
    metrics.json               # BC 训练与 MPS 评估
  rl/
    checkpoint.pt              # PPO 对照检查点
    metrics.json               # PPO 对照：CPU 16 个未见布局的最终对比
    eval_cpu_16.json           # 评估脚本原始输出
    train_metrics.json         # 训练过程与 MPS 评估原始输出
  rl_recap_grpo/
    checkpoint.pt              # RECAP+GRPO 正式检查点（含 advantage embedding）
    metrics.json               # 合并后的 CPU 16 布局评估 + 训练记录
    eval_cpu_16.json           # 评估脚本原始输出
    train_metrics.json         # 训练过程与 MPS 评估原始输出
```
