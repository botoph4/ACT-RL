# Franka MuJoCo 抓取实验与 LeRobot 0.7 集成

## 已完成

- 使用 `mujoco_menagerie` 的 Franka Emika Panda 模型搭建了一个 MuJoCo 抓取环境；
- 任务建模为“接近 → 夹住 → 抬升”的抓取阶段，暂未加入放置链；
- 成功判定要求真实夹持：两侧指尖垫同时接触方块、方块在手指之间居中、指间开口与 5 cm
  方块宽度一致，并且方块被抬离初始高度至少 2 cm；
- 生成合成演示轨迹，训练项目自带的 ACT 策略，32 个随机方块位置成功率达到 1.0，平均 81.3 步；
- 提供 LeRobot 0.7 原生 ACT 的训练入口，32 个随机位置实测成功率 1.0，平均 86.4 步；
- 完成 progress 头监督与 chunk-level RL 后训练，成功率保持 1.0，平均步数 86.4 → 83.8。

## 环境说明

- 机械臂：7 关节 Franka + 1 个夹爪控制；
- 动作：8 维关节目标（7 臂 + 1 夹爪）；
- 观测：机器人状态 8 维 + 环境状态 9 维（夹爪、方块、目标）；
- 控制周期：20 Hz（`substeps=10`，MuJoCo 时间步 0.005s）；
- 成功：`grasped()`（左右指尖垫都接触方块、方块在手坐标系内居中、指间开口约 5 cm、
  方块直立）且 `lifted()`（方块中心比初始高度高 ≥2 cm）；
- 方块位置：每个 episode 从 x∈[0.56, 0.66] m、y∈[0.03, 0.10] m 均匀采样，方块保持
  直立、不随机偏航；抓取/抬升位姿在每个 episode 用 MuJoCo 雅可比 IK 按当前方块位置重新求解。
  32 个评测 episode 因此对应 32 个不同位置，而不是重复同一场景。这个 10 cm × 7 cm 的范围
  刻意偏向高 x（机械臂伸得更远、动作幅度更大）；低 x（<0.55 m）区域对 BC 明显更难，未纳入。

旧版本的 success 只检查“夹爪站点距方块 <9 cm 且手指开口 <0.005 m”。5 cm 方块放在两指
之间时每根手指约 0.025 m，因此“完全闭合”恰恰说明方块不在夹爪内——夹爪压住方块侧面后
闭合也能触发成功。现在该判定已被上述几何与接触条件取代。

这是向量观测的抓取阶段版本，包含抬升但不包含放置，也没有真实图像，因此不能等同于完整的
table-top pick-and-place。

## 运行（不依赖 LeRobot）

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/run_franka.py
```

结果写入 `results/franka/act/metrics.json`。

## 运行（LeRobot 0.7 原生 ACT）

```bash
cd /Users/xingchenli/Documents/dev/lerobot-v0.7
uv sync
cd /Users/xingchenli/Documents/dev/ACT-RL
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/run_franka_lerobot.py
```

`run_franka_lerobot.py` 直接实例化 LeRobot 0.7 的 `ACTConfig` 与 `ACTPolicy`，使用
`observation.state` 和 `observation.environment_state` 作为输入，`action` 作为输出。

注意：

- 本机 `uv sync` 已完成，首次同步需下载 torch 等大依赖；
- 需要给 uv 环境注入 `mujoco`（`--with mujoco`）；
- 若遇到 macOS 的 OpenMP 冲突，在命令前设置
  `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE`。

## LeRobot 0.7 实测结果

默认配置：300 条随机位置演示、100 epoch BC、固定 seed 0。32 个评测 episode 对应
32 个不同方块位置（x 0.56–0.66、y 0.03–0.10）：

| 指标 | 结果 |
| --- | --- |
| success_rate | 1.0 |
| mean_steps | 86.4 |
| final_l1_loss | 0.00295 |
| final_kl_loss | 3.4e-05 |

作为对照，项目内 ACT（`run_franka.py`，300 条演示、100 epoch）为成功率 1.0、平均 81.3 步。
两者都在随机方块位置上完成真实夹持与抬升。该范围内固定 seed 0 的 BC 结果稳定；扩大到低 x
区域时成功率会明显下降，见“评测局限”。

## progress 头 + chunk-level RL 后训练

`run_franka_lerobot_rl.py` 在 LeRobot ACT 之上补上了项目目标中的另外两块：

- 监督 0–1 progress 头（17 维向量观测 → 1 维）；
- chunk-level PPO 后训练：以冻结的 BC 策略为行为先验，actor 为 LeRobot ACT 解码器的深拷贝，
  每个 6 步 chunk 作为一次决策，critic 只看 17 维向量观测。

actor 均值被约束在冻结 BC 均值 ±`max_deviation`（默认 0.003）内；`behavior_penalty` /
`behavior_loss_weight` 同时提供软先验。这个任务对手指-方块接触很敏感：探索噪声或均值漂移
稍大就会把方块推倒，因此默认 `init_std=0.003`、actor lr=1e-5。

### 运行

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/run_franka_lerobot_rl.py
```

结果写入 `results/franka/lerobot_rl/metrics.json` 与 `checkpoint.pt`。可用 `ACT_RL_*`
环境变量覆盖迭代数、学习率、探索噪声、偏差约束与奖励项（见脚本 docstring）。

### 实测结果

默认配置：300 条随机位置演示、100 epoch BC、40 epoch progress 头、24 个并行环境、horizon=16、
60 次 PPO 迭代、`behavior_penalty=1.0`、`behavior_loss_weight=1.0`、
`max_deviation=0.003`、`init_std=0.003`、actor lr=1e-5、固定 seed 0。

| 指标 | ACT 基线 | ACT-RL | 变化 |
| --- | --- | --- | --- |
| 任务成功率 | 1.000 | 1.000 | 保持 |
| 平均步数 | 86.4 | 83.8 | −3.0% |
| 命令空间 jerk（每步） | 0.00870 | 0.00902 | +3.6% |
| 关节速度均值 (rad/s) | 0.1199 | 0.1240 | +3.4% |
| 关节加速度均值 | 0.0376 | 0.0371 | −1.4% |
| 关节速度峰值 (rad/s) | 0.191 | 0.184 | −3.6% |
| progress MAE | 0.0136 | 0.0128 | 改善 |
| RL 训练期随机策略成功率 | — | 0.994（1561 episodes） | — |

解读：

1. 在 32 个随机方块位置上，chunk-level PPO 把平均步数从 86.4 降到 83.8（约 3%），成功率保持 1.0。
2. 关节速度均值略升，但关节加速度均值和速度峰值下降；命令 jerk 小幅上升。
3. progress 头在随机位置上 MAE 从 0.0136 降到 0.0128；训练期随机策略成功率 0.994。
4. 与之前的窄范围实验相比，步数更高是范围扩大、机械臂行程更长所致。

### 与项目内 ACT-RL 的对照

`run_franka_act_rl.py` 把同一套 chunk-level PPO 接到项目自己的 `ACTVAE`：同样的 300 条
随机演示、同样的 32 个评测位置（seed 1000+i）、同样的探索与约束（std=0.003、均值
±0.003 clamp、actor lr=1e-5、behavior penalty/loss=1.0）。项目内 ACT 的 BC 基线为
81.6 步，RL 后为 78.2 步：

| 指标 | 项目 ACT 基线 | 项目 ACT-RL | 变化 |
| --- | --- | --- | --- |
| 任务成功率 | 1.000 | 1.000 | 保持 |
| 平均步数 | 81.6 | 78.2 | −4.1% |
| 命令空间 jerk | 0.00916 | 0.00984 | +7.5% |
| 关节速度均值 | 0.1304 | 0.1429 | +9.6% |
| 关节加速度均值 | 0.0546 | 0.0780 | +43% |
| 关节速度峰值 | 0.275 | 0.353 | +28% |
| progress MAE | 0.0107 | 0.0147 | +38% |
| 训练期随机策略成功率 | — | 1.000 | — |

对照 LeRobot ACT-RL（86.4 → 83.8 步，−3.0%，关节加速度基本不变、速度峰值下降、
progress 改善）：

- 项目内 ACT-RL **确实能提速**（约 4%），但当前超参下平滑度和 progress 的代价明显更大；
- LeRobot 实现在这个精密抓取任务上给出更平衡的 Pareto 结果；
- 把项目内 ACT-RL 的 clamp 收紧到 0.0015 时约 79.6 步（−2.5%）、关节加速度 0.0678，
  仍然是“提速换平滑”的取舍。

注意：`GaussianChunkActor` 之前对冻结 ACT 的深拷贝会保留 `requires_grad=False`，
导致解码器主体实际没有训练；本次已显式重新启用梯度。因此旧的二维 ACT-RL 结果如果重跑，
数值可能不同。

### 修复记录：旧 success 是假阳性

最初的实现有三个问题，叠加起来在视觉上表现为“夹爪先闭合、撞上物体、没抓起来但返回 true”：

1. **success 判定错误**：`dist < 0.09` + `finger_open < 0.005`。5 cm 方块夹在两指之间时
   单指约 0.025 m；手指全闭恰恰说明方块不在夹爪内。夹爪压住方块侧面闭合即可通过。
2. **抓取位姿与高方块不匹配**：`pickup` 关键帧是给更矮的方块调的姿态，12 cm 高的方块会
   先被手掌胶囊碰到，夹爪无法下降到方块两侧。演示轨迹本身也没有真正夹住。
3. **演示中的停顿制造相位歧义**：在“抓取位姿保持张开”“抓住后保持不动”等阶段，
   相同观测对应“保持”和“闭合/抬升”两种动作，BC 会平均它们，导致过晚闭合或抓住后不抬升。

修复：

- 用 IK 重新求解 `pickup`（站点目标 z=0.125 m）和 `lift`（z=0.175 m）关键帧，手掌从方块顶部
  下降、指尖垫贴住方块上部的两侧；
- success 改为接触 + 居中 + 开口匹配 + 抬升 ≥2 cm；
- 奖励移除“把手指压到 0.005”的项，改为夹持每步奖励与抬升高度奖励；
- 演示改为单一风格、无停顿，抬升由“已夹住”状态触发；训练数据 300 条随机位置演示、BC 100 epoch；
- 每个 episode 用雅可比 IK 按当前方块位置重新求解抓取/抬升目标，训练与评测都覆盖随机位置；
- 范围扩展到 x∈[0.56,0.66]、y∈[0.03,0.10]（10 cm × 7 cm，机械臂行程明显更大）；
  该范围内脚本演示全部成功，BC 在 seed 0/1/2 下均为 32/32；
- 低 x（<0.55 m）区域对 BC 明显更难（只在该区域训练 100 条/80 epoch 时成功率约 25%），
  因此范围偏向高 x；若要覆盖低 x，需要更多数据或 DAgger 式纠正；
- RL 的探索 std 必须 ≤0.003、actor lr 需降到 1e-5，否则第一次 PPO 更新就会破坏精密夹持
  （训练期成功率会长期为 0）。

### 评测局限

- 方块位置只在 x∈[0.56,0.66] m、y∈[0.03,0.10] m 内均匀随机，不含偏航随机化；
  低 x（<0.55 m）不在范围内；更低或更宽的范围下 BC 成功率会下降；
- 32 个评测位置是随机采样而不是固定网格；所有结果固定 seed 0（最终范围内 3 个 seed
  均为 100%，但报告仍是单 seed）；
- 动作是 8 维关节目标，未验证力矩、接触力与安全约束；
- 仅单种子单次运行，幅度需要多种子重复确认；
- 任务是单阶段抓取+抬升，progress 头只做监督与误差评估；长程子任务切换仍在
  `run_experiment.py` 的二维任务中验证；
- 命令空间 jerk 仍是命令差分而非真实运动；关节速度/加速度指标同时报告，解读时以它们为准。

## 查看训练结果与仿真可视化

### 直接查看指标

训练指标是普通 JSON，不是 LeRobot 训练日志：

```bash
python3 -m json.tool results/franka/lerobot_rl/metrics.json
```

`lerobot-info` 只打印系统/依赖信息，`lerobot-dataset-viz` 需要 LeRobotDataset，
两者都不会读取这个 JSON。

### 用 `lerobot-eval` 重跑并导出视频

以下命令都在 `/Users/xingchenli/Documents/dev/ACT-RL` 目录执行（`--env.hub_path` 与
插件路径是相对路径）。

先把自定义 checkpoint 导出为 LeRobot 可加载的目录：

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/export_franka_lerobot_checkpoint.py
```

生成：

- `results/franka/lerobot_rl/lerobot/act_baseline`：冻结的 BC 模型；
- `results/franka/lerobot_rl/lerobot/act_rl_clamped`：RL actor + 冻结参考模型 +
  `max_deviation`，通过 `franka_act` 插件加载，行为与 `run_franka_lerobot_rl.py`
  完全一致（不是未加约束的原始 decoder）。

每个目录都包含 `config.json`、`model.safetensors`、`policy_preprocessor.json`、
`policy_postprocessor.json`。LeRobot 环境通过本地 EnvHub 目录
`integrations/franka_envhub/env.py` 接入：它把 17 维观测映射成
`observation.state`（8 维）与 `observation.environment_state`（9 维），并提供
MuJoCo 离屏渲染。

基线：

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE MUJOCO_GL=glfw \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  lerobot-eval \
  --policy.path=results/franka/lerobot_rl/lerobot/act_baseline \
  --env.type=envhub \
  --env.hub_path=integrations/franka_envhub \
  --env.use_native_batch=true \
  --env.trust_remote_code=true \
  --eval.n_episodes=1 --eval.batch_size=1 \
  --policy.device=cpu \
  --output_dir=results/franka/lerobot_rl/lerobot_eval_baseline
```

RL 策略额外加载插件：

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE MUJOCO_GL=glfw \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  --with ./integrations/lerobot_policy_franka_act \
  lerobot-eval \
  --policy.path=results/franka/lerobot_rl/lerobot/act_rl_clamped \
  --env.type=envhub \
  --env.hub_path=integrations/franka_envhub \
  --env.use_native_batch=true \
  --env.trust_remote_code=true \
  --eval.n_episodes=1 --eval.batch_size=1 \
  --policy.device=cpu \
  --output_dir=results/franka/lerobot_rl/lerobot_eval_rl
```

输出：

- `eval_info.json`：成功率、reward、episode 统计；
- `videos/hub_env_0/eval_episode_0.mp4`：640×480、20 fps 的仿真视频。

实测单 episode：基线 100% 成功、86 步、`sum_reward=-5.76`；RL 100% 成功、
84 步、`sum_reward=-5.56`。视频末尾可以看到方块被夹住并抬离桌面。`lerobot-eval`
默认 `--seed=0`，方块位置由该 seed 决定；换 seed 会得到新的随机位置。

注意：

- `lerobot-eval` 是重新跑评测，不会读取 `results/franka/lerobot_rl/metrics.json`；
  它生成自己的 `eval_info.json`；
- 每个 episode 的 `reset()` 会在 x∈[0.56,0.66]、y∈[0.03,0.10] 内重新采样方块位置，
  `--eval.n_episodes` 增大时会得到不同位置而不是重复同一场景；
- `--env.hub_path` 指向本地目录，`--env.trust_remote_code=true` 表示允许执行该
  `env.py`；
- 如果不想每次用 `--with` 构建插件，可一次性
  `uv pip install --project /Users/xingchenli/Documents/dev/lerobot-v0.7 -e integrations/lerobot_policy_franka_act`，
  之后直接调用 `lerobot-eval`。

### 实时 MuJoCo 查看器

CLI 只输出视频；要实时观察机械臂运动。macOS 上 MuJoCo 的 `launch_passive`
必须在 `mjpython` 下运行：

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  mjpython scripts/view_franka_lerobot_rl.py --policy rl --episodes 3
```

如果直接用 `python` 运行，脚本会检测到 `launch_passive` 不可用并自动回退到
OpenCV 窗口（`--backend opencv`）；`--backend mujoco` 可强制使用原生查看器并在
缺少 `mjpython` 时给出提示。`--policy baseline` 查看 BC 基线，`--headless`
可在无窗口环境做快速验证。查看器读取同一个 `checkpoint.pt`，因此 RL 的
±`max_deviation` 约束会被保留；每个 episode reset 时会重新采样方块位置。

## 与 LeRobot 数据集的对应关系

演示数据按 LeRobot 的特征约定拆成：

- `observation.state`：8 维机器人状态；
- `observation.environment_state`：9 维环境状态；
- `action`：8 维动作，形状为 `(batch, chunk_size, 8)`；
- `action_is_pad`：布尔掩码，与 LeRobot ACT 的 forward 接口一致。

正式接入 LeRobot 数据集管线时，应把 MuJoCo 环境包装成 gymnasium 接口，并通过
`lerobot.envs` / `lerobot.rollout` 采集与记录 episode，再走 `lerobot-dataset` 与
`lerobot-train` 的标准流程。

## Gymnasium 包装

`src/franka_gym.py` 提供 `FrankaPickGym`，实现了 `gymnasium.Env` 接口。LeRobot
0.7 的 `lerobot.envs` 可以消费这类环境做 rollout 与数据采集。当前仅支持向量观测，
没有渲染帧。
