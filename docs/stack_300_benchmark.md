# Franka 三色堆叠 300-episode yaw 随机化与 ACT-RL 基准

> 历史数据说明：本页数据由修复前的固定夹爪 yaw 规划器生成，只用于保留问题定位和首轮
> benchmark 记录，不能作为“严格 yaw 对齐抓取”的有效基准。修复后的数据、训练和结果见
> [`stack_yaw_alignment_fix.md`](stack_yaw_alignment_fix.md)。

本实验把 Franka 三色方块堆叠数据扩展到 300 个完整示教 episode，并在每个 episode
重新随机化三个方块的绕世界 Z 轴姿态（yaw / rz）。随后以同一个BC checkpoint
为行为先验，在同一训练配置下比较 PPO、RECAP、GRPO 与 RECAP+GRPO。

结果只对应当前运动学抓取仿真器、64×64 输入、单个训练种子和所列测试种子，
不能直接等同于真机成功率。

## 1. 数据

数据位于 `results/franka/stack_lerobot_300/dataset`，使用 LeRobot 0.7 的 v3
数据集格式，采集参数和审计结果如下：

| 项目 | 结果 |
| --- | ---: |
| 成功率（脚本规划示教） | 300/300 |
| 记录 episode | 300 |
| 总帧数 | 69,367 |
| 单局步数范围 / 均值 | 228–233 / 231.22 |
| 控制频率 | 40 Hz |
| 图像 | 128×128 腕部 RGB，训练时下采样到 64×64 |
| 方块 | 三个 0.04 m 立方体 |
| 位置随机化 | 三个槽位随机排列 + 每轴 ±0.003 m 抖动 |
| yaw 随机化 | 每个方块在 `[-π, π]` 独立均匀采样 |
| 初始 yaw 实测范围 | 约 `[-3.139, +3.138]` rad |
| 初始 yaw 四象限占比 | 27.3% / 25.0% / 22.9% / 24.8% |
| 数据完整性 | 索引连续，状态和动作无 NaN/Inf |

`observation.environment_state` 从旧的 16 维扩展到 19 维：

```text
gripper_xyz (3)
+ green/red/blue_xyz (9)
+ stack_target_xyz (3)
+ grasped (1)
+ green/red/blue_yaw (3)
= 19
```

每个 episode 都执行完整的绿→红→蓝堆叠。`observation.progress` 仍保存可监督阶段标签：
0.0、0.3、0.6、1.0。

需要区分两个层次：当前仿真器的中心吸附在物理上对方块 yaw 不敏感，因此本实验验证的是
策略能否在随机 yaw 的视觉观测和 19 维状态分布下稳定完成任务，不是带摩擦的指尖对齐抓取。

## 2. BC 基线与训练配置

BC 直接训练 LeRobot 0.7 `ACTPolicy`：

- ResNet18 视觉骨干 + Transformer encoder/decoder + CVAE；
- 输入为关节状态、腕部图像和 19 维环境状态；
- 输出 8 步动作 chunk，闭环执行前 6 步；
- 12 epoch、batch size 64、学习率 `3e-4`；
- 夹爪命令缩放到约 `[0,1]` 后训练，推理时反缩放并截断到 `[0,0.04]`。

训练结果：

| 指标 | 数值 |
| --- | ---: |
| BC 最终 L1 | 0.00511 |
| progress 头训练集 MAE | 0.00204 |
| 32 局 benchmark 测试成功率 | 87.5% |
| 100 局独立测试成功率 | 70.0% |

100 局结果明显低于 32 局，说明随机测试集的样本量会显著影响结论；下文同时报告两套测试，
并把 100 局结果视为更可靠的成功率估计。

## 3. 多种后训练方法

所有方法都从同一个 BC checkpoint 开始，使用相同训练种子、环境种子、奖励权重和
chunk-level 设置：

- 18 次 RL 迭代，前 3 次只训练训练期 Critic；
- 8 个并行环境，horizon 40 个 chunk，每次执行 6 个控制步；
- 动作均值被硬 clamp 在冻结 BC 参考附近：关节约 ±0.006 rad，夹爪约 ±0.0032 m；
- 奖励包含时间成本、命令 jerk、关节加速度、progress 增量和完整堆叠成功奖励；
- 检查点选择使用 seed 2000–2007 的 8 局验证集；
- 最终测试使用与选择集不重叠的 seed 1000–1031（32 局），并另用 seed 5000–5099
  （100 局）复核 BC、RECAP 和 GRPO；
- Critic、真实 progress 和仿真几何状态只在训练或离线评估中可见，部署 actor 不包含 Critic。

方法定义：

- **PPO**：用 GAE 和 clipped PPO 更新 chunk actor，不使用优势条件 replay；
- **RECAP**：加入负/中性/正三类优势嵌入，用 rollout 优势和 8,000 条中性优势示教
  chunk 做条件化模仿 replay；
- **GRPO**：从同一环境快照采样候选轨迹，按组内相对优势更新正优势条件；
- **RECAP+GRPO**：同一迭代内同时执行 RECAP replay 更新和 GRPO 组更新。

对 RECAP 系列，主表使用正优势类别。每个 RL 检查点都报告两种推理方式：

- **clamped**：同时运行 RL actor 和冻结 BC 参考模型，输出均值受硬约束，推理需要两次前向；
- **single_pass**：删除参考前向，只运行 RL actor，适合低延迟部署。

## 4. 32 局主基准结果

主基准由 `scripts/benchmark_franka_stack_lerobot.py` 在 CPU 上统一评估 32 个未见布局。
平均步数包含失败后运行到超时上限的 episode，因此不能单独解释为成功执行速度。

### Clamped 部署

| 方法 | 成功率 | 平均步数 | 关节命令 jerk | 关节加速度 | progress MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| BC | 87.5% | 252.47 | 0.03412 | 37.69 | 0.0675 |
| PPO | 87.5% | 252.47 | 0.03412 | 37.69 | 0.0675 |
| RECAP | **100.0%** | **202.72** | **0.03312** | **37.45** | **0.0061** |
| GRPO | 96.9% | 215.59 | 0.03504 | 38.62 | 0.0292 |
| RECAP+GRPO | 87.5% | 252.47 | 0.03412 | 37.69 | 0.0675 |

PPO 与 RECAP+GRPO 在验证集上没有超过第 0 轮先验，安全检查点因此回退到未更新的
BC actor；表中相应行与 BC 相同。这表示这两种方法在当前学习和奖励配置下策略退化，
不代表方法本身在所有配置下都无效。

### Single-pass 部署

| 方法 | 成功率 | 平均步数 | 关节命令 jerk | 关节加速度 | progress MAE | 推理吞吐（steps/s） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BC | 87.5% | 252.47 | 0.03412 | 37.69 | 0.0675 | 419.1 |
| PPO | 87.5% | 252.47 | 0.03412 | 37.69 | 0.0675 | 420.4 |
| RECAP | 93.8% | 225.88 | **0.03055** | **35.63** | 0.0330 | 406.1 |
| GRPO | 96.9% | 215.59 | 0.03504 | 38.61 | 0.0292 | 410.6 |
| RECAP+GRPO | 87.5% | 252.47 | 0.03412 | 37.69 | 0.0675 | 422.3 |

RECAP clamp 是任务成功率最高的配置；RECAP single-pass 牺牲一部分成功率，换来更低的
jerk 和加速度，并避免了第二个 BC 前向。RECAP 单前向的 32 局测试比 clamp 多 2 次失败，
因此当前结果仍优先推荐 clamp 作为稳定模式。

## 5. 100 局独立复核

32 局测试在高成功率区间方差较大，因此另外用 seed 5000–5099 复核 BC、最佳 RECAP
和最佳 GRPO：

| 方法 | 部署 | 成功率 | 平均步数 | 成功局步数 | 关节 jerk | 关节加速度 | progress MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BC | deterministic ACT | 70.0% | 322.40 | 203.43 | 0.03434 | 37.51 | 0.0983 |
| RECAP | clamp | **97.0%** | **215.42** | 203.53 | 0.03365 | 38.07 | **0.0094** |
| RECAP | single-pass | 92.0% | 233.64 | 201.78 | **0.03184** | **37.25** | 0.0207 |
| GRPO | clamp | 89.0% | 247.77 | 204.24 | 0.03553 | 39.27 | 0.0486 |
| GRPO | single-pass | 89.0% | 247.76 | 204.22 | 0.03617 | 39.82 | 0.0481 |

从 100 局结果可以得出：

1. RECAP clamp 把成功率从 70% 提升到 97%，是本实验最明显的单项收益；
2. RECAP 成功局平均步数约 203.5，与 BC 成功局约 203.4 基本相同。它的主要贡献是减少
   超时和失败，而不是压缩已成功轨迹的路径长度；
3. RECAP single-pass 的 jerk 比 BC 低约 7.3%，成功率仍为 92%；但 clamp 模式更可靠；
4. GRPO 把成功率提升到 89%，但本配置下 jerk 和加速度略差于 BC，说明组相对优势
   能改善任务完成率，却没有自动带来动作平滑；
5. progress 头训练集 MAE 只有 0.002，但 BC 闭环 MAE 达 0.098。RECAP 将闭环 MAE 降到
   0.009，说明通过 RL 保持更稳定的阶段轨迹能明显改善冻结 progress 头的推理质量。

## 6. 当前结论与限制

当前数据规模下，**RECAP 单项最有效，GRPO 次之，PPO 与 RECAP+GRPO 在给定配置下不稳定**。
如果优先级是任务成功率，选择 RECAP clamp；如果必须单前向低延迟且能接受约 5 个百分点的
成功率损失，选择 RECAP single-pass。

后续若要让 PPO 和 RECAP+GRPO超过 RECAP，应优先降低 actor 学习率或正优势更新强度，
提高 behavior anchor 权重，并做奖励权重/更新步数消融；当前结果不支持直接宣称组合方法最优。

限制：

- 中心吸附使抓取对 yaw 物理不变，尚不覆盖真实指尖摩擦和对齐误差；
- `observation.environment_state` 是仿真特权信息，真机部署需要目标检测或状态估计替代；
- 只训练了一个随机种子，32 局和 100 局成功率差异说明需要更多测试种子或多种子训练；
- RECAP、GRPO 的收益来自当前奖励和超参数，不能外推为通用最优后训练范式。

## 7. 复现

采集 300 条带 yaw 随机化的完整示教：

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL
UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/record_franka_stack_lerobot.py \
  --episodes 300 --seed 0 --image-size 128 \
  --randomize --randomize-yaw \
  --output results/franka/stack_lerobot_300/dataset
```

训练 BC：

```bash
UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python -u scripts/run_franka_stack_lerobot_rl.py \
  --dataset results/franka/stack_lerobot_300/dataset \
  --output results/franka/stack_lerobot_300/bc \
  --bc-epochs 12 --bc-batch 64 --progress-epochs 15 \
  --rl-iterations 0 --eval-episodes 32 --eval-every 0 \
  --randomize-yaw --device mps --seed 0
```

训练并比较四种 RL 方法：

```bash
UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python -u scripts/benchmark_franka_stack_lerobot.py \
  --dataset results/franka/stack_lerobot_300/dataset \
  --bc-checkpoint results/franka/stack_lerobot_300/bc/checkpoint.pt \
  --output results/franka/stack_lerobot_300/benchmark \
  --methods ppo,recap,grpo,recap_grpo \
  --rl-iterations 18 --n-envs 8 --horizon 40 \
  --eval-episodes 32 --eval-seed 1000 --selection-seed 2000 \
  --randomize-yaw --train-device mps --eval-device cpu --seed 0
```

主要机器可读结果在：

- `results/franka/stack_lerobot_300/benchmark/benchmark_results.json`
- `results/franka/stack_lerobot_300/benchmark/bc_eval_100.json`
- `results/franka/stack_lerobot_300/benchmark/recap/eval_100.json`
- `results/franka/stack_lerobot_300/benchmark/grpo/eval_100.json`
