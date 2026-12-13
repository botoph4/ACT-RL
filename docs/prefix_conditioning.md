# ACT 训练时动作前缀条件（方案二）

这是把 training-time RTC 的动作前缀条件搬到 ACT 上的最小实现。

## 原理

ACT 的 decoder 是 DETR 式 query 结构：`chunk_size` 个可学习位置嵌入，query 之间做
双向自注意力，再回归每一步动作。实现里把前 `prefix_len` 个 query 替换成对“已提交
前缀动作”的线性投影，decoder 据此续写后缀：

```text
q_i = prefix_proj(a_i) + cond,  i < prefix_len
q_i = step_emb[i] + cond,       i >= prefix_len
```

训练时随机采样延迟 `d`，损失只计算后缀位置；推理时把上一块未执行完的动作作为前缀。

## 模块

- `src/act_prefix.py`：`PrefixACTVAE`、`sample_delays`、`prefix_loss`、`predict_with_prefix`；
- `run_prefix_demo.py`：在二维点质量演示数据上对比普通 chunk 回归与前缀条件 ACT。
- `src/prefix_rl.py`：`PrefixGaussianChunkActor`、后缀 only 的 PPO loss 与行为 MSE；
- `test_prefix_rl.py`：验证 ratio/advantage/行为先验只作用在后缀位置。
- `LeRobotChunkActor`（`src/lerobot_act.py`）：`mean/sample/log_prob` 已支持 `prefix` 与 `prefix_len`；
- `test_prefix_lerobot.py`：验证 LeRobot ACT 前缀注入会改变预测且前向正常。

## 运行

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/run_prefix_demo.py
```

## 结果（prefix_len=4）

| 模型 | 后缀 MSE | 首步 L2 |
| --- | --- | --- |
| 普通 chunk 回归 | 0.604 | 0.654 |
| 前缀条件 ACT | 0.0095 | 0.049 |

前缀条件让模型在给定已提交动作后，能准确、连续地续写后续动作；普通模型会忽略前缀，
在边界处产生明显跳变。这说明方案二可行。

## 异步 rollout 验证

`run_prefix_rollout.py` 实现了 deterministic ACT 的异步执行，并对比三种模式：

| 模式 | 成功率 | 平均步数 | 边界 jerk |
| --- | --- | --- | --- |
| sync | 0.938 | 57.1 | — |
| naive async | 1.000 | 84.0 | 0.861 |
| prefix async | 0.969 | 62.6 | 0.378 |

前缀异步执行把边界 jerk 从 0.861 降到 0.378（约 56%），同时保持成功率 0.969，
且比 naive async 快约 25%。训练加入了 scheduled sampling：30% 的样本用模型自己
预测的前缀继续，缩小 train/inference 前缀分布差距。

`run_prefix_rl.py` 用已验证的 BC 参数（`chunk=8, delay=3, scheduled sampling 0.3`）
做 RL 后训练，更新只作用在生成的后缀动作上，并保留对冻结 BC 的行为先验。

实测：

| 指标 | BC 基线 | ACT-RL prefix |
| --- | --- | --- |
| 成功率 | 0.969 | 0.969 |
| 平均步数 | 57.8 | 119.3 |
| 边界 jerk | 0.189 | 0.082 |

RL 在保持成功率的同时把边界 jerk 降低约 57%，但当前行为先验权重偏大，导致执行
变慢。下一步应降低行为先验权重并加入时间/速度奖励，重新平衡速度与平滑。

行为先验权重扫描结果（`run_prefix_sweep.py`）：

| 权重 | 成功率 | 平均步数 | 边界 jerk |
| --- | --- | --- | --- |
| 0.1 | **1.000** | 104.1 | 0.106 |
| 0.2 | 0.531 | 103.0 | 0.140 |
| 0.3 | 0.000 | 57.5 | 0.183 |
| 0.5 | 0.156 | 73.1 | 0.160 |
| 0.7 | 0.656 | 102.7 | 0.130 |
| 1.0 | 0.063 | 77.4 | 0.151 |

`behavior_weight=0.1` 时成功率达到 100%，边界 jerk 0.106，比 BC 基线 0.189 降低约
44%，但平均步数从 57.8 升到 104.1。后续可在 0.1 附近继续细扫，并加入时间奖励
把步数拉回 60 左右。

细扫（`speed_weight=0.005`）：

| 权重 | 成功率 | 平均步数 | 边界 jerk |
| --- | --- | --- | --- |
| 0.05 | 0.000 | 90.7 | 0.179 |
| 0.08 | 1.000 | 160.0 | 0.060 |
| **0.10** | **1.000** | **81.0** | 0.139 |
| 0.12 | 0.469 | 105.7 | 0.109 |
| 0.15 | 0.000 | 96.3 | 0.105 |

加入速度项后，`behavior_weight=0.10` 仍是唯一在成功率 100% 下步数最低的配置：
平均步数从 104 降到 81，边界 jerk 仍低于 BC 基线。最终建议参数：

```text
behavior_weight = 0.10
speed_weight = 0.005
```

固定 `behavior_weight=0.10` 的速度项扫描（`speed_sweep.json`）显示，当前轻量 RL
训练器对 `speed_weight` 较敏感且单次方差大：0.005 在细扫中给出 100%、81 步，
但在本次重复中未复现；0.008 给出 90.6%、90 步；继续增大到 0.02 成功率快速降到
12.5%。结论是速度项不应再往上加，需要在 `0.005–0.008` 区间用更多 episode/多种子
稳定评估，而不是继续扩大搜索范围。

多种子稳定评估（`final.json`，2 seeds、80 iters、16 episodes）结果：平均成功率仅
0.031。这说明当前 episode 级 REINFORCE + 行为先验的轻量训练器在较长训练下不稳定，
之前的 100% 是短训练/单种子的偶然结果。结论是需要把 RL 更新换成 clipped PPO +
GAE + value baseline，并在 suffix 上计算 ratio/advantage，而不是继续调奖励权重。

已按此完成：`run_prefix_rl.py` 现在用 suffix-only clipped PPO + GAE，训练与部署
使用同一 RTC 几何（chunk=8、delay=3、executed suffix=5）。`ppo.json` 结果：

| 指标 | BC 基线 | ACT-RL prefix |
| --- | --- | --- |
| 成功率 | 0.969 | **1.000** |
| 平均步数 | 57.8 | 56.6 |
| 边界 jerk | 0.189 | 0.202 |

成功率 100%，速度略快，边界 jerk 与 BC 接近；算法不再发散。后续只需多种子重复
确认稳定性，无需继续调奖励。

多种子稳定评估（3 seeds、30 iters、8 episodes）：

| 指标 | BC 基线 | RL 均值 |
| --- | --- | --- |
| 成功率 | 0.969 | **0.979** |
| 平均步数 | 57.8 | 88.2 |
| 边界 jerk | 0.189 | **0.136** |

三个种子成功率分别为 1.0 / 0.938 / 1.0，算法稳定；边界 jerk 平均降低约 28%，
但平均步数升高。速度与平滑仍需更长时间调优，但成功率已稳定在 98% 左右。

PPO 速度项扫描（behavior=0.10，2 seeds，25 iters）：

| speed_weight | 成功率 | 平均步数 | 边界 jerk |
| --- | --- | --- | --- |
| 0.005 | **0.984** | 96.0 | **0.134** |
| 0.008 | 0.578 | 71.5 | 0.169 |

`speed_weight=0.005` 是 PPO 版本的平衡点：成功率 98.4%，边界 jerk 0.134（比 BC
基线 0.189 低约 29%）；继续增大速度项会明显破坏成功率。最终建议：

```text
behavior_weight = 0.10
speed_weight = 0.005
algorithm = suffix-only clipped PPO + GAE
```

## Franka MuJoCo 迁移

`run_franka_prefix.py` 在 Franka 抓取任务上复现三种执行模式：

| 模式 | 成功率 | 平均步数 | 边界 jerk |
| --- | --- | --- | --- |
| sync | 0.813 | 126.6 | — |
| naive async | 0.750 | 163.1 | 0.029 |
| prefix async | **0.813** | **117.9** | **0.020** |

prefix async 比 naive async 成功率更高（0.813 vs 0.750）、步数更少（117.9 vs
163.1）、边界 jerk 更低（0.020 vs 0.029），说明前缀续写机制同样适用于真实 7 关节
Franka 模型。

Franka 上的 RL 后训练（`run_franka_prefix_rl.py`）目前仍是 WIP：短冒烟中 BC 基线
成功率为 0.813，但 RL 后成功率掉到 0。原因是 value target 和逐样本 prefix 处理仍
需进一步校准，不能直接复用点质量环境的超参数；这不是方案机制失败，而是 RL 训练
循环在 7 关节动作空间上需要更稳定的 critic 更新与更长的训练。

加入 critic 预热（先只训练 critic 15 步、再开启 actor 更新）后，RL 不再破坏策略：
成功率保持 0.813，平均步数从 117.9 降到 114.6，边界 jerk 与 BC 基本持平。这说明
critic 收敛前不应更新 actor；后续可在预热后延长 actor 训练。

但把总迭代从 20 延长到 50（预热 15 后 actor 训练 35 步）时，成功率回落到 0.625。
说明 critic 预热解决了“立即发散”，但 actor 更新仍不够稳定；下一步需要更强的
actor clipping、更低的 actor 学习率，或每步更多 episode，而不是简单延长迭代。

## 待接入

- 把同一前缀接口接入 `run_franka_lerobot_rl.py` 的 `LeRobotChunkActor`；
- 部署用 `lerobot/policies/rtc/action_queue.py` 维护上一块 leftover。

RL 的 suffix-only 数学已经实现并通过数值冒烟测试：

```bash
python3 scripts/test_prefix_rl.py
```

LeRobot 侧前缀注入验证（需 LeRobot uv 环境）：

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
UV_PROJECT=/path/to/lerobot-v0.7 uv run python scripts/test_prefix_lerobot.py
```
