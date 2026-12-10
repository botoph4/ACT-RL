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
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE python3 run_prefix_demo.py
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

`run_prefix_rl.py` 实现了带正确 RTC 时序的 RL 后训练循环（只优化后缀
`[d, d+c)`，前缀不参与 ratio/行为先验）。当前该脚本是未调参的脚手架：快速运行
中 BC 在 `chunk_size=10` 下尚未收敛到任务成功，RL 也未取得正向收益，需要更多
BC epoch 和奖励/行为先验权重调优后才能作为稳定基线。

## 待接入

- 把同一前缀接口接入 `run_franka_lerobot_rl.py` 的 `LeRobotChunkActor`；
- 部署用 `lerobot/policies/rtc/action_queue.py` 维护上一块 leftover。

RL 的 suffix-only 数学已经实现并通过数值冒烟测试：

```bash
python3 test_prefix_rl.py
```

LeRobot 侧前缀注入验证（需 LeRobot uv 环境）：

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
UV_PROJECT=/path/to/lerobot-v0.7 uv run python test_prefix_lerobot.py
```
