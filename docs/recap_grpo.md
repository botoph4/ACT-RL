# ACT-RL：RECAP + GRPO 扩展

本扩展在原有 ACT-RL 的 chunk-level PPO 之外增加两条可独立消融的训练信号：

1. **RECAP 路径**：使用自主 rollout、成功/失败结果和人工纠正学习状态价值，再以负/中性/正优势条件训练 ACT 动作块。
2. **GRPO 路径**：从同一环境快照采样多个动作块，按组内相对奖励更新随机高斯动作头。

两条路径共享 ACT decoder、动作块 MDP、冻结参考策略和部署动作均值。它们不共享同一个概率比定义：

- RECAP 对回放中的动作做优势条件行为克隆；
- GRPO 只比较同一策略条件下采样候选的策略概率。

## 与现有代码的对应关系

| 原模块 | 扩展 |
| --- | --- |
| `GaussianChunkActor` | `AdvantageConditionedChunkActor` 增加优势类别嵌入 |
| chunk-level PPO | 保留，作为独立基线 `act_chunk_ppo` |
| critic / GAE | 增加 RECAP 价值训练和优势分类 |
| 在线 rollout | 增加固定容量混合回放 |
| chunk 环境 | 增加 `snapshot` / `restore`，支持 GRPO 同状态候选 |
| 部署均值动作 | 固定使用正优势条件，不运行 Critic |

## Chunk-level 数据

一次 chunk transition 定义为：

```text
o_t
u_t = [a_t, ..., a_{t+c-1}]
R_t^c = sum_{i=0}^{c-1} r_{t+i}
o_{t+c}
```

价值模型估计 `V(o_t)`，使用 chunk 折扣 `gamma^c`。RECAP 优势为：

```text
A_t = R_t^c + gamma^c * (1 - done_t) * V(o_{t+c}) - V(o_t)
```

批量归一化后分成三类：

```text
A < -delta   -> 负优势
|A| <= delta -> 中性
A > delta    -> 正优势
```

动作策略学习负、中性、正三类条件，使优势成为策略输入，而不是把整条轨迹的成功标签复制给每个动作。部署时使用正优势条件。

## GRPO 路径

对每个基础环境状态 `o`：

```text
for i in 1..G:
    restore(o)
    u_i, logp_i ~ pi_theta(u | o, positive_advantage)
    R_i = execute(u_i)
A_i = normalize_within_group(R_i)
```

随后使用 action-chunk log-prob：

```text
rho_i = exp(log pi_theta(u_i) - log pi_old(u_i))
L_GRPO = -mean(min(rho_i A_i,
                  clip(rho_i, 1-eps, 1+eps) A_i))
```

并保持与冻结 ACT 均值的偏离惩罚。组内奖励全相同时优势为零，该组不产生更新，这是稀疏接触任务必须监控的有效组比例。

## 训练顺序

1. 训练 ACT CVAE 与 progress 头；
2. 冻结 ACT 作为行为参考；
3. rollout 当前动作策略，得到 chunk transition；
4. 用 GAE/TD 目标更新价值模型；
5. 用价值和优势标签更新 RECAP 优势条件策略；
6. 在需要时从相同快照采样 GRPO 候选并精修动作头；
7. 评估时使用正优势条件与动作均值，不运行视频、Critic 或候选搜索。

## 运行

快速点质量实验：

```bash
MPLCONFIGDIR=/private/tmp/act-rl-mpl \
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
python3 scripts/run_recap_grpo.py
```

Franka 入口：

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
python3 scripts/run_franka_recap_grpo.py
```

数值测试：

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/test_recap_grpo.py
```

## 需要报告的证据

- ACT-SFT、ACT-Chunk-PPO、ACT-RECAP、ACT-RECAP-GRPO 的同条件对照；
- 成功率、完成时间、progress MAE、关节 jerk/加速度；
- 正/负优势样本比例、价值 MAE；
- GRPO 有效组比例、组内奖励标准差、裁剪比例；
- 动作均值相对 ACT 参考的偏离；
- Franka 接触成功率与安全事件，而不是只看演示视频。

## 边界

- 本扩展只对随机动作头的有效 `log_prob` 启用 GRPO；
- 环境必须支持完整状态快照，否则只能做 RECAP 或离线组重标，不能把不同初始状态误当作同一组；
- 优势分箱阈值需要按任务和机器人尺度校准；
- 真机在线更新仍需人工接管、动作限幅、低层保护和策略回滚；
- 当前结果不能替代多随机种子、跨场景和真实硬件评测。
