# ACT-RL 技术设计

## 1. 数据定义

一条遥操轨迹至少包含：

- 前视与腕部相机图像；
- 关节位置/速度等本体状态；
- 关节目标或末端目标动作；
- 夹爪命令；
- 统一时间戳；
- 子任务标签与关键事件时间戳；
- 成功、失败、接管与复位标记；
- 真实完成度 `y_progress`。

动作定义必须在采集、训练、推理三端一致：单位、关节顺序、零位、绝对/增量、控制频率。

## 2. Baseline ACT

配置建议：

```yaml
chunk_size: 100        # 每次预测的动作长度 K
exec_horizon: 8        # 每个 chunk 实际执行的步数 c
control_rate: 50       # Hz
```

`exec_horizon` 必须覆盖 p95 端到端推理延迟：

```text
c >= ceil(p95_latency * control_rate) + 1
```

先记录单步 BC、分块 BC、temporal ensemble 和完整 ACT 的对比，再进入 RL。

## 3. Chunk-level MDP

把 `c` 个原始步合并为一个 chunk 时间步：

```text
s_tau = s_{tau*c}
a_tau = [a_{tau*c}, ..., a_{tau*c+c-1}]
R_tau = sum_{i=0}^{c-1} r_{tau*c+i}
s_{tau+1} = s_{tau*c+c}
Gamma = gamma^c
```

PPO 在 chunk 级计算概率比与 GAE：

```text
A_tau^GAE = sum_{l>=0} (Gamma*lambda)^l * delta_{tau+l}
delta_tau = R_tau + Gamma * V(s_{tau+1}) - V(s_tau)
```

## 4. 网络结构

### 4.1 Actor

```text
observations -> ACT visual encoder
            -> ACT transformer encoder
            -> ACT action decoder
            -> mean over (K, action_dim)
```

后训练时不使用 CVAE latent。动作方差为可学习的 log-std：

```text
a ~ N(mu_theta(s), diag(sigma^2))
```

部署时使用 `mu_theta(s)` 的均值，降低抖动。

### 4.2 Critic

```text
observations -> ACT encoder(独立权重)
            -> mean pool
            -> MLP(256 -> 256 -> 1)
            -> V(s)
```

Critic 不输出动作，也不进入部署闭环。

### 4.3 Progress Head

```text
observations -> ACT encoder(共享或冻结)
            -> pool
            -> MLP
            -> sigmoid
            -> progress in [0,1]
```

训练目标：

```text
L_progress = MSE(progress, y_progress)
```

或采用分桶交叉熵，避免 0–1 极端值训练不稳。

## 5. 奖励设计

```text
r = r_task
  + r_progress
  - w_time * dt
  - w_acc * ||a_t - 2*a_{t-1} + a_{t-2}||^2
  - w_jerk * ||a_t - 3*a_{t-1} + 3*a_{t-2} - a_{t-3}||^2
  - w_boundary * boundary_discontinuity
  - r_safety
```

`r_task` 来自任务成功与阶段推进；`r_safety` 包含碰撞、接触力超限、关节限位、夹爪误动作与力矩变化率。

平滑奖励应使用鲁棒裁剪，并对不同关节做归一化。奖励中不应出现“鼓励高频动作”的项。

## 6. 损失设计

第一阶段（ACT 预训练）：

```text
L = L_recon + lambda_kl * KL
```

第二阶段（进度头监督）：

```text
L = L_ACT + lambda_progress * L_progress
```

第三阶段（chunk-level RL）：

```text
L = -L_PPO
  + lambda_kl * KL(pi_theta || pi_ACT)
  + c_v * L_value
  - c_e * H(pi_theta)
```

`pi_ACT` 是冻结的预训练参考策略。KL 约束用于保持动作块结构，避免 RL 为追逐稀疏奖励而崩溃。

### 6.1 RECAP 优势条件扩展

RECAP 把 chunk 回报与状态价值结合起来：

```text
A_tau = R_tau + Gamma * (1 - done_tau) * V(s_tau+1) - V(s_tau)
```

优势归一化后分为负、中性、正三类，ACT decoder 额外接收优势条件：

```text
pi_theta(a_tau | s_tau, z_A),  z_A in {negative, neutral, positive}
```

训练保留三类条件，部署固定使用正优势条件。这样可以使用自主轨迹、失败和人工纠正，而不是把所有动作都当作专家示范。

### 6.2 GRPO 组相对扩展

GRPO 要求同一任务与同一初始状态采样 `G` 个候选动作块：

```text
A_i = (R_i - mean(R_1..G)) / std(R_1..G)
```

再用动作块 log-prob 计算裁剪策略比。若动作头没有可定义的 `log_prob`，不能伪造 GRPO 比率。GRPO 与 RECAP 可分别消融，避免把价值条件收益和组相对策略收益混为一谈。

## 7. 长程任务状态机

子任务以 `(prompt, progress_threshold, timeout)` 形式入队。

```text
while task_queue not empty:
    subtask = task_queue.peek()
    chunk = actor(o_t, subtask)
    execute chunk
    p = progress_head(o_t, subtask)
    if p >= subtask.threshold:
        task_queue.pop()
    if timeout:
        mark failure and recover
```

切换建议：

- progress 超过阈值后再执行 `c` 步收尾，避免在动作块中间切换；
- 相邻子任务共享本体状态与动作空间；
- 切换时对新旧目标做约束插值，抑制瞬时跳变；
- 保留全局失败检测，不能把 progress 当作唯一安全判据。

## 8. 训练与部署差异

训练时存在、部署时不存在：

- Critic；
- 仿真特权状态；
- 接触力真值（如果只用于奖励）；
- 奖励与 advantage 计算；
- 随机动作采样（部署用均值）。
- RECAP 的价值模型、优势分类和 GRPO 候选组采样；

部署时保留：

- Actor；
- progress head；
- 动作队列；
- 低层 PD/WBC 与安全状态机。
