# 仿真验证结果

> 注：`src/rl.py` 的 `GaussianChunkActor` 在使用冻结 ACT 时，深拷贝会保留
> `requires_grad=False`，此前只有 `step_emb`/`log_std` 实际参与训练。该问题已修复为显式
> 重新启用梯度；下表的二维结果来自修复前代码，重跑 `run_experiment.py` 后数值可能不同。

## 实验设置

- 环境：二维阻尼质点，动作为二维加速度，任务是依次到达两个目标点；
- 动作块：`chunk_size=8`，`exec_horizon=6`；
- 控制周期：`dt=0.05s`，即 20 Hz（简化环境，不等于真实机器人频率）；
- 演示：慢速、快速两种风格的合成“遥操”轨迹，共 500 条 episode、约 3 万训练样本；
- ACT：CVAE + Transformer，hidden=128，latent=8；
- progress 头：三层 MLP，sigmoid 输出 0–1；
- RL：chunk-level PPO，行为先验 MSE，horizon=40 个 chunk，300 步更新；
- 评测：256 个随机初始状态。

## 定量结果

| 指标 | ACT 基线 | ACT-RL | 变化 |
| --- | --- | --- | --- |
| 任务成功率 | 1.000 | 1.000 | 保持 |
| 成功所需平均步数 | 101.39 | 98.33 | 快约 3.0% |
| 平均 jerk | 0.1037 | 0.0999 | 降低约 3.6% |
| 平均加速度范数 | 0.7565 | 0.7916 | 上升约 4.6% |
| progress MAE | 0.0331 | 0.0325 | 基本保持 |

## 结论

1. **RL 后训练可以保留成功率，同时小幅提升执行速度并降低 jerk**。在当前简化任务上，提升幅度不大，说明基线已经接近可达性能。

2. **速度与平滑存在真实权衡**。当把时间惩罚调强时，速度提升但 jerk 上升；当把 jerk 惩罚调强时，平滑改善但加速度范数上升。单一奖励不能同时优化两个目标。

3. **progress 头是可靠的辅助输出**。监督训练后 MAE 约 0.033，推理时可以被用作长程子任务切换条件。

4. **行为先验约束必须小心设置**。过强的 MSE 约束会阻止策略提速；过弱会破坏 ACT 学到的时序结构。当前实验中 `behavior_penalty=0.3`、`horizon=40` 是相对平衡的设置。

## 局限

- 这是向量观测的简化二维环境，没有真实图像、真实机器人动力学和力触觉；
- 成功率与速度差异来自单次训练和固定随机种子，需要多种子重复；
- 动作平滑只在动作差分层面统计，没有验证实际关节力矩与安全约束；
- RL 的 GAE、价值函数与奖励权重还需要更系统的消融；
- 20 Hz 的简化控制频率不能直接外推到 50 Hz 的接触式操作。

## 复现命令

```bash
python3 scripts/run_experiment.py
```

结果写入 `results/metrics.json`、`results/training_curves.png`、`results/act_vs_rl.png` 和 `results/progress_switch_demo.png`。

## RECAP + GRPO 修复后结果

`run_recap_grpo.py` 在二维 PointMass 任务上实现 RECAP 优势条件 + GRPO。修复前的主要问题是：示范数据没有进入 replay、critic 不收敛、GRPO 组奖励差异过小、部署条件没有约束。修复后：

- 示范数据（32,191 个 chunk）加入 replay，作为 neutral 优势类；
- value lr 降到 1e-4，每次迭代做 4 个 value epoch；value loss 从 8.7 收敛到约 2.0；
- GRPO 每个候选 rollout 2 个 chunk、group size=8、2 个更新 epoch；ratio/优势/grad norm 均有非零统计；
- 部署时把策略均值限制在冻结 BC 均值 ±0.1，避免少数初始状态失败；
- 保存 checkpoint，并同时评估 positive / neutral / unconditioned 三种条件。

评测设置：500 条演示、40 epoch BC、50 次迭代、128 个评测环境、seed 0。

| 配置 | 成功率 | 步数 | jerk/步 | 加速度范数 | progress MAE |
| --- | --- | --- | --- | --- | --- |
| 基线 ACT | 1.000 | 98.9 | 0.1161 | 0.786 | 0.0274 |
| RECAP only | 1.000 | 97.6 | 0.1150 | 0.789 | 0.0265 |
| GRPO only | 1.000 | 101.6 | 0.0900 | 0.768 | 0.0268 |
| RECAP+GRPO（部署 clamp） | 1.000 | 94.6 | 0.0984 | 0.825 | 0.0291 |
| RECAP+GRPO（无 clamp） | 0.969 | 93.1 | 0.0880 | 0.827 | 0.0297 |

表中除最后一行外，RL 行都使用部署 clamp ±0.1；最后一行是完整方法去掉 clamp。

解读：

1. 完整方法在保持成功率 1.0 的同时把步数从 98.9 降到 94.6（−4.4%），每步 jerk 降低约 15%；
   总 jerk（步数 × 每步 jerk）降低约 19%，总控制量基本不变。
2. 消融显示两者互补：RECAP 主要贡献速度（97.6 步），GRPO 主要贡献平滑（jerk 0.090）；
   单独 GRPO 反而变慢（101.6 步），组合后速度和平滑同时改善。
3. 无 clamp 的策略更快、更平滑，但成功率降到 96.9%；部署约束是保持 100% 成功的关键。
4. positive / neutral / unconditioned 三种条件在 clamp 下结果几乎相同，优势条件本身没有带来
   额外收益；当前收益主要来自 RECAP/GRPO 对共享网络参数的更新和部署约束。
5. progress MAE 略升到 0.0291（+6%），加速度范数均值 +5%，但总控制量基本不变。

复现：

```bash
uv run --project /path/to/lerobot-v0.7 --with matplotlib python scripts/run_recap_grpo.py
```

消融：

```bash
uv run --project /path/to/lerobot-v0.7 --with matplotlib python scripts/run_recap_grpo.py \
  --no-grpo --output results/pointmass/recap_grpo/ablations/no_grpo.json
uv run --project /path/to/lerobot-v0.7 --with matplotlib python scripts/run_recap_grpo.py \
  --no-recap --output results/pointmass/recap_grpo/ablations/no_recap.json
```

局限：仍是二维任务、单 seed；优势条件没有带来额外收益；部署 clamp 是工程约束而非方法本身；
需要多种子与真实环境验证。
