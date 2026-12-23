# 16/8 ACT 分块执行、重叠融合与前缀平滑

## 问题

旧配置为 `chunk_size=8`、`exec_horizon=6`，每次重规划直接丢弃旧块剩余动作。
对 40 Hz 关节目标逐关节统计后，第 5、7 关节在 chunk 边界的一阶差分分别是块内
的 1.9 和 2.3 倍；原始示教的动作方向反转率约为 4%～5%，推理时上升到
18%～19%。低惯量腕关节通过高增益位置伺服跟随这些目标，表现为明显晃动。

## 新执行几何

默认配置改为：

```text
chunk_size = 16
exec_horizon = 8
chunk_overlap_steps = 4
joint_smoothing_alpha = 0.65
```

每 8 步重规划一次。旧块剩余 8 步中的前 4 步作为严格已提交前缀，后 4 步与新块
对应位置按递增权重融合，新块第 8～15 步扩展执行队列。因此队列始终尽量维持 16
步深度，但实际每 8 步更新一次规划。

关节目标随后通过因果低通：

```text
q_smooth[t] = alpha * q_pred[t] + (1 - alpha) * q_smooth[t - 1]
```

夹爪命令不做低通，避免延迟闭合和释放接触。

## Prefix conditioning 训练

BC 每批动作除普通整块 L1/VAE 损失外，还随机采样长度 2～4 的已提交前缀，只对
后缀计算动作损失。30% 样本使用当前模型的无前缀预测作为前缀，缩小训练前缀与
推理队列之间的分布差异。

前缀边界处增加关节加速度损失：

```text
a_boundary = (a[d+1] - a[d]) - (a[d-1] - a[d-2])
```

RL 的 RECAP 和 GRPO actor 更新同样对合成 prefix 路径施加该边界损失。冻结 ACT
backbone 时仍训练 advantage embedding 和 prefix projector。

实现位置：

- `src/stack_chunk_controller.py`：队列、融合、因果滤波和跨边界损失；
- `src/lerobot_stack_act.py`：prefix-conditioned ACT、BC 后缀与边界目标；
- `src/lerobot_stack_eval.py`：部署同构的确定性评估控制器；
- `scripts/view_franka_stack_lerobot_rl.py`：MuJoCo 推理窗口使用同一控制器。

训练可通过 `--prefix-conditioning`、`--prefix-max-length`、
`--chunk-overlap-steps`、`--joint-smoothing-alpha` 和
`--boundary-smoothness-weight` 调整。旧检查点继续按其自身
`chunk_size/exec_horizon` 加载，不强制切换为 16/8。

## 旧检查点的运行时对照

用旧 8/6 checkpoint、同一 seed 1000，仅启用 4 步重叠与
`joint_smoothing_alpha=0.65`，不改变模型权重：

| 配置 | 成功率 | 步数 | 关节命令 jerk | 实际关节加速度 RMS |
| --- | ---: | ---: | ---: | ---: |
| 原始执行 | 100% | 785 | 0.01275 | 31.09 |
| 重叠 + 因果滤波 | 100% | 840 | **0.00781** | **22.24** |

运行时平滑把命令 jerk 降低约 39%、实际关节加速度降低约 28%，但单场景执行增加
55 步。这说明执行层能够直接抑制腕部晃动，也说明只加滤波会产生延迟；需要
16/8 prefix-conditioned 重训让策略提前补偿该延迟。

## 16/8 重训结果

500 条示教、8 轮 BC，随后执行 24 轮稳定版 GRPO。以下为未参与训练和模型选择的
seed 7000–7031（32 局），旧检查点与新模型均使用相同高摩擦环境和运行时控制器：

| 模型 | 成功率 | 平均步数 | 关节命令 jerk | 实际关节加速度 RMS | 对齐抓取率 | progress MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 旧 8/6 ACT | 53.13% | 975.7 | 0.01804 | 39.37 | 46.13% | **0.02599** |
| 新 16/8 prefix BC | **87.50%** | **882.0** | **0.00546** | **15.07** | **99.13%** | 0.02897 |
| 新 BC + GRPO clamp | 84.38% | 893.6 | 0.00560 | 15.47 | 100% | 0.04174 |
| 新 BC + GRPO single-pass | 84.38% | 893.6 | 0.00560 | 15.47 | 100% | 0.04174 |

新的 prefix BC 相对旧 ACT：成功率提高 34.37 个百分点，关节 jerk 降低约 70%，
实际加速度降低约 62%，平均执行步数减少约 9.6%。GRPO 在用于选择模型的
seed 1000–1031 上从 81.25% 提到 87.50%，但同一检查点在未见集下降到 84.38%，
且平滑和 progress 指标均不如纯 BC，因此部署推荐 `checkpoint_bc.pt`，不推荐
当前 GRPO actor。

新训练与评测文件位于：

```text
results/franka/stack_contact_500_observable_bg_dual_128/
  act_bc_rl_chunk16_prefix/
```
