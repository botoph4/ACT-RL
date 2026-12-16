# Franka yaw 对齐抓取修复与复训结果

本页记录对 `stack_lerobot_300` 数据中“夹爪不随方块 rz 旋转”的修复。原数据的格式和
19 维观测本身正确，但路径规划器始终使用固定 `R_DOWN`，且运动学抓取不检查朝向，
因此方块 yaw 虽随机，夹爪目标姿态基本恒定。

## 1. 修复内容

### 1.1 路径规划

轨迹生成不再调用固定 `solve_down()`，而是：

1. 读取目标方块当前 yaw；
2. 利用方块 90° 对称性，在 `yaw + kπ/2` 中选择距离当前腕部姿态最近的等价朝向；
3. 在安全高度 `travel_z` 通过完整 6-DoF IK 旋转腕部；
4. 使用 `Rz(yaw) @ R_DOWN` 保持该朝向下降、抓取和抬升；
5. 搬运到目标支撑上方后，在安全高度旋转到支撑方块的对齐 yaw，再执行放置。

IK 仍由上一路点 seed，因此保持同一关节分支。腕部不会在抓取下降或搬运贴物过程中旋转。

### 1.2 环境约束

`FrankaStackEnv` 现在显式计算两夹指中心连线与方块边的 yaw 差，并按方块四重对称性折算到
±45°。默认约束：

- 抓取朝向误差不超过 10° 才允许中心吸附；
- 叠放时上层与下层方块相对 yaw 不超过 10° 才判定堆叠成功；
- 每次 attempted grasp 记录 `grasp_yaw_error_rad`、`grasp_aligned` 和 `grasp_event`。

评估 JSON 因而新增：

- `aligned_grasp_rate`
- `mean_grasp_yaw_error_rad`
- `max_grasp_yaw_error_rad`
- `grasp_attempts`

这些指标只在旧 19 维 checkpoint 上自动开启；16 维旧任务保持兼容。

## 2. 修正版数据审计

新数据位于 `results/franka/stack_lerobot_300_yaw_aligned/dataset`，未覆盖旧数据。

| 项目 | 修正版结果 |
| --- | ---: |
| episode | 300 |
| 帧数 | 80,152 |
| 单局步数范围 / 均值 | 264–270 / 267.17 |
| 脚本示教成功率 | 300/300 |
| 夹取尝试 | 900 |
| 对齐夹取率 | 100% |
| 采集时平均 yaw 误差 | 2.5e-6 rad |
| 采集时最大 yaw 误差 | 8.6e-5 rad |
| 离线 FK 回算平均误差 | 0.00014° |
| 离线 FK 回算最大误差 | 0.0049° |
| 夹爪轴向 yaw 标准差 | 约 0.46 rad |

与修复前相比，夹爪 yaw 不再是固定常量；修正版数据的动作确实包含随方块 yaw 变化的腕部
旋转。旧 `stack_lerobot_300` 结果保留用于分析，但不再作为严格对齐抓取基准。

## 3. BC 复训

首次 12 epoch BC 能拟合动作，但严格 10° 对齐约束下闭环表现不足，因此采用渐进训练：

1. 标准 L1 训练 12 epoch；
2. 从该 checkpoint 再训练 12 epoch；
3. 最后 6 epoch 对包含夹爪开合切换的临界 chunk 使用 4× 监督权重，加强抓取时刻的姿态。

加权样本覆盖夹爪状态切换前最多 7 帧的 chunk，权重归一化后保持平均权重为 1。

| 阶段 | BC 原始 L1 | 32 局成功率（MPS 评估） | 对齐夹取率 | 平均 yaw 误差 |
| --- | ---: | ---: | ---: | ---: |
| 12 epoch | 0.00720 | 18.8% | 36.2% | 15.3° |
| +12 epoch | 0.00495 | 53.1% | 73.6% | 7.7° |
| +6 epoch 临界加权 | **0.00371** | **75.0%** | 76.0% | 6.9° |

最终加权 BC 在全新的 100 局 CPU 评估（seed 5000–5099）中：

- 成功率 73.0%；
- 对齐夹取率 79.1%；
- 平均 yaw 误差约 6.3°。

临界加权使 100 局 BC 成功率相对未加权第二阶段由 37.0% 提升到 73.0%，说明主要误差确实
集中在抓取/释放附近的姿态预测。

## 4. RECAP / RECAP+GRPO 结果

以最终加权 BC 作为冻结先验，使用与之前相同的 18 次 RL 迭代、8 环境、40-chunk horizon、
3 次 critic warmup 和 10° 严格对齐环境。验证选择集扩大为 32 局，避免 8 局被 BC 打满后
失去区分度。

统一 CPU 测试（seed 1000–1031，32 局）：

| 方法 | 部署 | 成功率 | 对齐夹取率 | 平均 yaw 误差 | 关节 jerk | progress MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BC | deterministic | 84.4% | 80.7% | 6.57° | 0.03746 | 0.0392 |
| RECAP | clamp | **100.0%** | **99.0%** | **2.86°** | **0.03086** | **0.0068** |
| RECAP | single-pass | 96.9% | 99.0% | 2.99° | 0.03002 | 0.0059 |
| RECAP+GRPO | clamp | 78.1% | 83.3% | 6.02° | 0.03401 | 0.0400 |
| RECAP+GRPO | single-pass | 75.0% | 78.3% | 6.10° | 0.03664 | 0.0561 |

100 局独立复核（seed 5000–5099，CPU）：

| 方法 | 部署 | 成功率 | 对齐夹取率 | 平均 yaw 误差 | 关节 jerk |
| --- | --- | ---: | ---: | ---: | ---: |
| 加权 BC | deterministic | 73.0% | 79.1% | 6.31° | 0.03711 |
| RECAP | clamp | **84.0%** | **92.5%** | **4.08°** | 0.03208 |
| RECAP | single-pass | **85.0%** | 87.9% | 5.11° | 0.03348 |

RECAP 是当前最佳方法。单前向与 clamp 在 100 局成功率接近，但 clamp 的对齐夹取率更高、
平均 yaw 误差更低，仍推荐 clamp 作为稳定配置。RECAP+GRPO 在本奖励和更新强度下明显退化，
不应作为当前默认方法。

## 5. 复现

采集修正版数据：

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL
UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python -u scripts/record_franka_stack_lerobot.py \
  --episodes 300 --seed 0 --image-size 128 \
  --randomize --randomize-yaw --grasp-alignment-tol-deg 10 \
  --output results/franka/stack_lerobot_300_yaw_aligned/dataset
```

标准 BC 与临界加权微调：

```bash
UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python -u scripts/run_franka_stack_lerobot_rl.py \
  --dataset results/franka/stack_lerobot_300_yaw_aligned/dataset \
  --output results/franka/stack_lerobot_300_yaw_aligned/bc_stage2 \
  --init-checkpoint results/franka/stack_lerobot_300_yaw_aligned/bc/checkpoint.pt \
  --bc-epochs 12 --progress-epochs 0 --rl-iterations 0

UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python -u scripts/run_franka_stack_lerobot_rl.py \
  --dataset results/franka/stack_lerobot_300_yaw_aligned/dataset \
  --output results/franka/stack_lerobot_300_yaw_aligned/bc_critical6 \
  --init-checkpoint results/franka/stack_lerobot_300_yaw_aligned/bc_stage2/checkpoint.pt \
  --bc-epochs 6 --bc-lr 0.0002 --bc-critical-weight 4.0 \
  --progress-epochs 0 --rl-iterations 0
```

最终 RECAP 检查点：

```text
results/franka/stack_lerobot_300_yaw_aligned/benchmark_critical_sel32/recap/checkpoint.pt
```

完整机器可读结果：

- `results/franka/stack_lerobot_300_yaw_aligned/record_summary.json`
- `results/franka/stack_lerobot_300_yaw_aligned/benchmark_critical_sel32/benchmark_results.json`
- `results/franka/stack_lerobot_300_yaw_aligned/benchmark_critical_sel32/recap/eval_100.json`

可视化：

```bash
UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  mjpython scripts/view_franka_stack_lerobot_rl.py \
  --checkpoint results/franka/stack_lerobot_300_yaw_aligned/benchmark_critical_sel32/recap/checkpoint.pt \
  --policy act_rl --episodes 20 --seed 5000 --device cpu
```
