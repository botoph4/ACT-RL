# 双相机纯视觉任务裁判员

## 输入与输出

裁判员只接收采集过程中的两张图像：

- `observation.images.wrist`
- `observation.images.third_person`

它不接收关节角、夹爪、environment state、方块位置或仿真 `progress`。网络输出
四个有序阶段 logits：

```text
stage 0 -> 0.0：绿色尚未完成放置
stage 1 -> 0.3：绿色稳定就位
stage 2 -> 0.6：绿色就位且红色稳定叠在绿色上
stage 3 -> 1.0：绿色、红色、蓝色依次稳定堆叠
```

概率加权分数为：

```text
score = p0 * 0 + p1 * 0.3 + p2 * 0.6 + p3 * 1.0
```

## 有序确认与停止

推理时使用 `SequentialRefereeGate`：

- 每级需要连续命中 `referee_confirm_updates` 次；
- 只允许 `0 → 0.3 → 0.6 → 1.0`，不接受跳级；
- 最后一级还要求 `p(stage=3) >= referee_threshold`；
- 最后一级也可以由第三视角 RGB 的有序颜色几何校核补证：红、绿、蓝三块均
  可见、x 方向对齐、蓝在红上、红在绿上，并且间距符合 4 cm 方块；
- 融合阶段仍必须至少为 `0.6`，因此几何校核不能从 `0.0/0.3` 直接跳过前两级；
- 确认 1.0 后停止调用 ACT policy，不再生成新的动作 chunk。

当前首版数据标签引导模型使用 5 次连续更新和完成概率阈值 0.99。门控状态每个
episode 独立重置。

几何校核只读取固定第三视角的 RGB 像素，不读取关节、环境状态、方块位姿或仿真
progress。加入它是为了解决腕部分支的闭环依赖：当 ACT 仍以预测进度 `0.6` 为条件
时，夹爪可能继续挡在蓝块附近，腕部图像会持续像“尚未完成”；只靠融合分类会把
已经堆好的塔继续判为 `0.6`。第三视角几何在该情况下可提供独立完成证据。

## 标签

标准训练直接读取数据集中的 `observation.progress`，只接受
`0.0 / 0.3 / 0.6 / 1.0` 四类标签。

人工区间标注可通过 `--labels-json` 覆盖：

```json
{
  "0": [
    {"start": 0, "end": 120, "progress": 0.0},
    {"start": 120, "end": 310, "progress": 0.3},
    {"start": 310, "end": 560, "progress": 0.6},
    {"start": 560, "end": 740, "progress": 1.0}
  ]
}
```

区间为 `[start, end)`，每个 episode 的每个视频帧必须且只能覆盖一次。训练输出
checkpoint 会记录 `human_labels=true/false`，避免把仿真标签引导版本当作人工标注
版本。

## 训练

```bash
python scripts/train_stack_visual_referee.py \
  --dataset /path/to/dataset \
  --repo-id local/franka_stack_contact_500_observable_bg_dual \
  --output /path/to/referee_output \
  --labels-json /path/to/human_labels.json \
  --image-size 128 --epochs 15 --batch 128 --device cuda
```

裁判员 checkpoint 与 ACT checkpoint 分离。人工标签更新后只重训裁判员，不需要
重训 ACT 主策略。

## 推理接入

viewer 和 evaluation 会优先加载同目录的 `referee.pt`，也可以用
`--referee-checkpoint` 显式指定。裁判员的确认阶段作为 ACT 的 progress 条件输入；
确认 1.0 后停止推理。

### 当前本地 MuJoCo 指令

在本地 `ACT-RL` 根目录执行：

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL

OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline \
  --project /Users/xingchenli/Documents/dev/lerobot-v0.7 \
  --with mujoco \
  mjpython scripts/view_franka_stack_lerobot_rl.py \
  --checkpoint results/franka/stack_contact_500_observable_bg_dual_128/act_bc_rl_chunk16_prefix/checkpoint_bc.pt \
  --policy act \
  --episodes 10 \
  --device cpu \
  --chunk-overlap-steps 4 \
  --joint-smoothing-alpha 0.65 \
  --referee-checkpoint results/franka/stack_contact_500_observable_bg_dual_128/act_bc_rl_chunk16_prefix/referee.pt \
  --referee-threshold 0.99 \
  --referee-confirm-updates 5 \
  --stop-on-referee
```

`referee.pt` 位于 `checkpoint_bc.pt` 同目录时，`--referee-checkpoint` 可以省略，
viewer 会自动发现并加载同目录裁判员。

页面右下角显示腕部相机和第三视角相机。顶部 `progress actual` 是仿真环境真值，
只用于对照；`predicted` 是裁判员有序确认后的阶段分数。终端每局结束打印：

```text
referee_success
ground_truth_success
referee_stopped
```

排查漏停、误停时可增加 `--log-referee`，每个 ACT chunk 更新时打印：

```text
referee step=792 actual=1.00 raw_stage=3 complete_p=0.9912 geometry=True ...
```

其中 `complete_p` 是融合分类器的原始 `p(1.0)`，`geometry` 是第三视角几何校核，
`confirmed` 和 `pending` 才是有序门控状态。

### 核心代码流程

入口位于 `scripts/view_franka_stack_lerobot_rl.py`。每个 episode 创建独立顺序
门控：

```python
referee_gate = SequentialRefereeGate(
    confirm_updates=5,
    completion_threshold=0.99,
)
```

每次 ACT 需要生成新 chunk 时，先执行裁判员：

```python
referee_prediction = referee.predict(head_obs)
gate_state = referee_gate.update(referee_prediction)
predicted_progress = gate_state.score

if stop_on_referee and gate_state.complete:
    referee_stopped = True
    break
```

本地 CPU/GLFW 与服务器 CUDA/EGL 的渲染和数值路径会产生不同的概率值。同一完成
帧在服务器 EGL 下的 `p(1.0)` 约为 `0.987–0.992`，在本地 GLFW/CPU 下可降到
`0.74–0.92`，因此单独的 `0.99` 阈值会在本地漏停。第三视角几何校核不依赖这组
概率校准，可以避免该类设备差异导致的卡死。

裁判员分数作为 ACT 的 progress 条件输入：

```python
raw_obs["observation.progress"] = torch.tensor(
    [[predicted_progress]],
    dtype=torch.float32,
)
policy_batch = raw_obs_to_policy_batch(
    raw_obs,
    device=device,
    condition_on_progress=True,
)
```

门控确认阶段 `1.0` 后，循环在调用 ACT `mean_fn()` 之前退出，因此不会继续生成和
执行新动作。裁判员网络与门控实现位于 `src/stack_referee.py`。

当前本地文件：

```text
results/franka/stack_contact_500_observable_bg_dual_128/
  act_bc_rl_chunk16_prefix/
    checkpoint_bc.pt
    referee.pt
    referee_metrics.json
```

## 首版闭环结果与信息边界

首版使用数据集中已有的仿真 `observation.progress` 标签训练
（`human_labels=false`），不是人工重标版本。500 条训练数据上裁判员
accuracy 为 99.984%，balanced accuracy 为 99.987%，完成阶段 37,668 帧全部
召回。

在 seed 7000–7031 的纯 BC 未见 rollout 上：

| 阈值 / 连续更新 | 停止率 | 停止时真实成功 | 最终成功率 |
| --- | ---: | ---: | ---: |
| 0.90 / 3 | 90.63% | 31.03% | 28.13% |
| 0.97 / 5 | 90.63% | **100%** | **90.63%** |
| 0.99 / 5 | 90.63% | **100%** | **90.63%** |

宽松门控会产生大量误停，因此默认采用 0.99 / 5。该版本没有把未完成状态误停为
成功，但仍有 3/32 个成功场景没有触发停止。要用于真机，需要用真实双视角数据
人工标注四阶段，并加入接近完成、对齐错误、错误顺序和接近目标但未稳定放置等
负样本；更新标签后只重训 referee。

### 第三视角几何校核后的本地闭环结果

在本地 Mac CPU + GLFW 渲染、无接触 8 维 ACT、`0.99 / 5` 门控下验证
seed 1000–1031（32 局）：

| 指标 | 结果 |
| --- | ---: |
| 环境真实成功 | 20/32 |
| 裁判正确停止 | 19 |
| 漏停 | 1 |
| 误停 | 1 |
| 停止判定精确率 | 95.0% |
| 停止判定召回率 | 95.0% |

同一配置在 seed 1000–1009 的 10 局中，7 个真实成功全部停止、3 个真实失败全部
未停止。剩余 1 个误停来自单目视觉的固有限制：三块可能在投影上对齐并符合颜色
顺序，但夹持接触或偏航尚不满足仿真堆叠条件。几何校核是纯视觉一致性证据，不是
物理接触传感器；若需要进一步消除该边界，应在闭环失败帧上补充人工标注和硬负
样本后重训视觉裁判。
