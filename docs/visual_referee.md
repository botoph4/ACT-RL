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
- 确认 1.0 后停止调用 ACT policy，不再生成新的动作 chunk。

当前首版数据标签引导模型使用 5 次连续更新和完成概率阈值 0.99。门控状态每个
episode 独立重置。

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

```bash
mjpython scripts/view_franka_stack_lerobot_rl.py \
  --checkpoint /path/to/checkpoint_bc.pt \
  --policy act \
  --referee-checkpoint /path/to/referee.pt \
  --referee-threshold 0.99 \
  --referee-confirm-updates 5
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
