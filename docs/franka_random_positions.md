# 宽工作空间与随机颜色排列的 ACT 训练

这组扩展用于解决手动摆放超出原固定槽位后，视觉 progress head 误判和 ACT
抓错颜色的问题。ACT 输入结构保持不变，不增加显式 `next_color` 或顺序 one-hot；
顺序仍由示教动作、双相机图像和视觉 progress 条件隐式学习。

## 随机采样

`StackConfig` 新增：

```text
randomize_positions = true
position_x_range = (0.34, 0.62)
position_y_range = (-0.07, 0.20)
min_block_separation = 0.095
min_stack_clearance = 0.090
```

每个 episode：

1. 在矩形工作空间独立采样三个方块中心；
2. 拒绝彼此中心距离小于 0.095m 或距堆叠目标小于 0.090m 的候选；
3. 用随机排列把三个采样位置分配给 Green、Red、Blue；
4. 三个 yaw 分别在整个 `[-π, π]` 内独立均匀采样；
5. 随机背景颜色仍独立变化。

采集命令对应开关为 `--randomize-positions`、`--position-x-range`、
`--position-y-range`、`--min-block-separation` 和 `--min-stack-clearance`。

## 宽随机数据集

正式数据目录：

```text
data/franka/stack_force_random_1000
```

统计：

```text
episodes          1000
frames            802333
fps               40
image             128 × 128 × 2 cameras
x range           0.3403 – 0.6200 m
y range           -0.0700 – 0.2000 m
min block sep     0.0950 m
min stack clear   0.0900 m
```

六种颜色空间顺序计数：

| 从左到右的空间顺序 | episodes |
| --- | ---: |
| Blue, Green, Red | 154 |
| Blue, Red, Green | 163 |
| Green, Blue, Red | 165 |
| Green, Red, Blue | 171 |
| Red, Blue, Green | 180 |
| Red, Green, Blue | 168 |

1000 条随机布局均由脚本示教生成，并完成绿→红→蓝全流程。

## 混合数据集

宽随机数据与原始固定槽位数据合并为：

```text
data/franka/stack_force_mixed_1500
```

合并后为 1500 episodes、1,212,615 帧。混合训练用于同时保留原始槽位的精度和
宽随机分布的泛化；学生部署输入仍只有 8 维机器人状态、7 维可观测环境状态、
双相机图像和视觉 progress 预测。

## 混合模型评估

网页 UI 默认检查点（ft2 policy + 硬负 progress head）：

```text
results/franka/stack_force_mixed_1500/act_mixed_progress_hard_neg/checkpoint.pt
```

评估结果：

| 分布 | 局数 | 成功率 | 对齐抓取率 | progress MAE |
| --- | ---: | ---: | ---: | ---: |
| 宽随机工作空间，seed 4000–4099 | 100 | 68% | 98.7% | 0.0209 |
| 原始固定槽位，seed 7000–7099 | 100 | 96% | 99.0% | 0.00488 |

用户截图中的具体手动布局也完成了全流程验证：

```text
Green (0.596, 0.200, -35°)
Red   (0.620, -0.054, 45°)
Blue  (0.480, 0.130, -30°)

Green grasp @ 120
Red grasp   @ 406
Blue grasp  @ 661
success     @ 804
```

该模型配置中保存了 `randomize_positions=true` 和宽工作空间范围，但 ACT 输入
没有显式颜色顺序字段。网页 UI 默认切换到这个混合模型。

### Progress head 硬负校准

ft2 的 policy 保持不变，使用一轮 64 条闭环 rollout 得到的 6624 个失败/成功
状态增量微调 progress head；环境实际 `progress` 作为监督标签，DAgger 样本
按 16 倍过采样。训练只更新 progress head，避免破坏已验证的放置策略。

在截图对应布局上，最终：

```text
环境实际 progress = 0.300
微调前视觉预测   ≈ 0.863
微调后视觉预测   = 0.3007
```

同一 32 局宽随机评估中，成功率由 53.1% 提升到 62.5%，progress MAE 由
0.0499 降到 0.0232。直接联合微调 policy 的试验把成功率降到 9.4%，已弃用，
最终版本只保留硬负 progress head 更新与 ft2 policy。

## 代码

- 随机采样：`src/franka_stack_env.py`
- 数据采集：`scripts/record_franka_stack_lerobot.py`
- 数据集合并：`scripts/merge_franka_stack_datasets.py`
- 训练/评估随机参数：`scripts/run_franka_stack_lerobot_rl.py`、
  `scripts/run_franka_stack_lerobot_dagger.py`、
  `scripts/evaluate_franka_stack_lerobot_rl.py`
- 手动网页 UI：`scripts/view_franka_stack_manual_ui.py`
