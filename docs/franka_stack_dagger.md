# 双视角无接触 ACT 的闭环 DAgger

本项目在 500 条示教训练的 8 维无接触 ACT 基线上增加了闭环 DAgger。学生策略
仍然只使用：

- 7 个机械臂关节角 + 1 个夹爪开合；
- 7 维可观测环境状态（夹爪 xyz、已知目标 xyz、抓取标志）；
- 腕部 RGB 与第三视角 RGB；
- 视觉 progress head 预测的归一化 progress 与四阶段 one-hot。

推理和训练都不读取六维力、`contact` 或 `lift_ready`。

## 闭环样本如何生成

入口为 `scripts/run_franka_stack_lerobot_dagger.py`。每轮先冻结当前检查点，
用与部署一致的 16/8 chunk、4 步 overlap、prefix conditioning、因果关节平滑
和视觉 progress 条件执行学生 rollout。每个新 chunk 预测前记录双相机图像与
学生状态，并使用以下专家动作标注：

1. 成功学生轨迹：保留学生自己的 action chunk 作为 on-policy 正样本；
2. 接近示教流形的失败状态：在示教数据中按阶段过滤后，用逆距离加权 3-NN
   action chunk 作为纠正标签；
3. 远离示教流形的失败状态：从该失败快照开始，用
   `ScriptedRecoveryPlanner` 产生连续的 80 步脚本 IK 恢复轨迹。

近邻和脚本恢复只在仿真训练阶段读取完整几何以生成专家动作；学生策略的观测
接口不增加任何特权字段。

训练时示教样本与 DAgger 样本联合微调，并同步更新 policy、prefix projector；
progress head 沿用原检查点并保持冻结。DAgger batch 与普通 BC batch 一样，
由视觉 progress head 根据当前双相机画面重新预测 progress，不使用样本真值
progress 作为策略条件。

## 本次训练配置

```text
初始检查点：act_bc_no_contact/checkpoint.pt
示教数据：  stack_force_close_500（500 episodes / 410282 frames）
DAgger：    2 rounds × 32 条闭环 rollout
每轮：      3 epochs，dagger-repeat=4，batch=128，lr=1e-4
近邻：      3 neighbors，最大归一化距离 2.5
恢复：      最多 80 步脚本 IK 连续轨迹
评估：      seed 1000–1031，32 局；独立盲测 seed 7000–7099，100 局
```

## 结果

### 训练期同 seed 评估

| 模型 | 成功率 | 平均步数 | 平均 progress MAE |
| --- | ---: | ---: | ---: |
| 无接触 BC 基线 | 56.25% | 965.84 | 0.05564 |
| DAgger 第 1 轮 | 100% | 810.13 | 0.00913 |
| DAgger 第 2 轮 | 100% | 840.09 | 0.00858 |

按 `selection_score`（成功率优先，其次步数、jerk 和 progress MAE）选择第 1 轮
检查点作为 `best_checkpoint.pt`。

### 独立 100 局盲测

seed 7000–7099 未参与示教训练、DAgger 收集或检查点选择：

| 指标 | 无接触 BC | DAgger 最佳检查点 |
| --- | ---: | ---: |
| 成功率 | 56% | **98%** |
| 平均步数 | 968.37 | **823.57** |
| 成功局平均步数 | 786.38 | 815.89 |
| progress MAE | 0.04166 | **0.01411** |
| final progress | 0.731 | **0.986** |
| command jerk | 0.03571 | **0.03324** |
| joint command jerk | 0.00624 | **0.00555** |
| joint command acc | 17.10 | **15.40** |

### 样本统计

| 轮次 | 本轮成功样本 | 本轮纠正样本 | 累计 DAgger 样本 |
| --- | ---: | ---: | ---: |
| 1 | 1882 | 1739 | 3621 |
| 2 | 3167 | 97 | 6885 |

第一轮采集了 32 条基线 rollout，其中近邻纠正 1639 个状态，另有 10 段共 800 步
脚本恢复。第二轮学生的 rollout 成功率已明显提高，只采集到 87 个近邻纠正和
1 段 80 步恢复。

## 文件

```text
results/franka/stack_force_close_500/act_bc_no_contact_dagger/
  best_checkpoint.pt       # 推荐推理检查点（第 1 轮）
  checkpoint.pt            # 第 2 轮最终检查点
  baseline_checkpoint.pt   # DAgger 前基线副本
  dagger_round_1.pt        # 3621 个 DAgger 样本
  dagger_round_2.pt        # 累计 6885 个 DAgger 样本
  metrics.json
  train.log
  eval_seed7000_100.json
```

## 手动摆放并运行网页 UI

`scripts/view_franka_stack_manual_ui.py` 提供浏览器控制页面，不依赖 Gradio
或 Flask。页面同时显示 MuJoCo 主场景、腕部相机和第三视角相机。三块方块的
初始位置分别以 `x / y / yaw` 数字框和滑杆输入（米和角度）。修改数字或拖动
滑杆后约 100ms 防抖自动应用并刷新三路 MuJoCo 画面，默认渲染 20 fps；也可以
点击 **Preview** 仅摆放，或直接点击 **Run** 摆放后开始当前最佳 DAgger 模型
推理；**Stop** 可中断当前 episode。推理运行期间输入会锁定，完成后恢复可编辑。

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL

OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline \
  --project /Users/xingchenli/Documents/dev/lerobot-v0.7 \
  --with mujoco \
  python scripts/view_franka_stack_manual_ui.py \
  --checkpoint results/franka/stack_force_close_500/act_bc_no_contact_dagger/best_checkpoint.pt
```

默认打开 `http://127.0.0.1:7860`。页面输入范围：

- `x`：`0.28–0.72 m`
- `y`：`-0.18–0.30 m`
- `yaw`：`-180–180°`
- 两方块中心距离至少 `0.050 m`

点击 Run 后，页面状态会实时显示 `step`、环境 progress、视觉 progress head
预测值和是否成功。方块摆放在当前物理场景中沉降 50 个物理步后开始控制，
方块目标堆叠位置仍为仿真配置中的 `(0.54, 0.02) m`。

## 重新运行

```bash
cd /home/xingchenli/ACT-RL

HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 \
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 \
/home/xingchenli/lerobot-v0.7/.venv/bin/python \
  scripts/run_franka_stack_lerobot_dagger.py \
  --dataset /home/xingchenli/ACT-RL/data/franka/stack_force_close_500 \
  --repo-id local/franka_force_close_500 \
  --init-checkpoint /home/xingchenli/ACT-RL/results/franka/stack_force_close_500/act_bc_no_contact/checkpoint.pt \
  --output /home/xingchenli/ACT-RL/results/franka/stack_force_close_500/act_bc_no_contact_dagger \
  --rounds 2 --collect-episodes 32 --epochs-per-round 3 \
  --dagger-repeat 4 --batch-size 128 --learning-rate 1e-4 \
  --critical-weight 8.0 --neighbors 3 --max-neighbor-distance 2.5 \
  --recovery-steps 80 --eval-episodes 32 --image-augment \
  --image-augment-strength 1.0 --device cuda --seed 0
```
