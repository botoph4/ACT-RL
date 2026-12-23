# 六维力接触裁判员与自动抬起

## 数据模态

重新采集的 LeRobot 数据集在原有双相机模态之外增加：

```text
observation.wrench      float32[6]  抓取 site 坐标系 [Fx,Fy,Fz,Tx,Ty,Tz]
observation.contact     float32[1]  夹指与方块是否接触
observation.lift_ready  float32[1]  是否已形成稳定夹持并可开始上抬
```

`contact` 在夹指-方块接触期间为 1。`lift_ready` 只在夹爪闭合、方块仍位于
抓取高度且尚未到达堆叠区域时为 1；开始稳定上抬后自动退出该阶段。

## ContactReferee

六维力裁判员是因果 TCN，只输入最近 `T=16` 帧六维力：

```text
[B, 16, 6] -> [B, 2]
```

两个输出分别是：

```text
contact_probability
lift_ready_probability
```

网络使用两层残差因果卷积，dilation 为 1、1、2、2、4。`lift_ready` 正样本较少，
训练使用逐输出正样本权重，最大为 20。控制环将概率按 0.5 阈值变成两个布尔量。

## ACT observation

原来 8 维机器人状态为：

```text
7 joint + 1 finger
```

加入接触裁判员后扩展为 10 维：

```text
7 joint + 1 finger + contact + lift_ready
```

先用六维力 TCN 对数据集生成这两个布尔特征，再以冻结裁判员特征训练 ACT。
推理时在线对最近 16 帧 wrench 预测并追加到 ACT 的 `observation.state`。
当 `contact=1` 且 `lift_ready=1` 时，ACT 使用训练示例中对应的上抬动作。

## 视觉机位

第三视角改成更近的固定机位以增加方块像素占比：

```text
position = (0.70, -0.30, 0.44)
target   = (0.45,  0.06, 0.11)
fovy     = 50 degrees
```

新数据集、图像裁判员、接触裁判员和 ACT 必须使用同一机位重新训练。

## 训练

```bash
# 六维力接触/抬起裁判员
python scripts/train_stack_contact_referee.py \
  --dataset /path/to/force_dataset \
  --repo-id local/franka_force_close_500 \
  --output /path/to/contact_referee \
  --window 16 --epochs 20 --batch 256 --device cuda

# ACT：使用冻结接触裁判员输出作为额外两维 state
python scripts/run_franka_stack_lerobot_rl.py \
  --dataset /path/to/force_dataset \
  --repo-id local/franka_force_close_500 \
  --contact-referee-checkpoint /path/to/contact_referee.pt \
  ...
```

viewer 和 evaluator 会自动加载 ACT checkpoint 同目录的 `contact_referee.pt`，
也可以用 `--contact-referee-checkpoint` 指定。

## 重新采集结果

新数据集为 500 条完整示教、410,282 帧、40 Hz：

```text
episodes recorded      500 / 500
contact positive       184,640 frames
lift_ready positive     16,359 frames
grasp alignment        1500 / 1500
```

六维力裁判员训练 20 epochs 后：

| 输出 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| contact | 0.9993 | 0.9998 | 0.9995 |
| lift_ready | 0.9915 | 1.0000 | 0.9957 |

另用未参与训练的 seed 1000–1009 重新生成 10 条示教做在线验证：

```text
contact:    precision=1.0  recall=1.0  F1=1.0
lift_ready: precision=1.0  recall=1.0  F1=1.0
```

## 重新训练 ACT

ACT 使用 10 维机器人状态：

```text
7 joint + 1 finger + predicted contact + predicted lift_ready
```

新近景双相机数据上完成 3 轮 progress head 和 6 轮 ACT BC 后：

- 选择集 seed 1000–1031：100%，817.2 步；
- 未见集 seed 7000–7031：**100%**，870.8 步；
- joint command jerk：0.00435；
- 实际关节加速度 RMS：12.07 rad/s²；
- 对齐抓取率：100%；视觉裁判员停止时真实成功率 100%。

在首次闭环检查中，contact 与 lift_ready 同时触发后，三次抓取的末端 z 在随后
20 帧内分别上升 0.114、0.111、0.131 m，确认 ACT 会自动进入上抬动作。

### 当前本地 MuJoCo 指令

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL

OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 \
  --with mujoco mjpython scripts/view_franka_stack_lerobot_rl.py \
  --checkpoint results/franka/stack_force_close_500/act_bc_chunk16_prefix/checkpoint_bc.pt \
  --policy act --episodes 10 --device cpu \
  --referee-checkpoint results/franka/stack_force_close_500/act_bc_chunk16_prefix/referee.pt \
  --contact-referee-checkpoint results/franka/stack_force_close_500/act_bc_chunk16_prefix/contact_referee.pt \
  --referee-threshold 0.99 --referee-confirm-updates 5 --stop-on-referee
```

两个裁判员也位于 ACT checkpoint 同目录，因此上述两条
`--*-referee-checkpoint` 参数可以省略，viewer 会自动加载。

## 在接触特征上继续 GRPO

RL 向量环境维护每个 worker 的 16 帧 wrench 历史，在每个 40 Hz 步更新；
`observe_batch()` 在线运行冻结 contact referee，把两个阈值化特征追加到
`observation.state`。GRPO 的 snapshot/restore 同时保存和恢复 wrench 历史，
确保组内候选从完全相同的观测与力序列分支。

从 100% BC checkpoint 继续 24 轮保守 GRPO（冻结 ACT 主干、最大动作偏差
0.003、行为约束权重 2、jerk/边界平滑约束 2）：

| 检查点 | 成功率 | 平均步数 | joint jerk | 关节加速度 |
| --- | ---: | ---: | ---: | ---: |
| iteration 0 / BC | **100%** | **814.3** | **0.00439** | **12.30** |
| 最终 iteration 24 | 96.88% | 824.8 | 0.00445 | 12.38 |
| single-pass actor | 96.88% | 825.8 | 0.00432 | 12.06 |

中途保持 100% 的候选在步数或平滑指标上未超过 BC，因此选择分数自动保留
iteration 0。结论：RL 链路已经完整接入接触裁判员特征，但当前任务上 BC
已接近饱和，这组 GRPO 超参数没有产生优于 BC 的策略，最终应继续使用
`act_bc_chunk16_prefix/checkpoint_bc.pt`。
