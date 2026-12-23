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
