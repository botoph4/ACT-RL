# 任务：Franka 三色方块堆叠

## 1. 任务定义

用 Franka 机械臂把红、绿、蓝三个方块依次堆叠：

1. 先把红色方块放到绿色方块上方；
2. 再把蓝色方块放到红色方块上方。

最终堆叠顺序自下而上是：

```text
蓝色
红色
绿色
```

成功条件：**三个方块都处于正确堆叠状态**，即红色方块在绿色方块正上方，蓝色方块在红色方块正上方。只完成两个不算成功。

## 2. 环境约定

### 2.1 观测

在 Franka 抓取观测基础上扩展为多物体：

- 机器人关节位置与夹爪开度；
- 夹爪位姿；
- 红、绿、蓝三个方块的位姿；
- 目标堆叠位置；
- 任务阶段或语言指令（可选）。

### 2.2 动作

- 7 关节目标 + 1 夹爪目标，共 8 维，与现有 Franka 环境一致；
- 位置控制，低层由 PD 跟踪。

### 2.3 随机化

每个 episode：

- 红、绿、蓝三个方块的初始位置都在工作空间内随机；
- 随机化时保证初始位置互不重叠、不超出机械臂可达范围；
- 测试时进一步覆盖训练未见过的位置分布。

### 2.4 成功判定

成功必须同时满足：

- 绿色方块在桌面；
- 红色方块位于绿色方块正上方，且与绿色方块稳定接触；
- 蓝色方块位于红色方块正上方，且与红色方块稳定接触；
- 三块保持堆叠超过若干控制步。

不能只检查“物体被抬升”，要检查**接触关系和水平位置偏差**，否则夹爪把方块举在空中也可能被误判为成功。

## 3. 路径规划示教采集

示教不是随机 rollout，而是用确定性的 pick-and-place 序列：

1. 找到绿色方块；
2. 抓取绿色方块并放到堆叠目标位置；
3. 抓取红色方块并放到绿色方块上方；
4. 抓取蓝色方块并放到红色方块上方；
5. 张开夹爪，退出。

每个 pick-and-place 阶段由路径规划器生成：

- 预抓取点：目标物体上方安全高度；
- 抓取点：根据物体位姿和抓取姿态；
- 提升点：抓取后竖直上移；
- 放置点：目标堆叠位置上方；
- 释放点：目标接触位置；
- 回退点：释放后后撤。

实现优先级：

1. 先基于 Franka 的 FK/IK 生成关节空间关键点；
2. 在关键点之间做关节空间线性插值；
3. 抓取和释放瞬间加入短暂停顿，保证夹爪闭合/张开状态稳定；
4. 后续再替换为 RRT/轨迹优化做避障与平滑。

采集时记录：

- 所有观测和动作；
- 每个阶段的进度标签；
- 抓取、释放、接触事件；
- 失败标记（掉落、碰撞、堆叠失败）。

## 4. ACT-RL 学习优化

### 4.1 ACT 行为克隆

- 用路径规划生成的示范训练 ACT；
- 输出动作块，夹爪和关节目标在同一动作空间中；
- 损失只监督动作块的有效部分。

### 4.2 RL 后训练

沿用现有 chunk-level PPO / RECAP + GRPO：

- 奖励包含：
  - 接近目标物体；
  - 稳定抓取；
  - 正确放置；
  - 堆叠高度与接触稳定性；
  - 时间成本、jerk、碰撞和夹爪误动作惩罚。
- 成功奖励只在三块全部正确堆叠时给出；
- 行为先验约束在路径规划 BC 附近。

### 4.3 progress 头

把任务进度按阶段监督：

```text
0.0   未开始
0.3   绿色方块已就位
0.6   红色方块已叠到绿色上方
1.0   蓝色方块已叠到红色上方
```

## 5. 评测协议

- 固定 N 个随机初始布局，多种子重复；
- 报告完整堆叠成功率、平均步数、每步 jerk、碰撞次数、掉落次数；
- 记录每个阶段的成功率和失败类型；
- 对比路径规划示教、BC、ACT-RL、ACT-RL+clamp；
- 训练数据与测试数据使用不同的方块位置分布。

## 6. 实现路线

```text
步骤 1  扩展 Franka 场景为三色三物体
步骤 2  实现抓取/放置路径规划与 IK 示教生成
步骤 3  实现多物体成功判定与分阶段 progress
步骤 4  训练 ACT 行为克隆基线
步骤 5  chunk-level RL / RECAP + GRPO 后训练
步骤 6  MuJoCo 可视化与标准评测
```

预计主要难点：

- 多物体抓取和堆叠的接触稳定性；
- 路径规划示教是否物理可行；
- RL 在长任务稀疏成功奖励下的信用分配。

## 7. 运行与可视化

脚本示教由 `src/franka_stack_demos.py` 生成，不需要训练 checkpoint。查看器把每一步动作
按 20 Hz 回放到 MuJoCo：

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  mjpython scripts/view_franka_stack_demos.py --episodes 2
```

参数：

- `--episodes`：回放多少个脚本示教 episode（默认 2）；
- `--seed`：方块初始布局的 seed；
- `--fps`：回放速度，默认 20（与 20 Hz 控制周期一致）；
- `--backend auto|mujoco|opencv`：macOS 原生窗口需要 `mjpython`；普通 `python`
  会自动回退到 OpenCV 窗口；
- `--headless`：不弹窗，只生成并打印脚本示教成功率。

无窗口快速验证：

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/view_franka_stack_demos.py --headless --episodes 2
```

当前 `StackConfig.randomize=False`，使用固定、无碰撞的初始布局，脚本示教可以稳定完成；
`randomize=True` 会随机排列方块槽位，但当前抓取/放置路径还无法稳定覆盖所有布局
（实测 0/2），因此演示默认使用固定布局。

训练 BC / chunk-level PPO 基线：

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python scripts/run_franka_stack.py \
  --demos 50 --bc-epochs 120 --iterations 40 --eval-episodes 16
```

指标写入脚本的 `RESULTS` 路径，当前为 `scripts/results/franka/stack/metrics.json`。
