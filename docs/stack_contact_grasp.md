# Franka 真实接触对中夹取改造

本页记录把运动学中心吸附替换为 MuJoCo 真实夹指接触、摩擦和夹持力的完整改造，
以及接触模式下 BC / RL 的实测结果。

## 1. 物理环境

`grasp_mode="contact"` 时不再覆盖方块位姿，也不再强制设置夹指 `qpos`：

1. 夹指由 position actuator 驱动，闭合指令目标为 0，方块阻挡夹指停在接触位置；
2. 机械臂继续使用位置伺服跟踪关节目标，不施加重力偏置，接触力仍可真实作用；
3. 只有左右夹指法向接触力都大于 0.05 N 且连续保持 2 个控制步，才建立抓取状态；
4. 同时检查中心误差、方块边与夹指轴线 yaw 误差；
5. 搬运过程中任意时刻失去双指接触，抓取状态立即清除；
6. 放置时在支撑面上方 2 mm 释放，夹指以每步 0.004 m 渐进卸载夹持力；
7. 空载和搬运统一限制为 0.3 m/s，搬运转腕限制为 2°/控制步；
8. 堆叠成功要求真实方块间接触、位置、竖直姿态和 10° 相对 yaw 全部满足。

旧 `grasp_mode="kinematic"` 保留用于复现历史运动学实验，不是默认接触流水线。

## 2. 几何标定

旧吸附规划把夹爪 site 放到方块中心上方 40 mm，但真实夹指中心只在 site 下方约
3.65 mm。旧抓取高度会让夹指停在方块上方约 8 mm，无法接触。

接触模式现按以下关系规划：

- 抓取：夹指几何中心对准方块中心，site z ≈ `cube_z + 0.00365`；
- 放置：根据夹持块中心相对夹指中心的实际偏移修正 site z；
- 方块 40 mm，夹指张开中心距 95.16 mm，闭合接触开度约 `0.020 m`；
- 方块质量 64 g，方块/夹指摩擦系数为 1.0/0.9；
- 夹指 actuator 位置增益350、阻尼10，闭合保持时可形成稳定力闭合。

原堆叠区 `(0.42, 0.07)` 距初始抓取槽位最近仅约84 mm，小于张开的夹爪跨度，
会在接近下一块时扫倒已放置的塔。接触模式把堆叠区移到 `(0.54, 0.02)`，与三个
初始槽位保持足够净空。

## 3. 接触示教数据

数据位于 `results/franka/stack_contact_100/dataset`：

| 项目 | 结果 |
| --- | ---: |
| episode | 100 |
| 帧数 | 81,459 |
| 单局步数范围 | 791–870 |
| 脚本示教成功率 | 100/100 |
| 夹取事件 | 300 |
| 对齐夹取率 | 100% |
| 平均 yaw 误差 | 1.23e-4 rad |
| 最大 yaw 误差 | 4.65e-4 rad |
| 闭合指令时实际指关节均值 | 约 0.0201 m |

实际指关节在闭合阶段不再为 0，而是由方块表面阻挡形成约 0.02 m 的接触开度，
证明接触和摩擦力真实参与了抓取。

## 4. BC 与 RL 实测

ACT BC 使用同一 LeRobot 0.7 数据格式，12 epoch、batch128、临界 chunk 4×权重，
随后再训练12 epoch并做8×临界加权微调：

| 阶段 | 原始 L1 | 接触闭环成功率 | 对齐抓取率 | 最终 progress 均值 |
| --- | ---: | ---: | ---: | ---: |
| 12 epoch | 0.00955 | 0% | 41.8% | 0.075 |
| +12 epoch | 0.00622 | 0% | 85.0% | 0.188 |
| +8×加权 8 epoch | 0.00546 | 0% | 16.7%（CPU）/ 85.1%（训练期 MPS） | 0.038 |

训练集种子 0 的回放可完成第一块，progress 达到 0.3，对齐率 100%，但无法完成后续
红、蓝块；未见种子的标准 ACT 闭环为零成功。Temporal ensembling 与逐步重规划也没有
解决长时程漂移。接触阈值还会放大小数值误差：同一 checkpoint 在训练期 MPS 评估的对齐率
为85.1%，切换到 CPU 部署评估降为16.7%，这是运动学固定夹取中不会出现的敏感性。

接触模式的 RL rollout 默认扩展为160 chunk（约960控制步），以覆盖完整 episode。
从最终 BC 继续训练18轮：

| 方法 | 训练最高成功 | 8局测试成功 | 对齐抓取率 | progress MAE |
| --- | ---: | ---: | ---: | ---: |
| RECAP | 0% | 0% | 10.4% | 0.216 |
| RECAP+GRPO | 0% | 0% | 31.2% | 0.338 |

## 5. 解读

真实接触改造本身成功：脚本规划器在100个随机场景中100%完成真实摩擦夹取与释放。
失败发生在 ACT 闭环模仿，而不是方块夹不住：

- 接触约束把成功变成对位置、yaw、闭合时机和保持时间的窄阈值条件；
- 800步长轨迹中很小的单步误差会累积为错过接触或提前闭爪；
- 成功信号在 RL 中极稀疏，从零成功 BC 出发的18轮更新无法跨过门槛。

因此当前结果验证了“运动学固定夹取会高估 ACT-RL 成功率”。若要把接触模式训练到高
成功率，下一步应采用闭环 DAgger：在学生策略访问的状态上用路径规划器/专家控制器
生成纠正动作，或采用接触阶段显式状态机 + ACT 残差，而不是继续增加离线 BC epoch。

## 6. 复现

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL

UV_OFFLINE=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
uv run --offline --project /Users/xingchenli/Documents/dev/lerobot-v0.7 --with mujoco \
  python -u scripts/record_franka_stack_lerobot.py \
  --episodes 100 --image-size 128 --randomize --randomize-yaw \
  --grasp-mode contact --grasp-alignment-tol-deg 10 \
  --output results/franka/stack_contact_100/dataset
```

主要结果：

- `results/franka/stack_contact_100/record_summary.json`
- `results/franka/stack_contact_100/bc/metrics.json`
- `results/franka/stack_contact_100/bc_stage2/metrics.json`
- `results/franka/stack_contact_100/bc_critical8/metrics.json`
- `results/franka/stack_contact_100/benchmark/bc_eval_8.json`
- `results/franka/stack_contact_100/benchmark/recap/eval_8.json`
- `results/franka/stack_contact_100/benchmark/recap_grpo/eval_8.json`
