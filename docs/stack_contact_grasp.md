# Franka 真实接触对中夹取改造

本页记录把运动学中心吸附替换为 MuJoCo 真实夹指接触、摩擦和夹持力的完整改造，
以及300条接触数据、闭环 DAgger 和 RL 平滑优化的结果。

## 1. 物理环境

`grasp_mode="contact"` 时不再覆盖方块位姿，也不再强制设置夹指 `qpos`：

1. 夹指由 position actuator 驱动，闭合指令目标为 0，方块阻挡夹指停在接触位置；
2. 机械臂继续使用位置伺服跟踪关节目标，不施加重力偏置，接触力仍可真实作用；
3. 只有左右夹指法向接触力都大于 0.05 N 且连续保持 2 个控制步，才建立抓取状态；
4. 同时检查中心误差、方块边与夹指轴线 yaw 误差；
5. 搬运过程中任意时刻失去双指接触，抓取状态立即清除；
6. 放置时在支撑面上方 2 mm 释放，夹指以每步 0.004 m 渐进卸载夹持力；
7. 空载和搬运限制为 0.3 m/s，搬运转腕限制为 2°/控制步；
8. 堆叠成功要求真实接触、位置、竖直姿态和 10° 相对 yaw 全部满足。

旧 `grasp_mode="kinematic"` 保留用于复现历史运动学实验，不是默认接触流水线。

## 2. 几何标定

旧吸附规划把夹爪 site 放到方块中心上方 40 mm，但真实夹指中心只在 site 下方约
3.65 mm。旧抓取高度会让夹指停在方块上方约 8 mm，无法接触。

接触模式按夹指真实几何中心规划抓取和放置高度。40 mm 方块可以装入
95.16 mm 最大开度；闭合接触时指关节约 0.020 m。方块质量64 g，方块/夹指摩擦系数
为1.0/0.9，夹指 actuator 足以形成稳定力闭合。

原堆叠区 `(0.42, 0.07)` 距初始槽位最近约84 mm，小于张开的夹爪跨度，会在接近
下一块时扫倒已放置的塔。接触模式把堆叠区移至 `(0.54, 0.02)`，保持足够净空。

## 3. 300条接触示教数据

最终合并数据位于 `results/franka/stack_contact_300/dataset`，由 seed 0–99 的100条
和 seed 100–299 的200条使用 LeRobot `aggregate_datasets` 合并：

| 项目 | 结果 |
| --- | ---: |
| episode | 300 |
| 帧数 | 244,910 |
| 单局步数范围 | 791–870 |
| 脚本示教成功率 | 300/300 |
| 夹取事件 | 900 |
| 对齐夹取率 | 100% |
| 平均 yaw 误差 | 1.23e-4 rad |
| 最大 yaw 误差 | 9.42e-4 rad |
| 闭合阶段实际指关节均值 | 约 0.0201 m |

实际指关节在闭合时由方块阻挡停在接触位置，不再被强制写为0，证明接触和摩擦真实
参与抓取。

## 4. BC 与闭环 DAgger

在100条数据上，12+12+8 epoch 训练后原始 L1 为0.00546，但闭环仍基本不能完成整局。
从该 checkpoint 在300条数据上继续训练6 epoch、batch128、LR 1e-4、临界权重8：

| 模型 | 原始 L1 | 8局成功率 | 对齐抓取率 | 关节 jerk | 最终 progress |
| --- | ---: | ---: | ---: | ---: | ---: |
| 300条继续6 epoch BC | **0.00366** | **25.0%** | 63.3% | 0.04116 | 0.475 |

训练集种子10000–10007上该 BC 学生成功3/8，说明扩展数据已使策略产生真实成功轨迹。

### 闭环 DAgger 实现

新增 `scripts/run_franka_contact_dagger.py`：

1. student 在真实接触环境执行当前 ACT；
2. 在每一组动作决策点渲染腕部图像、记录机器人/环境状态；
3. 对失败 episode 的访问状态检索最近脚本示教状态；
4. 回填专家8步动作 chunk，与原始数据联合微调；
5. 只保留失败轨迹作为纠正数据，支持多轮 checkpoint 与评估选择。

在300条基线上采集5个失败 episode 的1000个纠正状态，原始 L1 降到0.00313。但相同8局
闭环成功率从25%降到0%。最近邻标准化距离约3.27，说明学生失败状态离示教分布较远，
最近邻专家动作不可靠。当前保留未加 DAgger 的300条 BC，不把低 L1 误当成闭环改善。

## 5. RL 动作平滑

接触模式 RL rollout 使用160 chunk（约960步），覆盖完整 episode。除原 jerk/加速度
奖励外新增 chunk 内关节二阶差分损失，只作用于7个机械臂关节，不惩罚必要的夹爪开合：

- 接触模式默认 `actor_smoothness_weight=0.5`；
- 强化平滑实验使用 `actor_smoothness_weight=5.0`；
- 同时提高 `reward_jerk=0.5`、`reward_qacc=0.005` 和 behavior anchor。

16局 CPU 统一测试：

| 方法 | 成功率 | 关节 jerk | 关节加速度 | 对齐抓取率 | progress MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 300条 BC | 25.0% | 0.03978 | 56.54 | 22.95% | 0.1364 |
| 强化平滑 RECAP clamp | **31.3%** | **0.02703** | **41.53** | 72.29% | 0.1459 |
| 强化平滑 RECAP 单前向 | **31.3%** | **0.02487** | **40.24** | 69.88% | 0.1450 |

强化平滑 RL 相对 BC：

- 成功率提高6.25个百分点；
- clamp jerk 降低32.1%，单前向 jerk 降低37.5%；
- 关节加速度降低26.5%–28.8%；
- 对齐抓取率从22.95%提高到约70%；
- progress MAE 略差约7%，说明平滑动作不自动改善冻结 progress 头。

中等平滑权重在8局上曾出现 jerk 改善，但16局没有稳定收益；强平滑权重与更高奖励
约束在16局上得到稳定的32%–38% jerk 降幅，说明 RL 可以优化动作平滑，但需要足够强
的平滑信号。

## 6. 结论

- 真实接触改造与300条脚本数据均成功，脚本成功率300/300；
- 数据扩展到300条使接触 BC 从0%提升到25%；
- 最初的最近邻 DAgger 产生负结果，不能替代基于显式阶段状态机的专家；
- 强化平滑 RECAP 把成功率提高到31.25%，并将 jerk 降低32%–38%，证明 RL 能有效
  减少动作抖动；
- 连续恢复 DAgger、阶段条件、12 步 chunk 与 500 条数据将不重叠 100 局 CPU
  成功率推进到 **97%**，成功局平均 753 步，关节命令 jerk 为 0.00735。

## 7. 失败诊断：下降走偏与抓错颜色

### 蓝块下降走偏

脚本示教本身的蓝块下降轨迹由6-DoF IK直接求解，300条示教全部成功，原始动作不会
主动走偏。腕部相机也不是视野不足：在蓝块抓取闭合时，目标中心投影到相机坐标约为
`(-1.0°, -6.5°)`，远小于 fovy=75° 对应的 ±37.5° 半视场，距离约88 mm，画面中
蓝块清晰居中。

推理下降走偏来自策略闭环：policy每6步执行一次开环chunk，关节目标的微小误差在
数百步中累积，真实接触任务又要求夹指最终落在很窄的对齐窗口内。原始数据只覆盖
专家成功轨迹，没有学生偏离后的纠正状态；现有最近邻DAgger尚不足以修正远离示教的
失败状态。

### 应抓绿色却抓到蓝色

对强化平滑 checkpoint 的失败种子做了逐步审计：

- seed1000，progress=0（应抓绿色），策略直接移动到蓝色附近14.1 mm并抓住蓝色；
- seed1001，progress=0（应抓绿色），多次空抓后移动到红色附近5.0 mm并抓住红色；
- seed1002 在正确的绿色、红色、蓝色阶段分别以约1.2、3.6、5.5 mm中心误差抓取。

这说明颜色本身在图像中可区分，问题发生在子任务阶段判断。`observation.progress`
虽然记录在数据集中，但当前 ACT `input_features` 只有机器人状态、腕部图像和19维环境
状态，**progress 没有输入策略网络**。三个方块颜色位置又会在episode间随机排列，
网络只能从当前几何和图像隐式猜测下一块，容易在失败/偏离状态下选错颜色。

后续已经把归一化 progress 与 4 维阶段条件加入 ACT 输入并重新训练。仅增加输入
并不会自动解决颜色次序混淆：旧失败样本继续训练时，progress 条件版的 16 局 CPU
成功率仍为 31.25%。连续恢复 DAgger 与 12 步 chunk 组合后，颜色错抓显著减少，
12 步策略在 32 局 CPU 评估中达到 65.63%；但仍非零失败，不能声称已经完全解决。

## 8. 阶段条件、连续恢复 DAgger 与 12 步输出

### 输入条件

策略环境输入从 19 维扩展为 24 维，在原几何状态后追加：

1. 裁剪到 `[0, 1]` 的归一化 `progress`；
2. 四维 one-hot 阶段：`progress < 0.15` 抓绿块、`0.15–0.45` 抓红块、
   `0.45–0.80` 抓蓝块、`>= 0.80` 已完成。

当前离线评估使用环境的真实阶段标签。部署时不能假设该标签可知，需要接入已训练的
progress 头或显式任务管理器；这也是当前结果相对真机部署仍需补齐的一步。

### 连续恢复 DAgger

旧实现只对失败状态做单一最近邻，或直接丢弃超过距离阈值的远状态。新实现把失败纠错
分为两类：

- 标准化距离不超过 2.5 的近状态：在相同子任务阶段内检索 3 个示教状态，按反距离
  加权专家动作；
- 远离示教的失败状态：从该状态启动脚本化 IK 恢复器，实际执行并记录一段连续的
  80–96 步笛卡尔恢复轨迹，而不是只填一个孤立标签。恢复动作限制为每控制步最多
  7.5 mm 平移与 2° 旋转；若夹错颜色，先回到空闲槽位释放，再规划当前阶段目标。

恢复器是纠错信号生成器，不是承诺 100% 成功的通用专家求解器：快速闭环检查中
3/4 个初始位姿能恢复成功，其余仍可能卡在蓝块堆叠。因此训练必须保留有效学生成功
轨迹，并以成功率优先、jerk/progress 次优选择 checkpoint。

### 动作输出与执行 horizon

同一 8 步预测 chunk 只执行前 2/4/6/8 步的 8 局 CPU 对照为：

| 每次执行步数 | 成功率 | 关节命令 jerk |
| ---: | ---: | ---: |
| 2 | 0.00% | 0.07023 |
| 4 | 12.50% | 0.03548 |
| 6 | 12.50% | 0.02750 |
| 8 | 50.00% | 0.02599 |

显著收益来自执行完整预测 chunk、减少重规划次数，而不是输出更多但只执行少数几步。
进一步把模型输出长度从 8 步扩到 12 步；同一个 12 步模型在 16 局 CPU 评估中，
只执行前 8 步为 31.25%，执行完整 12 步提升到 68.75%，jerk 从 0.02174 降到
0.01296。这说明“预测更长”和“执行更长”必须同时匹配。

### 统一 CPU 对照

早期方案均为相同 16 个未见种子、每次执行 8 步：

| 方案 | 成功率 | 关节命令 jerk | progress MAE |
| --- | ---: | ---: | ---: |
| 300 条接触示教 BC | 31.25% | 0.03405 | 0.11695 |
| 改进 DAgger，无 progress 输入 | 50.00% | 0.02199 | 0.07251 |
| progress 输入 + 旧 DAgger 数据 | 31.25% | 0.01715 | 0.13928 |
| progress 输入 + 连续恢复 DAgger，8 步 chunk | 43.75% | 0.01723 | 0.09470 |

300 条数据上，12 步 chunk 的两个版本使用相同 32 个未见种子并执行完整 12 步：

| 方案 | 成功率 | 关节命令 jerk | progress MAE | 成功局平均步数 |
| --- | ---: | ---: | ---: | ---: |
| 12 步示教微调 | 62.50% | 0.01407 | 0.06921 | 780.7 |
| 12 步连续恢复 DAgger | 65.63% | 0.01033 | 0.04699 | 767.6 |

### 500 条数据与两轮闭环 DAgger

新增 seed 300–499 的 200 条完整接触示教后，合并数据为 500 个 episode、
407,959 帧、40 Hz，episode 长度 790–870 帧。新增示教 200/200 成功，
600/600 次夹取对齐；三色方块的 x/y 位置覆盖全部槽位随机范围，等效 yaw 在
−45° 到 +45° 范围内均匀覆盖。

所有 500 条模型均使用 `chunk_size=12`、`exec_horizon=12` 和
`condition_on_progress=true`：

| 阶段 | CPU 32 局（seed 1000–1031） | CPU 100 局盲测 | jerk（100 局） | progress MAE（100 局） |
| --- | ---: | ---: | ---: | ---: |
| 500 条示教继续微调 | 84.38% | 71%（seed 5000–5099） | 0.01019 | 0.04193 |
| 第一轮连续恢复 DAgger，32 条 rollout | 87.50% | 80%（seed 5000–5099） | 0.00947 | 0.03187 |
| 第二轮连续恢复 DAgger，48 条 rollout | 100%* | **97%**（seed 7000–7099） | **0.00735** | **0.01080** |

`*` 32 局用于选择和对照，不当作最终泛化结果。最终 100 局 seed 7000–7099
从未参与训练、DAgger 收集或模型选择；同一盲测集上，第一轮模型为 81%，第二轮为
97%，成功局平均从 756.8 步降到 752.8 步。因此推荐 checkpoint：
`results/franka/stack_contact_500/chunk12_dagger_round2_new/checkpoint.pt`。

第二轮 DAgger 收集 48 条学生轨迹，其中 37 条成功；训练集额外加入 2317 条成功
on-policy 样本、658 条可信近邻动作和 9 条连续恢复 rollout（1080 个动作）。
97% 是同一仿真随机化范围内的结果，不代表已对更广泛物体、相机外参变化或真机完成
域外验证。

### 在 97% 基线上接入 RECAP + GRPO

以 97% checkpoint 作为冻结 reference，在 500 条数据的混合 replay 上实际执行了
RECAP 优势条件模仿与 GRPO 组内相对策略更新；actor 输出经过 reference clamp。
两组参数均确认保存了 `actor` 和 `rl_config.algorithm=recap_grpo`：

| 配置 | CPU 32 局成功率 | 关节 jerk | progress MAE | 成功局平均步数 |
| --- | ---: | ---: | ---: | ---: |
| 97% reference ACT | **100%** | **0.00704** | **0.00735** | **752.8** |
| RECAP+GRPO，8 轮，选中第 4 轮，clamp 0.003 | 93.75% | 0.00743 | 0.01998 | 761.2 |
| 保守 RECAP+GRPO，2 轮，clamp 0.0015 | 96.88% | 0.00712 | 0.01350 | 746.5 |

第一组 actor_lr=`1e-6`、smoothness weight=`5`；保守组 actor_lr=`5e-7`、
smoothness weight=`10`。两组都在 CPU 上降低成功率或增大 jerk，未进入 100 局盲测，
也没有替换 97% reference。原因判断是当前 reference 已接近该任务上限，而 critic
训练 reward 仍包含明显负值（最后一轮训练 mean_reward 约为 −3.30 和 −2.33），
GRPO 组内优势主要在学习探索噪声，而不是提供足以改进接触精度的稳定长期回报信号。

### 继承旧初始化的无 DAgger 对照（不是纯 500 从零）

为了回答“不用 DAgger，只靠 500 条示教和 RL 后训练能到多少”，使用此前
300 条非 DAgger BC 权重作为初始化，在 500 条示教上继续训练 progress 条件和
12 步 chunk，再仅使用 500 条示教 replay 与 RL 自身 rollout 做 RECAP + GRPO。
该对照不使用任何 DAgger 成功轨迹、近邻纠正或脚本恢复样本；但初始权重并不是
随机初始化，因此结果不能宣称为“500 条从零训练”。

RECAP + GRPO 使用较宽松的 actor clamp 0.006、actor LR `2e-6`、smoothness
weight 2，共训练 12 轮；选择集为 seed 1000–1031，最终使用 seed 7000–7099 的
100 局 CPU 盲测：

| 无 DAgger 方案 | MPS 32 局选择集 | CPU 32 局 | CPU 100 局盲测 | jerk（100 局） | progress MAE（100 局） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 500 条纯示教 ACT reference | 18.75% | 31.25% | **38%** | **0.02240** | **0.1139** |
| RECAP+GRPO，选中第 4 轮 actor | 62.50% | 28.13% | 36% | 0.02247 | 0.1220 |
| RECAP+GRPO，single-pass actor | 37.50% | 28.13% | 36% | 0.02247 | 0.1220 |

设备差异非常明显：MPS 选择集把第 4 轮 actor 判断为明显提升，但独立 CPU 复核中
没有复现，100 局盲测反而比纯示教 ACT 低 2 个百分点。最终没有把该 actor 作为
推荐模型，也没有用盲测继续调参。

与 97% DAgger 模型相比，纯无 DAgger 路线的差距说明：500 条示教能改善监督覆盖，
但无法替代学生闭环偏离后的纠正数据。RECAP+GRPO 的组内 reward 信号在接触任务中
噪声较大，且参考策略较弱时无法稳定补出专家恢复动作；当前最有效的闭环纠错仍是
阶段感知近邻加脚本 IK 连续恢复 DAgger。

### 严格 pure-500：ACT → GRPO → RECAP

上面的对照使用了 300 条非 DAgger BC 初始化，因此不能回答“只从 500 条从零训练”
的问题。严格对照现在按以下协议重新完成：

1. 随机初始化 ACT，仅用 500 条示教训练 8 个 epoch（K=12、执行 12 步、
   progress + 阶段 one-hot），不加载旧 checkpoint；
2. 随机初始化并仅在该 500 条数据上训练 5 个 epoch progress head；
3. 以 pure-500 ACT 作冻结 reference，第一阶段仅训练 GRPO（关闭 RECAP）；
4. 第二阶段从第一阶段选中的 GRPO actor 初始化，仅训练 RECAP（关闭 GRPO）；
5. 全程不使用 DAgger、近邻纠正或脚本恢复样本。

pure-500 ACT 的 8 轮训练将 `raw_l1` 从 0.02717 降到 0.00611；GRPO 阶段选中
第 4 轮，RECAP 阶段也选中第 4 轮。CPU 100 局结果使用 seed 7000–7099：

| pure-500 顺序路线 | CPU 32 局选择集 | CPU 100 局盲测 | jerk（100 局） | progress MAE（100 局） |
| --- | ---: | ---: | ---: | ---: |
| pure-500 ACT | 34.38% | 41% | 0.03084 | 0.1094 |
| ACT → GRPO | 40.63% | 41% | 0.03178 | 0.0730 |
| ACT → GRPO → RECAP clamped | **56.25%** | **53%** | **0.02771** | **0.0983** |
| ACT → GRPO → RECAP single-pass | 50.00% | **53%** | 0.02798 | 0.0938 |

GRPO 在 CPU 32 局上把模式从 34.38% 提升到 40.63%，但 100 局盲测成功率仍与
BC 同为 41%；主要改善是 progress MAE（0.1094→0.0730）。随后 RECAP 把 32 局
提高到 56.25%，100 局提高到 53%，并相比 BC 降低 jerk。虽然顺序 RL 有真实增益，
但仍远低于含闭环专家纠正的 DAgger 路线（97%）。MPS 选择集曾给出 RECAP
87.5%，CPU 盲测未复现，因此不采用 MPS 数字作最终结论。

### 随机背景 + 腕部相机图像增强

为了降低策略对固定棋盘背景、固定照度和固定像素位置的依赖，重新采集了一版
500 条示教：

- 每个 episode 从 6 种低饱和背景色中独立选择一种，颜色避开红/绿/蓝方块；
- 共 500 episodes、407,717 帧、40 Hz，500/500 成功、1500/1500 夹取对齐；
- 与原数据集相同的随机槽位、抖动和 yaw 范围，但不混入旧的固定背景数据。

从随机初始化训练 8 个 epoch 的 12 步 ACT，训练阶段开启腕部图像增强：

- 几何：±6° 旋转、±3.5% 平移、0.94–1.06 缩放；
- 光照：亮度/对比度 ±15%、饱和度 ±12%、gamma ±8%；
- 退化：25% 概率轻微模糊、30% 概率高斯噪声；
- 验证和推理使用未增强图像；checkpoint 保存完整增强配置。

增强模型训练后 `raw_l1=0.00698`；固定背景无增强版本为 0.00611。视觉扰动带来
轻微监督误差上升，但闭环结果在随机背景分布上显著改善：

| 模型 / 评估背景 | CPU 32 局 | CPU 100 局盲测 | jerk（100 局） | progress MAE（100 局） |
| --- | ---: | ---: | ---: | ---: |
| 旧 pure-500 ACT，原固定背景 | 34.38% | 41% | 0.03084 | 0.1094 |
| 旧 pure-500 ACT，随机背景 | 0% | 0% | 0.12342 | 0.3256 |
| **新增强 ACT，随机背景** | **68.75%** | **63%** | **0.01188** | **0.0780** |
| 新增强 ACT，原固定棋盘背景 | 0% | 未测 | — | — |

新模型只从随机背景和增强图像学习，随机背景盲测从旧模型的 0% 提升到 **63%**。
它没有学到原始棋盘纹理：固定原背景评估为 0/32，说明当前两种背景分布几乎没有
重叠。若部署要同时覆盖原始棋盘和新背景，下一版应把原始棋盘纹理作为一个显式背景
模式加入随机分布，而不是只用纯色背景替换纹理。

随机背景模型 checkpoint：
`results/franka/stack_contact_500_random_bg/bc_aug8/checkpoint.pt`。

### 增强 ACT 接入顺序 GRPO → RECAP

以随机背景 + 图像增强的 pure-500 ACT 为冻结 reference，按同样顺序训练：
第一阶段关闭 RECAP、仅 GRPO；第二阶段从 GRPO actor 初始化、关闭 GRPO、仅
RECAP。RL 向量环境中每个并行 worker 使用独立 MuJoCo model 和腕部 renderer，
确保 4 个环境的背景颜色不会互相覆盖；全程不使用 DAgger。

训练设备 32 局选择集和 CPU 100 局随机背景盲测如下：

| 方案 | MPS 32 局 | CPU 32 局 | CPU 100 局盲测 | jerk（100 局） | progress MAE（100 局） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 增强 ACT reference | 68.75% | 68.75% | **63%** | **0.01188** | **0.0780** |
| ACT → GRPO | **87.50%** | 65.63% | 56% | 0.01293 | 0.0957 |
| ACT → GRPO → RECAP clamped | **87.50%** | 53.13% | 56% | 0.01304 | 0.1367 |
| ACT → GRPO → RECAP single-pass | 62.50% | 62.50% | 58% | 0.01295 | 0.1287 |

MPS 选择集再次明显高估收益：GRPO 和 RECAP 在 MPS 上达到 87.5%，但 CPU 盲测
都低于未做 RL 的增强 ACT。GRPO 在 MPS 上 jerk 有改善，但 CPU 盲测成功率和
jerk 都下降；RECAP 也没有恢复成功率。因此随机背景场景继续推荐 `bc_aug8`，
不采用这两个 RL actor。

### 纯步数奖励：去掉 jerk / 加速度 / progress 项

为验证“只优化最短时间”是否更好，在相同增强 ACT reference 和随机背景上设置：

- `reward_time=1.0`，每控制步固定成本；
- `success_bonus=2000`，成功必须优先于快速失败；
- `reward_jerk=0`、`reward_qacc=0`、`reward_qvel=0`、`reward_progress=0`；
- actor smoothness loss 为 0，行为先验权重降到 0.1，只保留结构稳定性。

等价的目标是：成功时最大化 `2000 - 步数`，不再显式奖励平滑。

第一次使用 `group_rollout_chunks=2` 时，每个 GRPO 候选只观察 24 步；候选都没有
成功，时间成本完全相同，组内 advantage 为 0，因此不能检验时间目标。随后把候选
完整 rollout 扩到 100 个 chunk（1200 步），使成功与否和完成步数进入组内 reward。
结果如下：

| 纯时间奖励方案 | MPS 32 局 | 成功局平均步数（MPS） | CPU 32 局 | 成功局平均步数（CPU） | jerk（CPU） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 增强 ACT reference | 68.75% | 813.0 | **68.75%** | **804.0** | **0.01126** |
| GRPO，完整 episode 组 rollout | 87.50% | 824.7 | 68.75% | 804.0 | 0.01126 |
| GRPO → RECAP clamped | 75.00% | 812.3 | 56.25% | 815.3 | 0.01336 |
| GRPO → RECAP single-pass | 50.00% | 796.6 | 56.25% | 802.0 | 0.01305 |

去掉 jerk 平滑后没有得到更短轨迹：CPU 32 局中没有超过 reference，RECAP actor 的
成功率和 jerk 都明显变差。训练过程中曾在后续 MPS 中间轮观察到“成功率下降、成功
轨迹缩短到约 766 步”的权衡，但 CPU 复核没有复现稳定速度收益。原因是纯时间与稀疏
成功奖励缺少过程信号，GRPO 完整 episode 的组内优势仍很弱；RECAP 对 critic 和
rollout 数量要求更高，10 轮不足以形成稳定提速。

因此当前推荐不变：

- 随机背景分布：使用随机背景 + 图像增强的 `bc_aug8`（63% 盲测）；
- 原始固定背景分布：使用 97% 的连续恢复 DAgger 模型；
- 纯步数 RL actor 仅保留为负结果检查点。

### 可观测双视角、监督 ProgressHead 与修正 500 条

前述实验的 `observation.environment_state` 含三个方块的精确 xyz 与 yaw，是只能
在仿真中读取的特权信息。修正数据协议将其删除，环境状态严格缩减为 7 维：

- `gripper_x/y/z`；
- 已知堆叠目标 `stack_x/y/z`；
- `grasped` 仿真抓取标志。

同时增加一台固定的正面斜视 `third_person` 相机，与原有腕部相机组成双视觉输入。
两条图像均为 128×128；为了适配 24 GB 统一内存，训练 loader 会在不修改原数据
的前提下缩放到 64×64。

ProgressHead 是一个独立监督网络，输入 8 维机器人状态和两张相机图，输出经过
Sigmoid 的 0–1 完成度。监督真值可在数据采集中指定，本次采用
`0 / 0.3 / 0.6 / 1.0` 对应绿块落位、红块叠上、蓝块叠上和完成。损失为 MSE 加
0.1×BCE，并同步使用双相机几何/光度增强。推理时 ProgressHead 先输出预测值，再与
阶段 one-hot 一起条件化 ACT/RECAP actor；训练 Critic 仍可读取仿真 progress，
这是只在训练中存在的特权信息。

重新从 seed 0–499 采集 8 个分片，合并后为 500 episodes、407,717 帧、40 Hz：

- 500/500 episode 完成三块堆叠，0 丢弃；
- 1,500/1,500 次抓取满足 yaw 对齐，最大误差 0.00064 rad；
- 腕部与第三视角视频键均存在；
- 环境状态为 7 维，字段名中不存在任何 `green/red/blue_box_x/y/z/yaw`。

训练沿用 K=12、执行 12 步、随机背景和双视角图像增强。ProgressHead 先训练 5 个
epoch，训练集 MAE 为 0.00108；随后冻结 ProgressHead，并以其预测 progress
条件化 ACT BC，避免训练期输入人工标签、推理期却输入预测值的分布不一致。ACT
BC 8 个 epoch 的 `raw_l1` 从 0.02763 降到 0.00966。

以该 ACT 为冻结 reference，先做 12 轮 group-size 4 的 GRPO；再从选中的 GRPO
actor 初始化，做 10 轮 RECAP。三份 checkpoint 在相同 CPU seed 7000–7099 上各
盲测 100 局：

| 修正后路线 | CPU 100 局成功率 | 平均步数 | command jerk | joint command jerk | progress MAE | final progress |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ACT BC | 15% | 1138.6 | 0.2478 | 0.04034 | 0.0933 | 0.260 |
| ACT → GRPO clamped | 11% | 1154.4 | 0.2656 | 0.04043 | 0.0968 | 0.181 |
| ACT → GRPO single-pass | 12% | 1150.5 | 0.2618 | 0.03970 | 0.0984 | 0.201 |
| **ACT → GRPO → RECAP clamped** | **34%** | **1059.5** | **0.2063** | 0.03435 | **0.0682** | 0.401 |
| ACT → GRPO → RECAP single-pass | 33% | 1063.7 | 0.2028 | 0.03544 | 0.0908 | 0.426 |

结论：

1. 去掉精确方块 xyz/yaw 后，ACT BC 从旧特权数据的 63% 降到 15%，不能把两个
   数字直接比较；这说明视觉与可观测状态仍不足以替代完整几何信息。
2. 单独 GRPO 没有在 CPU 盲测中改善 ACT，成功率降为 11%；随后接 RECAP 才把
   成功率提高到 34%，同时降低平均步数、command jerk 与 progress MAE。
3. RECAP clamped 与 single-pass 成功率只差 1 个百分点，说明部署可省去冻结 BC
   参考前向；single-pass 的 progress MAE 较差，若进度判断重要则保留 clamped。
4. MPS 选择集曾把 RECAP 中间轮评为 50%，CPU 100 局为 34%，继续沿用 CPU 盲测
   作为结论口径。
5. `grasped` 仍是仿真标志；真机版本需要由夹爪位置/接触力或视觉估计替代。

结果文件位于
`results/franka/stack_contact_500_observable_bg_dual/`：`act_bc/`、`act_grpo/`、
`act_grpo_recap/` 下分别有 `checkpoint.pt`、训练 `metrics.json` 和
`eval_cpu_100_seed7000*.json`。

### 可视化腕部相机

原生 MuJoCo viewer 右下角显示实时腕部相机画中画，默认 **320×320**，直接显示策略
实际使用的同机位画面；`--wrist-view-size` 可调整尺寸，设为 `0` 可关闭。
策略/回合/步数、actual/predicted progress、抓取与成功状态分别位于左上、右上、
左下角，不再叠加覆盖。`--viewer-camera wrist` 可把主窗口切到腕部相机。

### 服务器端 128×128 复训

在 `10.8.1.106`（主机 `gpu`、用户 `xingchen`）的 RTX 6000 Ada GPU 3 上使用
LeRobot 0.7、PyTorch 2.15 CUDA 13.2 和 MuJoCo EGL 无头渲染重新训练，输入保持
完整 128×128，不再缩放到 64×64：

- 代码目录：`/home/xingchen/ACT-RL`；
- LeRobot 目录：`/home/xingchen/lerobot-v0.7`；
- 500 条双视角数据暂存：`/home/xingchen/ACT-RL/data/franka/stack_contact_500_observable_bg_dual`；
- 预期 NAS 目录：`/mnt/isa_control`，但服务器采集时该 CIFS 卷已 100% 满，
  4 KB 写入返回 `No space left on device`，因此未删除任何已有数据，先使用本地盘。

双视角 128×128 训练将图像增强移到 GPU 执行，ACT BC 平均约 2.4 分钟/epoch。
8 epochs 最终 raw L1 为 0.008516，ProgressHead 数据集 MAE 为 0.00269。服务器上
32 局 GPU 选择集结果如下：

| 服务器 128×128 路线 | 32 局成功率 | 平均步数 | command jerk | progress MAE |
| --- | ---: | ---: | ---: | ---: |
| ACT BC | **75.00%** | **865.1** | 0.1043 | **0.00819** |
| ACT → GRPO（选择 Iteration 0） | **75.00%** | **865.1** | 0.1043 | **0.00819** |
| ACT → GRPO → RECAP（选择 Iteration 0） | **75.00%** | **865.1** | 0.1043 | **0.00819** |

GRPO 和 RECAP 的末轮 actor 分别退化到 46.88% 和 53.13%，选择器均保留训练初始
actor（Iteration 0）。与 64×64 的 15% 基线相比，128×128 显著提高了强基线的
成功率；当 BC 已达到 75% 时，当前 GRPO/RECAP 超参没有带来额外增益，不能把
强视觉基线上的 RL 结果外推到弱基线。

随后保持其余超参不变，将 GRPO 从 12 轮延长到 48 轮复测。48 轮 GRPO 用时
1,619.9 秒、收集 310 个训练 episode；末轮 actor 为 50%，选择器仍保留
Iteration 0。第 28 轮候选达到 75% 并把 command jerk 降至 0.0725，但平均步数
875.5、progress MAE 0.0151 均差于 baseline 的 865.1 与 0.00819，因此综合
selection score 仍未超过 baseline。说明单纯延长 GRPO 迭代没有解决 128×128
强基线上的奖励噪声和优化方向问题。

### GRPO 信用分配与稳定化修复

针对离线分析发现的 5 个问题，训练栈做了以下修改：

1. GRPO 强制 `group_rollout_chunks=1`。旧实现执行两段 chunk、累加两段 reward，
   却只对第一段计算 log-prob；现在 reward 与被更新动作严格一致。
2. 奖励改为折扣势函数 progress shaping，并将默认成本降为
   `time=0.005 / jerk=0.02 / qacc=0.0002`，阶段 progress 权重 5、成功奖励 50；
   同时逐项记录 time/jerk/motion/progress/success reward，用于验证组内方差来源。
3. 正优势分支直接使用归一化 trust-region loss 到冻结 reference，而非只约束
   neutral 分支；追加默认关闭的 `--grpo-task-signal-gate` 诊断开关。
4. 默认 joint/gripper std 降至 0.001/0.005，并按夹爪开度状态化缩放：夹爪接近
   闭合时 joint noise 降至 50%、gripper noise 降至 25%。
5. Critic 的 progress 输入与 actor 统一为 ProgressHead 预测值，不再由 actor 看
   预测值、Critic 看仿真真值。

128×128 稳定版 GRPO 从 75% ACT 出发训练 24 轮，冻结 ACT 主干、只适配
advantage embedding，max deviation 收紧到 joint 0.003、gripper 0.04，
behavior weight 2、actor LR `1e-5`。训练 rollout 平均成功率提升到约 40.5%，
最高 43.2%；选择器保留第 12 轮 actor：

| 稳定版 GRPO | 成功率 | 平均步数 | command jerk | joint command jerk | progress MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| ACT baseline | 75.00% | 865.1 | 0.1043 | 0.01640 | 0.00819 |
| 稳定版 GRPO clamped（Iteration 12） | **87.50%** | **818.0** | **0.0953** | **0.01519** | **0.00541** |
| 稳定版 GRPO single-pass | 59.38% | 939.3 | 0.1122 | 0.01789 | 0.03987 |

独立 task-signal gate 12 轮实验则因单-chunk 组几乎没有 progress/success 方差，
`grpo_policy_loss` 约 `1e-4`，actor 几乎不更新，最终回退 baseline 75%。这说明
严格门控能避免噪声更新，但需要后续把 GRPO 分组采样改为覆盖更多任务阶段，
才能同时满足“有任务信号”和“有足够更新样本”。

稳定版 checkpoint：
`/home/xingchen/ACT-RL/results/franka/stack_contact_500_observable_bg_dual_128/act_grpo_stabilized_24/checkpoint.pt`。

### 全 episode 分组 GRPO

为彻底解决单-chunk 组缺少任务事件的问题，新增
`--grpo-full-episode-groups`：每个组内候选从同一环境快照运行到成功或超时，
用整局 return 做组内归一化，候选轨迹上的每个 chunk 都使用该回报参与更新。
训练中还记录每轮完整轨迹 chunk 数、组内成功率、progress/success 方差占比
以及 active group 比例。

从 75% ACT 基线训练 12 轮，冻结主干、group size 4、状态噪声与平衡奖励保持
稳定版配置。第 4 轮 actor 被选择：

| 全 episode GRPO | 成功率 | 平均步数 | command jerk | joint command jerk | progress MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| ACT baseline | 75.00% | 865.1 | 0.1043 | 0.01640 | 0.00819 |
| 全 episode GRPO clamped（Iteration 4） | **87.50%** | 820.8 | 0.1009 | 0.01517 | 0.02737 |
| 全 episode GRPO single-pass | 56.25% | 953.0 | 0.1177 | 0.01834 | 0.04708 |

诊断指标相较单-chunk 方案明显改善：

- 平均每个组内候选成功率为 28.1%；
- 平均每轮覆盖 713 个完整轨迹 chunk；
- progress/success 任务信号方差占比平均 18.9%，最高 41.1%；
- 任务信号活跃组比例平均 50%，活跃组内部任务信号占比平均 35.8%；
- `grpo_policy_loss` 平均 0.103，actor 获得持续有效更新。

全 episode 方案与稳定版 24 轮都达到 87.5%，证明长程信用分配和任务回报进入
策略梯度。综合选择分数仍以稳定版 Iteration 12 略优（818 步、progress MAE
0.0054）。全 episode 模式计算成本也更高，12 轮约 12 分钟 rollout，而单-chunk
24 轮约 13 分钟。

checkpoint 位于
`/home/xingchen/ACT-RL/results/franka/stack_contact_500_observable_bg_dual_128/`。

## 9. 复现

```bash
cd /Users/xingchenli/Documents/dev/ACT-RL

# 新增 seed 300–499 分片（每片 25 条），随后合并 500 条
for seed in 300 325 350 375 400 425 450 475; do
  KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 \
    uv run --offline --project ../lerobot-v0.7 --with mujoco \
    python scripts/record_franka_stack_lerobot.py \
    --episodes 25 --seed "$seed" --image-size 128 \
    --randomize --randomize-yaw --grasp-mode contact \
    --output "results/franka/stack_contact_500_parts/shard_${seed}/dataset" \
    --repo-id local/franka_stack_wrist
done

python scripts/merge_franka_stack_datasets.py \
  --sources results/franka/stack_contact_300/dataset \
            results/franka/stack_contact_500_parts/shard_*/dataset \
  --output results/franka/stack_contact_500/dataset \
  --repo-id local/franka_stack_contact_500 \
  --source-repo-id local/franka_stack_wrist

# 在统一 CPU 种子集上评估推荐 checkpoint
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 \
uv run --offline --project ../lerobot-v0.7 --with mujoco \
  python scripts/evaluate_franka_stack_lerobot_rl.py \
  --checkpoint results/franka/stack_contact_500/chunk12_dagger_round2_new/checkpoint.pt \
  --policies act --episodes 100 --seed 7000 --device cpu \
  --exec-steps 12 \
  --output results/franka/stack_contact_500/chunk12_dagger_round2_new/eval_cpu_100_seed7000.json

# 在 MuJoCo 窗口中查看推理
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 \
uv run --offline --project ../lerobot-v0.7 --with mujoco \
  mjpython scripts/view_franka_stack_lerobot_rl.py \
  --checkpoint results/franka/stack_contact_500/chunk12_dagger_round2_new/checkpoint.pt \
  --policy act --episodes 3
```

主要结果：

- `results/franka/stack_contact_300/dataset/meta/info.json`
- `results/franka/stack_contact_300/bc_continue6/eval_cpu_8.json`
- `results/franka/stack_contact_300/dagger_failed_only/eval_cpu_8.json`
- `results/franka/stack_contact_300/rl_smooth/benchmark_results.json`
- `results/franka/stack_contact_300/rl_smooth/bc_eval_16.json`
- `results/franka/stack_contact_300/rl_smooth_strong/eval_16.json`
- `results/franka/stack_contact_300/rl_smooth_strong/checkpoint.pt`
- `results/franka/stack_contact_300/progress_dagger_recovery_v2/eval_cpu_16.json`
- `results/franka/stack_contact_300/chunk12_recovery_dagger/eval_cpu_32.json`
- `results/franka/stack_contact_300/chunk12_recovery_dagger/checkpoint.pt`
- `results/franka/stack_contact_500/dataset/meta/info.json`
- `results/franka/stack_contact_500/chunk12_continue2/eval_cpu_100_seed5000.json`
- `results/franka/stack_contact_500/chunk12_dagger/eval_cpu_100_seed7000.json`
- `results/franka/stack_contact_500/chunk12_dagger_round2_new/eval_cpu_100_seed7000.json`
- `results/franka/stack_contact_500/chunk12_dagger_round2_new/checkpoint.pt`
- `results/franka/stack_contact_500/rl_recap_grpo/eval_cpu_32.json`
- `results/franka/stack_contact_500/rl_recap_grpo_conservative/eval_cpu_32.json`
- `results/franka/stack_contact_500/no_dagger_500_bc4/eval_cpu_32.json`
- `results/franka/stack_contact_500/no_dagger_500_recap_grpo/eval_cpu_100_seed7000.json`
- `results/franka/stack_contact_500/pure500_act_bc8/eval_cpu_100_seed7000.json`
- `results/franka/stack_contact_500/pure500_grpo/eval_cpu_100_seed7000.json`
- `results/franka/stack_contact_500/pure500_grpo_recap/eval_cpu_100_seed7000.json`
- `results/franka/stack_contact_500_random_bg/dataset/meta/info.json`
- `results/franka/stack_contact_500_random_bg/bc_aug8/eval_cpu_32_random_bg.json`
- `results/franka/stack_contact_500_random_bg/bc_aug8/eval_cpu_100_random_bg_seed7000.json`
- `results/franka/stack_contact_500_random_bg/bc_aug8/checkpoint.pt`
- `results/franka/stack_contact_500_random_bg/grpo/eval_cpu_100_random_bg_seed7000.json`
- `results/franka/stack_contact_500_random_bg/grpo_recap/eval_cpu_100_random_bg_seed7000.json`
- `results/franka/stack_contact_500_random_bg/grpo_time_only_full/eval_cpu_32.json`
- `results/franka/stack_contact_500_random_bg/grpo_time_only_full_recap/eval_cpu_32.json`
