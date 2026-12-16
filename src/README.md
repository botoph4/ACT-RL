# 代码模块规划

当前模块按研究任务逐步实现，脚本入口统一放在仓库的 `scripts/` 目录。

## 当前已实现

- `env.py` / `franka_pick_env.py`：二维质点与 Franka MuJoCo 环境、演示生成、Franka 向量化环境；
- `act_model.py`：ACT CVAE 与 progress 头；
- `rl.py`：chunk-level PPO，actor 与环境可插拔（默认仍为二维质点）；
- `recap_grpo.py`：RECAP 价值/优势条件策略、混合回放与 GRPO 组相对更新；
- `lerobot_act.py`：LeRobot 0.7 ACT 的配置、BC 训练、冻结行为先验与 PPO chunk actor。
- `franka_stack_env.py` / `franka_stack_demos.py`：Franka 三色方块环境、运行时腕部相机注入、完整绿→红→蓝示教；
- `lerobot_stack_act.py`：LeRobot 0.7 数据加载、图像条件 ACT、progress 头、受限 chunk actor；
- `stack_rl.py`：三色方块腕部图像向量环境、长时域 GAE 与 chunk-level PPO；
- `stack_recap_grpo.py`：图像感知 RECAP replay、优势条件化更新与同快照 GRPO 组更新；
- `lerobot_stack_eval.py`：统一策略评估、指标计算与 checkpoint 加载。

## 后续可拆分模块

```text
src/
  dataset.py          # 遥操轨迹对齐、切 chunk、进度标注
  normalization.py    # 动作/状态归一化，与部署端一致
  act_model.py        # baseline ACT：encoder + transformer + decoder
  progress_head.py    # 0-1 完成度辅助头
  chunk_mdp.py        # c 步合并为一次决策，奖励与 GAE 聚合
  actor_critic.py     # chunk-level actor/critic，去掉 CVAE latent
  losses.py           # ACT loss、progress loss、PPO+KL loss
  recap_grpo.py       # RECAP advantage conditioning + GRPO group update
  reward.py           # 平滑、速度、安全奖励
  task_state_machine.py # 基于 progress 的子任务串联
  inference.py        # 动作队列、异步推理、temporal ensemble
```

## 最小接口草案

```python
@dataclass
class Observation:
    images: dict[str, Tensor]          # front, wrist
    state: Tensor                      # [state_dim]
    subtask_prompt: str | None

@dataclass
class PolicyOutput:
    action_chunk: Tensor               # [chunk_size, action_dim]
    progress: float                    # 0..1

class ACTRLPolicy:
    def forward(self, obs: Observation) -> PolicyOutput: ...

class ChunkMDP:
    def roll_chunk(self, actions: Tensor) -> tuple[float, Observation]: ...

class ProgressSwitcher:
    def should_advance(self, progress: float, elapsed: float) -> bool: ...
```

## 实现顺序

1. `normalization.py` 与 `dataset.py`，保证数据可回放；
2. `act_model.py`，复现 baseline；
3. `progress_head.py`，先做监督回归；
4. `chunk_mdp.py` 与 `reward.py`；
5. `actor_critic.py` 与 `losses.py`；
6. `recap_grpo.py`，先用 RECAP 建立价值和优势条件，再对可计算 log-prob 的动作头做 GRPO；
7. `inference.py` 与 `task_state_machine.py`。

## 注意

- 部署时只导出 Actor 与 progress head，不导出 Critic；
- 推理优先输出动作均值，不做高斯采样；
- GRPO 必须从同一环境快照采样候选；不同初始状态不能直接放进同一组；
- 纯确定性 ACT 解码器没有可用的策略概率比，只应使用 RECAP 或监督式优势加权；
- 平滑与速度指标需要在同一日志流中记录，便于事后定位失败来源。
