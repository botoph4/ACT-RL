"""Evaluation helpers for the LeRobot 0.7 wrist-camera stacking ACT-RL model."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler
from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

from .franka_stack_env import (
    FrankaStackEnv,
    StackConfig,
    ThirdPersonCameraRenderer,
    WristCameraRenderer,
    load_stack_model,
)
from .lerobot_stack_act import (
    ACTION_DIM,
    CHUNK,
    EXEC,
    IMAGE_KEY,
    PROGRESS_KEY,
    ROBOT_STATE_DIM,
    THIRD_PERSON_IMAGE_KEY,
    LeRobotWristChunkActor,
    WristProgressHead,
    build_stack_act_config,
    make_reference_mean,
    raw_obs_to_policy_batch,
    scale_actions,
    unscale_actions,
)
from .stack_chunk_controller import (
    ChunkExecutionConfig,
    ChunkedActionController,
)
from .stack_referee import SequentialRefereeGate


@torch.inference_mode()
def evaluate_policy(
    mean_fn,
    progress_head,
    *,
    config: StackConfig,
    image_size: int,
    device: str,
    n_episodes: int,
    seed: int = 1000,
    exec_steps: int | None = None,
    chunk_size: int | None = None,
    temporal_ensemble_coeff: float | None = None,
    overlap_steps: int = 4,
    joint_smoothing_alpha: float = 1.0,
    prefix_conditioning: bool = False,
    condition_on_progress: bool = False,
    use_third_person: bool = False,
    visual_progress_condition: bool = False,
    referee=None,
    referee_stop_threshold: float = 0.99,
    referee_confirm_updates: int = 5,
    stop_on_referee: bool = False,
    contact_referee=None,
    contact_window: int = 16,
) -> dict[str, float]:
    """Run deterministic chunked inference and collect task/smoothness metrics."""
    if n_episodes < 1:
        return {}

    model = load_stack_model()
    n_chunk = CHUNK if chunk_size is None else int(chunk_size)
    n_exec = EXEC if exec_steps is None else int(exec_steps)
    if n_chunk < 1:
        raise ValueError(f"chunk_size must be positive, got {n_chunk}")
    if n_exec < 1 or n_exec > n_chunk:
        raise ValueError(
            f"exec_steps must be in [1, {n_chunk}], got {n_exec}"
        )
    successes = 0
    steps_all: list[int] = []
    success_steps: list[int] = []
    cmd_vels: list[float] = []
    cmd_accs: list[float] = []
    cmd_jerks: list[float] = []
    joint_cmd_vels: list[float] = []
    joint_cmd_accs: list[float] = []
    joint_cmd_jerks: list[float] = []
    qvels: list[float] = []
    qaccs: list[float] = []
    max_qvels: list[float] = []
    progress_errors: list[float] = []
    final_progress: list[float] = []
    grasp_errors: list[float] = []
    grasp_attempts = 0
    aligned_grasps = 0
    wall_time_total = 0.0
    steps_total = 0
    referee_stops = 0
    referee_stop_steps: list[int] = []
    referee_true_successes = 0

    for i in range(n_episodes):
        # A fresh renderer per episode prevents MuJoCo's internal offscreen
        # state from leaking across resets and making repeated seeds diverge.
        renderer = WristCameraRenderer(model, size=image_size)
        third_person_renderer = (
            ThirdPersonCameraRenderer(model, size=image_size)
            if use_third_person
            else None
        )
        try:
            env = FrankaStackEnv(config, seed=seed + i, model=model)
            obs = env.reset(seed=seed + i)
            wrench_history = deque(
                [env.gripper_wrench().copy()]
                * int(contact_window),
                maxlen=int(contact_window),
            )
            done = False
            steps = 0
            cmd_vel_sum = cmd_acc_sum = cmd_jerk_sum = 0.0
            joint_cmd_vel_sum = joint_cmd_acc_sum = joint_cmd_jerk_sum = 0.0
            qvel_sum = qacc_sum = max_qvel = 0.0
            progress_sum = 0.0
            progress_count = 0
            referee_gate = (
                SequentialRefereeGate(
                    confirm_updates=referee_confirm_updates,
                    completion_threshold=referee_stop_threshold,
                )
                if referee is not None
                else None
            )
            stopped_by_referee = False
            ensembler = (
                ACTTemporalEnsembler(
                    float(temporal_ensemble_coeff),
                    n_chunk,
                )
                if temporal_ensemble_coeff is not None
                else None
            )
            controller = (
                None
                if ensembler is not None
                else ChunkedActionController(
                    ChunkExecutionConfig(
                        chunk_size=n_chunk,
                        exec_horizon=n_exec,
                        overlap_steps=int(overlap_steps),
                        joint_smoothing_alpha=float(joint_smoothing_alpha),
                    ),
                    initial_action=obs[:ROBOT_STATE_DIM],
                )
            )
            n_steps_per_prediction = 1 if ensembler is not None else n_exec
            started = time.perf_counter()

            while steps < config.max_steps and (
                referee is not None or not done
            ):
                rgb = renderer.render(env.data)
                image = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
                robot_state = obs[:ROBOT_STATE_DIM]
                contact_probability = 0.0
                lift_ready_probability = 0.0
                if contact_referee is not None:
                    wrench_window = torch.from_numpy(
                        np.asarray(wrench_history, dtype=np.float32)
                    ).unsqueeze(0).to(
                        next(contact_referee.parameters()).device
                    )
                    prediction = contact_referee.predict(wrench_window)
                    contact_probability = float(
                        prediction.contact_probability[0].item()
                    )
                    lift_ready_probability = float(
                        prediction.lift_ready_probability[0].item()
                    )
                    robot_state = np.concatenate(
                        [
                            robot_state,
                            np.asarray(
                                [
                                    float(contact_probability >= 0.5),
                                    float(lift_ready_probability >= 0.5),
                                ],
                                dtype=np.float32,
                            ),
                        ]
                    )
                raw_obs = {
                    OBS_STATE: torch.from_numpy(robot_state).float().unsqueeze(0),
                    OBS_ENV_STATE: torch.from_numpy(obs[ROBOT_STATE_DIM:])
                    .float()
                    .unsqueeze(0),
                    IMAGE_KEY: image,
                }
                if third_person_renderer is not None:
                    third_rgb = third_person_renderer.render(env.data)
                    raw_obs[THIRD_PERSON_IMAGE_KEY] = (
                        torch.from_numpy(third_rgb.transpose(2, 0, 1))
                        .float()
                        .unsqueeze(0)
                        / 255.0
                    )
                head_obs = {
                    key: value.to(device) for key, value in raw_obs.items()
                }
                if referee is not None:
                    assert referee_gate is not None
                    referee_prediction = referee.predict(head_obs)
                    gate_state = referee_gate.update(referee_prediction)
                    pred_progress = gate_state.score
                    if stop_on_referee and gate_state.complete:
                        stopped_by_referee = True
                        break
                else:
                    pred_progress = float(progress_head(head_obs).item())
                progress_for_policy = (
                    pred_progress
                    if referee is not None or visual_progress_condition
                    else float(env.progress())
                )
                raw_obs[PROGRESS_KEY] = torch.tensor(
                    [[progress_for_policy]],
                    dtype=torch.float32,
                )
                policy_batch = raw_obs_to_policy_batch(
                    raw_obs,
                    device=device,
                    condition_on_progress=condition_on_progress,
                )
                if ensembler is not None:
                    predicted = mean_fn(policy_batch)
                    action_scaled = ensembler.update(predicted)
                    chunk_raw = (
                        unscale_actions(action_scaled).cpu().numpy()
                    )
                else:
                    assert controller is not None
                    prefix_raw, prefix_len = controller.prefix_for_prediction(
                        use_prefix_conditioning=prefix_conditioning,
                    )
                    if prefix_len > 0:
                        prefix_scaled = scale_actions(
                            torch.from_numpy(prefix_raw).float()
                        ).to(device).unsqueeze(0)
                        predicted = mean_fn(
                            policy_batch,
                            prefix=prefix_scaled,
                            prefix_len=prefix_len,
                        )
                    else:
                        predicted = mean_fn(policy_batch)
                    predicted_raw = (
                        unscale_actions(predicted[0, :n_chunk])
                        .cpu()
                        .numpy()
                    )
                    controller.commit_prediction(predicted_raw)
                    chunk_raw = None

                progress_sum += abs(pred_progress - env.progress())
                progress_count += 1

                for k in range(n_steps_per_prediction):
                    if steps >= config.max_steps or (
                        referee is None and done
                    ):
                        break
                    action = (
                        chunk_raw[k]
                        if chunk_raw is not None
                        else controller.pop_action()
                    )
                    obs, _, done, info = env.step(action)
                    wrench_history.append(env.gripper_wrench().copy())
                    steps += 1
                    cmd_vel_sum += float(info["command_vel_norm"])
                    cmd_acc_sum += float(info["command_acc_norm"])
                    cmd_jerk_sum += float(info["command_jerk_norm"])
                    joint_cmd_vel_sum += float(info["joint_command_vel_norm"])
                    joint_cmd_acc_sum += float(info["joint_command_acc_norm"])
                    joint_cmd_jerk_sum += float(info["joint_command_jerk_norm"])
                    qvel_sum += float(info["qvel_norm"])
                    qacc_sum += float(info["qacc_norm"])
                    max_qvel = max(max_qvel, float(info["qvel_norm"]))
                    if info.get("grasp_event"):
                        grasp_attempts += 1
                        aligned_grasps += int(bool(info.get("grasp_aligned")))
                        grasp_errors.append(
                            float(info.get("grasp_yaw_error_rad", 0.0))
                        )

            elapsed = time.perf_counter() - started
            wall_time_total += elapsed
            steps_total += steps
            ok = env.success()
            successes += int(ok)
            if referee is not None:
                referee_stops += int(stopped_by_referee)
                if stopped_by_referee:
                    referee_stop_steps.append(steps)
                    referee_true_successes += int(ok)
            steps_all.append(steps)
            if ok:
                success_steps.append(steps)
            cmd_vels.append(cmd_vel_sum / max(1, steps))
            cmd_accs.append(cmd_acc_sum / max(1, steps))
            cmd_jerks.append(cmd_jerk_sum / max(1, steps))
            joint_cmd_vels.append(joint_cmd_vel_sum / max(1, steps))
            joint_cmd_accs.append(joint_cmd_acc_sum / max(1, steps))
            joint_cmd_jerks.append(joint_cmd_jerk_sum / max(1, steps))
            qvels.append(qvel_sum / max(1, steps))
            qaccs.append(qacc_sum / max(1, steps))
            max_qvels.append(max_qvel)
            progress_errors.append(progress_sum / max(1, progress_count))
            final_progress.append(env.progress())
        finally:
            renderer.close()
            if third_person_renderer is not None:
                third_person_renderer.close()

    result = {
        "success_rate": successes / n_episodes,
        "mean_steps": float(np.mean(steps_all)),
        "mean_success_steps": float(np.mean(success_steps)) if success_steps else float("nan"),
        "mean_command_vel": float(np.mean(cmd_vels)),
        "mean_command_acc": float(np.mean(cmd_accs)),
        "mean_command_jerk": float(np.mean(cmd_jerks)),
        "mean_joint_command_vel": float(np.mean(joint_cmd_vels)),
        "mean_joint_command_acc": float(np.mean(joint_cmd_accs)),
        "mean_joint_command_jerk": float(np.mean(joint_cmd_jerks)),
        "mean_joint_vel": float(np.mean(qvels)),
        "mean_joint_acc": float(np.mean(qaccs)),
        "max_joint_vel": float(np.mean(max_qvels)),
        "progress_mae": float(np.mean(progress_errors)),
        "final_progress": float(np.mean(final_progress)),
        "grasp_attempts": float(grasp_attempts),
        "aligned_grasp_rate": (
            float(aligned_grasps) / grasp_attempts
            if grasp_attempts
            else 0.0
        ),
        "mean_grasp_yaw_error_rad": (
            float(np.mean(grasp_errors)) if grasp_errors else 0.0
        ),
        "max_grasp_yaw_error_rad": (
            float(np.max(grasp_errors)) if grasp_errors else 0.0
        ),
        "wall_steps_per_second": steps_total / max(1e-6, wall_time_total),
        "wall_time_s": wall_time_total,
    }
    if referee is not None:
        result.update(
            {
                "referee_stop_rate": referee_stops / n_episodes,
                "referee_stop_true_success_rate": (
                    referee_true_successes / referee_stops
                    if referee_stops
                    else 0.0
                ),
                "referee_mean_stop_steps": (
                    float(np.mean(referee_stop_steps))
                    if referee_stop_steps
                    else float("nan")
                ),
            }
        )
    return result


def selection_score(metrics: dict[str, float] | None) -> float:
    """Success dominates; smoothness and speed break ties before progress."""
    if not metrics:
        return float("-inf")
    return (
        100.0 * metrics["success_rate"]
        - 0.2 * metrics["mean_steps"]
        - 100.0 * metrics["mean_joint_command_jerk"]
        - 0.01 * metrics["mean_joint_acc"]
        - 1.0 * metrics["progress_mae"]
    )


def load_stack_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load policy, progress head, and optional RL actor from one checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_config = checkpoint.get("config", {})
    image_size = int(checkpoint_config.get("image_size", 64))
    robot_state_dim = int(
        checkpoint_config.get("robot_state_dim", ROBOT_STATE_DIM)
    )
    contact_observation = bool(
        checkpoint_config.get("contact_observation", False)
    )
    use_env_state = bool(checkpoint_config.get("use_env_state", True))
    use_vae = bool(checkpoint_config.get("use_vae", True))
    env_state_dim = int(checkpoint_config.get("env_state_dim", 16))
    grasp_mode = str(checkpoint_config.get("grasp_mode", "kinematic"))
    condition_on_progress = bool(
        checkpoint_config.get("condition_on_progress", False)
    )
    randomize_background = bool(
        checkpoint_config.get("randomize_background", False)
    )
    image_augment = bool(checkpoint_config.get("image_augment", False))
    use_third_person = bool(
        checkpoint_config.get("use_third_person", False)
    )
    progress_use_env_state = bool(
        checkpoint_config.get(
            "progress_use_env_state",
            use_env_state and not use_third_person,
        )
    )
    visual_progress_condition = bool(
        checkpoint_config.get("visual_progress_condition", False)
    )
    chunk_size = int(checkpoint_config.get("chunk_size", CHUNK))
    exec_horizon = int(checkpoint_config.get("exec_horizon", EXEC))

    policy_config = build_stack_act_config(
        device=str(device),
        image_size=image_size,
        robot_state_dim=robot_state_dim,
        use_env_state=use_env_state,
        env_state_dim=env_state_dim,
        condition_on_progress=condition_on_progress,
        use_third_person=use_third_person,
        chunk_size=chunk_size,
        exec_horizon=exec_horizon,
        use_vae=use_vae,
    )
    policy = ACTPolicy(policy_config).to(device)
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    prefix_conditioning = bool(
        checkpoint_config.get("prefix_conditioning", False)
        and "prefix_projector" in checkpoint
    )
    prefix_projector = None
    if "prefix_projector" in checkpoint:
        prefix_projector = torch.nn.Linear(
            ACTION_DIM,
            int(policy.model.config.dim_model),
        ).to(device)
        prefix_projector.load_state_dict(checkpoint["prefix_projector"])
        prefix_projector.eval()
    reference_mean = make_reference_mean(
        policy,
        device=device,
        prefix_projector=prefix_projector,
    )

    progress_head = WristProgressHead(
        use_env_state=progress_use_env_state,
        env_state_dim=env_state_dim,
        use_third_person=use_third_person,
    ).to(device)
    if "progress_head" in checkpoint:
        progress_head.load_state_dict(checkpoint["progress_head"])
    progress_head.eval()

    actor = None
    algorithm = "ppo"
    num_advantage_classes = 0
    deployment_advantage_class: int | None = None
    if "actor" in checkpoint:
        rl_config = checkpoint.get("rl_config", {})
        algorithm = str(rl_config.get("algorithm", "ppo"))
        num_advantage_classes = int(
            rl_config.get(
                "num_advantage_classes",
                3 if algorithm == "recap_grpo" else 0,
            )
        )
        actor = LeRobotWristChunkActor(
            policy,
            device=device,
            init_std=float(rl_config.get("init_std", 0.003)),
            gripper_std=float(rl_config.get("gripper_std", 0.02)),
            ref_mean_fn=reference_mean,
            joint_max_deviation=float(rl_config.get("max_deviation", 0.006)),
            gripper_max_deviation=float(rl_config.get("gripper_max_deviation", 0.08)),
            num_advantage_classes=num_advantage_classes,
            condition_on_progress=condition_on_progress,
        ).to(device)
        if prefix_projector is not None:
            actor.model.prefix_proj.load_state_dict(
                prefix_projector.state_dict()
            )
        actor.load_state_dict(checkpoint["actor"])
        actor.eval()
        if "deployment_advantage_class" in rl_config:
            raw_cls = rl_config["deployment_advantage_class"]
            deployment_advantage_class = (
                None if raw_cls is None else int(raw_cls)
            )
        elif num_advantage_classes >= 3:
            deployment_advantage_class = actor.positive_advantage_class

    return {
        "checkpoint": checkpoint,
        "policy": policy,
        "reference_mean": reference_mean,
        "progress_head": progress_head,
        "actor": actor,
        "image_size": image_size,
        "robot_state_dim": robot_state_dim,
        "contact_observation": contact_observation,
        "contact_referee_window": int(
            checkpoint_config.get("contact_referee_window", 16)
        ),
        "env_state_dim": env_state_dim,
        "include_yaw": bool(
            checkpoint_config.get("include_yaw", env_state_dim > 16)
        ),
        "grasp_mode": grasp_mode,
        "condition_on_progress": condition_on_progress,
        "randomize_background": randomize_background,
        "image_augment": image_augment,
        "use_third_person": use_third_person,
        "progress_use_env_state": progress_use_env_state,
        "visual_progress_condition": visual_progress_condition,
        "chunk_size": chunk_size,
        "exec_horizon": exec_horizon,
        "use_env_state": use_env_state,
        "algorithm": algorithm,
        "num_advantage_classes": num_advantage_classes,
        "deployment_advantage_class": deployment_advantage_class,
        "prefix_conditioning": prefix_conditioning,
        "prefix_projector": prefix_projector,
        "chunk_overlap_steps": int(
            checkpoint_config.get("chunk_overlap_steps", 4)
        ),
        "joint_smoothing_alpha": float(
            checkpoint_config.get("joint_smoothing_alpha", 1.0)
        ),
    }
