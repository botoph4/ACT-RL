#!/usr/bin/env python3
"""Browser UI for manually placing the three blocks and running ACT inference.

The page displays a live MuJoCo scene plus wrist and third-person views.  The
three table poses are specified in metres and degrees; pressing **Run** resets
the simulator at those poses and starts deterministic chunked inference with
the selected LeRobot stack checkpoint.

Run locally (no mjpython or extra web framework is required)::

    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
    uv run --offline \
      --project /Users/xingchenli/Documents/dev/lerobot-v0.7 \
      --with mujoco \
      python scripts/view_franka_stack_manual_ui.py \
      --checkpoint results/franka/stack_force_close_500/act_bc_no_contact_dagger/best_checkpoint.pt
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if os.name == "posix" and os.uname().sysname == "Darwin":
    os.environ.setdefault("MUJOCO_GL", "glfw")
else:
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import argparse
import io
import json
import math
import sys
import threading
import time
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import mujoco
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

from src.franka_stack_env import (
    CUBE_NAMES,
    FrankaStackEnv,
    StackConfig,
    ThirdPersonCameraRenderer,
    WristCameraRenderer,
    load_stack_model,
)
from src.lerobot_stack_act import (
    IMAGE_KEY,
    PROGRESS_KEY,
    ROBOT_STATE_DIM,
    THIRD_PERSON_IMAGE_KEY,
    raw_obs_to_policy_batch,
    scale_actions,
    unscale_actions,
)
from src.lerobot_stack_eval import load_stack_checkpoint
from src.stack_chunk_controller import (
    ChunkExecutionConfig,
    ChunkedActionController,
)


DEFAULT_POSES = {
    "green_box": (0.36, 0.13, 0.0),
    "red_box": (0.36, 0.01, math.radians(45.0)),
    "blue_box": (0.48, 0.13, math.radians(-30.0)),
}
BLOCK_LABELS = {
    "green_box": "Green",
    "red_box": "Red",
    "blue_box": "Blue",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=(
            ROOT
            / "results/franka/stack_force_close_500/"
            "act_bc_no_contact_dagger/best_checkpoint.pt"
        ),
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--fps", type=float, default=40.0)
    parser.add_argument("--render-fps", type=float, default=20.0)
    parser.add_argument(
        "--open-browser",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def encode_jpeg(rgb: np.ndarray, quality: int = 82) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(
        buffer,
        format="JPEG",
        quality=quality,
        optimize=False,
    )
    return buffer.getvalue()


def parse_manual_poses(payload: dict[str, Any]) -> dict[str, tuple[float, float, float]]:
    source = payload.get("blocks")
    if not isinstance(source, dict):
        raise ValueError("request must contain blocks")
    parsed: dict[str, tuple[float, float, float]] = {}
    for name in CUBE_NAMES:
        entry = source.get(name)
        if not isinstance(entry, dict):
            raise ValueError(f"missing pose for {name}")
        try:
            x = float(entry["x"])
            y = float(entry["y"])
            yaw = float(entry["yaw"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid pose for {name}") from exc
        if not all(math.isfinite(value) for value in (x, y, yaw)):
            raise ValueError(f"{name} pose must be finite")
        if not 0.28 <= x <= 0.72:
            raise ValueError(f"{name} x must be in [0.28, 0.72]")
        if not -0.18 <= y <= 0.30:
            raise ValueError(f"{name} y must be in [-0.18, 0.30]")
        if not -180.0 <= yaw <= 180.0:
            raise ValueError(f"{name} yaw must be in [-180, 180] degrees")
        parsed[name] = (x, y, math.radians(yaw))
    names = list(parsed)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            distance = math.hypot(
                parsed[first][0] - parsed[second][0],
                parsed[first][1] - parsed[second][1],
            )
            if distance < 0.050:
                raise ValueError(
                    f"{first} and {second} are only {distance:.3f} m apart; "
                    "keep at least 0.050 m between block centres"
                )
    return parsed


class ManualSimulation:
    """Thread-safe MuJoCo/ACT controller backing the browser UI."""

    def __init__(self, checkpoint: Path, *, device: str, fps: float, render_fps: float):
        self.checkpoint = checkpoint
        self.device = device
        self.fps = float(fps)
        self.render_fps = float(render_fps)
        self.bundle = load_stack_checkpoint(checkpoint, device=device)
        if bool(self.bundle["contact_observation"]):
            raise ValueError(
                "manual UI supports the no-contact observable ACT checkpoint"
            )
        if int(self.bundle["robot_state_dim"]) != ROBOT_STATE_DIM:
            raise ValueError(
                "checkpoint robot_state_dim must be 8 for this UI"
            )
        self.model = load_stack_model()
        env_dim = int(self.bundle["env_state_dim"])
        include_yaw = bool(self.bundle["include_yaw"])
        self.cfg = StackConfig(
            randomize=True,
            randomize_yaw=include_yaw,
            include_yaw=include_yaw,
            include_block_state=env_dim >= 16,
            require_grasp_alignment=include_yaw,
            grasp_mode=str(self.bundle["grasp_mode"]),
            randomize_background=bool(self.bundle["randomize_background"]),
        )
        self.env = FrankaStackEnv(self.cfg, seed=0, model=self.model)
        self.env.reset_with_block_poses(DEFAULT_POSES, seed=0)
        self.image_size = int(self.bundle["image_size"])
        self.use_third_person = bool(self.bundle["use_third_person"])
        self.condition_on_progress = bool(
            self.bundle["condition_on_progress"]
        )
        self.visual_progress_condition = bool(
            self.bundle["visual_progress_condition"]
        )
        self.use_prefix = bool(self.bundle["prefix_conditioning"])
        self.controller_config = ChunkExecutionConfig(
            chunk_size=int(self.bundle["chunk_size"]),
            exec_horizon=int(self.bundle["exec_horizon"]),
            overlap_steps=int(self.bundle["chunk_overlap_steps"]),
            joint_smoothing_alpha=float(
                self.bundle["joint_smoothing_alpha"]
            ),
        )
        self.lock = threading.RLock()
        self.shutdown_event = threading.Event()
        self.pending_run: (
            tuple[
                dict[str, tuple[float, float, float]],
                int,
            ]
            | None
        ) = None
        self.pending_preview: (
            dict[str, tuple[float, float, float]] | None
        ) = None
        self.stop_requested = False
        self.active = False
        self.run_counter = 0
        self.latest_frames: dict[str, bytes] = {}
        self.status: dict[str, Any] = {
            "state": "idle",
            "message": "Set the three block poses and press Run.",
            "step": 0,
            "max_steps": int(self.cfg.max_steps),
            "actual_progress": float(self.env.progress()),
            "predicted_progress": None,
            "success": False,
            "blocks": self._block_pose_status(),
        }

        self.scene_renderer = mujoco.Renderer(
            self.model,
            height=480,
            width=640,
        )
        self.wrist_display = mujoco.Renderer(
            self.model,
            height=192,
            width=192,
        )
        self.third_display = mujoco.Renderer(
            self.model,
            height=192,
            width=192,
        )
        self.wrist_policy = WristCameraRenderer(
            self.model,
            size=self.image_size,
        )
        self.third_policy = (
            ThirdPersonCameraRenderer(
                self.model,
                size=self.image_size,
            )
            if self.use_third_person
            else None
        )
        self.scene_camera = mujoco.MjvCamera()
        self.scene_camera.lookat[:] = [0.46, 0.07, 0.14]
        self.scene_camera.distance = 1.35
        self.scene_camera.azimuth = 135.0
        self.scene_camera.elevation = -20.0

    def _block_pose_status(self) -> dict[str, dict[str, float]]:
        return {
            name: {
                "x": float(self.env.cube_pos(name)[0]),
                "y": float(self.env.cube_pos(name)[1]),
                "yaw": float(math.degrees(self.env.block_yaw(name))),
            }
            for name in CUBE_NAMES
        }

    def get_frame(self, kind: str) -> bytes | None:
        with self.lock:
            return self.latest_frames.get(kind)

    def get_status(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.status)

    def preview(self, poses: dict[str, tuple[float, float, float]]) -> None:
        with self.lock:
            if self.active or self.pending_run is not None:
                raise RuntimeError("inference is running; press Stop first")
            self.pending_preview = poses
            self.status = {
                "state": "idle",
                "message": "Applying block poses...",
                "step": 0,
                "max_steps": int(self.cfg.max_steps),
                "actual_progress": 0.0,
                "predicted_progress": None,
                "success": False,
            }

    def start_run(
        self,
        poses: dict[str, tuple[float, float, float]],
    ) -> None:
        with self.lock:
            if self.active or self.pending_run is not None:
                raise RuntimeError("inference is already running")
            self.run_counter += 1
            seed = 200 + self.run_counter
            self.stop_requested = False
            self.pending_preview = None
            self.pending_run = (poses, seed)
            self.status = {
                "state": "starting",
                "message": "Resetting blocks and arm...",
                "step": 0,
                "max_steps": int(self.cfg.max_steps),
                "actual_progress": 0.0,
                "predicted_progress": None,
                "success": False,
            }

    def stop(self) -> None:
        with self.lock:
            self.stop_requested = True

    def _render_once(self) -> None:
        self.scene_renderer.update_scene(
            self.env.data,
            camera=self.scene_camera,
        )
        scene = self.scene_renderer.render().copy()
        self.wrist_display.update_scene(
            self.env.data,
            camera="wrist",
        )
        wrist = self.wrist_display.render().copy()
        self.third_display.update_scene(
            self.env.data,
            camera="third_person",
        )
        third = self.third_display.render().copy()
        encoded = {
            "scene": encode_jpeg(scene),
            "wrist": encode_jpeg(wrist, quality=78),
            "third": encode_jpeg(third, quality=78),
        }
        with self.lock:
            self.latest_frames = encoded

    def run_forever(self) -> None:
        """Drive simulation, inference, and OpenGL rendering on the main thread."""
        chunk_controller: ChunkedActionController | None = None
        obs: np.ndarray | None = None
        steps = 0
        predicted_progress = 0.0
        next_step = time.perf_counter()
        next_render = 0.0
        control_period = 1.0 / max(1.0, self.fps)
        render_period = 1.0 / max(1.0, self.render_fps)
        while not self.shutdown_event.is_set():
            now = time.perf_counter()
            with self.lock:
                pending_run = self.pending_run
                pending_preview = self.pending_preview
                stop_requested = self.stop_requested
                self.pending_run = None
                self.pending_preview = None
                self.stop_requested = False
            if pending_run is not None and not self.active:
                poses, seed = pending_run
                try:
                    obs = self.env.reset_with_block_poses(poses, seed=seed)
                    chunk_controller = ChunkedActionController(
                        self.controller_config,
                        initial_action=obs[:ROBOT_STATE_DIM],
                    )
                    steps = 0
                    predicted_progress = 0.0
                    self.active = True
                    next_step = time.perf_counter()
                    with self.lock:
                        self.status = {
                            "state": "running",
                            "message": "ACT inference running",
                            "step": 0,
                            "max_steps": int(self.cfg.max_steps),
                            "actual_progress": float(self.env.progress()),
                            "predicted_progress": predicted_progress,
                            "success": False,
                            "blocks": self._block_pose_status(),
                        }
                except Exception as exc:
                    traceback.print_exc()
                    self.active = False
                    with self.lock:
                        self.status.update(
                            {
                                "state": "error",
                                "message": f"{type(exc).__name__}: {exc}",
                            }
                        )
            if pending_preview is not None and not self.active:
                try:
                    self.env.reset_with_block_poses(
                        pending_preview,
                        seed=100 + self.run_counter,
                    )
                    with self.lock:
                        self.status = {
                            "state": "idle",
                            "message": "Block poses applied. Press Run to start inference.",
                            "step": 0,
                            "max_steps": int(self.cfg.max_steps),
                            "actual_progress": float(self.env.progress()),
                            "predicted_progress": None,
                            "success": False,
                            "blocks": self._block_pose_status(),
                        }
                except Exception as exc:
                    with self.lock:
                        self.status.update(
                            {
                                "state": "error",
                                "message": f"{type(exc).__name__}: {exc}",
                            }
                        )
            if stop_requested and self.active:
                self.active = False
                with self.lock:
                    self.status.update(
                        {
                            "state": "stopped",
                            "message": "Stopped by user",
                            "step": steps,
                            "actual_progress": float(self.env.progress()),
                            "predicted_progress": predicted_progress,
                            "success": False,
                        }
                    )

            now = time.perf_counter()
            if (
                self.active
                and chunk_controller is not None
                and obs is not None
                and now >= next_step
            ):
                try:
                    if chunk_controller.needs_prediction:
                        wrist_rgb = self.wrist_policy.render(self.env.data)
                        third_rgb = (
                            self.third_policy.render(self.env.data)
                            if self.third_policy is not None
                            else None
                        )
                        raw_obs: dict[str, Any] = {
                            OBS_STATE: torch.from_numpy(
                                obs[:ROBOT_STATE_DIM].copy()
                            ).float().unsqueeze(0),
                            OBS_ENV_STATE: torch.from_numpy(
                                obs[ROBOT_STATE_DIM:].copy()
                            ).float().unsqueeze(0),
                            IMAGE_KEY: (
                                torch.from_numpy(
                                    wrist_rgb.transpose(2, 0, 1)
                                )
                                .float()
                                .unsqueeze(0)
                                / 255.0
                            ),
                        }
                        if third_rgb is not None:
                            raw_obs[THIRD_PERSON_IMAGE_KEY] = (
                                torch.from_numpy(
                                    third_rgb.transpose(2, 0, 1)
                                )
                                .float()
                                .unsqueeze(0)
                                / 255.0
                            )
                        if self.visual_progress_condition:
                            head_obs = {
                                key: value.to(self.device)
                                for key, value in raw_obs.items()
                            }
                            with torch.no_grad():
                                predicted_progress = float(
                                    self.bundle["progress_head"](head_obs)
                                    .reshape(-1)[0]
                                    .item()
                                )
                        else:
                            predicted_progress = float(self.env.progress())
                        raw_obs[PROGRESS_KEY] = torch.tensor(
                            [[predicted_progress]],
                            dtype=torch.float64,
                        )
                        policy_batch = raw_obs_to_policy_batch(
                            raw_obs,
                            device=self.device,
                            condition_on_progress=self.condition_on_progress,
                        )
                        prefix_raw, prefix_len = (
                            chunk_controller.prefix_for_prediction(
                                use_prefix_conditioning=self.use_prefix
                            )
                        )
                        if prefix_raw is not None and prefix_len > 0:
                            prefix_scaled = (
                                scale_actions(
                                    torch.from_numpy(prefix_raw).float()
                                )
                                .to(self.device)
                                .unsqueeze(0)
                            )
                            predicted = self.bundle["reference_mean"](
                                policy_batch,
                                prefix=prefix_scaled,
                                prefix_len=prefix_len,
                            )
                        else:
                            predicted = self.bundle["reference_mean"](
                                policy_batch
                            )
                        predicted_raw = (
                            unscale_actions(
                                predicted[
                                    0,
                                    : self.controller_config.chunk_size,
                                ]
                            )
                            .cpu()
                            .numpy()
                        )
                        chunk_controller.commit_prediction(predicted_raw)
                    action = chunk_controller.pop_action()
                    obs, _, _, _ = self.env.step(action)
                    steps += 1
                    done = bool(self.env.success())
                    with self.lock:
                        self.status.update(
                            {
                                "step": steps,
                                "actual_progress": float(
                                    self.env.progress()
                                ),
                                "predicted_progress": predicted_progress,
                                "success": done,
                            }
                        )
                    if done or steps >= self.cfg.max_steps:
                        self.active = False
                        with self.lock:
                            self.status.update(
                                {
                                    "state": (
                                        "success" if done else "failed"
                                    ),
                                    "message": (
                                        "Task completed"
                                        if done
                                        else "Reached maximum steps"
                                    ),
                                }
                            )
                    next_step += control_period
                    if next_step < time.perf_counter():
                        next_step = time.perf_counter()
                except Exception as exc:
                    traceback.print_exc()
                    self.active = False
                    with self.lock:
                        self.status.update(
                            {
                                "state": "error",
                                "message": f"{type(exc).__name__}: {exc}",
                            }
                        )

            now = time.perf_counter()
            if now >= next_render:
                try:
                    self._render_once()
                except Exception:
                    traceback.print_exc()
                next_render = time.perf_counter() + render_period
            self.shutdown_event.wait(0.005)

    def close(self) -> None:
        self.shutdown_event.set()
        for renderer in (
            self.scene_renderer,
            self.wrist_display,
            self.third_display,
            self.wrist_policy,
            self.third_policy,
        ):
            if renderer is not None:
                renderer.close()


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Franka ACT Manual Scene Runner</title>
  <style>
    :root { color-scheme: dark; --panel:#151a22; --line:#2c3543; --text:#eef3fa; --muted:#93a1b5; --accent:#38bdf8; --ok:#34d399; --warn:#fbbf24; }
    * { box-sizing: border-box; }
    body { margin:0; background:#0b0f15; color:var(--text); font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
    main { max-width:1180px; margin:0 auto; padding:24px; }
    h1 { margin:0 0 4px; font-size:24px; }
    .sub { color:var(--muted); margin-bottom:20px; }
    .layout { display:grid; grid-template-columns: 360px 1fr; gap:18px; align-items:start; }
    .panel { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px; }
    .block-card { border:1px solid var(--line); border-radius:10px; padding:12px; margin-bottom:12px; }
    .block-title { font-weight:700; margin-bottom:8px; }
    .green { color:#4ade80; } .red { color:#fb7185; } .blue { color:#60a5fa; }
    .grid { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; }
    label { display:block; color:var(--muted); font-size:12px; margin-bottom:4px; }
    input { width:100%; background:#0e131b; border:1px solid var(--line); color:var(--text); border-radius:7px; padding:8px 9px; }
    input[type="range"] { appearance:none; height:5px; padding:0; margin:8px 0 2px; background:#263243; border:0; accent-color:var(--accent); cursor:grab; }
    input[type="range"]:active { cursor:grabbing; }
    .buttons { display:flex; gap:8px; margin-top:6px; }
    button { border:0; border-radius:8px; padding:10px 16px; font-weight:700; cursor:pointer; }
    button:disabled { opacity:.45; cursor:not-allowed; }
    #run { background:var(--accent); color:#07131d; flex:1; }
    #preview { background:#253041; color:var(--text); }
    #stop { background:#5b2630; color:#fff; }
    .status { display:flex; gap:12px; align-items:center; margin-bottom:12px; flex-wrap:wrap; }
    .badge { padding:4px 9px; border-radius:999px; background:#253041; font-weight:700; }
    .metric { color:var(--muted); } .metric b { color:var(--text); }
    .scene { width:100%; display:block; border-radius:10px; background:#000; aspect-ratio:4/3; object-fit:contain; }
    .small { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:10px; }
    .small figure { margin:0; } .small img { width:100%; display:block; border-radius:9px; background:#000; }
    figcaption { color:var(--muted); font-size:12px; margin:5px 0 2px; }
    #message { color:var(--muted); margin-top:8px; min-height:20px; }
    @media (max-width:850px) { .layout { grid-template-columns:1fr; } }
  </style>
</head>
<body>
<main>
  <h1>Franka ACT Manual Scene Runner</h1>
  <div class="sub">Set initial table poses, then press <b>Run</b>. Coordinates are metres; yaw is degrees.</div>
  <div class="layout">
    <section class="panel">
      <div id="blocks"></div>
      <div class="buttons">
        <button id="run">Run</button>
        <button id="preview">Preview</button>
        <button id="stop">Stop</button>
      </div>
      <div id="message"></div>
    </section>
    <section class="panel">
      <div class="status">
        <span id="state" class="badge">idle</span>
        <span class="metric">Step <b id="step">0</b>/<b id="maxSteps">1200</b></span>
        <span class="metric">Actual <b id="actual">0.00</b></span>
        <span class="metric">Predicted <b id="predicted">-</b></span>
        <span class="metric">Success <b id="success">False</b></span>
      </div>
      <img id="scene" class="scene" src="/stream/scene">
      <div class="small">
        <figure><figcaption>Wrist camera</figcaption><img src="/stream/wrist"></figure>
        <figure><figcaption>Third-person camera</figcaption><img src="/stream/third"></figure>
      </div>
    </section>
  </div>
</main>
<script>
const defaults = {
  green_box: {label:"Green", cls:"green", x:0.36, y:0.13, yaw:0},
  red_box: {label:"Red", cls:"red", x:0.36, y:0.01, yaw:45},
  blue_box: {label:"Blue", cls:"blue", x:0.48, y:0.13, yaw:-30}
};
const root = document.getElementById("blocks");
for (const [name, cfg] of Object.entries(defaults)) {
  const card = document.createElement("div");
  card.className = "block-card";
  card.innerHTML = `<div class="block-title ${cfg.cls}">${cfg.label}</div>
    <div class="grid">
      <div><label>X (m)</label><input id="${name}_x" type="number" step="0.001" value="${cfg.x}"></div>
      <div><label>Y (m)</label><input id="${name}_y" type="number" step="0.001" value="${cfg.y}"></div>
      <div><label>Yaw (deg)</label><input id="${name}_yaw" type="number" step="1" value="${cfg.yaw}"></div>
    </div>
    <input id="${name}_x_range" type="range" min="0.28" max="0.72" step="0.002" value="${cfg.x}">
    <input id="${name}_y_range" type="range" min="-0.18" max="0.30" step="0.002" value="${cfg.y}">
    <input id="${name}_yaw_range" type="range" min="-180" max="180" step="1" value="${cfg.yaw}">`;
  root.appendChild(card);
}
let previewTimer = null;
let previewInFlight = false;
let previewQueued = false;
const allInputs = [];
for (const name of Object.keys(defaults)) {
  for (const field of ["x", "y", "yaw"]) {
    const number = document.getElementById(`${name}_${field}`);
    const range = document.getElementById(`${name}_${field}_range`);
    allInputs.push(number, range);
    range.addEventListener("input", () => {
      number.value = range.value;
      schedulePreview();
    });
    number.addEventListener("input", () => {
      if (number.value === "" || !Number.isFinite(Number(number.value))) return;
      range.value = number.value;
      schedulePreview();
    });
  }
}
function collect() {
  const blocks = {};
  for (const name of Object.keys(defaults)) {
    blocks[name] = {
      x: Number(document.getElementById(`${name}_x`).value),
      y: Number(document.getElementById(`${name}_y`).value),
      yaw: Number(document.getElementById(`${name}_yaw`).value)
    };
  }
  return {blocks};
}
async function sendPreview() {
  if (previewInFlight) {
    previewQueued = true;
    return;
  }
  previewInFlight = true;
  try {
    const response = await fetch("/api/preview", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify(collect())
    });
    const data = await response.json();
    if (!response.ok) setMessage(data.error || "Preview failed");
  } catch (err) {
    setMessage(String(err));
  } finally {
    previewInFlight = false;
    if (previewQueued) {
      previewQueued = false;
      schedulePreview(20);
    }
  }
}
function schedulePreview(delay = 100) {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(sendPreview, delay);
}
async function post(path) {
  setMessage("");
  try {
    const response = await fetch(path, {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify(collect())
    });
    const data = await response.json();
    if (!response.ok) setMessage(data.error || "Request failed");
  } catch (err) { setMessage(String(err)); }
}
function setMessage(text) { document.getElementById("message").textContent = text; }
document.getElementById("run").onclick = () => {
  clearTimeout(previewTimer);
  post("/api/run");
};
document.getElementById("preview").onclick = () => post("/api/preview");
document.getElementById("stop").onclick = () => post("/api/stop");
async function refresh() {
  try {
    const r = await fetch("/api/status", {cache:"no-store"});
    const s = await r.json();
    document.getElementById("state").textContent = s.state;
    document.getElementById("step").textContent = s.step;
    document.getElementById("maxSteps").textContent = s.max_steps;
    document.getElementById("actual").textContent = Number(s.actual_progress).toFixed(2);
    document.getElementById("predicted").textContent = s.predicted_progress == null ? "-" : Number(s.predicted_progress).toFixed(2);
    document.getElementById("success").textContent = s.success ? "True" : "False";
    document.getElementById("message").textContent = s.message || "";
    const running = ["starting","running"].includes(s.state);
    document.getElementById("run").disabled = running;
    document.getElementById("preview").disabled = running;
    document.getElementById("stop").disabled = !running;
    for (const input of allInputs) input.disabled = running;
  } catch (_) {}
}
refresh(); setInterval(refresh, 250);
</script>
</body>
</html>
"""


class UIHandler(BaseHTTPRequestHandler):
    simulation: ManualSimulation

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(
        self,
        payload: dict[str, Any],
        status: int = HTTPStatus.OK,
    ) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            body = INDEX_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/status":
            self._send_json(self.simulation.get_status())
            return
        if path.startswith("/stream/"):
            kind = path.removeprefix("/stream/")
            if kind not in {"scene", "wrist", "third"}:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header(
                "Content-Type",
                "multipart/x-mixed-replace; boundary=frame",
            )
            self.send_header("Cache-Control", "no-cache, no-store")
            self.end_headers()
            try:
                while True:
                    frame = self.simulation.get_frame(kind)
                    if frame is not None:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(
                            f"Content-Length: {len(frame)}\r\n\r\n".encode()
                        )
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                    time.sleep(1.0 / 20.0)
            except (BrokenPipeError, ConnectionResetError):
                return
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/stop":
            self.simulation.stop()
            self._send_json({"ok": True})
            return
        if path not in {"/api/run", "/api/preview"}:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(
                self.rfile.read(length).decode("utf-8") or "{}"
            )
            poses = parse_manual_poses(payload)
            if path == "/api/preview":
                self.simulation.preview(poses)
            else:
                self.simulation.start_run(poses)
            self._send_json({"ok": True})
        except Exception as exc:
            self._send_json(
                {"ok": False, "error": str(exc)},
                status=HTTPStatus.BAD_REQUEST,
            )


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    simulation = ManualSimulation(
        checkpoint,
        device=args.device,
        fps=args.fps,
        render_fps=args.render_fps,
    )
    UIHandler.simulation = simulation
    server = QuietServer((args.host, args.port), UIHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"checkpoint: {checkpoint}")
    print(f"open: {url}")
    print("press Ctrl+C to stop")
    if args.open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    server_thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.25},
        name="http-ui",
        daemon=True,
    )
    server_thread.start()
    try:
        simulation.run_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        simulation.close()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
