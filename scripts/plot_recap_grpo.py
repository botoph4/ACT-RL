from __future__ import annotations
import sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE, _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
"""Plot RECAP+GRPO results: evaluation/ablation comparison and training curves.

Reads ``results/pointmass/recap_grpo/metrics.json`` plus the two ablation files and writes
light/dark PNGs and a markdown table.  Run with::

    uv run --project /path/to/lerobot-v0.7 --with matplotlib \
        python plot_recap_grpo.py
"""


import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/pointmass/recap_grpo"

THEMES = {
    "light": {
        "surface": "#ffffff",
        "page": "#f9f9f9",
        "text": "#191919",
        "secondary": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "baseline": "#666666",
        "blue": "#257de0",
        "orange": "#f47230",
        "aqua": "#00b894",
        "light_blue": "#84b9f3",
    },
    "dark": {
        "surface": "#191919",
        "page": "#0b0b0b",
        "text": "#efefef",
        "secondary": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "baseline": "#9c9c9c",
        "blue": "#338ced",
        "orange": "#e76624",
        "aqua": "#00a888",
        "light_blue": "#1757ac",
    },
}

# Chinese-capable system font (all present on macOS); DejaVu is the fallback.
for name in ("PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def load_data(metrics_path: Path, ablation_dir: Path):
    metrics = json.loads(metrics_path.read_text())
    no_grpo = json.loads((ablation_dir / "no_grpo.json").read_text())
    no_recap = json.loads((ablation_dir / "no_recap.json").read_text())
    configs = [
        ("基线 ACT", metrics["baseline_act"], "baseline"),
        ("RECAP only", no_grpo["recap_grpo_act"], "orange"),
        ("GRPO only", no_recap["recap_grpo_act"], "aqua"),
        ("完整 · clamp", metrics["recap_grpo_act_deployed_positive"], "blue"),
        ("完整 · 无 clamp", metrics["recap_grpo_act_unclamped_positive"], "light_blue"),
    ]
    return metrics, configs


def style_axis(ax, theme: dict, grid_axis: str = "x") -> None:
    ax.set_facecolor(theme["surface"])
    ax.grid(axis=grid_axis, color=theme["grid"], linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme["axis"])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=theme["secondary"], labelsize=9, length=0)
    ax.title.set_color(theme["text"])
    ax.xaxis.label.set_color(theme["secondary"])
    ax.yaxis.label.set_color(theme["secondary"])


def rounded_bars(ax, y, values, colors, height=0.62):
    bars = ax.barh(y, values, height=height, color=colors, linewidth=0, zorder=2)
    return bars


def plot_eval(metrics, configs, theme: dict, out: Path) -> None:
    names = [c[0] for c in configs]
    results = [c[1] for c in configs]
    colors = [theme[c[2]] for c in configs]
    y = np.arange(len(configs))

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.0), facecolor=theme["surface"])
    fig.subplots_adjust(left=0.20, right=0.97, top=0.86, bottom=0.11, hspace=0.42, wspace=0.30)

    panels = [
        ("mean_steps_to_success", "平均完成步数（越低越好）", 1.20),
        ("mean_jerk", "每步 jerk（越低越好）", 1.22),
        ("progress_mae", "progress MAE（越低越好）", 1.25),
    ]
    for ax, (key, title, xpad) in zip(axes.flat[:3], panels):
        values = [r[key] for r in results]
        rounded_bars(ax, y, values, colors)
        ax.set_yticks(y)
        ax.set_yticklabels(names, color=theme["text"], fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * xpad)
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=10)
        style_axis(ax, theme, "x")
        for yi, (result, value) in enumerate(zip(results, values)):
            label = f"{value:.1f} · {result['success_rate'] * 100:.1f}%"
            if key == "mean_jerk":
                label = f"{value:.4f} · {result['success_rate'] * 100:.1f}%"
            if key == "progress_mae":
                label = f"{value:.4f} · {result['success_rate'] * 100:.1f}%"
            ax.text(
                value + max(values) * 0.015,
                yi,
                label,
                va="center",
                ha="left",
                color=theme["text"],
                fontsize=9.5,
            )

    ax = axes[1, 1]
    style_axis(ax, theme, "both")
    ax.set_title("速度–平滑度权衡（左下更好）", fontsize=11, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("平均完成步数")
    ax.set_ylabel("每步 jerk")
    markers = ["s", "o", "^", "*", "o"]
    sizes = [70, 90, 90, 230, 110]
    offsets = [(-58, 14), (-62, -18), (12, 10), (12, 12), (14, -8)]
    for (name, result, color_key), marker, size, offset in zip(
        configs, markers, sizes, offsets
    ):
        x = result["mean_steps_to_success"]
        yv = result["mean_jerk"]
        color = theme[color_key]
        hollow = name.endswith("无 clamp")
        ax.scatter(
            x,
            yv,
            s=size,
            marker=marker,
            facecolor="none" if hollow else color,
            edgecolor=color,
            linewidth=2.0 if hollow else 1.0,
            zorder=3,
        )
        label = f"{name}\n{x:.1f} 步 · {result['success_rate'] * 100:.1f}%"
        ax.annotate(
            label,
            (x, yv),
            xytext=offset,
            textcoords="offset points",
            color=theme["text"],
            fontsize=8.5,
            ha="left" if offset[0] > 0 else "right",
            va="bottom" if offset[1] > 0 else "top",
            arrowprops={
                "arrowstyle": "-",
                "color": theme["axis"],
                "linewidth": 0.8,
                "shrinkA": 2,
                "shrinkB": 4,
            },
        )
    ax.margins(x=0.20, y=0.18)
    ax.set_xlim(91.0, 103.0)
    ax.set_ylim(0.081, 0.122)

    fig.suptitle(
        "RECAP + GRPO 评测对比 · 128 个评测环境 × 5 种配置",
        fontsize=15,
        fontweight="bold",
        color=theme["text"],
        x=0.02,
        ha="left",
        y=0.97,
    )
    fig.text(
        0.02,
        0.925,
        "500 条演示 · 40 epoch BC · 50 次迭代 · seed 0；成功率标在数值后",
        fontsize=10,
        color=theme["secondary"],
        ha="left",
    )
    fig.text(
        0.02,
        0.012,
        "总 jerk（步数 × 每步 jerk）：11.49 → 9.31（−19%）；总控制量：77.8 → 78.0（基本不变）。",
        fontsize=9,
        color=theme["secondary"],
        ha="left",
    )
    fig.savefig(out, dpi=200, facecolor=theme["surface"], bbox_inches="tight")
    plt.close(fig)


def rolling(values, window=5):
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return np.array([]), np.array([])
    kernel = np.ones(window) / window
    return np.arange(window, len(values) + 1), np.convolve(values, kernel, mode="valid")


def plot_training(metrics, theme: dict, out: Path) -> None:
    hist = metrics["rl_history"]
    x = np.arange(1, len(hist) + 1)
    get = lambda key: np.asarray([row.get(key, np.nan) for row in hist], dtype=float)

    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.4), facecolor=theme["surface"])
    fig.subplots_adjust(left=0.055, right=0.972, top=0.84, bottom=0.12, hspace=0.48, wspace=0.32)

    def line_panel(ax, values, title, color_key, label_fmt="{:.3g}", zero=False):
        style_axis(ax, theme, "both")
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left", pad=8)
        ax.plot(x, values, color=theme[color_key], linewidth=2.0, zorder=3)
        if zero:
            ax.axhline(0.0, color=theme["axis"], linewidth=0.8, zorder=1)
        ax.set_xlabel("迭代")
        ax.set_xlim(x[0] - 1, x[-1] + 3)
        ax.margins(y=0.16)
        ax.annotate(
            label_fmt.format(values[-1]),
            (x[-1], values[-1]),
            xytext=(4, 8),
            textcoords="offset points",
            color=theme["text"],
            fontsize=8.5,
            ha="left",
            va="bottom",
            zorder=6,
            bbox={"facecolor": theme["surface"], "edgecolor": "none", "pad": 0.6},
        )

    ax = axes[0, 0]
    reward = get("mean_reward")
    style_axis(ax, theme, "both")
    ax.set_title("平均 chunk 奖励", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax.plot(x, reward, color=theme["secondary"], linewidth=1.2, alpha=0.6, label="原始", zorder=2)
    rx, ry = rolling(reward, 5)
    ax.plot(rx, ry, color=theme["blue"], linewidth=2.2, label="5 次滑动均值", zorder=3)
    ax.set_xlabel("迭代")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=theme["text"], loc="lower right")
    ax.set_xlim(x[0] - 1, x[-1] + 3)
    ax.margins(y=0.16)
    ax.annotate(
        f"{ry[-1]:.3f}",
        (rx[-1], ry[-1]),
        xytext=(4, 8),
        textcoords="offset points",
        color=theme["text"],
        fontsize=8.5,
        ha="left",
        va="bottom",
        zorder=6,
        bbox={"facecolor": theme["surface"], "edgecolor": "none", "pad": 0.6},
    )

    line_panel(axes[0, 1], get("value_loss"), "价值函数损失（critic）", "blue", "{:.2f}")
    line_panel(axes[0, 2], get("recap_action_loss"), "RECAP 动作损失", "orange", "{:.3f}")
    line_panel(axes[0, 3], get("recap_behavior_loss"), "RECAP 行为锚定损失", "orange", "{:.4f}")
    line_panel(axes[1, 0], get("grpo_policy_loss"), "GRPO 策略损失", "aqua", "{:.4f}", zero=True)
    line_panel(axes[1, 1], get("grpo_grad_norm"), "GRPO 梯度范数", "aqua", "{:.1f}")
    line_panel(axes[1, 2], get("grpo_group_reward_std"), "GRPO 组内奖励标准差", "aqua", "{:.3f}")
    line_panel(axes[1, 3], get("grpo_clipped_fraction"), "GRPO 裁剪比例", "aqua", "{:.3f}")

    fig.suptitle(
        "RECAP + GRPO 训练过程 · 完整方法（部署 clamp 前）",
        fontsize=15,
        fontweight="bold",
        color=theme["text"],
        x=0.012,
        ha="left",
        y=0.965,
    )
    fig.text(
        0.012,
        0.912,
        "50 次迭代 · 每次 32 环境 × 16 chunk · group=8 · 2 个候选 chunk · seed 0",
        fontsize=10,
        color=theme["secondary"],
        ha="left",
    )
    fig.text(
        0.012,
        0.025,
        "GRPO policy loss 接近 0 是组内零和优势下的正常现象；关注梯度范数、组内奖励标准差与裁剪比例。",
        fontsize=9,
        color=theme["secondary"],
        ha="left",
    )
    fig.savefig(out, dpi=200, facecolor=theme["surface"], bbox_inches="tight")
    plt.close(fig)


def write_table(configs) -> None:
    baseline = configs[0][1]
    lines = [
        "| 配置 | 成功率 | 平均步数 | jerk/步 | 加速度范数 | progress MAE | 总 jerk | 总控制量 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, result, _ in configs:
        steps = result["mean_steps_to_success"]
        total_jerk = steps * result["mean_jerk"]
        total_acc = steps * result["mean_acc_norm"]
        lines.append(
            f"| {name} | {result['success_rate']:.3f} | {steps:.1f} | "
            f"{result['mean_jerk']:.4f} | {result['mean_acc_norm']:.3f} | "
            f"{result['progress_mae']:.4f} | {total_jerk:.2f} | {total_acc:.1f} |"
        )
    lines += [
        "",
        "相对基线的变化：",
        "",
        "| 配置 | 步数 | jerk/步 | progress MAE |",
        "| --- | --- | --- | --- |",
    ]
    for name, result, _ in configs[1:]:
        lines.append(
            f"| {name} | {result['mean_steps_to_success'] / baseline['mean_steps_to_success'] - 1:+.1%} | "
            f"{result['mean_jerk'] / baseline['mean_jerk'] - 1:+.1%} | "
            f"{result['progress_mae'] / baseline['progress_mae'] - 1:+.1%} |"
        )
    (RESULTS / "analysis_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=RESULTS / "metrics.json")
    parser.add_argument("--ablation-dir", type=Path, default=RESULTS / "ablations")
    parser.add_argument("--out-dir", type=Path, default=RESULTS)
    parser.add_argument("--theme", choices=["light", "dark", "both"], default="both")
    args = parser.parse_args()

    metrics, configs = load_data(args.metrics, args.ablation_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_table(configs)

    themes = ["light", "dark"] if args.theme == "both" else [args.theme]
    for theme_name in themes:
        theme = THEMES[theme_name]
        plot_eval(metrics, configs, theme, args.out_dir / f"eval_analysis_{theme_name}.png")
        plot_training(metrics, theme, args.out_dir / f"training_curves_{theme_name}.png")
        print(f"wrote {args.out_dir / f'eval_analysis_{theme_name}.png'}")
        print(f"wrote {args.out_dir / f'training_curves_{theme_name}.png'}")
    print(f"wrote {args.out_dir / 'analysis_table.md'}")


if __name__ == "__main__":
    main()
