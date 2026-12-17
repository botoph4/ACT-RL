#!/usr/bin/env python3
"""Generate the ACT-RL technical-roadmap infographic as a high-resolution PNG."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT = 3200, 2000

FONT_REGULAR = "/System/Library/Fonts/Hiragino Sans GB.ttc"
FONT_BOLD = "/System/Library/Fonts/Hiragino Sans GB.ttc"

BG_TOP = (244, 247, 252)
BG_BOTTOM = (232, 238, 248)
NAVY = "#10233F"
NAVY_2 = "#18395F"
INK = "#15233B"
MUTED = "#5D6D84"
BLUE = "#2563EB"
BLUE_SOFT = "#E7F0FF"
CYAN = "#0E7490"
CYAN_SOFT = "#E3F6FA"
GREEN = "#0F766E"
GREEN_BRIGHT = "#0E9F6E"
GREEN_SOFT = "#E4F7EF"
AMBER = "#B45309"
AMBER_SOFT = "#FFF3D9"
RED = "#B42318"
RED_SOFT = "#FDECEC"
VIOLET = "#5B4BC4"
VIOLET_SOFT = "#EEECFF"
WHITE = "#FFFFFF"
BORDER = "#D4DDEB"

_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, bold)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(
            FONT_BOLD if bold else FONT_REGULAR,
            size=size,
            index=2 if bold else 0,
        )
    return _FONT_CACHE[key]


def gradient_background(top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Image.Image:
    rows = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)[:, None, None]
    top_array = np.asarray(top, dtype=np.float32)[None, None, :]
    bottom_array = np.asarray(bottom, dtype=np.float32)[None, None, :]
    pixels = (top_array * (1.0 - rows) + bottom_array * rows).astype(np.uint8)
    pixels = np.repeat(pixels, WIDTH, axis=1)
    return Image.fromarray(pixels, mode="RGB")


def shadowed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    radius: int = 28,
    fill: str = WHITE,
    outline: str = BORDER,
    width: int = 2,
    shadow: bool = True,
) -> None:
    x1, y1, x2, y2 = box
    if shadow:
        draw.rounded_rectangle(
            (x1 + 6, y1 + 8, x2 + 6, y2 + 8),
            radius=radius,
            fill="#DCE4F0",
        )
    draw.rounded_rectangle(
        box,
        radius=radius,
        fill=fill,
        outline=outline,
        width=width,
    )


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    color: str = "#7D8DA5",
    width: int = 6,
    head: int = 18,
) -> None:
    x1, y1 = start
    x2, y2 = end
    draw.line((x1, y1, x2, y2), fill=color, width=width)
    if abs(x2 - x1) >= abs(y2 - y1):
        direction = 1 if x2 > x1 else -1
        points = [
            (x2, y2),
            (x2 - direction * head, y2 - head // 2),
            (x2 - direction * head, y2 + head // 2),
        ]
    else:
        direction = 1 if y2 > y1 else -1
        points = [
            (x2, y2),
            (x2 - head // 2, y2 - direction * head),
            (x2 + head // 2, y2 - direction * head),
        ]
    draw.polygon(points, fill=color)


def pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    *,
    fill: str,
    text_fill: str,
    size: int = 22,
    pad_x: int = 18,
    pad_y: int = 8,
    outline: str | None = None,
) -> int:
    text_font = font(size, True)
    bounds = draw.textbbox((0, 0), text, font=text_font)
    w = bounds[2] - bounds[0] + 2 * pad_x
    h = bounds[3] - bounds[1] + 2 * pad_y
    draw.rounded_rectangle(
        (x, y, x + w, y + h),
        radius=h // 2,
        fill=fill,
        outline=outline,
        width=2 if outline else 1,
    )
    draw.text(
        (x + pad_x, y + pad_y - 2),
        text,
        font=text_font,
        fill=text_fill,
    )
    return w


def draw_lines(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    lines: list[str],
    *,
    size: int,
    fill: str,
    bold: bool = False,
    line_gap: int = 12,
) -> int:
    current_y = y
    text_font = font(size, bold)
    for line in lines:
        draw.text((x, current_y), line, font=text_font, fill=fill)
        bbox = draw.textbbox((x, current_y), line, font=text_font)
        current_y = bbox[3] + line_gap
    return current_y


def method_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    title: str,
    lines: list[str],
    accent: str,
    soft: str,
) -> None:
    shadowed_rect(draw, box, radius=22, fill=WHITE, outline=BORDER, width=2)
    x1, y1, x2, y2 = box
    draw.rounded_rectangle((x1, y1, x1 + 14, y2), radius=7, fill=accent)
    pill(
        draw,
        x1 + 34,
        y1 + 20,
        title,
        fill=soft,
        text_fill=accent,
        size=24,
        pad_x=16,
        pad_y=7,
    )
    draw_lines(
        draw,
        x1 + 34,
        y1 + 76,
        lines,
        size=20,
        fill=INK,
        line_gap=6,
    )


def lane_node(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    title: str,
    lines: list[str],
    accent: str,
    soft: str,
    metric: str | None = None,
    metric_color: str | None = None,
    metric_size: int = 40,
) -> None:
    shadowed_rect(draw, box, radius=22, fill=WHITE, outline=BORDER, width=2)
    x1, y1, x2, y2 = box
    draw.rounded_rectangle((x1, y1, x2, y1 + 12), radius=6, fill=accent)
    draw.text(
        (x1 + 25, y1 + 23),
        title,
        font=font(26, True),
        fill=INK,
    )
    body_y = y1 + 76
    if metric:
        draw.text(
            (x1 + 25, y1 + 62),
            metric,
            font=font(metric_size, True),
            fill=metric_color or accent,
        )
        body_y = y1 + 121
    draw_lines(
        draw,
        x1 + 25,
        body_y,
        lines,
        size=19,
        fill=MUTED,
        line_gap=5,
    )


def generate(output: Path) -> None:
    image = gradient_background(BG_TOP, BG_BOTTOM)
    draw = ImageDraw.Draw(image)

    # Header
    shadowed_rect(
        draw,
        (70, 48, 3130, 252),
        radius=34,
        fill=NAVY,
        outline="#29486F",
        width=2,
        shadow=True,
    )
    draw.rounded_rectangle((105, 78, 120, 222), radius=8, fill="#37C6A5")
    draw.text((150, 76), "ACT-RL 技术路线图", font=font(68, True), fill=WHITE)
    draw.text(
        (152, 164),
        "从动作分块行为克隆，到闭环纠错与高可靠接触堆叠",
        font=font(30),
        fill="#C7D8EC",
    )
    draw.rounded_rectangle(
        (2450, 78, 3088, 222),
        radius=26,
        fill="#17385C",
        outline="#2E5B88",
        width=2,
    )
    draw.text(
        (2492, 94),
        "当前推荐路线",
        font=font(25, True),
        fill="#B8D5EF",
    )
    draw.text(
        (2492, 130),
        "97%",
        font=font(56, True),
        fill="#52E2BB",
    )
    draw.text(
        (2665, 151),
        "CPU 100 局盲测",
        font=font(26, True),
        fill=WHITE,
    )

    # Top pipeline
    pipeline_y1, pipeline_y2 = 292, 532
    pipeline_x = [70, 675, 1280, 1885, 2490]
    pipeline_width = 570
    pipeline = [
        (
            "01",
            "平台与数据格式",
            "#2563EB",
            "#E7F0FF",
            [
                "2D 质点 → Franka 抓取 → 三色堆叠",
                "腕部 RGB + 关节/环境状态 + 8D 动作",
                "LeRobot 0.7 数据 · MuJoCo 控制",
            ],
        ),
        (
            "02",
            "500 条完整示教",
            "#0E7490",
            "#E3F6FA",
            [
                "seed 0–499 · 407,959 帧 · 40 Hz",
                "新增 200/200 成功 · 600/600 对齐",
                "随机槽位 x/y + 方块 yaw",
            ],
        ),
        (
            "03",
            "观测与阶段条件",
            "#5B4BC4",
            "#EEECFF",
            [
                "robot 8D + env 19D + wrist RGB",
                "+ progress 1D + 阶段 one-hot 4D",
                "progress: 0 / 0.3 / 0.6 / 1.0",
            ],
        ),
        (
            "04",
            "ACT 策略",
            "#B45309",
            "#FFF3D9",
            [
                "CVAE + Transformer 编解码",
                "冻结 BC reference + 可选 actor",
                "行为先验 clamp · 阶段条件输入",
            ],
        ),
        (
            "05",
            "动作块与评估",
            "#0F766E",
            "#E4F7EF",
            [
                "K=12 · 每次完整执行 12 步",
                "笛卡尔直线 / IK / 接触夹持",
                "盲测：CPU 100 局 · seed 7000–7099",
            ],
        ),
    ]
    for x, (number, title, accent, soft, lines) in zip(pipeline_x, pipeline):
        shadowed_rect(
            draw,
            (x, pipeline_y1, x + pipeline_width, pipeline_y2),
            radius=24,
            fill=WHITE,
            outline=BORDER,
            width=2,
        )
        draw.ellipse((x + 24, pipeline_y1 + 22, x + 84, pipeline_y1 + 82), fill=soft)
        draw.text(
            (x + 39, pipeline_y1 + 33),
            number,
            font=font(24, True),
            fill=accent,
        )
        draw.text(
            (x + 102, pipeline_y1 + 29),
            title,
            font=font(29, True),
            fill=INK,
        )
        draw_lines(
            draw,
            x + 28,
            pipeline_y1 + 100,
            lines,
            size=22,
            fill=MUTED,
            line_gap=10,
        )
    for index in range(4):
        arrow_x1 = pipeline_x[index] + pipeline_width + 5
        arrow_x2 = pipeline_x[index + 1] - 7
        draw_arrow(
            draw,
            (arrow_x1, (pipeline_y1 + pipeline_y2) // 2),
            (arrow_x2, (pipeline_y1 + pipeline_y2) // 2),
            color="#71829B",
            width=6,
            head=17,
        )

    # Left method-family panel
    left_box = (70, 575, 790, 1448)
    shadowed_rect(draw, left_box, radius=28, fill=WHITE, outline=BORDER, width=2)
    draw.text((110, 610), "核心方法族", font=font(34, True), fill=INK)
    draw.text(
        (110, 658),
        "跨任务复用的技术积木",
        font=font(21),
        fill=MUTED,
    )
    method_cards = [
        (
            (108, 704, 752, 844),
            "ACT 行为克隆 / SFT",
            [
                "示教 → 条件 VAE → 动作块",
                "ProgressHead 监督 0–1 完成度",
            ],
            BLUE,
            BLUE_SOFT,
        ),
        (
            (108, 858, 752, 1028),
            "动作前缀 / RTC 式异步",
            [
                "前缀动作注入 decoder，续写后缀",
                "随机延迟 + scheduled sampling",
                "异步执行降低块边界 jerk",
            ],
            CYAN,
            CYAN_SOFT,
        ),
        (
            (108, 1042, 752, 1234),
            "Chunk-level RL",
            [
                "PPO：chunk-GAE + clipped ratio",
                "RECAP：优势条件 replay",
                "GRPO：同快照组内相对优势",
                "冻结 BC 行为先验 + 输出 clamp",
            ],
            AMBER,
            AMBER_SOFT,
        ),
        (
            (108, 1248, 752, 1408),
            "Progress / 长程任务",
            [
                "progress 头监控子任务完成度",
                "阈值/阶段状态机串联绿→红→蓝",
                "仿真用真值标签；部署需预测阶段",
            ],
            VIOLET,
            VIOLET_SOFT,
        ),
    ]
    for box, title, lines, accent, soft in method_cards:
        method_card(draw, box, title=title, lines=lines, accent=accent, soft=soft)

    # Main empirical lane panel
    main_panel = (825, 575, 3130, 1448)
    shadowed_rect(draw, main_panel, radius=28, fill="#FBFCFE", outline=BORDER, width=2)
    draw.text(
        (870, 606),
        "Franka 接触堆叠：技术分支与实测结果",
        font=font(35, True),
        fill=INK,
    )
    draw.text(
        (3034, 618),
        "成功率 = 成功局 / 测试局",
        font=font(21),
        fill=MUTED,
        anchor="ra",
    )

    # Lane A
    pill(
        draw,
        870,
        674,
        "A  纯监督与动作块",
        fill=BLUE_SOFT,
        text_fill=BLUE,
        size=22,
    )
    a_boxes = [
        (870, 720, 1305, 900),
        (1350, 720, 1845, 900),
        (1890, 720, 2528, 900),
    ]
    lane_node(
        draw,
        a_boxes[0],
        title="行为克隆基线",
        lines=["300 条 BC · CPU16", "8 步执行 · 不注入 progress"],
        accent=BLUE,
        soft=BLUE_SOFT,
        metric="31.25%",
        metric_color=BLUE,
    )
    lane_node(
        draw,
        a_boxes[1],
        title="动作块长度与执行 horizon",
        lines=["同一模型只执行 8 步：31.25%", "K=12 时执行完整 12 步：68.75%（CPU16）"],
        accent=CYAN,
        soft=CYAN_SOFT,
        metric="68.75%",
        metric_color=CYAN,
    )
    lane_node(
        draw,
        a_boxes[2],
        title="pure-500 ACT（无 DAgger）",
        lines=["随机初始化 · CPU100盲测 · jerk .03084", "progress MAE .1094 · GRPO 后 41%"],
        accent="#3B82F6",
        soft=BLUE_SOFT,
        metric="41%",
        metric_color="#2563EB",
    )
    draw_arrow(draw, (1309, 810), (1344, 810), color="#8796AA")
    draw_arrow(draw, (1849, 810), (1884, 810), color="#8796AA")
    draw_arrow(draw, (2532, 810), (2594, 810), color="#4A9E8E", width=8, head=22)

    # Lane B
    pill(
        draw,
        870,
        925,
        "B  Chunk-level RL 后训练",
        fill=AMBER_SOFT,
        text_fill=AMBER,
        size=22,
    )
    b_boxes = [
        (870, 970, 1395, 1150),
        (1435, 970, 1940, 1150),
        (1980, 970, 2528, 1150),
    ]
    lane_node(
        draw,
        b_boxes[0],
        title="早期 yaw 对齐统一基准",
        lines=[
            "RECAP 100局 97% · GRPO 89%",
            "PPO / RECAP+GRPO 87.5%",
        ],
        accent=AMBER,
        soft=AMBER_SOFT,
        metric="97%",
        metric_color=AMBER,
    )
    lane_node(
        draw,
        b_boxes[1],
        title="接触任务：强化平滑 RECAP",
        lines=["接触 BC：25% → 31.25%", "jerk 下降 32%–38%"],
        accent="#D97706",
        soft=AMBER_SOFT,
        metric="31.25%",
        metric_color="#B45309",
    )
    lane_node(
        draw,
        b_boxes[2],
        title="pure-500：GRPO → RECAP",
        lines=["CPU100盲测：GRPO 41% → RECAP 53%", "jerk .02771 · progress .0983"],
        accent=GREEN_BRIGHT,
        soft=GREEN_SOFT,
        metric="53%",
        metric_color=GREEN,
        metric_size=40,
    )
    draw_arrow(draw, (1399, 1060), (1429, 1060), color="#A58A55")
    draw_arrow(draw, (1944, 1060), (1974, 1060), color="#A58A55")

    # Lane C
    pill(
        draw,
        870,
        1180,
        "C  闭环纠错 DAgger",
        fill=GREEN_SOFT,
        text_fill=GREEN,
        size=22,
    )
    c_boxes = [
        (870, 1225, 1215, 1418),
        (1258, 1225, 1690, 1418),
        (1733, 1225, 2165, 1418),
        (2208, 1225, 2528, 1418),
    ]
    lane_node(
        draw,
        c_boxes[0],
        title="最近邻 DAgger",
        lines=["失败状态单 NN 标签", "跨阶段动作混用", "闭环负结果"],
        accent="#9A6B66",
        soft=RED_SOFT,
        metric="早期失败",
        metric_color="#7A4D49",
    )
    lane_node(
        draw,
        c_boxes[1],
        title="阶段感知 kNN",
        lines=["同阶段 3-NN", "反距离加权 + 距离门控", "成功学生轨迹=正样本"],
        accent=GREEN_BRIGHT,
        soft=GREEN_SOFT,
    )
    lane_node(
        draw,
        c_boxes[2],
        title="远状态连续恢复",
        lines=["脚本 IK 生成恢复轨迹", "80–120 步连续 rollout", "≤7.5 mm / 2° 每控制步"],
        accent="#0F766E",
        soft=GREEN_SOFT,
    )
    lane_node(
        draw,
        c_boxes[3],
        title="500 条 · 两轮 DAgger",
        lines=["第一轮81% → 第二轮盲测", "jerk .00735 · progress .0108"],
        accent="#047857",
        soft=GREEN_SOFT,
        metric="97%",
        metric_color=GREEN,
        metric_size=38,
    )
    draw_arrow(draw, (1219, 1322), (1252, 1322), color="#67A292")
    draw_arrow(draw, (1694, 1322), (1727, 1322), color="#4F9A84")
    draw_arrow(draw, (2169, 1322), (2202, 1322), color="#3F927A")
    draw_arrow(draw, (2532, 1322), (2594, 1322), color="#2A8C70", width=8, head=22)

    # Recommended route card
    winner = (2600, 710, 3092, 1414)
    shadowed_rect(
        draw,
        winner,
        radius=30,
        fill="#103B35",
        outline="#2B8F76",
        width=3,
        shadow=True,
    )
    pill(
        draw,
        2638,
        744,
        "当前推荐路线",
        fill="#D5F6E9",
        text_fill="#075E4D",
        size=22,
    )
    draw_lines(
        draw,
        2638,
        808,
        [
            "500 条示教",
            "progress + 阶段条件",
            "K=12 / 执行12步",
            "两轮连续恢复 DAgger",
            "冻结 ACT · 无额外 RL",
        ],
        size=25,
        fill=WHITE,
        bold=True,
        line_gap=11,
    )
    draw.text((2638, 1018), "97%", font=font(106, True), fill="#54E4BC")
    draw.text(
        (2948, 1084),
        "/ 100",
        font=font(35, True),
        fill="#BDEEDC",
    )
    draw.text(
        (2638, 1136),
        "CPU 盲测 · seed 7000–7099",
        font=font(21),
        fill="#BDEEDC",
    )
    draw.line((2638, 1178, 3054, 1178), fill="#397166", width=2)
    draw_lines(
        draw,
        2638,
        1200,
        [
            "成功局：752.8 步",
            "关节命令 jerk：.00735",
            "progress MAE：.0108",
            "对齐抓取率：85.6%",
        ],
        size=22,
        fill="#E7FFF8",
        line_gap=9,
    )
    draw.ellipse((2988, 756, 3078, 846), fill="#1D5D50", outline="#62CCB0", width=4)
    draw.line((3009, 800, 3028, 819, 3059, 774), fill="#70E6C6", width=11, joint="curve")

    # Bottom conclusions
    draw.text((70, 1480), "路线结论与边界", font=font(34, True), fill=INK)
    conclusion_y1, conclusion_y2 = 1534, 1792
    conclusions = [
        (
            (70, conclusion_y1, 1040, conclusion_y2),
            "已验证有效",
            GREEN,
            GREEN_SOFT,
            "✓",
            [
                "阶段条件：归一化 progress + 4 维 one-hot",
                "K=12 与完整执行 12 步必须匹配",
                "500 条示教 + 两轮连续恢复 DAgger",
                "最终 97%，jerk 0.00735，752.8 步",
            ],
        ),
        (
            (1070, conclusion_y1, 2040, conclusion_y2),
            "有条件有效",
            AMBER,
            AMBER_SOFT,
            "≈",
            [
                "Prefix / RTC 异步执行：降低块边界 jerk",
                "PPO / RECAP / GRPO：依赖任务、奖励与超参",
                "早期 yaw 基准 RECAP 可到 97%",
                "RL 是高成功率后的可选微调，不是通用增益",
            ],
        ),
        (
            (2070, conclusion_y1, 3130, conclusion_y2),
            "负结果与停止条件",
            RED,
            RED_SOFT,
            "×",
            [
                "pure-500 ACT：41%；GRPO：41%；RECAP：53%",
                "旧最近邻 DAgger：单 NN 标签不可靠",
                "97% 基线上 RECAP+GRPO：93.75–96.88%",
                "pure-500 顺序 RL 仍远低于 DAgger 97%",
            ],
        ),
    ]
    for box, title, accent, soft, symbol, lines in conclusions:
        shadowed_rect(draw, box, radius=26, fill=WHITE, outline=BORDER, width=2)
        x1, y1, x2, y2 = box
        draw.rounded_rectangle((x1, y1, x2, y1 + 18), radius=9, fill=accent)
        draw.ellipse((x1 + 28, y1 + 42, x1 + 92, y1 + 106), fill=soft)
        draw.text(
            (x1 + 60, y1 + 72),
            symbol,
            font=font(34, True),
            fill=accent,
            anchor="mm",
        )
        draw.text((x1 + 112, y1 + 46), title, font=font(30, True), fill=INK)
        draw_lines(
            draw,
            x1 + 34,
            y1 + 126,
            lines,
            size=22,
            fill=MUTED,
            line_gap=10,
        )

    # Footer
    footer = (70, 1824, 3130, 1968)
    shadowed_rect(
        draw,
        footer,
        radius=24,
        fill=NAVY,
        outline="#2C4A6E",
        width=2,
        shadow=True,
    )
    draw.text(
        (108, 1852),
        "评估口径",
        font=font(23, True),
        fill="#7FE1C5",
    )
    draw.text(
        (108, 1890),
        "成功率来自 MuJoCo CPU 评估；早期基准使用各自未参与选择的测试集，不能跨设置直接相减。",
        font=font(21),
        fill="#D5E1F0",
    )
    draw.text(
        (1735, 1852),
        "部署边界",
        font=font(23, True),
        fill="#F6C86B",
    )
    draw.text(
        (1735, 1890),
        "当前仿真评估使用环境真值 progress/阶段；真机需预测 progress 或显式任务管理器。",
        font=font(21),
        fill="#D5E1F0",
    )
    draw.text(
        (108, 1940),
        "来源：docs/stack_contact_grasp.md  ·  docs/stack_300_benchmark.md  ·  docs/技术路线总结.md",
        font=font(18),
        fill="#8FA8C4",
    )
    draw.text(
        (3088, 1940),
        "ACT-RL · Technical Roadmap",
        font=font(18, True),
        fill="#8FA8C4",
        anchor="ra",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG", optimize=True, dpi=(180, 180))
    print(f"wrote {output} ({WIDTH}x{HEIGHT})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs" / "assets" / "act_rl_technical_roadmap.png",
    )
    return parser.parse_args()


if __name__ == "__main__":
    generate(parse_args().output.resolve())
