"""生成论文框架总览图 results/figures/framework.png。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(7.4, 4.1), dpi=300)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

STAGES = [
    (
        "① 图谱与问题解析",
        "#2f5597",
        [
            "MetaQA：13.5 万三元组",
            "4.3 万实体 / 9 种关系",
            "主题实体链接 [e] → 节点",
            "双向邻接，top-5 关系",
        ],
    ),
    (
        "② 语义引导路径搜索",
        "#1f7a5c",
        [
            "LLM + TF-IDF 关系打分",
            "位置感知 last / bridge",
            "重复关系衰减 0.5",
            "A*：语义分 + 跳数上界",
            "并列裁决：证据支持度",
        ],
    ),
    (
        "③ 证据聚合与校准",
        "#a35a00",
        [
            "答案聚合与支持度",
            "6 维证据特征校准",
            "对比式重排（λ 权重）",
            "输出校准置信度 p",
        ],
    ),
    (
        "④ 决策与交互",
        "#6b3fa0",
        [
            "Top-k 答案 + 证据子图",
            "p < τ 时拒答",
            "风险—覆盖率曲线",
            "FastAPI + Streamlit",
        ],
    ),
]

x0, y_top, box_h, gap = 0.012, 0.90, 0.62, 0.032
box_w = (1 - 2 * x0 - 3 * gap) / 4

for i, (title, color, lines) in enumerate(STAGES):
    x = x0 + i * (box_w + gap)
    ax.add_patch(
        FancyBboxPatch(
            (x, y_top - box_h),
            box_w,
            box_h,
            boxstyle="round,pad=0.003,rounding_size=0.012",
            linewidth=1.0,
            edgecolor=color,
            facecolor=color + "0d",
            zorder=2,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x, y_top - 0.10),
            box_w,
            0.10,
            boxstyle="round,pad=0.003,rounding_size=0.012",
            linewidth=0,
            facecolor=color,
            zorder=3,
        )
    )
    ax.text(
        x + box_w / 2,
        y_top - 0.05,
        title,
        ha="center",
        va="center",
        color="white",
        fontsize=8.2,
        fontweight="bold",
        zorder=4,
    )
    for j, line in enumerate(lines):
        ax.text(
            x + 0.010,
            y_top - 0.165 - j * 0.092,
            "· " + line,
            ha="left",
            va="center",
            fontsize=6.6,
            color="#1a1a1a",
            zorder=4,
        )
    if i < 3:
        ax.add_patch(
            FancyArrowPatch(
                (x + box_w + 0.002, y_top - box_h / 2),
                (x + box_w + gap - 0.002, y_top - box_h / 2),
                arrowstyle="-|>",
                mutation_scale=8,
                linewidth=1.0,
                color="#555555",
                zorder=5,
            )
        )

bar_h = 0.175
ax.add_patch(
    FancyBboxPatch(
        (x0, 0.06),
        1 - 2 * x0,
        bar_h,
        boxstyle="round,pad=0.003,rounding_size=0.012",
        linewidth=0.9,
        edgecolor="#8a8a8a",
        facecolor="#f4f4f4",
        zorder=2,
    )
)
ax.text(
    x0 + 0.012,
    0.06 + bar_h - 0.042,
    "对照与消融（同一评测协议：MetaQA test 前 200 题，Hits@1）",
    ha="left",
    va="center",
    fontsize=7.2,
    fontweight="bold",
    color="#333333",
    zorder=4,
)
ax.text(
    x0 + 0.012,
    0.06 + bar_h - 0.088,
    "打分器：词法 TF-IDF / LLM / 混合(α=0.1) / +位置感知    搜索：A* / MCTS / GA / 集成    置信：raw / Platt / 6 维证据特征",
    ha="left",
    va="center",
    fontsize=6.3,
    color="#333333",
    zorder=4,
)
ax.text(
    x0 + 0.012,
    0.06 + 0.030,
    "部署：FastAPI 后端 + Streamlit 前端，支持单题推理与基线并排对比",
    ha="left",
    va="center",
    fontsize=6.3,
    color="#333333",
    zorder=4,
)

for i in (1, 2):
    x = x0 + i * (box_w + gap) + box_w / 2
    ax.add_patch(
        FancyArrowPatch(
            (x, y_top - box_h - 0.004),
            (x, 0.06 + bar_h + 0.004),
            arrowstyle="-|>",
            mutation_scale=7,
            linewidth=0.7,
            linestyle=(0, (3, 2)),
            color="#999999",
            zorder=1,
        )
    )

out = Path(__file__).resolve().parents[1] / "results" / "figures" / "framework.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out)
