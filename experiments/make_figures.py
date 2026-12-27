# -*- coding: utf-8 -*-
"""生成论文图表：可靠性图、风险—覆盖率曲线、各方法 Hits@1 对比。

用法：python experiments/make_figures.py
输出：results/figures/*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RES = ROOT / "results"
FIG = RES / "figures"

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def fig_reliability(hop: int = 3) -> None:
    p = RES / f"calibration_{hop}hop.json"
    if not p.exists():
        print(f"[skip] {p.name} 不存在")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    raw_bins = d["raw"]["bins"]
    cal_bins = d["evidence"]["full"]["bins"]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    for ax, bins, title, ece in (
        (axes[0], raw_bins, "Before calibration (raw path score)", d["raw"]["ece"]),
        (axes[1], cal_bins, "After evidence-based calibration (dev labels)", d["evidence"]["full"]["ece"]),
    ):
        xs, conf, acc = [], [], []
        for i, b in enumerate(bins):
            if not b["n"]:
                continue
            xs.append((b["lo"] + b["hi"]) / 2)
            conf.append(b["conf"])
            acc.append(b["acc"])
        ax.bar(xs, acc, width=0.085, color="#c7d2fe", edgecolor="#6366f1", label="Accuracy")
        ax.plot(xs, conf, "o-", color="#dc2626", lw=1.6, ms=5, label="Confidence")
        ax.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Predicted confidence")
        ax.set_title(f"{title}\nECE={ece:.3f}", fontsize=10)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    axes[0].set_ylabel("Empirical accuracy")
    fig.tight_layout()
    out = FIG / f"reliability_{hop}hop.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def fig_risk_coverage(hop: int = 3) -> None:
    p = RES / f"abstain_{hop}hop.json"
    if not p.exists():
        print(f"[skip] {p.name} 不存在")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    labels = {
        "raw": "raw path score",
        "naive_contrast": "naive contrast (top1 - top2)",
        "calibrated": "calibrated probability",
    }
    colors = {"raw": "#94a3b8", "naive_contrast": "#6366f1", "calibrated": "#dc2626"}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, sig in d["signals"].items():
        c = sig["curve"]
        ax.plot(c["coverage"], c["risk"], lw=1.8,
                color=colors.get(name, "#111827"),
                label=f"{labels.get(name, name)}  (AURC={sig['aurc']:.3f})")
    ax.set_xlabel("Coverage (fraction of questions answered)")
    ax.set_ylabel("Error rate on answered questions")
    ax.set_xlim(0.05, 1.0)
    ax.set_ylim(0, max(0.5, ax.get_ylim()[1]))
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(f"Risk–coverage curve, MetaQA {hop}-hop (n={d['n_test']})", fontsize=10)
    fig.tight_layout()
    out = FIG / f"risk_coverage_{hop}hop.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def fig_methods() -> None:
    specs = [
        ("lexical", "lexical_d0.5", "Lexical + A*"),
        ("llm", "llm_d0.5", "LLM scoring + A*"),
        ("composite", "composite_a0.1_k9_d0.5", "Hybrid scoring + A*"),
        ("full", "composite_a0.1_k9_d0.5_pos", "+ position-aware"),
    ]
    hops = [1, 2, 3]
    data = {}
    for key, tag, _ in specs:
        vals = []
        for h in hops:
            f = RES / f"baseline_{h}hop_{tag}.json"
            if not f.exists():
                vals.append(None)
                continue
            vals.append(json.loads(f.read_text(encoding="utf-8"))["hits@1"])
        data[key] = vals
    if all(v is None for vals in data.values() for v in vals):
        print("[skip] 没有基线结果")
        return

    import numpy as np

    x = np.arange(len(hops))
    w = 0.2
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    palette = ["#cbd5e1", "#93c5fd", "#6366f1", "#dc2626"]
    for i, (key, _, label) in enumerate(specs):
        vals = [v if v is not None else 0 for v in data[key]]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, label=label, color=palette[i])
        for b, v in zip(bars, data[key]):
            if v is not None:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}-hop" for h in hops])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Hits@1")
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="lower right")
    ax.set_title("MetaQA test (first 200 questions per hop)", fontsize=10)
    fig.tight_layout()
    out = FIG / "methods_hits1.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    for h in (2, 3):
        fig_reliability(h)
        fig_risk_coverage(h)
    fig_methods()
