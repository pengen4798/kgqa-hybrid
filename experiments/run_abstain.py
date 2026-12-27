# -*- coding: utf-8 -*-
"""拒答实验：风险—覆盖率曲线与幻觉率。

对每题给出置信信号，按信号降序排列；覆盖率 c 表示只回答最靠前的 c 比例：
  - 已回答中的错误率（幻觉率）
  - AURC = 各覆盖率下风险的平均值（越小越好）
对比三种信号：原始路径分 / 朴素对比分（最高分−第二名）/ 校准概率（证据结构特征）。

用法：python experiments/run_abstain.py --hop 3 --limit 200 --dev-limit 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.calibrate import EvidenceCalibrator, auc_score  # noqa: E402
from src.contrastive import FEATURES  # noqa: E402
from src.kg import KnowledgeGraph  # noqa: E402
from src.pipeline import build_scorer, collect_records, load_qa  # noqa: E402


def risk_coverage(signal, correct, points: int = 50):
    """按 signal 降序排列，返回 (coverage 网格, 风险网格, AURC)。"""
    signal = np.asarray(signal, dtype=float)
    wrong = 1.0 - np.asarray(correct, dtype=float)
    order = np.argsort(-signal, kind="mergesort")
    w = wrong[order]
    n = len(w)
    cum_risk = np.cumsum(w) / np.arange(1, n + 1)
    aurc = float(cum_risk.mean())
    grid = np.linspace(1.0 / n, 1.0, min(points, n))
    idx = np.clip((grid * n).round().astype(int) - 1, 0, n - 1)
    return grid, cum_risk[idx], aurc


def error_at(signal, correct, cov: float) -> float:
    signal = np.asarray(signal, dtype=float)
    wrong = 1.0 - np.asarray(correct, dtype=float)
    order = np.argsort(-signal, kind="mergesort")
    k = max(1, int(round(cov * len(signal))))
    return float(wrong[order][:k].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/metaqa"))
    ap.add_argument("--hop", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--dev-limit", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--llm-top-k", type=int, default=9)
    ap.add_argument("--eps", type=float, default=0.3)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    kg = KnowledgeGraph.from_file(Path(args.data) / "kb/kb.txt")
    scorer = build_scorer(kg, "full", alpha=args.alpha, llm_top_k=args.llm_top_k, eps=args.eps)

    dev_rows = load_qa(Path(args.data) / f"{args.hop}-hop/vanilla/qa_dev.txt", args.dev_limit)
    test_rows = load_qa(Path(args.data) / f"{args.hop}-hop/vanilla/qa_test.txt", args.limit)
    dev = collect_records(kg, dev_rows, args.hop, scorer, top_k=args.top_k, lam=0.0, eps=args.eps)
    test = collect_records(kg, test_rows, args.hop, scorer, top_k=args.top_k, lam=0.0, eps=args.eps)

    y_dev = np.array([r["correct"] for r in dev], dtype=float)
    y = np.array([r["correct"] for r in test], dtype=float)
    X_dev = np.array([[r["features"][f] for f in FEATURES] for r in dev], dtype=float)
    X_test = np.array([[r["features"][f] for f in FEATURES] for r in test], dtype=float)
    cal = EvidenceCalibrator().fit(X_dev, y_dev)
    p = cal.predict_proba(X_test)

    print(f"[data] dev={len(dev)} test={len(test)} hits@1={y.mean():.3f} 校准AUC={auc_score(p, y):.3f}")

    signals = {
        "raw": X_test[:, 0],                                  # 原始路径分
        "naive_contrast": np.array([r["margin"] for r in test]),  # 朴素对比分（最高−第二名）
        "calibrated": p,                                      # 证据结构特征校准概率
    }
    coverages = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    curves = {}
    for name, sig in signals.items():
        grid, risk, aurc = risk_coverage(sig, y)
        curves[name] = {
            "aurc": round(aurc, 4),
            "error_at_coverage": {f"{c:.1f}": round(error_at(sig, y, c), 4) for c in coverages},
            "curve": {
                "coverage": [round(float(x), 3) for x in grid],
                "risk": [round(float(v), 4) for v in risk],
            },
        }
        print(f"[{name:15s}] AURC={aurc:.4f}  " +
              "  ".join(f"cov{c:.1f}={error_at(sig, y, c):.3f}" for c in coverages))

    result = {
        "hop": args.hop,
        "top_k": args.top_k,
        "n_dev": len(dev),
        "n_test": len(test),
        "hits@1": round(float(y.mean()), 4),
        "calib_auc": round(auc_score(p, y), 4),
        "coverages": coverages,
        "signals": curves,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"abstain_{args.hop}hop.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
