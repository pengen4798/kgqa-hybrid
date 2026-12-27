# -*- coding: utf-8 -*-
"""置信度校准实验：dev 上拟合，test 上评估 ECE / Brier / AUC。

对比三种置信度来源：
  1. raw 路径分（归一化到 [0,1] 直接当概率）
  2. raw 的一维 Platt scaling
  3. 证据结构特征的多特征逻辑回归（并列规模、支持度份额等）

用法：python experiments/run_calibration.py --hop 3 --dev-limit 200 --test-limit 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.calibrate import (  # noqa: E402
    EvidenceCalibrator,
    PlattScaler,
    auc_score,
    brier_score,
    expected_calibration_error,
    log_loss,
)
from src.contrastive import FEATURES  # noqa: E402
from src.kg import KnowledgeGraph  # noqa: E402
from src.pipeline import build_scorer, collect_records, load_qa, q_text  # noqa: E402


def check_coverage(kg, rows, scorer) -> int:
    """检查 dev 模板是否已被 LLM / 位置打分缓存覆盖。"""
    pos, llm = scorer.pos, scorer.base.llm
    templates = {q_text(q) for q, _ in rows}
    miss_llm = [t for t in templates if any(llm._key(t, r) not in llm.cache for r in kg.relations)]
    miss_pos = [t for t in templates if pos._key(t) not in pos.cache]
    if miss_llm or miss_pos:
        print(f"[覆盖] 模板 {len(templates)} 个，LLM 缺 {len(miss_llm)}，位置打分缺 {len(miss_pos)}")
        for t in (miss_llm or miss_pos)[:5]:
            print("   缺:", repr(t))
    return max(len(miss_llm), len(miss_pos))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/metaqa"))
    ap.add_argument("--hop", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--dev-limit", type=int, default=200)
    ap.add_argument("--test-limit", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--llm-top-k", type=int, default=9)
    ap.add_argument("--eps", type=float, default=0.3)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--n-list", default="50,100,200")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    kg = KnowledgeGraph.from_file(Path(args.data) / "kb/kb.txt")
    scorer = build_scorer(kg, "full", alpha=args.alpha, llm_top_k=args.llm_top_k, eps=args.eps)

    dev_qa = load_qa(Path(args.data) / f"{args.hop}-hop/vanilla/qa_dev.txt", args.dev_limit)
    test_qa = load_qa(Path(args.data) / f"{args.hop}-hop/vanilla/qa_test.txt", args.test_limit)
    missing = check_coverage(kg, dev_qa, scorer)
    if missing:
        print(f"[退出] dev 还有 {missing} 个模板未预热，先跑 warm_pos / run_baseline --split dev --warm-only")
        sys.exit(1)

    print(f"[collect] dev {len(dev_qa)} 题 / test {len(test_qa)} 题，hop={args.hop}，top_k={args.top_k}")
    dev = collect_records(kg, dev_qa, args.hop, scorer, top_k=args.top_k, lam=0.0, eps=args.eps)
    test = collect_records(kg, test_qa, args.hop, scorer, top_k=args.top_k, lam=0.0, eps=args.eps)

    y_dev = np.array([r["correct"] for r in dev], dtype=float)
    y_test = np.array([r["correct"] for r in test], dtype=float)
    X_dev = np.array([[r["features"][f] for f in FEATURES] for r in dev], dtype=float)
    X_test = np.array([[r["features"][f] for f in FEATURES] for r in test], dtype=float)
    raw_dev, raw_test = X_dev[:, 0], X_test[:, 0]
    print(f"[acc] dev={y_dev.mean():.3f}  test={y_test.mean():.3f}")

    def evaluate(name: str, p: np.ndarray) -> dict:
        ece, bins = expected_calibration_error(p, y_test, n_bins=10)
        out = {
            "ece": round(ece, 4),
            "brier": round(brier_score(p, y_test), 4),
            "nll": round(log_loss(p, y_test), 4),
            "auc": round(auc_score(p, y_test), 4),
            "mean_prob": round(float(np.mean(p)), 4),
            "bins": bins,
        }
        print(f"[{name:16s}] ECE={out['ece']:.4f} Brier={out['brier']:.4f} "
              f"NLL={out['nll']:.4f} AUC={out['auc']:.3f} mean_p={out['mean_prob']:.3f}")
        return out

    results = {}
    # 1) raw 直接当概率
    results["raw"] = evaluate("raw score", np.clip(raw_test, 0, 1))
    # 2) raw 的一维 Platt
    platt = PlattScaler().fit(raw_dev, y_dev)
    results["platt_1d"] = evaluate("platt(raw)", platt.predict(raw_test))
    # 3) 证据结构特征
    n_list = [int(x) for x in args.n_list.split(",") if x.strip()]
    rng = np.random.RandomState(0)
    per_n = {}
    for n in n_list:
        eces, briers, aucs = [], [], []
        for _ in range(args.seeds):
            idx = rng.permutation(len(dev))[: min(n, len(dev))]
            cal = EvidenceCalibrator().fit(X_dev[idx], y_dev[idx])
            p = cal.predict_proba(X_test)
            eces.append(expected_calibration_error(p, y_test)[0])
            briers.append(brier_score(p, y_test))
            aucs.append(auc_score(p, y_test))
        per_n[str(n)] = {
            "ece_mean": round(float(np.mean(eces)), 4),
            "ece_std": round(float(np.std(eces)), 4),
            "brier_mean": round(float(np.mean(briers)), 4),
            "auc_mean": round(float(np.mean(aucs)), 4),
        }
        print(f"[evidence n={n:3d}] ECE={per_n[str(n)]['ece_mean']:.4f}±{per_n[str(n)]['ece_std']:.4f} "
              f"Brier={per_n[str(n)]['brier_mean']:.4f} AUC={per_n[str(n)]['auc_mean']:.3f}")

    full = EvidenceCalibrator().fit(X_dev, y_dev)
    p_full = full.predict_proba(X_test)
    results["evidence_full"] = evaluate("evidence(full)", p_full)
    results["evidence_full"]["model"] = full.to_dict()

    result = {
        "hop": args.hop,
        "top_k": args.top_k,
        "n_dev": len(dev),
        "n_test": len(test),
        "acc_dev": round(float(y_dev.mean()), 4),
        "acc_test": round(float(y_test.mean()), 4),
        "features": FEATURES,
        "raw": results["raw"],
        "platt_1d": results["platt_1d"],
        "platt_1d_params": {"a": round(platt.a, 4), "b": round(platt.b, 4)},
        "evidence": {
            "by_n": per_n,
            "seeds": args.seeds,
            "full": results["evidence_full"],
        },
        "feature_importance": {
            f: round(float(c), 3) for f, c in zip(FEATURES, full.coef)
        },
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"calibration_{args.hop}hop.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("特征权重:", result["feature_importance"])
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
