# -*- coding: utf-8 -*-
"""对比式证据：把「竞争答案的结构」显式算出来，用于置信度与拒答。

为什么不是简单的「最高分 − 第二名分」：
路径分只依赖「关系序列」，与实体无关，因此同一关系序列指向的多个候选答案
常常**完全同分**。实测 3-hop 有 90% 的题最高分与第二名并列，朴素对比分恒为 0，
不携带任何信息（这是一条负结果，写进论文的「问题与改进」）。

所以对比式证据取下面这组结构化量，它们才真正区分「有唯一强证据」与「证据分散」：
  - tie_size    ：与最高分并列的候选答案数
  - n_cand      ：候选答案总数
  - sup_share   ：最高分答案的支持路径数 / 全部候选支持路径数（证据份额）
  - sup_ratio   ：最高分答案支持度 / 次高答案支持度
  - unique_top  ：最高分是否唯一
  - contrast    ：朴素对比分 max s(a) − λ·max s(¬a)（保留作为对照）
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

FEATURES = ["raw", "tie_size", "n_cand", "sup_share", "sup_ratio", "unique_top"]


@dataclass
class Evidence:
    answer: str
    best_score: float      # 支持该答案的最高路径分
    support: int           # 支持路径条数
    other_best: float      # 其它答案的最高路径分
    contrast: float        # S(a) = best_score − λ · other_best


def aggregate_by_answer(paths) -> Dict[str, tuple]:
    """按答案聚合候选路径：answer -> (最高分, 支持路径数, 原始答案)。"""
    agg: Dict[str, list] = {}
    for p in paths:
        key = p.answer.strip().lower()
        if not key:
            continue
        if key not in agg:
            agg[key] = [p.score, 1, p.answer]
        else:
            agg[key][0] = max(agg[key][0], p.score)
            agg[key][1] += 1
    return {k: (v[0], v[1], v[2]) for k, v in agg.items()}


def rank_answers(paths, lam: float = 1.0) -> List[Evidence]:
    """按对比分排序候选答案。lam=0 时等价于按最高路径分排序（并列按支持度裁决）。"""
    agg = aggregate_by_answer(paths)
    if not agg:
        return []
    scores = {k: v[0] for k, v in agg.items()}
    out: List[Evidence] = []
    for ans, (best, cnt, raw) in agg.items():
        other = max((s for k, s in scores.items() if k != ans), default=0.0)
        out.append(Evidence(raw, float(best), int(cnt), float(other), float(best - lam * other)))
    out.sort(key=lambda e: (round(e.contrast, 9), round(e.best_score, 9), e.support), reverse=True)
    return out


def evidence_features(
    paths, hops: int, eps: float = 0.3, lam: float = 1.0, ranked: Optional[List[Evidence]] = None
) -> Dict[str, float]:
    """把候选证据汇总成置信度特征。"""
    ranked = ranked if ranked is not None else rank_answers(paths, lam)
    if not ranked:
        return {k: 0.0 for k in FEATURES}
    top = ranked[0]
    best = top.best_score
    tie = [e for e in ranked if abs(e.best_score - best) < 1e-9]
    total_sup = sum(e.support for e in ranked) or 1
    second_sup = max([e.support for e in ranked[1:]], default=0) or 1
    raw = min(1.0, max(0.0, best / (hops * (1.0 + eps))))
    return {
        "raw": float(raw),
        "tie_size": float(len(tie)),
        "n_cand": float(len(ranked)),
        "sup_share": float(top.support / total_sup),
        "sup_ratio": float(top.support / second_sup),
        "unique_top": 1.0 if len(tie) == 1 else 0.0,
    }


def decide(paths, lam: float = 1.0, tau: float = 0.0) -> Dict[str, object]:
    """返回排序后的候选与是否拒答（朴素对比分版，用于界面对照）。"""
    ranked = rank_answers(paths, lam)
    if not ranked:
        return {"answer": None, "abstain": True, "contrast": 0.0, "margin": 0.0,
                "candidates": [], "reason": "no_path"}
    top = ranked[0]
    abstain = top.contrast < tau
    return {
        "answer": top.answer,
        "abstain": abstain,
        "contrast": top.contrast,
        "margin": top.best_score - top.other_best,
        "best_score": top.best_score,
        "runner_up": ranked[1].answer if len(ranked) > 1 else None,
        "candidates": ranked,
        "reason": "low_contrast" if abstain else "ok",
    }
