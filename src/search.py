# -*- coding: utf-8 -*-
"""语义引导的 A* 路径搜索（最小可用版）。"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List

from .kg import KnowledgeGraph


def score_relations(scorer, question: str, rels: List[str], depth: int | None = None,
                    max_hops: int | None = None) -> Dict[str, float]:
    """统一打分入口：打分器若支持位置感知（score_many_at）就按深度取分。"""
    fn = getattr(scorer, "score_many_at", None)
    if fn is not None and depth is not None and max_hops is not None:
        return fn(question, rels, depth, max_hops)
    return scorer.score_many(question, rels)


@dataclass
class Path:
    entities: List[str]
    relations: List[str]
    score: float = 0.0

    @property
    def answer(self) -> str:
        return self.entities[-1] if self.entities else ""


def astar_search(
    kg: KnowledgeGraph,
    question: str,
    topic: str,
    max_hops: int,
    scorer,
    top_k: int = 5,
    max_relations: int = 5,
    max_tails: int = 15,
    max_expansions: int = 2000,
    repeat_decay: float = 0.5,
) -> List[Path]:
    """在知识图谱上按 f = 已得语义分 + 剩余跳数上界 做最佳优先搜索。

    关系分在 [0,1]，因此 h=(剩余跳数)*1.0 是可采纳上界。

    repeat_decay：同一关系在路径中第 k 次出现时，贡献乘以 decay^k。
    没有这一项时，「同一高分关系连用三次」的路径得分与正确路径并列，
    会让搜索返回错误答案（见 experiments/error_analysis.py 的诊断）。
    """
    if not topic or topic not in kg.entities:
        return []

    counter = 0
    start = Path([topic], [], 0.0)
    heap = [(-(float(max_hops)), counter, start)]
    best_seen = {}
    results: List[Path] = []
    expansions = 0

    while heap and expansions < max_expansions:
        neg_f, _, path = heapq.heappop(heap)
        depth = len(path.relations)

        if depth == max_hops:
            results.append(path)
            if len(results) >= top_k:
                break
            continue

        state_key = (path.entities[-1], depth)
        if best_seen.get(state_key, -1e9) >= path.score:
            continue
        best_seen[state_key] = path.score
        expansions += 1

        rels = kg.relation_candidates(path.entities[-1])
        if not rels:
            continue

        scores = score_relations(scorer, question, rels, depth, max_hops)
        top_rels = sorted(rels, key=lambda r: scores.get(r, 0.0), reverse=True)[:max_relations]

        for rel in top_rels:
            tails = [t for rr, t, _ in kg.neighbors_undirected(path.entities[-1]) if rr == rel][:max_tails]
            for tail in tails:
                # 同一关系重复出现时按 decay 衰减，避免"刷分"路径与正确路径并列
                used = path.relations.count(rel)
                new_score = path.score + scores.get(rel, 0.0) * (repeat_decay ** used)
                new_path = Path(path.entities + [tail], path.relations + [rel], new_score)
                counter += 1
                f = new_score + (max_hops - depth - 1) * 1.0
                heapq.heappush(heap, (-f, counter, new_path))

    # 并列裁决：路径分只依赖「关系序列」，不依赖实体，因此同一关系序列指向的多个
    # 候选答案常常完全同分。若只按得分排序，并列时由堆的弹出顺序（实现细节）决定，
    # 结果会随 top_k / 展开预算漂移。这里改用「证据支持度」——同一答案被多少条
    # 候选路径支持——作为并列时的确定性裁决依据。
    support: Dict[str, int] = {}
    for p in results:
        support[p.answer] = support.get(p.answer, 0) + 1
    results.sort(key=lambda p: (round(p.score, 9), support[p.answer]), reverse=True)
    return results[:top_k]
