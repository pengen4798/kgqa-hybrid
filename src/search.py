# -*- coding: utf-8 -*-
"""语义引导的 A* 路径搜索（最小可用版）。"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import List

from .kg import KnowledgeGraph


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
) -> List[Path]:
    """在知识图谱上按 f = 已得语义分 + 剩余跳数上界 做最佳优先搜索。

    关系分在 [0,1]，因此 h=(剩余跳数)*1.0 是可采纳上界。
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

        scores = scorer.score_many(question, rels)
        top_rels = sorted(rels, key=lambda r: scores.get(r, 0.0), reverse=True)[:max_relations]

        for rel in top_rels:
            tails = [t for rr, t, _ in kg.neighbors_undirected(path.entities[-1]) if rr == rel][:max_tails]
            for tail in tails:
                new_score = path.score + scores.get(rel, 0.0)
                new_path = Path(path.entities + [tail], path.relations + [rel], new_score)
                counter += 1
                f = new_score + (max_hops - depth - 1) * 1.0
                heapq.heappush(heap, (-f, counter, new_path))

    results.sort(key=lambda p: p.score, reverse=True)
    return results[:top_k]
