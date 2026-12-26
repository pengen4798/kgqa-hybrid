# -*- coding: utf-8 -*-
"""遗传算法路径优化：在 A* 候选路径之外重组/变异出新的关系序列。

个体 = 一条完整实体路径；
适应度 = 与 A* 相同的语义分（含关系重复衰减，支持位置感知打分）；
交叉 = 两条路径在同一深度的公共实体处交换后缀（保证拼接后仍连通）；
变异 = 替换某一跳的关系，再随机补全剩余跳数。
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional

from .kg import KnowledgeGraph
from .search import Path, astar_search
from .search_mcts import rel_scores


def path_score(scorer, question: str, relations: List[str], max_hops: int,
               decay: float, memo: Dict) -> float:
    """逐跳取分（深度相关），含同一关系重复出现的衰减。"""
    total, seen = 0.0, []
    for i, r in enumerate(relations):
        sc = rel_scores(scorer, question, [r], memo, i, max_hops)
        total += sc.get(r, 0.0) * (decay ** seen.count(r))
        seen.append(r)
    return total


def ga_search(
    kg: KnowledgeGraph,
    question: str,
    topic: str,
    max_hops: int,
    scorer,
    pop_size: int = 50,
    generations: int = 30,
    top_k: int = 5,
    max_relations: int = 5,
    max_tails: int = 15,
    repeat_decay: float = 0.5,
    p_cross: float = 0.7,
    p_mut: float = 0.3,
    elite: int = 2,
    seed: int = 0,
    seeds: Optional[List[Path]] = None,
) -> List[Path]:
    if not topic or topic not in kg.entities:
        return []

    rng = random.Random(seed)
    memo: Dict = {}

    def top_rels(entity: str, depth: int) -> List[str]:
        rels = kg.relation_candidates(entity)
        if not rels:
            return []
        sc = rel_scores(scorer, question, rels, memo, depth, max_hops)
        return sorted(rels, key=lambda r: sc.get(r, 0.0), reverse=True)[:max_relations]

    def tails_of(entity: str, rel: str) -> List[str]:
        return [t for rr, t, _ in kg.neighbors_undirected(entity) if rr == rel][:max_tails]

    def make_path(ents: List[str], rels: List[str]) -> Path:
        return Path(ents, rels, path_score(scorer, question, rels, max_hops, repeat_decay, memo))

    def complete(entities: List[str], relations: List[str]) -> Optional[Path]:
        """从已有前缀随机补全到 max_hops；补不全则返回 None。"""
        ents, rels = list(entities), list(relations)
        while len(rels) < max_hops:
            cand = top_rels(ents[-1], len(rels))
            if not cand:
                return None
            rel = rng.choice(cand)
            tails = tails_of(ents[-1], rel)
            if not tails:
                return None
            ents.append(rng.choice(tails))
            rels.append(rel)
        return make_path(ents, rels)

    def random_individual() -> Optional[Path]:
        return complete([topic], [])

    # ---- 初始化：A* 候选 + 随机个体 ----
    if seeds is None:
        seeds = astar_search(
            kg, question, topic, max_hops, scorer, top_k=max(pop_size // 2, 10),
            max_relations=max_relations, max_tails=max_tails, repeat_decay=repeat_decay,
        )
    population: List[Path] = list(seeds)
    while len(population) < pop_size:
        ind = random_individual()
        if ind is None:
            break
        population.append(ind)
    if not population:
        return []
    population = population[:pop_size]

    def tournament() -> Path:
        cand = rng.sample(population, k=min(3, len(population)))
        return max(cand, key=lambda p: p.score)

    for _ in range(generations):
        population.sort(key=lambda p: p.score, reverse=True)
        nxt: List[Path] = population[:elite]  # 精英保留

        while len(nxt) < pop_size:
            p1 = tournament()
            child: Optional[Path] = None

            # 交叉：同一深度的公共实体处交换后缀
            if rng.random() < p_cross:
                p2 = tournament()
                common = [
                    i for i in range(1, max_hops)
                    if i < len(p1.entities) and p1.entities[i] in p2.entities[1:]
                ]
                if common:
                    i = rng.choice(common)
                    j = p2.entities.index(p1.entities[i], 1)
                    if j == i:
                        ents = p1.entities[: i + 1] + p2.entities[i + 1 :]
                        rels = p1.relations[:i] + p2.relations[i:]
                        if len(rels) == max_hops:
                            child = make_path(ents, rels)

            # 变异：替换某一跳关系后补全
            if child is None and rng.random() < p_mut:
                i = rng.randrange(max_hops)
                base = p1.entities[: i + 1]
                prefix_rels = p1.relations[:i]
                cand = [r for r in top_rels(base[-1], i) if r not in prefix_rels] or top_rels(base[-1], i)
                if cand:
                    rel = rng.choice(cand)
                    tails = tails_of(base[-1], rel)
                    if tails:
                        child = complete(base + [rng.choice(tails)], prefix_rels + [rel])

            if child is None:
                child = p1
            nxt.append(child)

        population = nxt

    population.sort(key=lambda p: p.score, reverse=True)
    out, seen = [], set()
    for p in population:
        key = tuple(p.entities)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
        if len(out) >= top_k:
            break
    return out
