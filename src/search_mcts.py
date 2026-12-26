# -*- coding: utf-8 -*-
"""语义引导的 MCTS 路径搜索。

用途：3-hop 分支爆炸时，A* 的 beam 容易把正确路径挤出去；
MCTS 用同一套语义打分做有限预算的随机探索，按 UCT 平衡「已知高分路径」与「探索不足的分支」。
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

from .kg import KnowledgeGraph
from .search import Path, score_relations


def rel_scores(scorer, question: str, rels: List[str], memo: Dict,
               depth: int | None = None, max_hops: int | None = None) -> Dict[str, float]:
    """带记忆的关系打分：同一 (问题模板, 深度, 关系集合) 只调用一次打分器。"""
    key = (question, depth, tuple(sorted(rels)))
    if key in memo:
        return memo[key]
    got = score_relations(scorer, question, list(rels), depth, max_hops)
    memo[key] = got
    return got


class _Node:
    __slots__ = (
        "entity", "entities", "relations", "score", "parent",
        "children", "untried", "visits", "value", "expanded",
    )

    def __init__(self, entity, entities, relations, score, parent):
        self.entity = entity
        self.entities = entities
        self.relations = relations
        self.score = score
        self.parent = parent
        self.children: List["_Node"] = []
        self.untried: List[Tuple[str, str, float]] = []
        self.visits = 0
        self.value = 0.0
        self.expanded = False


def mcts_search(
    kg: KnowledgeGraph,
    question: str,
    topic: str,
    max_hops: int,
    scorer,
    n_sim: int = 128,
    top_k: int = 5,
    max_relations: int = 5,
    max_tails: int = 15,
    repeat_decay: float = 0.5,
    c_uct: float = 1.2,
    seed: int = 0,
) -> List[Path]:
    if not topic or topic not in kg.entities:
        return []

    rng = random.Random(seed)
    memo: Dict = {}

    def step_score(relations: List[str], rel: str, s: float) -> float:
        return s * (repeat_decay ** relations.count(rel))

    def expand(node: _Node) -> None:
        rels = kg.relation_candidates(node.entity)
        if rels:
            sc = rel_scores(scorer, question, rels, memo, len(node.relations), max_hops)
            top = sorted(rels, key=lambda r: sc.get(r, 0.0), reverse=True)[:max_relations]
            for rel in top:
                tails = [t for rr, t, _ in kg.neighbors_undirected(node.entity) if rr == rel]
                if len(tails) > max_tails:
                    tails = rng.sample(tails, max_tails)
                for tail in tails:
                    node.untried.append((rel, tail, sc.get(rel, 0.0)))
            rng.shuffle(node.untried)
        node.expanded = True

    def rollout(node: _Node) -> float:
        entity, entities, relations, score = node.entity, node.entities, node.relations, node.score
        depth = len(relations)
        while depth < max_hops:
            rels = kg.relation_candidates(entity)
            if not rels:
                break
            sc = rel_scores(scorer, question, rels, memo, depth, max_hops)
            cand = sorted(rels, key=lambda r: sc.get(r, 0.0), reverse=True)[:max_relations]
            weights = [max(sc.get(r, 0.0), 1e-3) for r in cand]
            rel = rng.choices(cand, weights=weights, k=1)[0]
            tails = [t for rr, t, _ in kg.neighbors_undirected(entity) if rr == rel]
            if not tails:
                break
            tail = rng.choice(tails)
            score += step_score(relations, rel, sc.get(rel, 0.0))
            entities = entities + [tail]
            relations = relations + [rel]
            entity = tail
            depth += 1
        return score

    root = _Node(topic, [topic], [], 0.0, None)
    expand(root)

    for _ in range(n_sim):
        # 1) 选择
        node = root
        while node.expanded and not node.untried and node.children:
            best, best_uct = None, -1e18
            log_n = math.log(max(node.visits, 1))
            for ch in node.children:
                uct = ch.value / max(ch.visits, 1) + c_uct * math.sqrt(log_n / max(ch.visits, 1))
                if uct > best_uct:
                    best, best_uct = ch, uct
            node = best
            if node is None:
                break
        if node is None:
            continue

        # 2) 扩展
        if node.untried and len(node.relations) < max_hops:
            rel, tail, s = node.untried.pop()
            child = _Node(
                tail,
                node.entities + [tail],
                node.relations + [rel],
                node.score + step_score(node.relations, rel, s),
                node,
            )
            node.children.append(child)
            node = child
            expand(node)

        # 3) 模拟 + 4) 回传
        value = rollout(node)
        cur = node
        while cur is not None:
            cur.visits += 1
            cur.value += value
            cur = cur.parent

    # 收集叶子路径，按（得分, 访问次数）排序
    leaves: List[_Node] = []

    def collect(node: _Node) -> None:
        if len(node.relations) == max_hops:
            leaves.append(node)
            return
        if not node.children:
            return
        for ch in node.children:
            collect(ch)

    collect(root)
    leaves.sort(key=lambda n: (n.score, n.visits), reverse=True)

    out, seen = [], set()
    for n in leaves:
        key = tuple(n.entities)
        if key in seen:
            continue
        seen.add(key)
        out.append(Path(list(n.entities), list(n.relations), n.score))
        if len(out) >= top_k:
            break
    return out
