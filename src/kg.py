# -*- coding: utf-8 -*-
"""知识图谱加载与基础查询。"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

ENTITY_RE = re.compile(r"\[([^\]]+)\]")


@dataclass(frozen=True)
class Triple:
    head: str
    relation: str
    tail: str


class KnowledgeGraph:
    def __init__(self, triples: List[Triple]):
        self.triples = triples
        self.out: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self.inv: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self.entities = set()
        self.relations = set()
        for t in triples:
            self.out[t.head].append((t.relation, t.tail))
            self.inv[t.tail].append((t.relation, t.head))
            self.entities.add(t.head)
            self.entities.add(t.tail)
            self.relations.add(t.relation)

    @classmethod
    def from_file(cls, path: str | Path) -> "KnowledgeGraph":
        triples = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("|")
                if len(parts) != 3:
                    continue
                triples.append(Triple(parts[0], parts[1], parts[2]))
        return cls(triples)

    def neighbors(self, entity: str) -> List[Tuple[str, str]]:
        return self.out.get(entity, [])

    def neighbors_undirected(self, entity: str) -> List[Tuple[str, str, str]]:
        """返回 (relation, other_entity, direction)，用于双向路径搜索。"""
        res = [(r, t, "out") for r, t in self.out.get(entity, [])]
        res += [(r, h, "in") for r, h in self.inv.get(entity, [])]
        return res

    def relation_candidates(self, entity: str) -> List[str]:
        rels = {r for r, _ in self.out.get(entity, [])}
        rels |= {r for r, _ in self.inv.get(entity, [])}
        return sorted(rels)

    def degree(self, entity: str) -> int:
        return len(self.out.get(entity, [])) + len(self.inv.get(entity, []))


def extract_topic(question: str) -> str:
    """MetaQA 用 [entity] 标出主题实体。"""
    m = ENTITY_RE.search(question)
    return m.group(1).strip() if m else ""


def clean_question(question: str) -> str:
    return ENTITY_RE.sub(r"\1", question).strip()


def link_entity(question: str, kg: KnowledgeGraph) -> str:
    """优先用方括号；否则用最长实体子串匹配（供界面手工输入使用）。"""
    topic = extract_topic(question)
    if topic:
        return topic
    q = question.lower()
    best = ""
    for e in kg.entities:
        if len(e) > len(best) and e.lower() in q:
            best = e
    return best
