# -*- coding: utf-8 -*-
"""实验与服务的公共装配层：构造打分器、跑单题、批量收集逐题记录。"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from .contrastive import evidence_features, rank_answers
from .kg import KnowledgeGraph, clean_question, extract_topic
from .metrics import hits_at_1
from .positional import PositionalLLM, PositionalScorer
from .scorer import CompositeScorer, LexicalScorer, LLMScorer, LLMUnavailable
from .search import astar_search

ROOT = Path(__file__).resolve().parents[1]


def q_text(question: str, topic: Optional[str] = None) -> str:
    """去掉主题实体，得到纯模板文本（LLM 打分只依赖模板与关系，与实体无关）。

    topic 可显式传入：界面上手输的问题没有方括号，实体链接结果要由调用方给出。
    """
    topic = topic if topic is not None else extract_topic(question)
    text = clean_question(question)
    return text.replace(topic, " ") if topic else text


def load_qa(path: Path, limit: Optional[int] = None) -> List[tuple]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            line = line.rstrip("\n")
            if not line:
                continue
            q, a = line.split("\t")[:2]
            rows.append((q, a.split("|")))
    return rows


def build_scorer(
    kg: KnowledgeGraph,
    mode: str = "full",
    alpha: float = 0.1,
    llm_top_k: int = 9,
    eps: float = 0.3,
    results_dir: Optional[Path] = None,
):
    """mode: lexical | llm | composite | full(=composite + 位置感知)。"""
    results_dir = Path(results_dir) if results_dir else ROOT / "results"
    lexical = LexicalScorer(kg.relations)
    if mode == "lexical":
        return lexical
    llm = LLMScorer(cache_path=results_dir / "llm_cache.json", relations=kg.relations)
    if mode == "llm":
        return llm
    scorer = CompositeScorer(lexical, llm, alpha=alpha, llm_top_k=llm_top_k)
    if mode == "composite":
        return scorer
    if mode == "full":
        pos = PositionalLLM(cache_path=results_dir / "llm_pos_cache.json", relations=kg.relations)
        return PositionalScorer(scorer, pos, eps=eps)
    raise ValueError(f"unknown mode {mode}")


def answer_question(
    kg: KnowledgeGraph,
    question: str,
    hops: int,
    scorer,
    top_k: int = 20,
    repeat_decay: float = 0.5,
    lam: float = 1.0,
    tau: float = 0.0,
    eps: float = 0.3,
    topic: Optional[str] = None,
) -> Dict[str, object]:
    """单题推理：返回答案、对比分、候选证据与是否拒答。"""
    topic = topic if topic is not None else extract_topic(question)
    qt = q_text(question, topic)
    paths = astar_search(kg, qt, topic, hops, scorer, top_k=top_k, repeat_decay=repeat_decay)
    ranked = rank_answers(paths, lam)
    feats = evidence_features(paths, hops, eps=eps, lam=lam, ranked=ranked)
    if not ranked:
        return {
            "question": question, "topic": topic, "hops": hops, "answer": None,
            "abstain": True, "raw": 0.0, "contrast": 0.0, "margin": 0.0,
            "paths": [], "candidates": [], "features": feats,
        }
    top = ranked[0]
    return {
        "question": question,
        "topic": topic,
        "hops": hops,
        "answer": top.answer,
        "abstain": bool(top.contrast < tau),
        "raw": feats["raw"],
        "contrast": float(top.contrast),
        "margin": float(top.best_score - top.other_best),
        "paths": paths,
        "candidates": ranked,
        "features": feats,
    }


def collect_records(
    kg: KnowledgeGraph,
    qa: List[tuple],
    hops: int,
    scorer,
    top_k: int = 20,
    repeat_decay: float = 0.5,
    lam: float = 1.0,
    eps: float = 0.3,
    fallback_scorer=None,
) -> List[Dict[str, object]]:
    """逐题跑一遍，收集校准/拒答实验需要的字段。"""
    records: List[Dict[str, object]] = []
    for q, golds in qa:
        try:
            res = answer_question(kg, q, hops, scorer, top_k=top_k,
                                  repeat_decay=repeat_decay, lam=lam, eps=eps)
        except LLMUnavailable:
            if fallback_scorer is None:
                raise
            res = answer_question(kg, q, hops, fallback_scorer, top_k=top_k,
                                  repeat_decay=repeat_decay, lam=lam, eps=eps)
        top1 = res["answer"] or ""
        records.append(
            {
                "question": q,
                "topic": res["topic"],
                "gold": golds,
                "top1": top1,
                "correct": hits_at_1(top1, golds),
                "raw": res["raw"],
                "contrast": res["contrast"],
                "margin": res["margin"],
                "features": res["features"],
                "n_candidates": len(res["candidates"]),
            }
        )
    return records
