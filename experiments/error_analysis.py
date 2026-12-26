# -*- coding: utf-8 -*-
"""误差诊断：LLM 打分错在哪 —— 是模型没认出正确关系，还是并列分数让搜索选错路。

做法：对同一批题分别用词法与 LLM 打分跑 A*，交叉统计对错；
对「词法对、LLM 错」的样例，取词法给出的正确路径上的关系，检查 LLM 给这些关系打了多少分。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.kg import KnowledgeGraph, clean_question, extract_topic  # noqa: E402
from src.metrics import hits_at_1  # noqa: E402
from src.scorer import LexicalScorer, LLMScorer  # noqa: E402
from src.search import astar_search  # noqa: E402


def q_text(q: str) -> str:
    topic = extract_topic(q)
    text = clean_question(q)
    return text.replace(topic, " ") if topic else text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hop", type=int, default=3)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--scorer", default="llm", choices=["llm", "lexical"])
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()

    kg = KnowledgeGraph.from_file(ROOT / "data/metaqa/kb/kb.txt")
    qa_path = ROOT / f"data/metaqa/{args.hop}-hop/vanilla/qa_test.txt"
    rows = []
    with open(qa_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= args.limit:
                break
            q, a = line.rstrip("\n").split("\t")[:2]
            rows.append((q, set(a.split("|"))))

    lex = LexicalScorer(kg.relations)
    llm = LLMScorer(cache_path=ROOT / "results/llm_cache.json", relations=kg.relations) \
        if args.scorer == "llm" else None
    scorer = llm if llm is not None else lex

    both = lex_only = llm_only = neither = 0
    cases = []
    for q, golds in rows:
        topic = extract_topic(q)
        qt = q_text(q)
        p_lex = astar_search(kg, qt, topic, args.hop, lex, top_k=args.top_k)
        pred_lex = p_lex[0].answer if p_lex else ""
        p_llm = astar_search(kg, qt, topic, args.hop, scorer, top_k=args.top_k)
        pred_llm = p_llm[0].answer if p_llm else ""
        h_lex = hits_at_1(pred_lex, golds)
        h_llm = hits_at_1(pred_llm, golds)
        if h_lex and h_llm:
            both += 1
        elif h_lex:
            lex_only += 1
        elif h_llm:
            llm_only += 1
        else:
            neither += 1

        if (not h_llm) and h_lex and llm is not None:
            gold_rels = p_lex[0].relations  # 词法走对的这条路径即金标关系序列
            sc = llm.score_many(qt, sorted(set(gold_rels)))
            cases.append((q, pred_llm, pred_lex, gold_rels, sc,
                          [(p.answer, p.relations, round(p.score, 2)) for p in p_llm[:2]]))

    n = len(rows)
    print(f"=== hop{args.hop} n={n} scorer={args.scorer} ===")
    print(f"两者都对 {both} | 仅词法对 {lex_only} | 仅LLM对 {llm_only} | 都错 {neither}")

    if cases:
        low = sum(1 for c in cases if min(c[4].values()) < 0.5)
        print(f"\n「仅词法对」{len(cases)} 例中，LLM 把金标关系打低分(<0.5)的有 {low} 例")
        print(f"其余 {len(cases) - low} 例是 LLM 给了高分但并列/排序导致选错路径\n")
        for q, pl, plx, grels, sc, top2 in cases[:12]:
            print(f"- Q: {q}")
            print(f"    LLM预测={pl!r} | 词法预测={plx!r}")
            print(f"    金标关系={grels}  LLM分数={sc}")
            print(f"    LLM 前2路径={top2}")


if __name__ == "__main__":
    main()
