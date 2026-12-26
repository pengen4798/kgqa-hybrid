# -*- coding: utf-8 -*-
"""混合路径搜索实验：A* / MCTS / GA 单用与集成，支持消融与结果落盘。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ga import ga_search  # noqa: E402
from src.kg import KnowledgeGraph, clean_question, extract_topic  # noqa: E402
from src.metrics import f1, hits_at_1  # noqa: E402
from src.scorer import CompositeScorer, LexicalScorer, LLMScorer  # noqa: E402
from src.positional import PositionalLLM, PositionalScorer  # noqa: E402
from src.search import astar_search  # noqa: E402
from src.search_mcts import mcts_search  # noqa: E402


def q_text(q: str) -> str:
    topic = extract_topic(q)
    text = clean_question(q)
    return text.replace(topic, " ") if topic else text


def load_qa(path: Path, limit: int):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            q, a = line.rstrip("\n").split("\t")[:2]
            rows.append((q, a.split("|")))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/metaqa"))
    ap.add_argument("--hop", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--scorer", default="composite", choices=["lexical", "llm", "composite"])
    ap.add_argument("--strategies", default="astar,mcts,ga")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--llm-top-k", type=int, default=9)
    ap.add_argument("--repeat-decay", type=float, default=0.5)
    ap.add_argument("--positional", action="store_true")
    ap.add_argument("--n-sim", type=int, default=128)
    ap.add_argument("--pop", type=int, default=50)
    ap.add_argument("--gen", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    kg = KnowledgeGraph.from_file(Path(args.data) / "kb/kb.txt")
    qa = load_qa(Path(args.data) / f"{args.hop}-hop/vanilla/qa_test.txt", args.limit)
    lexical = LexicalScorer(kg.relations)
    if args.scorer == "lexical":
        scorer = lexical
    elif args.scorer == "llm":
        scorer = LLMScorer(cache_path=ROOT / "results/llm_cache.json", relations=kg.relations)
    else:
        scorer = CompositeScorer(
            lexical,
            LLMScorer(cache_path=ROOT / "results/llm_cache.json", relations=kg.relations),
            alpha=args.alpha,
            llm_top_k=args.llm_top_k,
        )

    if args.positional:
        pos = PositionalLLM(cache_path=ROOT / "results/llm_pos_cache.json", relations=kg.relations)
        scorer = PositionalScorer(scorer, pos)

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    names = strategies + (["ensemble"] if len(strategies) > 1 else [])
    hits = {n: [] for n in names}
    f1s = {n: [] for n in names}
    t0 = time.time()

    for i, (q, golds) in enumerate(qa, 1):
        topic = extract_topic(q)
        qt = q_text(q)
        pool = []
        per = {}
        for s in strategies:
            if s == "astar":
                paths = astar_search(kg, qt, topic, args.hop, scorer, top_k=3,
                                     repeat_decay=args.repeat_decay)
            elif s == "mcts":
                paths = mcts_search(kg, qt, topic, args.hop, scorer, n_sim=args.n_sim,
                                    top_k=3, repeat_decay=args.repeat_decay, seed=args.seed)
            elif s == "ga":
                paths = ga_search(kg, qt, topic, args.hop, scorer, pop_size=args.pop,
                                  generations=args.gen, top_k=3,
                                  repeat_decay=args.repeat_decay, seed=args.seed)
            else:
                raise ValueError(f"unknown strategy {s}")
            per[s] = paths
            pool.extend(paths)

        for s in strategies:
            pred = per[s][0].answer if per[s] else ""
            hits[s].append(hits_at_1(pred, golds))
            f1s[s].append(f1(pred, golds))

        if "ensemble" in names:
            # 集成：得分优先，同分按被多少策略提出投票
            votes = Counter(p.answer for p in pool)
            best = {}
            for p in pool:
                if p.answer not in best or p.score > best[p.answer]:
                    best[p.answer] = p.score
            if best:
                ans = max(best, key=lambda a: (round(best[a], 6), votes[a]))
            else:
                ans = ""
            hits["ensemble"].append(hits_at_1(ans, golds))
            f1s["ensemble"].append(f1(ans, golds))

        if i % 50 == 0 or i == len(qa):
            msg = "  ".join(f"{n}={sum(hits[n]) / len(hits[n]):.3f}" for n in names)
            print(f"[{i}/{len(qa)}] {msg}  elapsed={time.time() - t0:.1f}s")

    result = {
        "hop": args.hop,
        "limit": len(qa),
        "scorer": args.scorer,
        "alpha": args.alpha,
        "llm_top_k": args.llm_top_k,
        "repeat_decay": args.repeat_decay,
        "n_sim": args.n_sim,
        "pop": args.pop,
        "gen": args.gen,
        "seconds": round(time.time() - t0, 1),
        "metrics": {
            n: {"hits@1": round(sum(hits[n]) / len(hits[n]), 4),
                "f1": round(sum(f1s[n]) / len(f1s[n]), 4)}
            for n in names
        },
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"hybrid_{args.hop}hop_{args.scorer}_d{args.repeat_decay:g}"
    if args.positional:
        tag += "_pos"
    path = out / f"{tag}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
