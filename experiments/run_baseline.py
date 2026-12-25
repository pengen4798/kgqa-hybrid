# -*- coding: utf-8 -*-
"""基线实验：在 MetaQA 上跑 A* 路径搜索，输出 Hits@1 / F1。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.kg import KnowledgeGraph, clean_question, extract_topic  # noqa: E402
from src.metrics import f1, hits_at_1  # noqa: E402
from src.scorer import CompositeScorer, LexicalScorer, LLMScorer  # noqa: E402
from src.search import astar_search  # noqa: E402


def load_qa(path: Path, limit: int | None):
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/metaqa"))
    ap.add_argument("--hop", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--scorer", default="lexical", choices=["lexical", "llm", "composite"])
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    data = Path(args.data)
    kg = KnowledgeGraph.from_file(data / "kb/kb.txt")
    qa = load_qa(data / f"{args.hop}-hop/vanilla/qa_{args.split}.txt", args.limit)
    print(f"[data] {len(kg.entities)} entities, {len(kg.triples)} triples, {len(qa)} questions")

    if args.scorer == "lexical":
        scorer = LexicalScorer(kg.relations)
    elif args.scorer == "llm":
        scorer = LLMScorer(cache_path=ROOT / "results/llm_cache.json")
    else:
        scorer = CompositeScorer(
            LexicalScorer(kg.relations),
            LLMScorer(cache_path=ROOT / "results/llm_cache.json"),
        )

    hits, f1s = [], []
    t0 = time.time()
    for i, (q, golds) in enumerate(qa, 1):
        topic = extract_topic(q)
        q_text = clean_question(q)
        if topic:
            q_text = q_text.replace(topic, " ")
        paths = astar_search(kg, q_text, topic, args.hop, scorer, top_k=args.top_k)
        pred = paths[0].answer if paths else ""
        hits.append(hits_at_1(pred, golds))
        f1s.append(f1(pred, golds))
        if i % 50 == 0 or i == len(qa):
            print(f"[{i}/{len(qa)}] hits@1={sum(hits) / len(hits):.3f}  elapsed={time.time() - t0:.1f}s")

    result = {
        "hop": args.hop,
        "split": args.split,
        "scorer": args.scorer,
        "limit": len(qa),
        "hits@1": round(sum(hits) / len(hits), 4),
        "f1": round(sum(f1s) / len(f1s), 4),
        "seconds": round(time.time() - t0, 1),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"baseline_{args.hop}hop_{args.scorer}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + json.dumps(result, ensure_ascii=False, indent=2))
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
