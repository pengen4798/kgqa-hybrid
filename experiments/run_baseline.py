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
from src.scorer import (  # noqa: E402
    CompositeScorer,
    LexicalScorer,
    LLMScorer,
    LLMUnavailable,
)
from src.positional import PositionalLLM, PositionalScorer  # noqa: E402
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


def _q_text(q: str) -> str:
    """去掉主题实体，得到纯模板文本（LLM 打分只依赖模板与关系，与实体无关）。"""
    topic = extract_topic(q)
    text = clean_question(q)
    return text.replace(topic, " ") if topic else text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/metaqa"))
    ap.add_argument("--hop", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--scorer", default="lexical", choices=["lexical", "llm", "composite"])
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.5, help="composite 中词法分的权重")
    ap.add_argument("--llm-top-k", type=int, default=6, help="composite 中交给 LLM 精排的关系数")
    ap.add_argument("--repeat-decay", type=float, default=0.5, help="同一关系重复出现的衰减系数")
    ap.add_argument("--positional", action="store_true", help="启用位置感知打分（最后一跳 vs 桥接跳）")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument(
        "--warm-only",
        action="store_true",
        help="只把本跳数所有问题模板的 LLM 打分写入缓存，不做评测（可反复运行续跑）",
    )
    args = ap.parse_args()

    data = Path(args.data)
    kg = KnowledgeGraph.from_file(data / "kb/kb.txt")
    qa = load_qa(data / f"{args.hop}-hop/vanilla/qa_{args.split}.txt", args.limit)
    print(f"[data] {len(kg.entities)} entities, {len(kg.triples)} triples, {len(qa)} questions")

    lexical = LexicalScorer(kg.relations)
    llm = None
    if args.scorer in ("llm", "composite") or args.warm_only:
        llm = LLMScorer(cache_path=ROOT / "results/llm_cache.json", relations=kg.relations)
    if args.scorer == "lexical":
        scorer = lexical
    elif args.scorer == "llm":
        scorer = llm
    else:
        scorer = CompositeScorer(lexical, llm, alpha=args.alpha, llm_top_k=args.llm_top_k)

    if args.positional:
        pos = PositionalLLM(cache_path=ROOT / "results/llm_pos_cache.json", relations=kg.relations)
        scorer = PositionalScorer(scorer, pos)

    templates = sorted({_q_text(q) for q, _ in qa})

    if args.warm_only:
        assert llm is not None
        t0 = time.time()
        print(f"[warm] 模板 {len(templates)} 个，打包批量打分中…")
        try:
            added = llm.warm_many(templates)
        except LLMUnavailable as e:
            print(f"[warm] 中断: {str(e)[:120]}（已打分部分已落盘，可重跑续跑）")
            llm._flush()
            print(f"[warm] 当前缓存 {len(llm.cache)} 条，统计 {llm.stats}")
            return
        print(f"[warm] 完成，新增 {added} 条，缓存共 {len(llm.cache)} 条，"
              f"用时 {time.time() - t0:.1f}s，统计 {llm.stats}")
        return

    hits, f1s = [], []
    fallbacks = 0
    t0 = time.time()
    for i, (q, golds) in enumerate(qa, 1):
        topic = extract_topic(q)
        q_text = _q_text(q)
        paths = []
        try:
            paths = astar_search(kg, q_text, topic, args.hop, scorer, top_k=args.top_k,
                                 repeat_decay=args.repeat_decay)
        except LLMUnavailable as e:
            # 限流降级：该题改用词法打分，单独计数，不污染其余结果
            fallbacks += 1
            if fallbacks <= 3 or fallbacks % 10 == 0:
                print(f"[{i}/{len(qa)}] LLM 不可用，本题降级词法: {str(e)[:70]}")
            paths = astar_search(kg, q_text, topic, args.hop, lexical, top_k=args.top_k,
                                 repeat_decay=args.repeat_decay)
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
        "llm_fallbacks": fallbacks,
    }
    if llm is not None:
        result["llm_stats"] = dict(llm.stats)
    if isinstance(scorer, CompositeScorer):
        result["composite_fallbacks"] = scorer.fallbacks
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.scorer}"
    if args.scorer == "composite":
        tag += f"_a{args.alpha:g}_k{args.llm_top_k}"
    tag += f"_d{args.repeat_decay:g}"
    if args.positional:
        tag += "_pos"
    path = out / f"baseline_{args.hop}hop_{tag}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + json.dumps(result, ensure_ascii=False, indent=2))
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
