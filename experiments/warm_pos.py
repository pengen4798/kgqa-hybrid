# -*- coding: utf-8 -*-
"""预热位置感知打分缓存：给某跳数下所有问题模板打上 last / bridge 关系。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.kg import KnowledgeGraph, clean_question, extract_topic  # noqa: E402
from src.positional import PositionalLLM  # noqa: E402
from src.scorer import LLMUnavailable  # noqa: E402


def q_text(q: str) -> str:
    topic = extract_topic(q)
    text = clean_question(q)
    return text.replace(topic, " ") if topic else text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hop", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--data", default=str(ROOT / "data/metaqa"))
    args = ap.parse_args()

    kg = KnowledgeGraph.from_file(Path(args.data) / "kb/kb.txt")
    rows = []
    with open(Path(args.data) / f"{args.hop}-hop/vanilla/qa_{args.split}.txt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= args.limit:
                break
            rows.append(line.split("\t")[0])

    items = [(q_text(q), args.hop) for q in rows]
    pos = PositionalLLM(cache_path=ROOT / "results/llm_pos_cache.json", relations=kg.relations)
    print(f"[pos] 模板 {len(set(items))} 个，已有缓存 {len(pos.cache)} 条")
    try:
        added = pos.warm(items)
    except LLMUnavailable as e:
        print(f"[pos] 中断: {str(e)[:120]}（已完成部分已落盘，可重跑续跑）")
        pos._flush()
        print(f"[pos] 缓存 {len(pos.cache)} 条，统计 {pos.stats}")
        return
    print(f"[pos] 新增 {added} 条，缓存共 {len(pos.cache)} 条，统计 {pos.stats}")


if __name__ == "__main__":
    main()
