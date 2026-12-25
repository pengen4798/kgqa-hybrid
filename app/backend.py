# -*- coding: utf-8 -*-
"""FastAPI 后端：POST /api/ask 返回答案与证据路径。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from pydantic import BaseModel  # noqa: E402

load_dotenv(ROOT / ".env")

from src.kg import KnowledgeGraph, clean_question, link_entity  # noqa: E402
from src.scorer import LexicalScorer  # noqa: E402
from src.search import astar_search  # noqa: E402

DATA = Path(os.getenv("METAQA_DIR", str(ROOT / "data/metaqa")))
kg = KnowledgeGraph.from_file(DATA / "kb/kb.txt")
scorer = LexicalScorer(kg.relations)

app = FastAPI(title="KGQA Hybrid", version="0.1.0")


class AskRequest(BaseModel):
    question: str
    hops: int = 1
    top_k: int = 5


@app.get("/api/health")
def health():
    return {"ok": True, "entities": len(kg.entities), "triples": len(kg.triples)}


@app.post("/api/ask")
def ask(req: AskRequest):
    topic = link_entity(req.question, kg)
    q_text = clean_question(req.question)
    if topic:
        q_text = q_text.replace(topic, " ")
    paths = astar_search(kg, q_text, topic, req.hops, scorer, top_k=req.top_k)
    return {
        "question": req.question,
        "topic": topic,
        "hops": req.hops,
        "answer": paths[0].answer if paths else None,
        "confidence": round(paths[0].score, 4) if paths else 0.0,
        "paths": [
            {
                "entities": p.entities,
                "relations": p.relations,
                "score": round(p.score, 4),
            }
            for p in paths
        ],
    }
