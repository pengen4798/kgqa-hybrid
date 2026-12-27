# -*- coding: utf-8 -*-
"""FastAPI 后端：POST /api/ask 返回答案、置信度与证据路径；/api/compare 做基线对比。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from pydantic import BaseModel  # noqa: E402

load_dotenv(ROOT / ".env")

from src.kg import KnowledgeGraph, clean_question, link_entity  # noqa: E402
from src.pipeline import answer_question, build_scorer, q_text  # noqa: E402
from src.scorer import LLMUnavailable  # noqa: E402

DATA = Path(os.getenv("METAQA_DIR", str(ROOT / "data/metaqa")))
kg = KnowledgeGraph.from_file(DATA / "kb/kb.txt")

_scorers: Dict[str, object] = {}


def get_scorer(mode: str):
    if mode not in _scorers:
        _scorers[mode] = build_scorer(kg, mode)
    return _scorers[mode]


def load_calibrator(hops: int):
    """读取校准模型（由 experiments/run_calibration.py 产出），没有则返回 None。"""
    p = ROOT / "results" / f"calibration_{hops}hop.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        model = d["evidence"]["full"]["model"]
        from src.calibrate import EvidenceCalibrator

        return EvidenceCalibrator.from_dict(model)
    except Exception:
        return None


def _confidence(feats: dict, raw: float, hops: int) -> float:
    cal = load_calibrator(hops)
    if cal is None:
        return raw
    x = [[feats.get(f, 0.0) for f in cal.features]]
    return float(cal.predict_proba(x)[0])


def _warm_template(qt: str, hops: int) -> None:
    """缓存未命中时在线补打一次（失败不影响主流程，会走降级）。"""
    try:
        scorer = get_scorer("full")
        pos = scorer.pos
        if pos._key(qt) not in pos.cache:
            pos.warm([(qt, hops)])
        llm = scorer.base.llm
        if any(llm._key(qt, r) not in llm.cache for r in kg.relations):
            llm.warm_many([qt])
    except Exception:
        pass


app = FastAPI(title="KGQA Hybrid", version="0.2.0")


class AskRequest(BaseModel):
    question: str
    hops: int = 3
    top_k: int = 3
    mode: str = "full"      # lexical | composite | full
    lam: float = 1.0        # 对比式系数
    tau: float = 0.0        # 拒答阈值
    warm: bool = True       # 缓存未命中时是否在线调用 LLM


@app.get("/api/health")
def health():
    return {"ok": True, "entities": len(kg.entities), "triples": len(kg.triples),
            "modes": ["lexical", "composite", "full"]}


@app.get("/api/examples")
def examples():
    """演示用示例问题（模板已预热，秒回）。"""
    curated = {
        "3": [
            "what are the genres of the films whose actors also appear in [Walk the Line]",
            "who are the screenwriters that the directors of their movies also directed [100 Girls]",
            "who are the directors of the movies written by the writer of [She]",
        ],
        "2": [],
        "1": [],
    }
    out = {}
    for hop in (1, 2, 3):
        p = DATA / f"{hop}-hop/vanilla/qa_test.txt"
        rows = []
        seen = set()
        for q in curated.get(str(hop), []):
            seen.add(q)
            rows.append({"question": q, "answer": ""})
        with open(p, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if len(rows) >= 8:
                    break
                q, a = line.rstrip("\n").split("\t")[:2]
                if q in seen:
                    continue
                rows.append({"question": q, "answer": a})
        out[str(hop)] = rows
    return out


def _run(question: str, hops: int, top_k: int, mode: str, lam: float, tau: float,
         warm: bool) -> dict:
    topic = link_entity(question, kg)
    qt = q_text(question, topic)
    if warm and mode == "full":
        _warm_template(qt, hops)

    used = mode
    try:
        scorer = get_scorer(mode)
        res = answer_question(kg, question, hops, scorer, top_k=top_k, lam=lam, tau=tau,
                              topic=topic)
    except LLMUnavailable:
        # 语义打分不可用：先退到词法+语义（无位置感知），再退到纯词法
        used = "composite" if mode == "full" else "lexical"
        try:
            scorer = get_scorer("composite" if mode == "full" else "lexical")
            res = answer_question(kg, question, hops, scorer, top_k=top_k, lam=lam, tau=tau,
                                  topic=topic)
        except LLMUnavailable:
            used = "lexical"
            res = answer_question(kg, question, hops, get_scorer("lexical"),
                                  top_k=top_k, lam=lam, tau=tau, topic=topic)

    paths = res["paths"]
    feats = res.get("features", {})
    conf = _confidence(feats, res["raw"], hops)
    # 拒答判定以校准置信度为依据（与论文一致），未设阈值时沿用对比分判定
    abstain = bool(conf < tau) if tau > 0 else bool(res["abstain"])
    return {
        "question": question,
        "topic": topic,
        "hops": hops,
        "mode": mode,
        "backend": used,
        "answer": res["answer"],
        "abstain": abstain,
        "raw": round(res["raw"], 4),
        "confidence": round(conf, 4),
        "contrast": round(res["contrast"], 4),
        "margin": round(res["margin"], 4),
        "features": {k: round(float(v), 3) for k, v in feats.items()},
        "runner_up": res["candidates"][1].answer if len(res["candidates"]) > 1 else None,
        "paths": [
            {
                "entities": p.entities,
                "relations": p.relations,
                "score": round(p.score, 4),
            }
            for p in paths
        ],
        "candidates": [
            {
                "answer": c.answer,
                "best_score": round(c.best_score, 4),
                "support": c.support,
                "other_best": round(c.other_best, 4),
                "contrast": round(c.contrast, 4),
            }
            for c in res["candidates"][:10]
        ],
    }


@app.post("/api/ask")
def ask(req: AskRequest):
    return _run(req.question, req.hops, req.top_k, req.mode, req.lam, req.tau, req.warm)


@app.post("/api/compare")
def compare(req: AskRequest):
    """同一问题分别跑基线与完整框架，供界面并排对比。"""
    base = _run(req.question, req.hops, req.top_k, "lexical", req.lam, req.tau, warm=False)
    full = _run(req.question, req.hops, req.top_k, "full", req.lam, req.tau, warm=req.warm)
    return {"question": req.question, "hops": req.hops, "baseline": base, "full": full}
