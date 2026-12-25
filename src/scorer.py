# -*- coding: utf-8 -*-
"""关系打分器：词法基线、LLM 语义打分、二者混合。"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _norm_rel(rel: str) -> str:
    return rel.replace("_", " ")


class LexicalScorer:
    """TF-IDF 字符 n-gram 余弦相似度，零成本基线。"""

    def __init__(self, relations: Iterable[str]):
        self.relations = sorted(set(relations))
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), lowercase=True
        )
        self.matrix = self.vectorizer.fit_transform([_norm_rel(r) for r in self.relations])
        self.index = {r: i for i, r in enumerate(self.relations)}
        self._q_cache: Dict[str, object] = {}

    def _qvec(self, question: str):
        if question not in self._q_cache:
            self._q_cache[question] = self.vectorizer.transform([question.lower()])
        return self._q_cache[question]

    def score(self, question: str, relation: str) -> float:
        if relation not in self.index:
            return 0.0
        qv = self._qvec(question)
        rv = self.matrix[self.index[relation]]
        return float(cosine_similarity(qv, rv)[0, 0])

    def score_many(self, question: str, relations: List[str]) -> Dict[str, float]:
        return {r: self.score(question, r) for r in relations}


class LLMScorer:
    """调用 OpenAI 兼容接口给关系打 0-1 分，带磁盘缓存。"""

    def __init__(self, cache_path: str | Path = "results/llm_cache.json", flush_every: int = 50):
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()
        api_key = os.getenv("ZHIPU_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "未找到 ZHIPU_API_KEY / OPENAI_API_KEY，请先复制 .env.example 为 .env 并填入密钥"
            )
        self.client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
            timeout=40,
        )
        self.model = os.getenv("LLM_MODEL", "glm-4.7-flash")
        self.cache_path = Path(cache_path)
        self.flush_every = flush_every
        self._dirty = 0
        self.cache: Dict[str, float] = {}
        if self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.cache = {}

    def _key(self, question: str, relation: str) -> str:
        return f"{question}||{relation}"

    def _flush(self) -> None:
        if self._dirty <= 0:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.cache_path)
        self._dirty = 0

    @staticmethod
    def _parse(text: str) -> float:
        nums = re.findall(r"\d+(?:\.\d+)?", text or "")
        if not nums:
            return 0.0
        val = float(nums[-1])
        return max(0.0, min(1.0, val))

    def score(self, question: str, relation: str) -> float:
        key = self._key(question, relation)
        if key in self.cache:
            return self.cache[key]

        prompt = (
            "Score how useful the knowledge-graph relation is for answering the question.\n"
            f"Question: {question}\n"
            f"Relation: {_norm_rel(relation)}\n"
            "Return ONLY one number between 0 and 1. 1 = directly relevant, 0 = irrelevant."
        )
        val = 0.0
        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=256,
                )
                val = self._parse(resp.choices[0].message.content or "")
                break
            except Exception as e:  # 限流/网络抖动：退避重试
                if attempt == 2:
                    print(f"[LLMScorer] 调用失败: {e}")
                time.sleep(2 ** attempt)

        self.cache[key] = val
        self._dirty += 1
        if self._dirty >= self.flush_every:
            self._flush()
        return val

    def score_many(self, question: str, relations: List[str]) -> Dict[str, float]:
        return {r: self.score(question, r) for r in relations}

    def __del__(self):
        try:
            self._flush()
        except Exception:
            pass


class CompositeScorer:
    """词法先筛，只让 LLM 打分最可能的前 top-k 个关系，控制调用量。"""

    def __init__(self, lexical: LexicalScorer, llm: LLMScorer, alpha: float = 0.5, llm_top_k: int = 6):
        self.lexical = lexical
        self.llm = llm
        self.alpha = alpha
        self.llm_top_k = llm_top_k

    def score_many(self, question: str, relations: List[str]) -> Dict[str, float]:
        lex = self.lexical.score_many(question, relations)
        order = sorted(relations, key=lambda r: lex.get(r, 0.0), reverse=True)
        top = set(order[: self.llm_top_k])
        out = {}
        for r in relations:
            l = lex.get(r, 0.0)
            if r in top:
                out[r] = self.alpha * l + (1 - self.alpha) * self.llm.score(question, r)
            else:
                out[r] = self.alpha * l
        return out
