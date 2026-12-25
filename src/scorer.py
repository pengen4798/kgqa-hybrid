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
        self.thinking = os.getenv("LLM_THINKING", "disabled").lower()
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
        return f"v2|{self.model}|{question}||{relation}"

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

    @staticmethod
    def _parse_json_scores(text: str, relations: List[str]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                data = json.loads(m.group(0))
                for k, v in data.items():
                    if k in relations:
                        out[k] = max(0.0, min(1.0, float(v)))
            except Exception:
                pass
        if not out:
            for r in relations:
                mm = re.search(rf'"{re.escape(r)}"\s*:\s*([0-9.]+)', text)
                if mm:
                    out[r] = max(0.0, min(1.0, float(mm.group(1))))
        return out

    def _batch_call(self, question: str, relations: List[str]) -> Dict[str, float]:
        prompt = (
            "You are scoring candidate relations for a movie knowledge-graph question.\n"
            f"Question: {question}\n"
            f"Relations: {', '.join(relations)}\n"
            "The relation may be traversed forward or backward.\n"
            "Give each relation a score between 0 and 1: 1 means it helps answer the question, 0 means irrelevant.\n"
            'Output JSON only, e.g. {"directed_by": 0.9, "starred_actors": 0.1}.'
        )
        kwargs = {}
        if self.thinking == "disabled":
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=512,
                    **kwargs,
                )
                return self._parse_json_scores(resp.choices[0].message.content or "", relations)
            except Exception as e:  # 限流/网络抖动：退避重试
                if attempt == 3:
                    print(f"[LLMScorer] 调用失败: {e}")
                time.sleep(4 * (attempt + 1))
        return {}

    def score_many(self, question: str, relations: List[str]) -> Dict[str, float]:
        relations = list(dict.fromkeys(relations))
        missing = [r for r in relations if self._key(question, r) not in self.cache]
        if missing:
            got = self._batch_call(question, missing)
            for r in missing:
                if r in got:
                    self.cache[self._key(question, r)] = got[r]
            self._dirty += len(missing)
            if self._dirty >= self.flush_every:
                self._flush()
        return {r: self.cache.get(self._key(question, r), 0.0) for r in relations}

    def score(self, question: str, relation: str) -> float:
        return self.score_many(question, [relation]).get(relation, 0.0)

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
        top = order[: self.llm_top_k]
        llm_scores = self.llm.score_many(question, top) if top else {}
        out = {}
        for r in relations:
            l = lex.get(r, 0.0)
            if r in llm_scores:
                out[r] = self.alpha * l + (1 - self.alpha) * llm_scores[r]
            else:
                out[r] = self.alpha * l
        return out
