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


class LLMUnavailable(RuntimeError):
    """LLM 打分最终失败（限流/网络），调用方必须降级而不是当作 0 分。"""


def _is_rate_limit(msg: str) -> bool:
    m = (msg or "").lower()
    return any(k in m for k in ("429", "rate limit", "too many", "访问量过大", "速率限制", "quota"))


class LLMScorer:
    """调用 OpenAI 兼容接口给关系打 0-1 分，带磁盘缓存与限流退避。

    关键设计：MetaQA 全图只有 9 个关系，因此每次调用一次性给「全部关系」打分，
    而不是按实体逐个请求——调用量下降一个量级，同一模板后续直接命中缓存。
    """

    def __init__(
        self,
        cache_path: str | Path = "results/llm_cache.json",
        flush_every: int = 1,
        relations: Iterable[str] | None = None,
        min_interval: float | None = None,
        max_retries: int = 5,
    ):
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()
        api_key = os.getenv("ZHIPU_API_KEY") or os.getenv("OPENAI_API_KEY")
        # 未配置密钥时仍可运行：缓存已覆盖实验用到的全部模板，只有缓存未命中才会报错
        self.client = None
        if api_key:
            self.client = OpenAI(
                api_key=api_key,
                base_url=os.getenv("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
                timeout=60,
            )
        self.model = os.getenv("LLM_MODEL", "glm-4.5-flash")
        self.thinking = os.getenv("LLM_THINKING", "disabled").lower()
        # 主模型被限流时依次切换的备用模型（同为免费额度）
        fallbacks = os.getenv("LLM_FALLBACK_MODELS", "glm-4.5-flash,glm-4-flash")
        self.models = list(dict.fromkeys([self.model] + [m.strip() for m in fallbacks.split(",") if m.strip()]))
        self._model_idx = 0
        self.cache_path = Path(cache_path)
        self.flush_every = flush_every
        self._dirty = 0
        self.universe: List[str] = sorted(set(relations)) if relations else []
        self.min_interval = float(
            min_interval if min_interval is not None else os.getenv("LLM_MIN_INTERVAL", "2.0")
        )
        self.max_retries = max_retries
        self._last_call = 0.0
        self.stats = {"calls": 0, "cache_hits": 0, "rate_limited": 0, "failures": 0}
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

    def _rotate_model(self) -> None:
        """被限流时切到下一个备用免费模型。"""
        if len(self.models) > 1:
            self._model_idx = (self._model_idx + 1) % len(self.models)
            self.model = self.models[self._model_idx]

    def _pace(self) -> None:
        """请求间隔控制，避免撞上免费模型的速率限制。"""
        wait = self.min_interval - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)

    def _batch_call(self, question: str, relations: List[str]) -> Dict[str, float]:
        if self.client is None:
            raise LLMUnavailable("未配置 ZHIPU_API_KEY / OPENAI_API_KEY，且该模板未命中缓存")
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

        last_err = ""
        for attempt in range(self.max_retries):
            self._pace()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=512,
                    **kwargs,
                )
                self._last_call = time.time()
                self.stats["calls"] += 1
                got = self._parse_json_scores(resp.choices[0].message.content or "", relations)
                if not got:
                    last_err = "空响应/解析失败"
                return got
            except Exception as e:
                self._last_call = time.time()
                last_err = str(e)
                limited = _is_rate_limit(last_err)
                if limited:
                    self.stats["rate_limited"] += 1
                    self._rotate_model()
                if attempt == self.max_retries - 1:
                    break
                # 限流：切到备用模型后短退避；其它错误：指数退避
                backoff = min(30.0, 2.0 * (2 ** attempt))
                print(
                    f"[LLMScorer] {'限流→切换模型 ' + self.model if limited else '失败'}，"
                    f"{backoff:.0f}s 后重试 ({attempt + 1}/{self.max_retries - 1})"
                )
                time.sleep(backoff)

        self.stats["failures"] += 1
        raise LLMUnavailable(f"LLM 打分失败: {last_err[:160]}")

    def _targets(self, need: List[str]) -> List[str]:
        """一次性给全图所有关系打分，避免同一模板被反复请求。"""
        if self.universe:
            return list(dict.fromkeys(list(self.universe) + need))
        return list(dict.fromkeys(need))

    # ---------- 批量预热：一次请求给多个问题模板打分 ----------

    def _parse_batch(self, text: str, n: int, relations: List[str]) -> Dict[int, Dict[str, float]]:
        """解析 {"1": {"directed_by": 0.9, ...}, ...} 形式的批量结果。"""
        out: Dict[int, Dict[str, float]] = {}
        text = text or ""
        m = re.search(r"\{.*\}", text, re.S)
        data = None
        if m:
            try:
                data = json.loads(m.group(0))
            except Exception:
                data = None
        if isinstance(data, dict):
            items = data.items()
        else:
            # 输出被截断时，逐个抢救完整的内层对象 {"1": {...}, "2": {...}}
            items = re.findall(r'"(\d+)"\s*:\s*(\{[^{}]*\})', text)
        for k, v in items:
            idx = re.findall(r"\d+", str(k))
            if not idx:
                continue
            if isinstance(v, str):
                try:
                    v = json.loads(v)
                except Exception:
                    continue
            if not isinstance(v, dict):
                continue
            i = int(idx[0])
            if not (1 <= i <= n):
                continue
            row = {}
            for r in relations:
                if r in v:
                    try:
                        row[r] = max(0.0, min(1.0, float(v[r])))
                    except Exception:
                        pass
            if row:
                out[i] = row
        return out

    def _batch_call_multi(
        self, templates: List[str], relations: List[str]
    ) -> Dict[int, Dict[str, float]]:
        if self.client is None:
            raise LLMUnavailable("未配置 ZHIPU_API_KEY / OPENAI_API_KEY，无法预热缓存")
        body = "\n".join(f"{i}. {t.strip()}" for i, t in enumerate(templates, 1))
        prompt = (
            "You are scoring candidate relations for movie knowledge-graph questions.\n"
            f"Candidate relations: {', '.join(relations)}\n"
            "A relation may be traversed forward or backward.\n"
            "For EACH numbered question below, score every candidate relation in [0,1]: "
            "1 = the relation helps answer the question, 0 = irrelevant.\n"
            'Output JSON only, keyed by question number, e.g. '
            '{"1": {"directed_by": 0.9, "starred_actors": 0.1}, "2": {...}}.\n\n'
            f"Questions:\n{body}"
        )
        kwargs = {}
        if self.thinking == "disabled":
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        last_err = ""
        for attempt in range(self.max_retries):
            self._pace()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=256 + 160 * len(templates),
                    **kwargs,
                )
                self._last_call = time.time()
                self.stats["calls"] += 1
                got = self._parse_batch(
                    resp.choices[0].message.content or "", len(templates), relations
                )
                if got:
                    return got
                last_err = "批量响应解析失败"
            except Exception as e:
                self._last_call = time.time()
                last_err = str(e)
                limited = _is_rate_limit(last_err)
                if limited:
                    self.stats["rate_limited"] += 1
                    self._rotate_model()
                if attempt == self.max_retries - 1:
                    break
                backoff = min(30.0, 2.0 * (2 ** attempt))
                print(
                    f"[LLMScorer] {'限流→切换模型 ' + self.model if limited else '失败'}，"
                    f"{backoff:.0f}s 后重试 ({attempt + 1}/{self.max_retries - 1})"
                )
                time.sleep(backoff)

        self.stats["failures"] += 1
        raise LLMUnavailable(f"批量打分失败: {last_err[:160]}")

    def warm_many(self, templates: List[str], batch_size: int | None = None) -> int:
        """把多个问题模板打包进一次 LLM 请求并写入缓存，返回新增条目数。"""
        bs = int(batch_size or os.getenv("LLM_BATCH_SIZE", "4"))
        rels = self.universe or []
        todo = [
            t for t in dict.fromkeys(templates)
            if any(self._key(t, r) not in self.cache for r in rels) or not rels
        ]
        added = 0
        for s in range(0, len(todo), bs):
            chunk = todo[s : s + bs]
            got = self._batch_call_multi(chunk, rels)
            for i, row in got.items():
                t = chunk[i - 1]
                for r, v in row.items():
                    self.cache[self._key(t, r)] = v
                    added += 1
            self._dirty += added
            self._flush()
            print(f"[warm] {min(s + bs, len(todo))}/{len(todo)} 模板已打分，新增 {added} 条")
        return added

    def score_many(self, question: str, relations: List[str]) -> Dict[str, float]:
        relations = list(dict.fromkeys(relations))
        need = [r for r in relations if self._key(question, r) not in self.cache]
        if need:
            got = self._batch_call(question, self._targets(need))
            for r, v in got.items():
                self.cache[self._key(question, r)] = v
            self._dirty += len(got)
            if self._dirty >= self.flush_every:
                self._flush()
        else:
            self.stats["cache_hits"] += 1

        missing = [r for r in relations if self._key(question, r) not in self.cache]
        if missing:
            # 宁可抛错让调用方降级，也不静默返回 0 分污染评测结果
            raise LLMUnavailable(f"LLM 未返回这些关系的分数: {missing}")
        return {r: self.cache[self._key(question, r)] for r in relations}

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
        self.fallbacks = 0

    def score_many(self, question: str, relations: List[str]) -> Dict[str, float]:
        lex = self.lexical.score_many(question, relations)
        order = sorted(relations, key=lambda r: lex.get(r, 0.0), reverse=True)
        top = order[: self.llm_top_k]
        try:
            llm_scores = self.llm.score_many(question, top) if top else {}
        except LLMUnavailable as e:
            # 限流时退回纯词法打分，保证评测不中断、结果不被 0 分污染
            self.fallbacks += 1
            if self.fallbacks <= 3 or self.fallbacks % 20 == 0:
                print(f"[Composite] 第 {self.fallbacks} 次降级为词法打分: {str(e)[:80]}")
            llm_scores = {}
        out = {}
        for r in relations:
            l = lex.get(r, 0.0)
            if r in llm_scores:
                out[r] = self.alpha * l + (1 - self.alpha) * llm_scores[r]
            else:
                out[r] = l if not llm_scores else self.alpha * l
        return out
