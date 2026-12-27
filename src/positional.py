# -*- coding: utf-8 -*-
"""位置感知的关系打分。

问题：位置无关打分把「written_by→written_by→release_year」和
「release_year→release_year→written_by」判成同分（两者关系集合相同），
但后者答的是作家而不是年份——关系序列方向反了。

做法：让 LLM 对每个问题模板判断
  - last  ：最后一跳（直接产出答案的关系，由问题问的答案类型决定）
  - bridge：前面各跳的桥接关系
搜索时按当前深度取对应的一组分数。
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List

from .scorer import LLMScorer, LLMUnavailable, _is_rate_limit


class PositionalLLM(LLMScorer):
    """复用 LLMScorer 的客户端/重试/限流切换，只换提示词与缓存结构。"""

    def __init__(
        self,
        cache_path: str | Path = "results/llm_pos_cache.json",
        relations: Iterable[str] | None = None,
        min_interval: float | None = None,
        max_retries: int = 5,
    ):
        super().__init__(
            cache_path=cache_path,
            flush_every=1,
            relations=relations,
            min_interval=min_interval,
            max_retries=max_retries,
        )

    def _key(self, question: str) -> str:
        return f"pos|{self.model}|{question}"

    # ---- 解析 ----
    @staticmethod
    def _norm_list(v) -> List[str]:
        out = []
        if isinstance(v, str):
            v = [v]
        if isinstance(v, list):
            for x in v:
                s = str(x).strip().lower().replace(" ", "_")
                if s:
                    out.append(s)
        return out

    def _parse_batch(self, text: str, n: int) -> Dict[int, Dict[str, List[str]]]:
        out: Dict[int, Dict[str, List[str]]] = {}
        m = re.search(r"\{.*\}", text or "", re.S)
        data = None
        if m:
            try:
                data = json.loads(m.group(0))
            except Exception:
                data = None
        items = data.items() if isinstance(data, dict) else re.findall(
            r'"(\d+)"\s*:\s*(\{[^{}]*\})', text or ""
        )
        for k, v in items:
            if isinstance(v, str):
                try:
                    v = json.loads(v)
                except Exception:
                    continue
            if not isinstance(v, dict):
                continue
            idx = re.findall(r"\d+", str(k))
            if not idx:
                continue
            i = int(idx[0])
            if not (1 <= i <= n):
                continue
            row = {}
            for field in ("last", "bridge"):
                if field in v:
                    row[field] = self._norm_list(v[field])
            if row:
                out[i] = row
        return out

    # ---- 调用 ----
    def _call_batch(self, items: List[tuple]) -> Dict[int, Dict[str, List[str]]]:
        """items: [(template, hop_count), ...]"""
        if self.client is None:
            raise LLMUnavailable("未配置 ZHIPU_API_KEY / OPENAI_API_KEY，且该模板未命中位置打分缓存")
        lines = "\n".join(
            f"{i}. (hops={L}) {t.strip()}" for i, (t, L) in enumerate(items, 1)
        )
        prompt = (
            "You analyze movie knowledge-graph questions. Each question is answered by "
            "a path of L hops starting from a movie/person.\n"
            f"Candidate relations: {', '.join(self.universe)}\n"
            "- The LAST hop is the relation that directly yields the answer entity "
            '(e.g. "which languages" -> in_language, "who directed" -> directed_by, '
            '"release years" -> release_year).\n'
            "- Earlier hops are BRIDGE relations used to reach the entity holding the answer.\n"
            "For each numbered question, give:\n"
            '  "last": list of relations that can be the final hop,\n'
            '  "bridge": list of relations (with repetition, in traversal order) for earlier hops.\n'
            'Output JSON only, e.g. {"1": {"last": ["in_language"], '
            '"bridge": ["starred_actors", "starred_actors"]}, "2": {...}}.\n\n'
            f"Questions:\n{lines}"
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
                    max_tokens=256 + 160 * len(items),
                    **kwargs,
                )
                self._last_call = time.time()
                self.stats["calls"] += 1
                got = self._parse_batch(resp.choices[0].message.content or "", len(items))
                if got:
                    return got
                last_err = "位置打分响应解析失败"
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
                time.sleep(backoff)
        self.stats["failures"] += 1
        raise LLMUnavailable(f"位置打分失败: {last_err[:160]}")

    def warm(self, items: List[tuple], batch_size: int | None = None) -> int:
        """items: [(template, hop_count)]，把缺的模板打包打分并写入缓存。"""
        bs = int(batch_size or os.getenv("LLM_BATCH_SIZE", "4"))
        todo = [(t, L) for t, L in dict.fromkeys(items) if self._key(t) not in self.cache]
        added = 0
        for s in range(0, len(todo), bs):
            chunk = todo[s : s + bs]
            got = self._call_batch(chunk)
            for i, row in got.items():
                t = chunk[i - 1][0]
                self.cache[self._key(t)] = row
                added += 1
            self._dirty += added
            self._flush()
            print(f"[pos-warm] {min(s + bs, len(todo))}/{len(todo)} 模板已打分")
        return added

    def scores(self, question: str, rels: List[str], is_last: bool) -> Dict[str, float]:
        entry = self.cache.get(self._key(question))
        if entry is None:
            raise LLMUnavailable(f"位置打分未覆盖模板: {question!r}")
        want = set(entry.get("last" if is_last else "bridge", []))
        return {r: (1.0 if r in want else 0.0) for r in rels}


class PositionalScorer:
    """位置感知打分器：在基础分上加 eps × 位置分（last / bridge）。

    为什么是「加分」而不是「替换」：位置判断本身会有约 4% 出错
    （如 "co-writers of X" 被理解成 X 演过的电影的编剧），
    纯替换会把基础分里本来正确的判断也丢掉；作为小幅加分只用于打破并列，
    实测 2-hop 0.895→0.905、3-hop 0.575→0.875。
    """

    def __init__(self, base, pos: PositionalLLM, eps: float = 0.3):
        self.base = base
        self.pos = pos
        self.eps = eps

    def score_many_at(self, question: str, rels: List[str], depth: int, max_hops: int) -> Dict[str, float]:
        base = self.base.score_many(question, rels)
        p = self.pos.scores(question, rels, depth == max_hops - 1)
        return {r: base.get(r, 0.0) + self.eps * p[r] for r in rels}

    def score_many(self, question: str, rels: List[str]) -> Dict[str, float]:
        return self.base.score_many(question, rels)
