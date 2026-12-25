# -*- coding: utf-8 -*-
"""Hits@1 与 F1（MetaQA 允许多个答案，用 | 分隔）。"""
from __future__ import annotations


def _norm(s: str) -> str:
    return s.strip().lower()


def hits_at_1(pred: str, golds) -> float:
    return 1.0 if _norm(pred) in {_norm(g) for g in golds} else 0.0


def f1(pred: str, golds) -> float:
    pred_set = {_norm(pred)} if pred else set()
    gold_set = {_norm(g) for g in golds}
    if not pred_set or not gold_set:
        return 0.0
    tp = len(pred_set & gold_set)
    if tp == 0:
        return 0.0
    p = tp / len(pred_set)
    r = tp / len(gold_set)
    return 2 * p * r / (p + r)
