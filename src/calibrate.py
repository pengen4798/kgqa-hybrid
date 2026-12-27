# -*- coding: utf-8 -*-
"""置信度校准：Platt scaling 与 ECE / Brier 评估。

路径得分是「关系分之和」，取值 0~hops×(1+eps)，并不是概率：
正确时接近上界、错误时也常常很高（例如 3 跳里只有 2 跳关系判对也能拿到 0.67）。
所以先做一次单调归一化得到 raw confidence，再用少量 dev 标注做 Platt scaling
把分数映射为校准过的概率，最后用 ECE / Brier 衡量校准质量。
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


class PlattScaler:
    """一维 Platt scaling：p = sigmoid(a·s + b)。

    目标做 Platt 1999 的平滑（t+ = (N+ + 1)/(N+ + 2)，t- = 1/(N- + 2)），
    避免小样本下完全可分导致的极端斜率；加 L2 正则进一步稳定。
    用 Newton-Raphson 解 2 参数逻辑回归，不依赖 scipy。
    """

    def __init__(self, l2: float = 1e-2, max_iter: int = 100):
        self.l2 = l2
        self.max_iter = max_iter
        self.a = 1.0
        self.b = 0.0

    def fit(self, scores, labels) -> "PlattScaler":
        x = np.asarray(scores, dtype=float)
        y = np.asarray(labels, dtype=float)
        n_pos = float(y.sum())
        n_neg = float(len(y) - n_pos)
        t = np.where(y > 0.5, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))

        a, b = 1.0, 0.0
        for _ in range(self.max_iter):
            p = sigmoid(a * x + b)
            w = p * (1.0 - p) + 1e-9
            g_a = float(np.sum((p - t) * x)) + self.l2 * a
            g_b = float(np.sum(p - t))
            h_aa = float(np.sum(w * x * x)) + self.l2
            h_ab = float(np.sum(w * x))
            h_bb = float(np.sum(w)) + 1e-9
            det = h_aa * h_bb - h_ab * h_ab
            if abs(det) < 1e-12:
                break
            d_a = (h_bb * g_a - h_ab * g_b) / det
            d_b = (-h_ab * g_a + h_aa * g_b) / det
            a -= d_a
            b -= d_b
            if abs(d_a) + abs(d_b) < 1e-9:
                break
        self.a, self.b = float(a), float(b)
        return self

    def predict(self, scores) -> np.ndarray:
        return sigmoid(self.a * np.asarray(scores, dtype=float) + self.b)


def expected_calibration_error(
    probs, labels, n_bins: int = 10
) -> Tuple[float, List[Dict[str, float]]]:
    """ECE = Σ (n_b/N)·|acc_b − conf_b|，等宽分箱；同时返回各箱明细（画可靠性图用）。"""
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows: List[Dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs < hi) if i < n_bins - 1 else (probs >= lo) & (probs <= hi)
        n = int(mask.sum())
        if n == 0:
            rows.append({"lo": float(lo), "hi": float(hi), "n": 0, "conf": None, "acc": None})
            continue
        conf = float(probs[mask].mean())
        acc = float(labels[mask].mean())
        ece += n / len(probs) * abs(acc - conf)
        rows.append(
            {"lo": float(lo), "hi": float(hi), "n": n, "conf": conf, "acc": acc}
        )
    return float(ece), rows


def brier_score(probs, labels) -> float:
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=float)
    return float(np.mean((probs - labels) ** 2))


def log_loss(probs, labels, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(probs, dtype=float), eps, 1 - eps)
    y = np.asarray(labels, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc_score(scores, labels) -> float:
    """ROC AUC 的秩和公式实现，不依赖 sklearn。"""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


class EvidenceCalibrator:
    """证据结构特征的逻辑回归置信度校准（Platt scaling 的多特征推广）。

    输入 6 个证据特征（路径分、并列规模、候选数、支持度份额、支持度比、是否唯一最高），
    输出「当前答案正确的概率」。拟合前做标准化，预测只用 numpy，便于服务端直接加载。
    """

    def __init__(self, features=None, C: float = 1.0):
        from .contrastive import FEATURES

        self.features = list(features or FEATURES)
        self.C = C
        self.mean = np.zeros(len(self.features))
        self.scale = np.ones(len(self.features))
        self.coef = np.zeros(len(self.features))
        self.intercept = 0.0

    def _matrix(self, rows) -> np.ndarray:
        if isinstance(rows, np.ndarray):
            return rows.astype(float)
        if isinstance(rows[0], dict):
            return np.asarray([[float(r[f]) for f in self.features] for r in rows], dtype=float)
        return np.asarray(rows, dtype=float)

    def fit(self, X, y) -> "EvidenceCalibrator":
        from sklearn.linear_model import LogisticRegression

        X = self._matrix(X)
        y = np.asarray(y, dtype=float)
        self.mean = X.mean(axis=0)
        self.scale = X.std(axis=0)
        self.scale[self.scale < 1e-9] = 1.0
        Z = (X - self.mean) / self.scale
        if len(set(y.tolist())) < 2:  # 全对/全错：退化为常数概率
            p = float(np.clip(y.mean(), 0.02, 0.98))
            self.coef = np.zeros(X.shape[1])
            self.intercept = float(np.log(p / (1 - p)))
            return self
        clf = LogisticRegression(C=self.C, max_iter=2000)
        clf.fit(Z, y)
        self.coef = clf.coef_[0].astype(float)
        self.intercept = float(clf.intercept_[0])
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = self._matrix(X)
        Z = (X - self.mean) / self.scale
        z = Z @ self.coef + self.intercept
        return sigmoid(z)

    def to_dict(self) -> dict:
        return {
            "features": self.features,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EvidenceCalibrator":
        obj = cls(features=d.get("features"))
        obj.mean = np.asarray(d["mean"], dtype=float)
        obj.scale = np.asarray(d["scale"], dtype=float)
        obj.coef = np.asarray(d["coef"], dtype=float)
        obj.intercept = float(d["intercept"])
        return obj
