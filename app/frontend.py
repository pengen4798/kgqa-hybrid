# -*- coding: utf-8 -*-
"""Streamlit 前端：输入问题，展示答案、校准置信度、对比式证据与子图；支持基线与完整框架并排对比。"""
from __future__ import annotations

import html
import os

import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="KGQA Hybrid", layout="wide")

# ---------------- 子图渲染 ----------------
def _text_w(s: str, fs: int = 12) -> float:
    """粗略估算文本宽度（中英混排）。"""
    w = 0.0
    for ch in s:
        w += fs * (1.0 if ord(ch) > 127 else 0.58)
    return w


def render_paths_svg(paths, max_rows: int = 3) -> str:
    """把前若干条证据路径画成横向链式子图（纯 SVG，无额外依赖）。"""
    if not paths:
        return ""
    rows = paths[:max_rows]
    pad_x, pad_y = 16, 12
    node_h, fs = 26, 12
    row_h = node_h + 26
    widths = []
    for p in rows:
        w = 0.0
        for i, e in enumerate(p["entities"]):
            w += _text_w(e, fs) + 26
            if i < len(p["relations"]):
                w += _text_w(p["relations"][i].replace("_", " "), fs - 1) + 44
        widths.append(w)
    W = int(max(widths) + 2 * pad_x + 60)
    H = int(len(rows) * row_h + 2 * pad_y + 6)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
             f'font-family="Segoe UI, Microsoft YaHei, sans-serif">']
    parts.append('<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="7" refY="3" '
                 'orient="auto"><path d="M0,0 L7,3 L0,6 z" fill="#64748b"/></marker></defs>')
    for r, p in enumerate(rows):
        y = pad_y + r * row_h
        x = pad_x
        score = p.get("score", 0.0)
        parts.append(f'<text x="{pad_x}" y="{y - 4}" font-size="11" fill="#64748b">'
                     f'#{r + 1}  score={score:.2f}</text>')
        for i, ent in enumerate(p["entities"]):
            tw = _text_w(ent, fs)
            w = tw + 22
            is_last = i == len(p["entities"]) - 1
            fill = "#dcfce7" if is_last else "#eef2ff"
            stroke = "#16a34a" if is_last else "#6366f1"
            parts.append(
                f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{node_h}" rx="7" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
            )
            parts.append(
                f'<text x="{x + w / 2:.1f}" y="{y + 17}" font-size="{fs}" text-anchor="middle" '
                f'fill="#1e1b4b">{html.escape(ent[:28])}</text>'
            )
            x += w
            if i < len(p["relations"]):
                rel = p["relations"][i].replace("_", " ")
                rw = _text_w(rel, fs - 1) + 34
                parts.append(
                    f'<line x1="{x + 4:.1f}" y1="{y + node_h / 2}" x2="{x + rw - 6:.1f}" '
                    f'y2="{y + node_h / 2}" stroke="#64748b" stroke-width="1.4" marker-end="url(#ar)"/>'
                )
                parts.append(
                    f'<text x="{x + rw / 2:.1f}" y="{y + node_h / 2 - 6}" font-size="{fs - 1}" '
                    f'text-anchor="middle" fill="#475569">{html.escape(rel)}</text>'
                )
                x += rw
    parts.append("</svg>")
    return "".join(parts)


def show_svg(svg: str, height: int = 0) -> None:
    if not svg:
        st.info("没有可视化路径")
        return
    st.markdown(
        f'<div style="background:#ffffff;border:1px solid #e5e7eb;border-radius:10px;'
        f'padding:8px;overflow-x:auto">{svg}</div>',
        unsafe_allow_html=True,
    )


# ---------------- 数据请求 ----------------
@st.cache_data(ttl=600)
def get_examples():
    try:
        r = requests.get(f"{API}/api/examples", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}


def call_ask(payload):
    r = requests.post(f"{API}/api/ask", json=payload, timeout=180)
    r.raise_for_status()
    return r.json()


def call_compare(payload):
    r = requests.post(f"{API}/api/compare", json=payload, timeout=240)
    r.raise_for_status()
    return r.json()


def paths_df(paths, limit=5):
    rows = []
    for i, p in enumerate(paths[:limit], 1):
        chain = ""
        for e, rel in zip(p["entities"][:-1], p["relations"]):
            chain += f"{e} —[{rel}]→ "
        chain += p["entities"][-1]
        rows.append({"排名": i, "证据路径": chain, "得分": p["score"]})
    return pd.DataFrame(rows)


# ---------------- 页面 ----------------
st.title("KGQA Hybrid · 知识图谱多跳推理")
st.caption("A* 语义引导搜索 + 位置感知打分 + 对比式证据与拒答")

with st.sidebar:
    st.header("设置")
    mode = st.radio("模式", ["完整框架", "基线对比"], index=0,
                    help="完整框架 = 词法+LLM 混合打分 + 位置感知 + 对比式检索；基线对比 = 同一问题并排跑词法基线与完整框架")
    hops = st.selectbox("跳数", [1, 2, 3], index=2)
    lam = st.slider("对比式系数 λ", 0.0, 1.5, 1.0, 0.1,
                    help="S(a)=最高路径分 − λ×其它答案最高路径分；λ=0 即普通最大路径分")
    tau = st.slider("拒答阈值 τ", 0.0, 1.0, 0.0, 0.05,
                    help="对比分低于 τ 时拒答，不给出答案")
    top_k = st.slider("候选路径数", 1, 20, 3, 1,
                      help="主实验统一用 3；增大可取更多候选证据，但并列裁决会更依赖支持度")
    st.divider()
    st.caption("后端: " + API)

examples = get_examples()
options = ["（手动输入）"]
for h in ("3", "2", "1"):
    for item in examples.get(h, []):
        options.append(f"[{h}跳] {item['question']}")
pick = st.selectbox("示例问题", options, index=1 if len(options) > 1 else 0)
default_q = ""
if pick != "（手动输入）":
    default_q = pick.split("] ", 1)[1]
question = st.text_input("问题（实体可用 [ ] 标出，也可直接写实体名）", value=default_q)
if pick != "（手动输入）":
    try:
        hops = int(pick[1])
    except Exception:
        pass

go = st.button("查询", type="primary")

if go and question.strip():
    payload = {"question": question.strip(), "hops": int(hops), "top_k": int(top_k),
               "lam": float(lam), "tau": float(tau)}
    if mode == "完整框架":
        with st.spinner("检索证据路径中…"):
            try:
                data = call_ask({**payload, "mode": "full"})
            except Exception as e:
                st.error(f"请求失败：{e}")
                st.stop()
        feats = data.get("features", {}) or {}
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("答案", data.get("answer") or "（拒答）")
        c2.metric("校准置信度", f"{data.get('confidence', 0):.3f}")
        c3.metric("并列候选数", f"{int(feats.get('tie_size', 0))}")
        c4.metric("识别实体", data.get("topic") or "—")
        if data.get("abstain"):
            st.warning(f"证据不足，系统拒答（校准置信度 {data.get('confidence', 0):.3f} < τ={tau:.2f}）。"
                       f"候选第二名：{data.get('runner_up') or '—'}")
        if data.get("backend") != data.get("mode"):
            st.info(f"语义打分暂不可用，已降级为 {data.get('backend')} 后端。")

        st.subheader("证据子图（前 3 条路径）")
        show_svg(render_paths_svg(data.get("paths", [])))

        left, right = st.columns([1.1, 1])
        with left:
            st.subheader("候选答案（对比式重排）")
            cand = data.get("candidates", [])
            if cand:
                df = pd.DataFrame([
                    {
                        "候选答案": c["answer"],
                        "最高路径分": c["best_score"],
                        "支持路径数": c["support"],
                        "竞争最高分": c["other_best"],
                        "对比分": c["contrast"],
                    }
                    for c in cand
                ])
                st.dataframe(df, use_container_width=True, hide_index=True)
        with right:
            st.subheader("证据路径")
            if data.get("paths"):
                st.dataframe(paths_df(data["paths"]), use_container_width=True, hide_index=True)
    else:
        with st.spinner("并排对比基线与完整框架…"):
            try:
                data = call_compare(payload)
            except Exception as e:
                st.error(f"请求失败：{e}")
                st.stop()
        col_a, col_b = st.columns(2)
        for col, key, title in ((col_a, "baseline", "基线：词法打分 + A*"),
                                (col_b, "full", "完整框架：语义引导 + 位置感知 + 对比式")):
            d = data[key]
            with col:
                st.subheader(title)
                st.metric("答案", d.get("answer") or "（拒答）")
                st.write(f"校准置信度 **{d.get('confidence', 0):.3f}** ｜ 原始路径分 **{d.get('raw', 0):.3f}**"
                         f" ｜ 并列候选 **{int((d.get('features') or {}).get('tie_size', 0))}** ｜ 后端 `{d.get('backend')}`")
                show_svg(render_paths_svg(d.get("paths", [])))
                if d.get("paths"):
                    st.dataframe(paths_df(d["paths"], 3), use_container_width=True, hide_index=True)
