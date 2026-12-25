# -*- coding: utf-8 -*-
"""Streamlit 前端：输入问题，展示答案与证据路径。"""
from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="KGQA Hybrid", layout="wide")
st.title("KGQA Hybrid · 知识图谱多跳推理")
st.caption("A* 路径搜索 + 语义打分（当前为词法基线，接入 LLM 后自动切换）")

with st.sidebar:
    st.header("设置")
    hops = st.number_input("跳数", min_value=1, max_value=3, value=1, step=1)
    top_k = st.slider("返回路径数", 1, 10, 5)
    st.caption("后端: " + API)

question = st.text_input(
    "问题（MetaQA 风格，实体用 [ ] 标出）",
    value="[Joe Thomas] appears in which movies",
)

if st.button("查询", type="primary"):
    try:
        r = requests.post(
            f"{API}/api/ask",
            json={"question": question, "hops": int(hops), "top_k": int(top_k)},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        st.error(f"请求失败：{e}")
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("答案", data.get("answer") or "—")
    c2.metric("置信度", f"{data.get('confidence', 0):.3f}")
    c3.metric("识别实体", data.get("topic") or "—")

    st.subheader("证据路径")
    rows = []
    for i, p in enumerate(data.get("paths", []), 1):
        rows.append(
            {
                "排名": i,
                "路径": " → ".join(
                    f"{e} --[{r}]--> " for e, r in zip(p["entities"][:-1], p["relations"])
                )
                + p["entities"][-1],
                "得分": p["score"],
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("没有找到路径")
