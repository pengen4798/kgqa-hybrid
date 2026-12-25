# -*- coding: utf-8 -*-
"""从 HuggingFace 镜像下载 MetaQA 文本数据（约 64MB）。"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

BASE = "https://hf-mirror.com/datasets/camazlucas/MetaQA/resolve/main/"
FILES = ["kb/kb.txt"] + [
    f"{h}-hop/vanilla/qa_{s}.txt"
    for h in (1, 2, 3)
    for s in ("train", "dev", "test")
]


def download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"[get ] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "kgqa-hybrid/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print(f"[ ok ] {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/metaqa")
    args = ap.parse_args()
    out = Path(args.out)

    for rel in FILES:
        download(BASE + rel, out / rel)

    kb = out / "kb/kb.txt"
    n = sum(1 for _ in open(kb, encoding="utf-8"))
    print(f"\nkb.txt 三元组数: {n}")
    for h in (1, 2, 3):
        p = out / f"{h}-hop/vanilla/qa_test.txt"
        n = sum(1 for _ in open(p, encoding="utf-8"))
        print(f"{h}-hop test 题量: {n}")
    print(f"\n数据就绪: {out.resolve()}")


if __name__ == "__main__":
    main()
