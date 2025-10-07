#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_token_scores.py
- 將已打分影像 (score_images 輸出) 的 prompt 拆成逗號片段，做 token 平均分數
- 維持舊介面參數以相容既有 .bat
- 進階：若提供 vocab YAML（或自動偵測 vocab/default_girl.yaml），輸出各分類 Top/Bottom 榜

輸入 CSV 需要欄位: score, prompt
輸出:
  --out_csv (原本的總表) 例如 outputs/token_scores.csv
  額外：
    outputs/token_by_cat_top.csv
    outputs/token_by_cat_bottom.csv
"""

import argparse
import os
from pathlib import Path
from collections import defaultdict

import pandas as pd

def split_tokens(s: str):
    parts = [p.strip() for p in (s or "").split(",") if p.strip()]
    return parts

def try_load_vocab(vocab_path: Path):
    """
    嘗試載入 YAML 詞庫，回傳 {category: [tokens...]}。
    若失敗或不存在，回傳 None（不影響主流程）。
    """
    if vocab_path is None or not vocab_path.exists():
        return None
    try:
        import yaml  # 僅在需要時載入
        data = yaml.safe_load(vocab_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        # 僅保留 list 類型的分類
        out = {}
        for k, v in data.items():
            if isinstance(v, list) and v:
                # 標準化：去空白
                out[k] = [str(x).strip() for x in v if str(x).strip()]
        return out if out else None
    except Exception:
        return None

def build_token2cat(vocab: dict):
    """
    將 vocab 轉為 token->category 的查表（多分類重複時，保留第一個命中的分類）。
    排除負面類別（key 以 'negative_' 開頭）。
    採用大小寫不敏感映射：token_lower -> 類別
    """
    token2cat = {}
    if not vocab:
        return token2cat
    for cat, toks in vocab.items():
        if str(cat).lower().startswith("negative_"):
            continue
        for t in toks:
            tl = t.lower()
            if tl not in token2cat:
                token2cat[tl] = cat
    return token2cat

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored_csv", type=str, default="data/round1_scored.csv",
                    help="需要欄位: score, prompt")
    ap.add_argument("--min_count", type=int, default=3,
                    help="token 至少出現幾次才輸出到總表")
    ap.add_argument("--out_csv", type=str, default="outputs/token_scores.csv",
                    help="總表輸出路徑")
    # 進階（可選）：載入 vocab 分類，產生各分類 Top/Bottom
    ap.add_argument("--vocab", type=str, default="vocab/default_sexy.yaml",
                    help="（可選）vocab YAML；不存在時自動略過分類榜")
    ap.add_argument("--topk", type=int, default=10, help="各分類輸出前/後 K 名")
    args = ap.parse_args()

    scored_path = Path(args.scored_csv)
    if not scored_path.exists():
        raise SystemExit(f"找不到 scored_csv：{scored_path}")

    df = pd.read_csv(scored_path)
    need = ["score", "prompt"]
    for c in need:
        if c not in df.columns:
            raise SystemExit(f"缺少欄位 {c} 於 {scored_path}")

    # ---- 聚合 token 分數（與舊版一致）----
    sums = defaultdict(float)
    cnts = defaultdict(int)
    for _, row in df.iterrows():
        try:
            sc = float(row["score"])
        except Exception:
            continue
        toks = split_tokens(str(row["prompt"]))
        if not toks:
            continue
        w = 1.0 / len(toks)
        for t in toks:
            sums[t] += sc * w
            cnts[t] += 1

    rows = []
    for t, c in cnts.items():
        if c >= args.min_count:
            rows.append({"token": t, "count": c, "score": sums[t] / c})

    out_df = pd.DataFrame(rows).sort_values("score", ascending=False)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"[done] token scores -> {out_csv}  (rows: {len(out_df)})")

    # ---- 分類榜（不影響既有 .bat）----
    vocab_file = Path(args.vocab)
    vocab = try_load_vocab(vocab_file) if vocab_file.exists() else None
    if vocab is None:
        print("[info] 找不到 vocab 或解析失敗，略過分類榜輸出。")
        return

    token2cat = build_token2cat(vocab)
    if not token2cat:
        print("[info] vocab 中沒有可用分類（或全部是 negative_*），略過分類榜輸出。")
        return

    # 以小寫作鍵，利於比對
    out_df["_token_lower"] = out_df["token"].str.lower()
    out_df["_category"] = out_df["_token_lower"].map(lambda x: token2cat.get(x, "uncategorized"))

    # 各分類 Top/Bottom K
    top_rows, bottom_rows = [], []
    for cat, sub in out_df.groupby("_category", sort=False):
        sub_sorted = sub.sort_values("score", ascending=False)
        top_k = sub_sorted.head(args.topk).copy()
        bot_k = sub_sorted.tail(args.topk).copy()

        # 加上 rank 與輸出欄位
        top_k = top_k.assign(category=cat)
        bot_k = bot_k.assign(category=cat)

        # 重新排序欄位
        top_k = top_k[["category", "token", "count", "score"]].reset_index(drop=True)
        bot_k = bot_k[["category", "token", "count", "score"]].reset_index(drop=True)

        top_rows.append(top_k)
        bottom_rows.append(bot_k)

        # Console 簡短摘要
        def preview(df_, head=True):
            items = []
            for _, r in df_.head(3 if head else 3).iterrows():
                items.append(f"{r['token']}({r['score']:.3f})")
            return "，".join(items) if items else "(none)"
        print(f"[cat] {cat} | TOP: {preview(top_k, True)} | BOTTOM: {preview(bot_k, False)}")

    top_df = pd.concat(top_rows, ignore_index=True) if top_rows else pd.DataFrame(columns=["category","token","count","score"])
    bot_df = pd.concat(bottom_rows, ignore_index=True) if bottom_rows else pd.DataFrame(columns=["category","token","count","score"])

    # 檔名：沿用 out_csv 前綴
    base = out_csv.with_suffix("")  # e.g., outputs/token_scores
    top_path = base.parent / (base.name + "_by_cat_top.csv")
    bot_path = base.parent / (base.name + "_by_cat_bottom.csv")

    top_df.to_csv(top_path, index=False)
    bot_df.to_csv(bot_path, index=False)
    print(f"[done] per-category TOP -> {top_path}  (rows: {len(top_df)})")
    print(f"[done] per-category BOTTOM -> {bot_path}  (rows: {len(bot_df)})")

if __name__ == "__main__":
    main()
