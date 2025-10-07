#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import open_clip
from torchvision import transforms
from PIL import Image

# --- 模型定義需和訓練/生成時一致 ---
class LinearScorer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(dim))
        self.b = nn.Parameter(torch.zeros(1))
    def forward(self, x):
        return x @ self.w + self.b

class MLPScorer(nn.Module):
    def __init__(self, dim, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x):
        return self.layers(x).squeeze(-1)

# --- 新增：讀取多個 meta 檔案的輔助函式 ---
def load_meta_all(meta_list, img_col="file", prompt_col="prompt"):
    dfs = []
    for path in meta_list:
        if not Path(path).exists():
            print(f"[warn] Meta file not found, skipping: {path}")
            continue
        df = pd.read_csv(path)
        if img_col not in df.columns:
            print(f"[warn] Image column '{img_col}' not in {path}, skipping.")
            continue
        if prompt_col not in df.columns:
            df[prompt_col] = ""
        dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True).drop_duplicates(subset=[img_col])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    # --- 修改：meta_csv 允許多個輸入 ---
    ap.add_argument("--meta_csv", type=str, nargs='*', help="單一或多個 meta_csv；若不指定則自動掃描 data/round*_meta.csv")
    ap.add_argument("--img_col", type=str, default="file")
    ap.add_argument("--prompt_col", type=str, default="prompt")
    ap.add_argument("--model_dir", type=str, default="models")
    ap.add_argument("--out_csv", type=str, default="data/all_scored.csv") # 預設輸出到合併檔
    ap.add_argument("--feat_cache", type=str, default="cache/clip_feats.parquet")
    ap.add_argument("--use_cache", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    md = Path(args.model_dir)
    if not (md/"pref_head.pt").exists():
        raise SystemExit(f"模型檔案 pref_head.pt 不存在於 {md}。請先執行訓練。")

    state = torch.load(md/"pref_head.pt", map_location=device)
    stat = np.load(md/"feat_stat.npz")
    mean, std = stat["mean"], stat["std"]
    clip_name_info = (md/"clip_model_name.txt").read_text(encoding="utf-8").strip()
    clip_model_name, pretrained = clip_name_info.split("::")

    clip_model, _, preprocess = open_clip.create_model_and_transforms(clip_model_name, pretrained=pretrained)
    clip_model.eval().to(device)

    config_path = md / "model_config.json"
    if not config_path.exists():
        config = {"model_type": "linear", "dim": clip_model.visual.output_dim}
    else:
        with open(config_path, "r") as f:
            config = json.load(f)

    if config["model_type"] == "linear":
        model = LinearScorer(config["dim"]).to(device)
    else:
        model = MLPScorer(dim=config["dim"], hidden_dim=config.get("hidden_dim", 256), dropout=config.get("dropout", 0.2)).to(device)
    
    model.load_state_dict(state)
    model.eval()

    # --- 修改：自動偵測或使用指定的 meta_csv ---
    if not args.meta_csv:
        meta_files = sorted(Path("data").glob("round*_meta.csv"))
        if not meta_files:
            raise SystemExit("找不到任何 meta_csv 檔案，請用 --meta_csv 指定。")
        print(f"[load] 自動找到 {len(meta_files)} 個 meta_csv 進行評分。")
    else:
        meta_files = args.meta_csv
    
    df = load_meta_all(meta_files, args.img_col, args.prompt_col)
    if df.empty:
        raise SystemExit("讀取 meta_csv 後沒有任何資料可評分。")

    if args.use_cache and Path(args.feat_cache).exists():
        feats = pd.read_parquet(args.feat_cache)
        # 確保 feats 和 df 的檔案列表一致
        df_files = set(df[args.img_col].astype(str))
        feats = feats[feats['file'].isin(df_files)]
    else:
        rows = []
        for i, row in df.iterrows():
            p = str(row[args.img_col])
            try:
                im = Image.open(p).convert("RGB")
            except Exception as e:
                print(f"[warn] 讀圖失敗 {p}: {e}")
                continue
            x = preprocess(im).unsqueeze(0).to(device)
            f = clip_model.encode_image(x)
            f = f / f.norm(dim=-1, keepdim=True)
            vec = f.squeeze(0).cpu().numpy().astype("float32")
            rows.append({"file": p, **{f"f{j}": vec[j] for j in range(len(vec))}})
        feats = pd.DataFrame(rows)
    
    if feats.empty:
        raise SystemExit("沒有成功抽取任何圖片特徵。")

    feat_cols = [c for c in feats.columns if c.startswith("f") and c[1:].isdigit()]
    X = feats[feat_cols].values
    Xz = (X - mean) / std

    X_tensor = torch.tensor(Xz, dtype=torch.float32).to(device)
    s = model(X_tensor).cpu().numpy()

    out = feats[["file"]].copy()
    out["score"] = s
    out = out.merge(df[[args.img_col, args.prompt_col]], left_on="file", right_on=args.img_col, how="left")
    
    if f"{args.img_col}_y" in out.columns:
        out = out.drop(columns=[f"{args.img_col}_y"])
    if f"{args.img_col}_x" in out.columns:
        out = out.rename(columns={f"{args.img_col}_x": args.img_col})

    out.to_csv(args.out_csv, index=False)
    print(f"[done] 所有圖片評分完成 -> {args.out_csv} (共 {len(out)} 筆)")

if __name__ == "__main__":
    main()