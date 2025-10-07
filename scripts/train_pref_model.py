#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, os, time, math, json
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
import open_clip
from torchvision import transforms

def load_meta_all(meta_list, img_col="file", prompt_col="prompt"):
    dfs = []
    for path in meta_list:
        df = pd.read_csv(path)
        if img_col not in df.columns:
            raise SystemExit(f"[meta] 找不到欄位 {img_col} in {path}")
        if prompt_col not in df.columns:
            df[prompt_col] = ""
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True).drop_duplicates(subset=[img_col])

def load_pairs_all(pairs_list):
    dfs = []
    for path in pairs_list:
        df = pd.read_csv(path)
        need = ["pair_id","left_file","right_file","choice"]
        for c in need:
            if c not in df.columns:
                raise SystemExit(f"[pairs] {path} 缺欄位 {c}")
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def load_pairs_auto(pairs_dir: Path) -> pd.DataFrame:
    all_csv = pairs_dir / "pairs_all.csv"
    if all_csv.exists():
        print(f"[load] 使用合併檔: {all_csv}")
        return pd.read_csv(all_csv)
    else:
        files = sorted(pairs_dir.glob("pairs_round*.csv"))
        if not files:
            print("[warn] 沒有找到 pairs 檔案，將回傳空 DataFrame")
            return pd.DataFrame(columns=["pair_id","left_file","right_file","choice"])
        print(f"[load] 合併 {len(files)} 個 pairs_round*.csv → pairs_all.csv")
        dfs = [pd.read_csv(f) for f in files if f.stat().st_size > 0]
        if not dfs:
            print("[warn] pairs_round*.csv 全部是空的")
            return pd.DataFrame(columns=["pair_id","left_file","right_file","choice"])
        out = pd.concat(dfs, ignore_index=True)
        out.to_csv(all_csv, index=False)  # 自動生成合併檔，下次可直接用
        return out

def build_preprocess(model_name, image_size):
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                             std=(0.26862954, 0.26130258, 0.27577711)),
    ])

@torch.no_grad()
def extract_feats(df, img_col, model, preprocess, device, cache_path=None):
    if cache_path and Path(cache_path).exists():
        return pd.read_parquet(cache_path)
    rows = []
    for i, row in df.iterrows():
        path = str(row[img_col])
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"[WARN] 讀圖失敗 {path}: {e}")
            continue
        x = preprocess(img).unsqueeze(0).to(device)
        feat = model.encode_image(x)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        vec = feat.squeeze(0).cpu().numpy().astype("float32")
        rows.append({"file": path, **{f"f{j}": vec[j] for j in range(len(vec))}})
        if (i+1) % 50 == 0: print(f"[feat] {i+1}/{len(df)}")
    out = pd.DataFrame(rows)
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache_path, index=False)
    return out

# --- 新舊模型定義 ---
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

def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Init] device={device}")

    meta_files = [str(p) for p in Path(args.meta_dir).glob("round*_meta.csv")]
    print(f"[load] meta={len(meta_files)} files from {args.meta_dir}")
    meta = load_meta_all(meta_files, args.img_col, args.prompt_col)
    pairs = load_pairs_auto(Path(args.pairs_dir))

    model_name = args.clip_model
    clip_model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=args.pretrained)
    clip_model.eval().to(device)

    feats = extract_feats(meta, args.img_col, clip_model, preprocess, device, cache_path=args.feat_cache)
    if feats.empty: raise SystemExit("特徵為空，請檢查影像路徑")
    feat_cols = [c for c in feats.columns if c.startswith("f") and c[1:].isdigit()]
    dim = len(feat_cols)

    X = feats[feat_cols].values.astype("float32")
    mean = X.mean(0, keepdims=True)
    std = X.std(0, keepdims=True) + 1e-6
    feats_map = {row["file"]: ((row[feat_cols].values - mean.squeeze(0)) / std.squeeze(0)).astype("float32")
                 for _, row in feats.iterrows()}

    use = pairs[pairs["choice"].isin(["L","R"])].copy()
    if use.empty: raise SystemExit("pairs 裡沒有 L/R 資料可訓練。")
    pathsL = use["left_file"].astype(str).tolist()
    pathsR = use["right_file"].astype(str).tolist()
    y = np.array([1.0 if c=="L" else 0.0 for c in use["choice"]], dtype="float32")

    ok = [i for i,(pl,pr) in enumerate(zip(pathsL, pathsR)) if (pl in feats_map) and (pr in feats_map)]
    pathsL = [pathsL[i] for i in ok]
    pathsR = [pathsR[i] for i in ok]
    y = y[ok]

    XL = torch.tensor(np.stack([feats_map[p] for p in pathsL]), device=device)
    XR = torch.tensor(np.stack([feats_map[p] for p in pathsR]), device=device)
    y  = torch.tensor(y, device=device)

    # --- 根據參數選擇模型 ---
    if args.model_type == "linear":
        model = LinearScorer(dim).to(device)
    else:
        model = MLPScorer(dim, args.hidden_dim, args.dropout).to(device)
    print(f"[model] 使用模型: {args.model_type}")
    print(model)
    
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    def bt_loss(sL, sR, y):
        logits = sL - sR
        return nn.functional.binary_cross_entropy_with_logits(logits, y)

    best_loss, best = 1e9, None
    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad()
        sL = model(XL)
        sR = model(XR)
        loss = bt_loss(sL, sR, y)
        loss.backward()
        opt.step()
        print(f"[train] epoch {epoch+1}/{args.epochs}  loss={loss.item():.4f}")
        if loss.item() < best_loss:
            best_loss = loss.item()
            best = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    torch.save(best, Path(args.out_dir, "pref_head.pt"))
    np.savez(Path(args.out_dir, "feat_stat.npz"), mean=mean, std=std)
    Path(args.out_dir, "clip_model_name.txt").write_text(f"{model_name}::{args.pretrained}", encoding="utf-8")
    
    # --- 儲存模型設定檔 ---
    model_config = {
        "model_type": args.model_type,
        "dim": dim,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout
    }
    with open(Path(args.out_dir, "model_config.json"), "w") as f:
        json.dump(model_config, f, indent=2)

    print("[done] saved to", args.out_dir)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_col", type=str, default="file")
    ap.add_argument("--prompt_col", type=str, default="prompt")
    ap.add_argument("--clip_model", type=str, default="ViT-L-14")
    ap.add_argument("--pretrained", type=str, default="openai")
    ap.add_argument("--feat_cache", type=str, default="cache/clip_feats.parquet")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--out_dir", type=str, default="models")
    # --- 新增模型參數 ---
    ap.add_argument("--model_type", type=str, choices=["linear", "mlp"], default="mlp")
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--pairs_dir", type=str, default="data/pairs")
    ap.add_argument("--meta_dir", type=str, default="data")
    args = ap.parse_args()
    args = ap.parse_args()
    train(args)

if __name__ == "__main__":
    main()