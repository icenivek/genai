#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
from pathlib import Path
from datetime import datetime
import json

import torch
from diffusers import AutoPipelineForText2Image, StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from huggingface_hub import hf_hub_download
from PIL import Image

import torch.nn as nn
import numpy as np
import open_clip

# ===== 模型定義 (不變) =====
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

# ===== Scorer 初始化函式 (不變) =====
def init_scorer(model_dir: Path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_info = (model_dir / "clip_model_name.txt").read_text().strip()
    clip_name, clip_pretrained = clip_info.split("::")
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        clip_name, pretrained=clip_pretrained
    )
    clip_model.eval().to(device)
    stat = np.load(model_dir / "feat_stat.npz")
    mean, std = stat["mean"], stat["std"]
    config_path = model_dir / "model_config.json"
    if not config_path.exists():
        config = {"model_type": "linear", "dim": clip_model.visual.output_dim}
    else:
        with open(config_path, "r") as f: config = json.load(f)
    if config["model_type"] == "linear":
        scorer = LinearScorer(config["dim"]).to(device)
    else:
        scorer = MLPScorer(dim=config["dim"], hidden_dim=config.get("hidden_dim", 256), dropout=config.get("dropout", 0.2)).to(device)
    state = torch.load(model_dir / "pref_head.pt", map_location=device, weights_only=True)
    scorer.load_state_dict(state)
    scorer.eval()
    return clip_model, clip_preprocess, scorer, mean, std, device

def read_lines(p: Path):
    if not p.exists(): return []
    return [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

def main():
    ap = argparse.ArgumentParser()
    # ... (所有參數保持不變) ...
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--prompts", type=str, required=True)
    ap.add_argument("--negatives", type=str, default=None)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--csv_out", type=str, default=None)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--guidance", type=float, default=6.0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=1280)
    ap.add_argument("--per_prompt", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pref_model", type=str, required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[GEN] starting…\n[GEN] model={args.model}")
    
    prompts = read_lines(Path(args.prompts))
    negatives = read_lines(Path(args.negatives)) if args.negatives else []
    if negatives and len(negatives) != len(prompts):
        negatives = [negatives[0]] * len(prompts)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[GEN] init pipeline on device={device} …")

    # ===== ★★★ 最終且正確的核心修正點 ★★★ =====
    model_id = args.model
    dpo_lora_path = "models/dpo_lora/dpo_lora_adapter"
    
    pipe = None
    try:
        # --- 步驟 1: 先載入基礎模型 ---
        if "juggernaut-xl" in model_id.lower():
            model_path = hf_hub_download(repo_id=model_id, filename="Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors")
            pipe = StableDiffusionXLPipeline.from_single_file(model_path, torch_dtype=dtype, use_safetensors=True)
            print("[GEN] Loaded Juggernaut-XL as a single-file checkpoint.")
        else:
            pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=dtype, use_safetensors=True)
            print("[GEN] Loaded as a standard diffusers pipeline.")
        
        pipe.to(device)
        print(f"[Log] Base model '{model_id}' loaded successfully.")

        # --- 步驟 2: 在基礎模型之上，載入 DPO LoRA ---
        if Path(dpo_lora_path).exists():
            print(f"[Log] Loading your trained DPO LoRA adapter from: {dpo_lora_path}")
            pipe.load_lora_weights(dpo_lora_path, weight_name="adapter_model.safetensors")
            pipe.fuse_lora() # 融合 LoRA 以提升速度
            print("[Log] DPO LoRA fused successfully.")
            
    except Exception as e:
        print(f"[FATAL] Failed to load the model '{model_id}'. Error: {e}")
        exit(1)

    print("[GEN] pipeline ready for generation.")

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    generator = torch.manual_seed(args.seed)

    clip_model, clip_preprocess, scorer, mean, std, score_device = init_scorer(Path(args.pref_model))

    @torch.no_grad()
    def score_images(images):
        feats = []
        for img in images:
            x = clip_preprocess(img).unsqueeze(0).to(score_device)
            feat = clip_model.encode_image(x).squeeze(0)
            feat /= feat.norm()
            vec = ((feat.cpu().numpy() - mean) / std).astype("float32")
            feats.append(vec)
        scores = scorer(torch.tensor(np.stack(feats), device=score_device))
        return scores.view(-1).cpu().tolist()

    rows = []
    for idx, prompt in enumerate(prompts):
        neg = negatives[idx] if negatives else None
        images = pipe(prompt=prompt, negative_prompt=neg, num_inference_steps=args.steps, guidance_scale=args.guidance,
                      height=args.height, width=args.width, num_images_per_prompt=args.per_prompt, generator=generator).images
        
        scores = score_images(images)
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        best_img, best_score = images[best_idx], scores[best_idx]
        
        fname = f"gen_{idx:04d}.png"
        fpath = out_dir / fname
        best_img.save(str(fpath))

        rows.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "index": idx, "prompt": prompt,
                     "negative": neg or "", "file": str(fpath), "score": f"{best_score:.4f}"})
        print(f"[{idx+1}/{len(prompts)}] best saved: {fname} (score={best_score:.3f})")

    if args.csv_out and rows:
        csv_path = Path(args.csv_out)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print("CSV saved:", str(csv_path))

if __name__ == "__main__":
    main()