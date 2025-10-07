#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
import torch
from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import load_image, export_to_gif
from PIL import Image

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_image", type=str, required=True, help="輸入的單張圖片路徑")
    ap.add_argument("--out_dir", type=str, default="outputs/videos", help="影片輸出資料夾")
    ap.add_argument("--seed", type=int, default=42, help="隨機種子")
    ap.add_argument("--decode_chunk_size", type=int, default=8, help="解碼塊大小，VRAM較少時可降低")
    ap.add_argument("--fps", type=int, default=7, help="輸出 GIF 的幀率")
    # 如果您未來訓練了 LoRA，會用到這個參數
    ap.add_argument("--lora_path", type=str, default=None, help="（可選）LoRA 權重檔案 (.safetensors) 的路徑")
    args = ap.parse_args()

    # --- 1. 載入 SVD 模型 ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[SVD] Loading Stable Video Diffusion model...")

    # 使用 SVD-XT 模型，這是標準的 Image-to-Video 模型
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        "stabilityai/stable-video-diffusion-img2vid-xt",
        torch_dtype=dtype,
        variant="fp16"
    )
    pipe.to(device)
    print("[SVD] Model loaded.")

    # --- 2. (可選) 載入並融合 LoRA ---
    if args.lora_path:
        print(f"[SVD] Loading and fusing LoRA from: {args.lora_path}")
        pipe.load_lora_weights(args.lora_path)
        # 融合 LoRA 到主模型，可以稍微加速並節省 VRAM
        pipe.fuse_lora()
        print("[SVD] LoRA fused.")

    # --- 3. 準備輸入圖片 ---
    print(f"[SVD] Loading input image: {args.input_image}")
    image = load_image(args.input_image)
    # SVD 需要 1024x576 的尺寸，會自動縮放
    image = image.resize((1024, 576))

    generator = torch.manual_seed(args.seed)

    # --- 4. 生成影片 ---
    print("[SVD] Generating video frames...")
    frames = pipe(
        image,
        decode_chunk_size=args.decode_chunk_size,
        generator=generator,
        motion_bucket_id=127, # 較高的值通常意味著更多的動態
        noise_aug_strength=0.1, # 輕微的噪聲增強可以增加動態
        num_frames=25 # 生成的幀數
    ).frames[0]
    print("[SVD] Generation complete.")

    # --- 5. 儲存影片 ---
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 建立一個獨特的檔名
    base_name = Path(args.input_image).stem
    out_path = out_dir / f"{base_name}_seed{args.seed}.gif"

    export_to_gif(frames, out_path, fps=args.fps)
    print(f"[Done] Video saved to: {out_path}")

if __name__ == "__main__":
    main()