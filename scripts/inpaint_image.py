import argparse
from pathlib import Path
import torch
from diffusers import AutoPipelineForInpainting
from diffusers.utils import load_image

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=str, required=True, help="A description of what to draw in the masked area.")
    # --model 參數雖然還在，但我們將在程式碼中固定使用官方的 inpainting 模型以確保穩定
    ap.add_argument("--model", type=str, required=True, help="Model ID from setenv.bat (used for reference).")
    ap.add_argument("--input_dir", type=str, default="outputs/inpaint_inputs", help="Directory with composite_image.png and mask_image.png")
    ap.add_argument("--out_dir", type=str, default="outputs/inpaint_results", help="Directory to save the final image.")
    ap.add_argument("--strength", type=float, default=0.85, help="Inpainting strength (0.0 to 1.0).")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    # --- 核心修正：直接使用官方推薦的 SDXL Inpainting 模型 ---
    # 這能確保 Inpainting 功能最穩定且效果最好
    inpainting_model_id = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    
    print(f"[Inpaint] Loading the official SDXL Inpainting model: {inpainting_model_id}")
    pipe = AutoPipelineForInpainting.from_pretrained(
        inpainting_model_id, 
        torch_dtype=dtype, 
        variant="fp16",
        use_safetensors=True
    )
    pipe.to(device)
    print(f"[Inpaint] Model loaded successfully.")

    # --- 載入圖片與遮罩 ---
    input_dir = Path(args.input_dir)
    init_image_path = input_dir / "composite_image.png"
    mask_image_path = input_dir / "mask_image.png"

    if not init_image_path.exists() or not mask_image_path.exists():
        raise SystemExit(f"Error: Make sure 'composite_image.png' and 'mask_image.png' exist in '{input_dir}'")

    init_image = load_image(str(init_image_path))
    mask_image = load_image(str(mask_image_path))
    
    # --- 執行 Inpainting ---
    # 使用隨機種子以獲得多樣化的結果
    generator = torch.Generator(device="cuda").manual_seed(torch.randint(0, 1000000, (1,)).item())
    image = pipe(
        prompt=args.prompt,
        image=init_image,
        mask_image=mask_image,
        strength=args.strength,
        num_inference_steps=30,
        generator=generator
    ).images[0]

    # --- 儲存結果 ---
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = init_image_path.stat().st_mtime
    out_path = out_dir / f"result_{int(timestamp)}.png"
    image.save(str(out_path))
    
    print(f"[Done] Inpainted image saved to: {str(out_path)}")

if __name__ == "__main__":
    main()