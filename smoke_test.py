# smoke_test.py
import os, sys, platform, time
from pathlib import Path

print("=== [A] Runtime ===")
print("OS:", platform.platform())
print("Python:", platform.python_version())

# ---------- PyTorch ----------
print("\n=== [B] PyTorch ===")
try:
    import torch
    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Torch CUDA build:", torch.version.cuda)
    if torch.cuda.is_available():
        print("GPU name:", torch.cuda.get_device_name(0))
except Exception as e:
    print("[PyTorch ERR]", repr(e))

# ---------- Core libs ----------
print("\n=== [C] Core libs import ===")
ok = True
for name in ["numpy", "pandas", "PIL", "cv2"]:
    try:
        __import__(name if name != "PIL" else "PIL.Image")
        print(f"{name}: OK")
    except Exception as e:
        ok = False
        print(f"[{name} ERR]", repr(e))

# ---------- Transformers / Diffusers / Open-CLIP ----------
print("\n=== [D] Transformers / Diffusers / Open-CLIP ===")
try:
    import transformers, diffusers, open_clip
    print("transformers:", transformers.__version__)
    print("diffusers:", diffusers.__version__)
    print("open_clip: OK")
except Exception as e:
    print("[Import ERR]", repr(e))

# ---------- Quick CLIP encoding ----------
print("\n=== [E] Quick CLIP encode (sanity) ===")
try:
    import open_clip
    import torch
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    with torch.no_grad():
        txt = tokenizer(["a photo of a cat", "a photo of a car"])
        txt_feat = model.encode_text(txt)
        print("Open-CLIP text features:", tuple(txt_feat.shape))
except Exception as e:
    print("[Open-CLIP ERR]", repr(e))

# ---------- Optional: SDXL-Turbo image gen ----------
print("\n=== [F] Diffusers SDXL-Turbo image (optional) ===")
save_path = Path("outputs/smoke/sdxl_turbo.png")
try:
    from diffusers import AutoPipelineForText2Image
    import torch

    # 若無 GPU 也可跑（會很慢）
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # 需要 Hugging Face 登入並同意條款：stabilityai/sdxl-turbo
    # 你可先跑: huggingface-cli login
    model_id = "stabilityai/sdxl-turbo"
    t0 = time.time()
    pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=torch.float16 if device=="cuda" else torch.float32)
    if device == "cuda":
        pipe = pipe.to("cuda")
    #prompt = "a full body of a young adult girl, 50mm photograph, elegant, cute, Smooth face, smiling, japanese, shallow depth of field, naked, bedroom, prone position"
    prompt = "an young girls in a bedroom, smiling, lively mood, naked, candid moment, sharp focus, high detail, 8k, cinematic lighting, full bodys, Realistic appearance, Provocative pose, Clear chest"
    negative_prompt = ("blurry, lowres, out of focus, extra limbs, bad anatomy, distorted face, low quality")
    image = pipe(prompt, negative_prompt=negative_prompt, num_igeneratornference_steps=20, guidance_scale=0.0, height=1024, width=768).images[0]
    image.save(save_path)
    print(f"Generated: {save_path}  ({time.time()-t0:.1f}s)")
    print("SDXL-Turbo smoke: OK ✅")
except Exception as e:
    print("[SDXL-Turbo WARN] 未能生成影像（這通常是因為未登入 HF 或未同意模型授權）。")
    print("詳細：", repr(e))
    print("若要啟用此段：")
    print("  1) pip install huggingface_hub")
    print("  2) huggingface-cli login")
    print("  3) 到 Hugging Face 搜尋 'stabilityai/sdxl-turbo'，按『同意條款』")
    print("  4) 重新執行此腳本")

print("\n=== Smoke Test Finished ===")
