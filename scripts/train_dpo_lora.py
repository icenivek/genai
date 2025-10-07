import argparse
import gc
import os
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from huggingface_hub import hf_hub_download
from peft import LoraConfig
from PIL import Image
from torchvision import transforms
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
from trl import DPOConfig, DPOTrainer, DDPOStableDiffusionPipeline

class AestheticDataset(torch.utils.data.Dataset):
    def __init__(self, df, tokenizer1, tokenizer2, image_processor):
        self.df = df
        self.tokenizer1 = tokenizer1
        self.tokenizer2 = tokenizer2
        self.image_processor = image_processor

    def __len__(self):
        return len(self.df)

    def tokenize_prompt(self, prompt):
        tokenizers = [self.tokenizer1, self.tokenizer2]
        prompt_embeds_list = []
        for tokenizer in tokenizers:
            text_inputs = tokenizer(
                prompt,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            prompt_embeds_list.append(text_inputs.input_ids)
        return torch.concat(prompt_embeds_list, dim=-1).squeeze(0)

    def process_image(self, path):
        try:
            img = Image.open(path).convert("RGB")
            return self.image_processor(img)
        except Exception as e:
            print(f"[WARN] Could not load image {path}, returning blank image. Error: {e}")
            return torch.zeros((3, 1024, 1024))

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        prompt_text = row.get('prompt', '') 
        
        if row['choice'] == 'L':
            chosen_path = row['left_file']
            rejected_path = row['right_file']
        else: # 'R'
            chosen_path = row['right_file']
            rejected_path = row['left_file']

        return {
            "prompt": prompt_text,
            "prompt_ids": self.tokenize_prompt(prompt_text),
            "chosen_image": self.process_image(chosen_path),
            "rejected_image": self.process_image(rejected_path),
        }

def main(args):
    training_config = DPOConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_steps=args.max_train_steps,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to="tensorboard",
        beta=args.beta,
    )
    
    print(f"[Log] Loading base model: {args.model_id}")
    tokenizer_one = CLIPTokenizer.from_pretrained(args.model_id, subfolder="tokenizer", use_fast=False)
    tokenizer_two = CLIPTokenizer.from_pretrained(args.model_id, subfolder="tokenizer_2", use_fast=False)
    text_encoder_one = CLIPTextModel.from_pretrained(args.model_id, subfolder="text_encoder", torch_dtype=torch.float16, variant="fp16")
    text_encoder_two = CLIPTextModelWithProjection.from_pretrained(args.model_id, subfolder="text_encoder_2", torch_dtype=torch.float16, variant="fp16")
    vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae", torch_dtype=torch.bfloat16, variant="fp16")
    unet = UNet2DConditionModel.from_pretrained(args.model_id, subfolder="unet", torch_dtype=torch.float16, variant="fp16")
    noise_scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")
    
    if "juggernaut-xl" in args.model_id.lower():
        print("[Log] Juggernaut-XL detected. Loading single file weights into UNet...")
        model_path = hf_hub_download(repo_id=args.model_id, filename="Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors")
        unet.load_state_dict(StableDiffusionXLPipeline.from_single_file(model_path, torch_dtype=torch.float16).unet.state_dict())

    vae.requires_grad_(False)
    text_encoder_one.requires_grad_(False)
    text_encoder_two.requires_grad_(False)
    
    # ===== ★★★ 核心修正點 ★★★ =====
    # 我們將啟用 xformers 的程式碼用 try...except 包起來
    # 這樣如果沒有安裝 xformers，程式只會印出一個警告，而不是直接崩潰
    try:
        unet.enable_xformers_memory_efficient_attention()
        print("[Log] xformers memory efficient attention enabled.")
    except ImportError:
        print("[WARN] xformers not installed. Training will proceed without memory efficient attention.")
        # 如果沒有 xformers，可以啟用 PyTorch 內建的替代方案 (效果稍差，但聊勝於無)
        unet.enable_attention_slicing()

    print(f"[Log] Loading and processing preference data from: {args.pairs_csv}")
    df = pd.read_csv(args.pairs_csv)
    df = df[df['choice'].isin(['L', 'R'])].copy()
    df['prompt'] = df.apply(lambda row: row['left_prompt'] if row['choice'] == 'L' else row['right_prompt'], axis=1)
    df = df.dropna(subset=['prompt', 'left_file', 'right_file'])
    print(f"[Log] Found {len(df)} valid preference pairs for training.")

    image_processor = transforms.Compose([
        transforms.Resize(1024, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(1024),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    
    train_dataset = AestheticDataset(df, tokenizer_one, tokenizer_two, image_processor)

    print("[Log] Initializing DPOTrainer...")
    dpo_trainer = DPOTrainer(
        unet,
        None,
        args=training_config,
        dataset=train_dataset,
        tokenizer=None,
        text_encoder=None,
        vae=vae,
        noise_scheduler=noise_scheduler,
        peft_config=LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, target_modules=["to_k", "to_q", "to_v", "to_out.0"], use_dora=True),
        beta=args.beta,
        max_prompt_length=225,
    )
    
    print("[Log] Starting DPO training...")
    dpo_trainer.train()
    print("[Log] Training finished.")

    output_path = Path(args.output_dir) / "dpo_lora_adapter"
    output_path.mkdir(parents=True, exist_ok=True)
    dpo_trainer.model.save_pretrained(str(output_path))
    print(f"[Done] Trained LoRA adapter saved to: {str(output_path)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="RunDiffusion/Juggernaut-XL-v9", help="Base model ID.")
    parser.add_argument("--pairs_csv", type=str, default="data/pairs/pairs_all.csv", help="Path to your preference data.")
    parser.add_argument("--output_dir", type=str, default="models/dpo_lora", help="Directory to save the trained LoRA.")
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--max_train_steps", type=int, default=500)
    parser.add_argument("--beta", type=float, default=1000.0, help="DPO beta parameter.")
    args = parser.parse_args()
    main(args)