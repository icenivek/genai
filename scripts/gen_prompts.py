#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import random
import re
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

try:
    import yaml
except ImportError:
    raise SystemExit("PyYAML not found. Please install it first: pip install pyyaml")

# --- I/O Utilities ---
def read_yaml(path: Path) -> Dict[str, List[str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("YAML root node must be a dictionary.")
    clean = {}
    for k, v in data.items():
        if isinstance(v, list):
            vs = [str(x).strip() for x in v if str(x).strip()]
            if vs:
                clean[k] = vs
    return clean

def write_lines(path: Path, lines: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def assemble_negative(neg_groups: Dict[str, List[str]], keys: List[str], joiner: str = ", ") -> str:
    items = [term.strip() for k in keys for term_string in neg_groups.get(k, []) for term in term_string.split(',')]
    return joiner.join(dict.fromkeys(t for t in items if t))

def choose_k(items: List[str], k: int, rng: random.Random) -> List[str]:
    if k <= 0: return []
    if k >= len(items): return list(items)
    return rng.sample(items, k)

# ===== ★★★ V8 版「結構化配方」生成邏輯 ★★★ =====
def generate_structured_prompts(n: int, vocab: Dict[str, List[str]], rng: random.Random, min_per_multi: int, max_per_multi: int, base: str) -> List[str]:
    prompts = []
    print("[Log] Using 'Structured Recipe' generator...")
    
    # --- 根據前綴分離單選和多選類別 ---
    single_choice_cats = {k: v for k, v in vocab.items() if k.startswith('pick_one_')}
    multi_choice_cats = {k: v for k, v in vocab.items() if k.startswith('pick_many_')}
    
    print(f"[Log] Found {len(single_choice_cats)} single-choice categories.")
    print(f"[Log] Found {len(multi_choice_cats)} multi-choice categories.")

    for _ in range(n):
        prompt_parts = [p.strip() for p in base.split(',') if p.strip()]
        
        # --- 步驟 1: 處理所有「單選」類別，每個必抽一個 ---
        for cat, terms in single_choice_cats.items():
            if terms:
                prompt_parts.append(rng.choice(terms))

        # --- 步驟 2: 處理所有「多選」類別，每個隨機抽 N 個 ---
        for cat, terms in multi_choice_cats.items():
            if terms:
                k = rng.randint(min_per_multi, max_per_multi)
                prompt_parts.extend(choose_k(terms, k, rng))
        
        # --- 組合與清理 ---
        final_parts = [term.strip() for part in prompt_parts for term in part.split(',') if term.strip()]
        prompts.append(", ".join(dict.fromkeys(final_parts)))
        
    return prompts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=str, required=True)
    ap.add_argument("--out_file", type=str, required=True)
    ap.add_argument("--negative_out", type=str, default=None)
    ap.add_argument("--negative_keys", type=str, default="")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=datetime.now().microsecond)
    ap.add_argument("--base", type=str, default="", help="A base string to prepend to every prompt.")
    ap.add_argument("--dedup", action="store_true")
    # --- 重新命名參數以符合新邏輯 ---
    ap.add_argument("--min_per_multi", type=int, default=1, help="Min keywords from each MULTI-CHOICE category.")
    ap.add_argument("--max_per_multi", type=int, default=2, help="Max keywords from each MULTI-CHOICE category.")
    args = ap.parse_args()
    
    print("[Log] Starting gen_prompts.py...")
    rng = random.Random(args.seed)
    
    full_vocab = read_yaml(Path(args.vocab))
    print(f"[Log] Loaded vocabulary from: {args.vocab}")

    pos_vocab = {k: v for k, v in full_vocab.items() if not k.startswith('negative_')}
    neg_groups = {k: v for k, v in full_vocab.items() if k.startswith('negative_')}
    neg_keys = [k.strip() for k in args.negative_keys.split(",") if k.strip()]
    
    prompts = generate_structured_prompts(args.n, pos_vocab, rng, args.min_per_multi, args.max_per_multi, args.base)

    if args.dedup:
        original_count = len(prompts)
        prompts = list(dict.fromkeys(prompts))
        print(f"[Log] Deduplication: reduced from {original_count} to {len(prompts)} unique prompts.")

    neg_line = assemble_negative(neg_groups, neg_keys)
    negatives = [neg_line] * len(prompts)
    
    out_file = Path(args.out_file)
    write_lines(out_file, prompts)
    print(f"[Done] Generated {len(prompts)} prompts -> {out_file}")
    
    if args.negative_out:
        neg_out_file = Path(args.negative_out)
        write_lines(neg_out_file, negatives)
        print(f"[Done] Generated {len(negatives)} negative prompts -> {neg_out_file}")

if __name__ == "__main__":
    main()