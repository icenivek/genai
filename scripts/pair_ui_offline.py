#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import os
import time
import uuid
import random
import hashlib
from itertools import combinations
from pathlib import Path
from typing import List, Tuple, Optional

import pandas as pd
from PIL import Image, ImageTk

import tkinter as tk
from tkinter import ttk, messagebox

# --- I/O Functions (no changes) ---
def read_meta_all(meta_list: List[Path], img_col: str, prompt_col: str) -> pd.DataFrame:
    dfs = []
    for p in meta_list:
        if not p.exists(): continue
        df = pd.read_csv(p)
        if img_col not in df.columns: raise SystemExit(f"Cannot find image column '{img_col}' in {p}")
        if prompt_col not in df.columns: df[prompt_col] = ""
        df[img_col] = df[img_col].astype(str)
        dfs.append(df[[img_col, prompt_col]])
    if not dfs: raise SystemExit("Could not find any meta_csv files.")
    all_df = pd.concat(dfs, ignore_index=True)
    all_df = all_df.drop_duplicates(subset=[img_col])
    return all_df.reset_index().rename(columns={"index": "row_idx"})

def ensure_out_csv(out_csv: Path):
    if not out_csv.exists():
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=["pair_id","idx_left","idx_right","left_file","right_file","left_prompt","right_prompt","choice","ts","session_id"]).to_csv(out_csv, index=False)

def load_done_ids(out_csv: Path) -> set:
    if not out_csv.exists(): return set()
    try:
        df = pd.read_csv(out_csv)
        if "pair_id" in df.columns: return set(df["pair_id"].astype(str).tolist())
    except Exception: pass
    return set()

def append_record(out_csv: Path, rec: dict):
    header = not out_csv.exists() or os.path.getsize(out_csv) == 0
    pd.DataFrame([rec]).to_csv(out_csv, mode="a", index=False, header=header)

def rewrite_without_last(out_csv: Path, last_pair_id: str):
    try:
        df = pd.read_csv(out_csv)
        df = df[df["pair_id"] != last_pair_id]
        df.to_csv(out_csv, index=False)
    except Exception: pass

def make_pair_id(lp: str, rp: str) -> str:
    a, b = sorted([lp, rp])
    h = hashlib.sha256()
    h.update(a.encode("utf-8"))
    h.update(b.encode("utf-8"))
    return h.hexdigest()[:16]

# --- Build Pairs Function (no changes) ---
def build_pairs(df: pd.DataFrame, img_col: str, prompt_col: str,
                mode: str, seed: int, pair_strategy: str, max_pairs: int,
                scored_csv: Optional[Path] = None) -> List[Tuple]:
    if pair_strategy == "active_learning":
        if scored_csv is None or not scored_csv.exists():
            raise SystemExit(f"--pair_strategy=active_learning requires a valid --scored_csv file")
        scored_df = pd.read_csv(scored_csv)
        if img_col not in scored_df.columns or 'score' not in scored_df.columns:
            raise SystemExit(f"Scored CSV {scored_csv} is missing '{img_col}' or 'score' column")
        
        # ===== ★★★ 核心修正點 ★★★ =====
        # 將排序方式改為 ascending=False (由高到低)
        print("[Log] Active Learning: Sorting images by score in DESCENDING order.")
        scored_df = scored_df.merge(df[[img_col, prompt_col]], on=img_col, how='left')
        sorted_items = scored_df.sort_values('score', ascending=False).to_dict('records')
        
        pairs_data = []
        for i in range(len(sorted_items) - 1):
            item_a, item_b = sorted_items[i], sorted_items[i+1]
            left, right = (item_a, item_b) if random.random() < 0.5 else (item_b, item_a)
            pairs_data.append({'left_file': left[img_col], 'right_file': right[img_col], 'left_prompt': left.get(prompt_col, ""), 'right_prompt': right.get(prompt_col, ""), 'idx_left': -1, 'idx_right': -1})
    else:
        files, prompts = df[img_col].tolist(), df[prompt_col].tolist()
        n = len(files)
        idxs = list(range(n))
        if mode == "shuffle": random.Random(seed).shuffle(idxs)
        pairs_idx = []
        if pair_strategy == "disjoint":
            for i in range(0, n - 1, 2): pairs_idx.append((idxs[i], idxs[i + 1]))
        elif pair_strategy == "sliding":
            for i in range(n - 1): pairs_idx.append((idxs[i], idxs[i + 1]))
        else:
            all_combos = list(combinations(range(n), 2))
            k = max_pairs if max_pairs > 0 and pair_strategy == "random" else len(all_combos)
            k = min(k, len(all_combos))
            if pair_strategy == "random": pairs_idx = random.Random(seed).sample(all_combos, k)
            else: pairs_idx = all_combos[:k]
        pairs_data = [{'left_file': files[il], 'right_file': files[ir], 'left_prompt': prompts[il], 'right_prompt': prompts[ir], 'idx_left': il, 'idx_right': ir} for il, ir in pairs_idx]
    out = [(p['idx_left'], p['idx_right'], p['left_file'], p['right_file'], p['left_prompt'], p['right_prompt'], make_pair_id(p['left_file'], p['right_file'])) for p in pairs_data]
    return out[:max_pairs] if max_pairs > 0 else out

# --- AppState Class (no changes) ---
class AppState:
    # ... (no changes in this class) ...
    def __init__(self, pairs, out_csv: Path, done_ids: set, max_pairs: int):
        self.pairs = pairs
        self.ptr = 0
        self.out_csv = out_csv
        self.done_ids = done_ids
        self.max_pairs = max_pairs if max_pairs > 0 else len(pairs)
        self.session_id = str(uuid.uuid4())[:8]
        self.undo_stack = []
    def current(self) -> Optional[Tuple]:
        while self.ptr < len(self.pairs) and self.pairs[self.ptr][6] in self.done_ids:
            self.ptr += 1
        if self.ptr >= len(self.pairs) or self.count_done() >= self.max_pairs:
            return None
        return self.pairs[self.ptr]
    def count_done(self) -> int: return len(self.done_ids)
    def advance(self): self.ptr += 1
    def record_choice(self, choice: str):
        cur = self.current()
        if cur is None: return None
        il, ir, pl, pr, tl, tr, pid = cur
        rec = {"pair_id": pid, "idx_left": il, "idx_right": ir, "left_file": pl, "right_file": pr, "left_prompt": tl, "right_prompt": tr, "choice": choice, "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "session_id": self.session_id}
        append_record(self.out_csv, rec)
        self.done_ids.add(pid)
        self.undo_stack.append(rec)
        self.advance()
        return rec
    def undo(self) -> bool:
        if not self.undo_stack: return False
        last = self.undo_stack.pop()
        rewrite_without_last(self.out_csv, last["pair_id"])
        if last["pair_id"] in self.done_ids: self.done_ids.remove(last["pair_id"])
        for i, p in enumerate(self.pairs):
            if p[6] == last["pair_id"]:
                self.ptr = i
                break
        return True

# --- PairApp Class (no changes, only Main) ---
class PairApp(tk.Tk):
    # ... (no changes in this class) ...
    def __init__(self, df, out_csv, img_col, prompt_col, mode, seed, max_pairs, pair_strategy, win_w, win_h, scored_csv):
        super().__init__()
        self.title("2-Choice Preference Labeling (Offline)")
        self.geometry(f"{win_w}x{win_h}")
        self.configure(bg="#222222")
        style = ttk.Style(self); style.theme_use("clam")
        pairs = build_pairs(df, img_col, prompt_col, mode=mode, seed=seed, pair_strategy=pair_strategy, max_pairs=max_pairs, scored_csv=scored_csv)
        print(f"[Log] Total pairs generated by build_pairs: {len(pairs)}")
        out_csv_path = Path(out_csv)
        ensure_out_csv(out_csv_path)
        done_ids = load_done_ids(out_csv_path)
        print(f"[Log] Found {len(done_ids)} completed pair IDs in {out_csv_path}")
        self.state_obj = AppState(pairs, out_csv_path, done_ids, max_pairs)
        new_pairs_count = len([p for p in pairs if p[6] not in done_ids])
        print(f"[Log] Calculated {new_pairs_count} new, unlabeled pairs available for this session.")
        if new_pairs_count == 0:
            print("[CRITICAL] No new pairs to label. This is why the UI shows 'completed' immediately.")
            print("[CRITICAL] Check if new meta.csv files are being loaded, or if all possible combinations are already in pairs_all.csv.")
        self.win_w, self.win_h = win_w, win_h
        top = ttk.Frame(self); top.pack(fill="x", padx=8, pady=6)
        self.progress_var = tk.StringVar(value=self._progress_text())
        ttk.Label(top, textvariable=self.progress_var).pack(side="left")
        self.info_var = tk.StringVar(value=f"Session {self.state_obj.session_id}")
        ttk.Label(top, textvariable=self.info_var).pack(side="right")
        mid = ttk.Frame(self); mid.pack(fill="both", expand=True, padx=8, pady=6)
        self.canvas_left = tk.Canvas(mid, bg="#111111", highlightthickness=0); self.canvas_left.pack(side="left", fill="both", expand=True, padx=(0,4))
        self.canvas_right = tk.Canvas(mid, bg="#111111", highlightthickness=0); self.canvas_right.pack(side="right", fill="both", expand=True, padx=(4,0))
        cap = ttk.Frame(self); cap.pack(fill="x", padx=8)
        self.cap_left, self.cap_right = tk.StringVar(), tk.StringVar()
        ttk.Label(cap, textvariable=self.cap_left).pack(side="left", fill="x", expand=True)
        ttk.Label(cap, textvariable=self.cap_right).pack(side="right", fill="x", expand=True)
        ctrl = ttk.Frame(self); ctrl.pack(fill="x", padx=8, pady=8)
        ttk.Button(ctrl, text="< Left (A)", command=lambda: self.choose("L")).pack(side="left")
        ttk.Button(ctrl, text="Right (D) >", command=lambda: self.choose("R")).pack(side="left", padx=6)
        ttk.Button(ctrl, text="= Tie (W)", command=lambda: self.choose("TIE")).pack(side="left", padx=6)
        ttk.Button(ctrl, text=">> Skip (S)", command=lambda: self.choose("SKIP")).pack(side="left", padx=6)
        ttk.Button(ctrl, text="Undo (Z)", command=self.undo).pack(side="left", padx=6)
        ttk.Button(ctrl, text="Exit (ESC)", command=self.safe_exit).pack(side="right")
        self.bind_all("<a>", lambda e: self.choose("L")); self.bind_all("<d>", lambda e: self.choose("R")); self.bind_all("<w>", lambda e: self.choose("TIE")); self.bind_all("<s>", lambda e: self.choose("SKIP")); self.bind_all("<z>", lambda e: self.undo()); self.bind_all("<Escape>", lambda e: self.safe_exit())
        self.canvas_left.bind("<Configure>", lambda e: self._redraw()); self.canvas_right.bind("<Configure>", lambda e: self._redraw())
        self._show_current()
        self.protocol("WM_DELETE_WINDOW", self.safe_exit)
    def _progress_text(self):
        done = self.state_obj.count_done(); total_target = min(self.state_obj.max_pairs, len(self.state_obj.pairs)); return f"{done} / {total_target}"
    def _resize_image_to_canvas(self, img, canvas):
        cw, ch = max(50, canvas.winfo_width()), max(50, canvas.winfo_height()); scale = min(cw/img.size[0], ch/img.size[1]); nw, nh = max(1, int(img.size[0]*scale)), max(1, int(img.size[1]*scale)); return img.resize((nw, nh), Image.LANCZOS)
    def _render_on_canvas(self, img, canvas):
        canvas.delete("all"); tkimg = ImageTk.PhotoImage(img); w, h = canvas.winfo_width(), canvas.winfo_height(); canvas.create_image(w//2, h//2, image=tkimg); canvas.image = tkimg; return tkimg
    def _show_current(self):
        cur = self.state_obj.current()
        if cur is None:
            self.cap_left.set(""); self.cap_right.set("")
            self.canvas_left.delete("all"); self.canvas_right.delete("all")
            messagebox.showinfo("Complete", "🎉 All pairs have been labeled or the limit has been reached.")
            self.progress_var.set(self._progress_text())
            return
        il, ir, pl, pr, tl, tr, pid = cur
        self.info_var.set(f"Session {self.state_obj.session_id} | pair_id={pid}")
        self.progress_var.set(self._progress_text())
        try:
            self._imgL_raw = Image.open(pl).convert("RGB"); self._imgR_raw = Image.open(pr).convert("RGB")
        except Exception as e:
            messagebox.showerror("Image Error", f"Could not load image:\n{e}\n\nSkipping this pair.")
            self.choose("SKIP")
            return
        self._redraw()
        self.cap_left.set((tl or "")[:200]); self.cap_right.set((tr or "")[:200])
    def _redraw(self):
        if not hasattr(self, "_imgL_raw"): return
        imgL = self._resize_image_to_canvas(self._imgL_raw, self.canvas_left); imgR = self._resize_image_to_canvas(self._imgR_raw, self.canvas_right)
        self._render_on_canvas(imgL, self.canvas_left); self._render_on_canvas(imgR, self.canvas_right)
    def choose(self, choice: str): self.state_obj.record_choice(choice); self._show_current()
    def undo(self):
        if not self.state_obj.undo(): messagebox.showinfo("Undo", "Nothing to undo.")
        self._show_current()
    def safe_exit(self): self.destroy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta_csv", type=str, nargs="*", help="One or more meta_csv files; scans data/round*_meta.csv if not provided")
    ap.add_argument("--out_csv", type=str, default="data/pairs/pairs_all.csv")
    ap.add_argument("--img_col", type=str, default="file")
    ap.add_argument("--prompt_col", type=str, default="prompt")
    ap.add_argument("--pair_mode", type=str, choices=["shuffle","sequential"], default="shuffle")
    ap.add_argument("--seed", type=int, default=20250913)
    ap.add_argument("--max_pairs", type=int, default=99999)
    ap.add_argument("--win_w", type=int, default=1400)
    ap.add_argument("--win_h", type=int, default=800)
    ap.add_argument("--pair_strategy", type=str, choices=["disjoint","sliding","random","all","active_learning"], default="disjoint")
    ap.add_argument("--scored_csv", type=str, default="data/all_scored.csv", help="Scored CSV file for the active_learning strategy")
    args = ap.parse_args()

    if not args.meta_csv:
        meta_files = sorted(Path("data").glob("round*_meta.csv"))
        if not meta_files: raise SystemExit("No meta_csv files found in data/")
        print(f"[Log] Auto-detected {len(meta_files)} meta.csv files in the 'data' directory.")
        for f in meta_files: print(f"  - Found: {f}")
    else:
        meta_files = [Path(p) for p in args.meta_csv]

    df_all = read_meta_all(meta_files, args.img_col, args.prompt_col)
    print(f"[Log] Total unique images loaded from all meta files: {len(df_all)}")
    if len(df_all) < 2:
        print("[CRITICAL] Not enough images (< 2) to create pairs. Exiting.")
        return

    print(f"[Log] Initializing UI...")
    app = PairApp(df=df_all, out_csv=args.out_csv, img_col=args.img_col, prompt_col=args.prompt_col,
                  mode=args.pair_mode, seed=args.seed, max_pairs=args.max_pairs, pair_strategy=args.pair_strategy,
                  win_w=args.win_w, win_h=args.win_h, scored_csv=Path(args.scored_csv) if args.scored_csv else None)
    app.mainloop()

if __name__ == "__main__":
    main()