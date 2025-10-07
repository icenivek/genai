#!/usr/bin/env python3
import argparse, pandas as pd
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta_csv", default="data/round1_meta.csv")
    ap.add_argument("--pairs_csv", default="data/pairs/pairs_round1.csv")
    ap.add_argument("--img_col", default="file")
    args = ap.parse_args()

    m = pd.read_csv(args.meta_csv)
    p = pd.read_csv(args.pairs_csv)
    files = set(m[args.img_col].astype(str))

    p_lr = p[p["choice"].isin(["L","R"])].copy()
    print("[info] pairs total:", len(p), "  L/R only:", len(p_lr))

    both_ok = p_lr[p_lr["left_file"].astype(str).isin(files) & p_lr["right_file"].astype(str).isin(files)]
    print("[info] pairs intersect with meta:", len(both_ok))

    missL = p_lr[~p_lr["left_file"].astype(str).isin(files)]
    missR = p_lr[~p_lr["right_file"].astype(str).isin(files)]
    print("[info] missing left files:", len(missL), "  missing right files:", len(missR))
    if len(missL) or len(missR):
        print(missL.head(3)[["left_file","choice"]])
        print(missR.head(3)[["right_file","choice"]])

if __name__ == "__main__":
    main()
