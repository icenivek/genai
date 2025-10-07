import argparse
import pandas as pd
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description="Filter a scored CSV to keep only the top percentile of images.")
    ap.add_argument("--scored_csv", required=True, help="Path to the CSV file with image scores.")
    ap.add_argument("--meta_csv_dir", required=True, help="Directory containing all round*_meta.csv files.")
    ap.add_argument("--out_csv", required=True, help="Path to save the new meta CSV for elite images.")
    ap.add_argument("--top_percent", type=float, default=0.5, help="Top percentile to keep (e.g., 0.5 for top 50%).")
    ap.add_argument("--img_col", type=str, default="file", help="Name of the image file column.")
    args = ap.parse_args()

    print(f"[Filter] Loading scores from: {args.scored_csv}")
    scored_df = pd.read_csv(args.scored_csv)
    
    # --- 篩選出分數最高的圖片 ---
    scored_df = scored_df.sort_values("score", ascending=False)
    top_n = int(len(scored_df) * args.top_percent)
    elite_files = set(scored_df.head(top_n)[args.img_col].astype(str))
    
    print(f"[Filter] Identified {len(elite_files)} elite files (top {args.top_percent * 100:.0f}%).")

    # --- 從所有 meta.csv 中找到這些菁英圖片的完整資訊 ---
    all_meta_files = sorted(Path(args.meta_csv_dir).glob("round*_meta.csv"))
    if not all_meta_files:
        raise SystemExit(f"No meta files found in {args.meta_csv_dir}")

    all_meta_df = pd.concat([pd.read_csv(f) for f in all_meta_files])
    all_meta_df[args.img_col] = all_meta_df[args.img_col].astype(str)
    
    elite_meta_df = all_meta_df[all_meta_df[args.img_col].isin(elite_files)]

    # --- 儲存結果 ---
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    elite_meta_df.to_csv(out_path, index=False)
    
    print(f"[Done] Saved metadata for {len(elite_meta_df)} elite images to: {out_path}")

if __name__ == "__main__":
    main()