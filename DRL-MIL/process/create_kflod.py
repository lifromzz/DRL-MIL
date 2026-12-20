"""Five slide folds stratified by STAS. The legacy mode reproduces the old KFold CSVs."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split


def kfold_with_val(seed, total_label, output_folder, k=5, val_ratio=0.2, legacy=False):
    df = pd.read_csv(total_label)
    if df[["path", "STAS"]].isna().any().any():
        raise ValueError("Slide IDs and labels must not be missing")
    if df["path"].duplicated().any():
        raise ValueError("Expected one row per unique slide ID")
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between zero and one")
    if not legacy and df.STAS.value_counts().min() < k:
        raise ValueError("Each class needs at least one slide per test fold")
    splitter = KFold if legacy else StratifiedKFold
    outer = splitter(n_splits=k, shuffle=True, random_state=seed)
    output = Path(output_folder)
    output.mkdir(parents=True, exist_ok=True)
    for fold, (pool_idx, test_idx) in enumerate(outer.split(df.path, df.STAS)):
        pool = df.iloc[pool_idx]
        # Floor the validation size to give 1367/341/428 for CPTAC fold 0.
        size = val_ratio if legacy else int(len(pool) * val_ratio)
        train, val = train_test_split(pool, test_size=size, stratify=pool.STAS, random_state=seed)
        for part, rows in (("train", train), ("val", val), ("test", df.iloc[test_idx])):
            rows.to_csv(output / f"fold{fold}_{part}.csv", index=False, lineterminator="\n")
    print(f"Created {k} slide folds in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--legacy", action="store_true", help="Unstratified outer KFold, historical validation rounding")
    args = parser.parse_args()
    kfold_with_val(args.seed, args.input_csv, args.output_dir, args.folds, args.val_ratio, args.legacy)


if __name__ == "__main__":
    main()
