"""
check_recall.py - detection recall at the category thresholds.

RMSE and MAE are averages, so a model can look fine overall while being
systematically wrong on the rare severe storms. This thresholds the
continuous predictions at the Saffir-Simpson boundaries and reports the
classification view of the same test set: recall, precision and the
confusion matrix at 96 kt (Cat 3) and 64 kt (Cat 1).

Run:  python check_recall.py
      python check_recall.py --ckpt checkpoints/best.pt

Reads the same storm-disjoint test split evaluate.py uses. Prints a table
and writes figures/recall.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config
from dataset import make_datasets
from model import MultiModalCycloneModel
from evaluate import predict          # reuse the exact inference path


def get_test_split():
    ds = make_datasets()
    if isinstance(ds, dict):
        return ds["test"]
    if isinstance(ds, (tuple, list)):
        return ds[-1]                 # make_datasets() -> (train, val, test)
    return ds


def confusion(df, thr):
    """Positive = at or above the threshold, by true and by predicted."""
    t = df["true"].values >= thr
    p = df["pred"].values >= thr
    tp = int((t & p).sum())
    fn = int((t & ~p).sum())
    fp = int((~t & p).sum())
    tn = int((~t & ~p).sum())
    rec = tp / (tp + fn) if tp + fn else float("nan")
    pre = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * rec * pre / (rec + pre) if rec + pre else float("nan")
    return {"threshold_kt": thr, "n_positive": tp + fn,
            "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "recall": rec, "precision": pre, "f1": f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(config.CKPT_DIR / "best.pt"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = MultiModalCycloneModel().to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"checkpoint: {Path(args.ckpt).name}   device: {device}")

    df = predict(model, get_test_split(), device)
    print(f"test windows: {len(df)}  storms: {df['sid'].nunique()}\n")

    rows = [confusion(df, 96.0), confusion(df, 64.0)]
    out = pd.DataFrame(rows)

    name = {96.0: "Cat 3+  (>= 96 kt)", 64.0: "Cat 1+  (>= 64 kt)"}
    print(f"{'band':<20}{'n':>5}{'TP':>5}{'FN':>5}{'FP':>5}"
          f"{'recall':>9}{'precision':>11}{'F1':>8}")
    print("-" * 68)
    for r in rows:
        print(f"{name[r['threshold_kt']]:<20}{r['n_positive']:>5}{r['TP']:>5}"
              f"{r['FN']:>5}{r['FP']:>5}{r['recall']:>9.3f}"
              f"{r['precision']:>11.3f}{r['f1']:>8.3f}")

    # How far below the line were the ones it missed? A miss by 2 kt and a
    # miss by 40 kt are very different failures, and recall cannot tell
    # them apart.
    miss = df[(df["true"] >= 96) & (df["pred"] < 96)]
    if len(miss):
        short = (96 - miss["pred"]).values
        print(f"\nOf the {len(miss)} missed Cat 3+ windows, the prediction fell "
              f"short of the 96 kt line by")
        print(f"  median {np.median(short):.1f} kt, "
              f"90th pct {np.percentile(short, 90):.1f} kt, "
              f"max {short.max():.1f} kt")
        near = int((short <= 5).sum())
        print(f"  {near} of {len(miss)} were within 5 kt of the threshold")
    else:
        print("\nNo Cat 3+ window was missed.")

    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(config.FIG_DIR / "recall.csv", index=False)
    print(f"\nSaved {config.FIG_DIR / 'recall.csv'}")
    print("\nSingle checkpoint (seed 42), not a five-seed mean - "
          "report it as such.")


if __name__ == "__main__":
    main()
