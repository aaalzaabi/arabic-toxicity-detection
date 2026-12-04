"""Sensitivity check: re-compute test metrics without rows that also occur in train or validation.

Uses the frozen test predictions in outputs/predictions/final_test_predictions.csv; it does not
re-run any model and does not touch the frozen decisions. Rows are matched by the normalised-text
hash used in data preparation (data/processed/*.csv, column text_hash).
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from aratox_nlp.data import TOXIC_LABELS

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
PREDICTIONS = ROOT / "outputs" / "predictions" / "final_test_predictions.csv"
OUT = ROOT / "outputs" / "final" / "test_overlap_sensitivity.csv"


def main():
    train = pd.read_csv(PROCESSED / "train.csv", usecols=["text_hash"])
    val = pd.read_csv(PROCESSED / "validation.csv", usecols=["text_hash"])
    test = pd.read_csv(PROCESSED / "test.csv", usecols=["text_raw", "text_hash"])
    preds = pd.read_csv(PREDICTIONS)
    if len(test) != len(preds) or not (test["text_raw"].astype(str).values == preds["text_raw"].astype(str).values).all():
        raise SystemExit("test.csv and final_test_predictions.csv are not row-aligned")

    seen = set(train["text_hash"]) | set(val["text_hash"])
    overlap = test["text_hash"].isin(seen).to_numpy()
    keep = ~overlap
    gold = preds[TOXIC_LABELS].to_numpy()

    systems = sorted({c.split("_pred_")[0] for c in preds.columns if "_pred_" in c})
    rows = []
    for key in systems:
        cols = [f"{key}_pred_{label}" for label in TOXIC_LABELS]
        if not all(c in preds.columns for c in cols):
            continue
        pred = preds[cols].to_numpy()
        full = f1_score(gold, pred, average="macro", zero_division=0)
        dedup = f1_score(gold[keep], pred[keep], average="macro", zero_division=0)
        rows.append({
            "system": key,
            "macro_f1_all": full,
            "macro_f1_without_overlap": dedup,
            "difference": dedup - full,
            "n_all": len(gold),
            "n_overlap_removed": int(overlap.sum()),
        })
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
