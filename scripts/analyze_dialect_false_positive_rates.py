"""Per-dialect false-positive rates and label-consistency evidence (validation only).

Writes:
  outputs/ethics/false_positive_rate_by_predicted_region.csv
  outputs/ethics/label_consistency_terms.csv

Predicted dialect comes from the independent CAMeLBERT-NADI classifier; it is not
ground truth and is never a toxicity-model input. Nothing here touches the test split.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from aratox_nlp.config import ROOT
from aratox_nlp.constants import TOXIC_LABELS
from aratox_nlp.ethics import false_positive_rates_by_region, label_consistency

ETHICS = ROOT / "outputs" / "ethics"
PREDICTIONS = ROOT / "outputs" / "predictions"
# Recurring terms whose labels vary across comments (gloss in the report, Table C1).
CONSISTENCY_TERMS = ("خولات", "منايك", "العصملي")


def main():
    dialect = pd.read_csv(PREDICTIONS / "validation_with_predicted_dialect.csv")
    qarib = pd.read_csv(PREDICTIONS / "qarib_validation.csv")
    if len(dialect) != len(qarib) or not (dialect.text.astype(str).values == qarib.text_raw.astype(str).values).all():
        raise SystemExit("Dialect and QARiB validation predictions are not row-aligned. Rerun the dialect inference.")
    scores = qarib[[f"qarib_score_{label}" for label in TOXIC_LABELS]]
    rates = false_positive_rates_by_region(qarib, scores, dialect.predicted_region)
    ETHICS.mkdir(parents=True, exist_ok=True)
    rates.to_csv(ETHICS / "false_positive_rate_by_predicted_region.csv", index=False)
    print(rates.to_string(index=False))

    frame = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    consistency = label_consistency(frame, CONSISTENCY_TERMS)
    consistency.to_csv(ETHICS / "label_consistency_terms.csv", index=False)
    print(consistency.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
