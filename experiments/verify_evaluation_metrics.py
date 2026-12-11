"""Recompute detection metrics from the published evaluation predictions."""

import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


METRICS = {
    "accuracy": accuracy_score,
    "precision": precision_score,
    "recall": recall_score,
    "f1": f1_score,
    "roc_auc": roc_auc_score,
}


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(predictions, summary):
    labels = np.array([int(r["label"]) for r in predictions])
    decisions = np.array([int(r["prediction"]) for r in predictions])
    scores = np.array([float(r["probability"]) for r in predictions])
    if len(labels) != int(summary.get("test_rows", len(labels))):
        raise ValueError(f"Unexpected test size: {summary}")
    for name, metric in METRICS.items():
        value = metric(labels, scores if name == "roc_auc" else decisions)
        if not np.isclose(value, float(summary[name]), rtol=0, atol=1e-9):
            raise ValueError(f"{name} differs for {summary}: computed {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/evaluations"))
    args = parser.parse_args()
    root = args.results
    positions = {}
    count = 0
    for summary in rows(root / "internal/metrics.csv"):
        dataset, model = summary["dataset"], summary["model"]
        if dataset not in positions:
            manifest = rows(root / "internal" / f"{dataset}_matched_test_rows.csv")
            positions[dataset] = [int(r["test_position_zero_based"]) for r in manifest]
        record = rows(root / "internal" / f"{dataset}_{model}.csv.gz")
        verify([record[i] for i in positions[dataset]], summary)
        count += 1
    for summary in rows(root / "transfer/metrics.csv"):
        verify(rows(root / "transfer" / summary["prediction_file"]), summary)
        count += 1
    by_model = defaultdict(list)
    with gzip.open(root / "external/predictions.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            by_model[record["model"]].append(record)
    for summary in rows(root / "external/metrics.csv"):
        verify(by_model[summary["model"]], summary)
        count += 1
    print(f"Reproduced detection metrics for {count} model and cohort combinations.")


if __name__ == "__main__":
    main()
