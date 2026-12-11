"""Recompute paired focal-weighting contrasts from the original seed-level F1 scores."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import t, wilcoxon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed_scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.seed_scores.open(newline="", encoding="utf-8-sig") as stream:
        data = {}
        for row in csv.DictReader(stream):
            key = tuple(row[name] for name in ("imbalance_ratio", "threshold_strategy", "method", "seed"))
            if key in data:
                raise ValueError(f"Duplicate F1 record: {key}")
            data[key] = float(row["f1"])
    results = []
    ratios = ("1_to_3", "1_to_5", "1_to_10")
    thresholds = ("fixed_0_5", "validation_f1_tuned")
    baselines = ("standard", "class_weight_balanced")
    for ratio, threshold, baseline in product(ratios, thresholds, baselines):
        focal, other = [
            np.array([data[ratio, threshold, method, str(seed)] for seed in range(42, 52)])
            for method in ("focal", baseline)
        ]
        difference = focal - other
        mean = difference.mean()
        half_width = t.ppf(.975, 9) * difference.std(ddof=1) / np.sqrt(10)
        results.append(dict(
            imbalance_ratio=ratio, threshold_strategy=threshold,
            comparison=f"focal_minus_{baseline}", paired_seeds=10,
            focal_f1_mean=focal.mean(), baseline_f1_mean=other.mean(),
            mean_f1_difference=mean, difference_ci95_low=mean-half_width,
            difference_ci95_high=mean+half_width,
            wilcoxon_p_raw=wilcoxon(difference, zero_method="pratt", alternative="two-sided", method="exact").pvalue,
        ))
    running = 0.0
    for rank, row in enumerate(sorted(results, key=lambda row: row["wilcoxon_p_raw"])):
        running = min(1.0, max(running, (len(results) - rank) * row["wilcoxon_p_raw"]))
        row["wilcoxon_p_holm"] = running
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
