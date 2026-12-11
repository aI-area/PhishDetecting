# Evaluation records

| Directory | Contents |
| --- | --- |
| [Internal](internal) | Predictions and shared test positions for 11 models across PhishStorm, Ebbu2017, and PhishFusion. |
| [Transfer](transfer) | Predictions and metrics for nine baselines across four source–target transfers. |
| [External](external) | Predictions and paired comparisons on 93,788 PhishTank/Common Crawl URLs. LitePhish uses the frozen 568-feature fit and preprocessing used in the smartphone benchmark. |
| [Focal weighting](focal_weighting) | Seed-level results and 12 paired F1 contrasts across training ratios, threshold rules, and baselines. |
| [Repeated splits](repeated_splits) | Results from ten PhishFusion domain-group splits and Student-t interval half-widths. |
| [Compactness](compactness/held_out_evaluation.json) | Held-out detection metrics and fitted-artifact checksums for the raw and compact PhishFusion models. |
| [Temporal](temporal) | Predictions for 290 phishing URLs and the recall calculation against the 11,376-row PhishFusion reference partition. |

Label 1 denotes phishing. Threshold-dependent metrics use a cutoff of 0.5 unless a record specifies a validation-selected threshold. Internal test positions are zero-based within each archived split. Transfer prediction positions are zero-based in target order. The transfer metrics file reports the fraction of URL strings that match the corresponding target file exactly.

Run these commands from the repository root in the documented Python environment:

```bash
python -m experiments.verify_evaluation_metrics
python -m experiments.analyze_focal_weighting results/evaluations/focal_weighting/per_seed.csv focal_weighting_comparisons.csv
```

The temporal reference labels and decisions are in [the released PhishFusion fit predictions](internal/PhishFusion_LitePhish_released_fit.csv.gz).
