"""Evaluate expert-supervised threshold selection with each clinician held out in turn.

Uses only the saved scores. The original glove network and the midpoint alignment
are fixed. Lower scores predict errors. All procedures for one clinician stay in
one fold. On the other clinicians, choose the threshold with maximum pooled
balanced accuracy, breaking ties in favour of the threshold closest to 0.4.
"""
import csv

import numpy as np
from scipy.stats import rankdata

from evaluate_clinical import STUDY, THRESHOLD, load_cases


def binary_counts(scores, error, threshold):
    """Return TP, FP, FN and TN with clinical error as the positive class."""
    predicted = scores < threshold
    return np.array([np.sum(predicted & error), np.sum(predicted & ~error),
                     np.sum(~predicted & error), np.sum(~predicted & ~error)])


def fit_threshold(scores, error):
    """Select a cutoff on training clinicians using pooled balanced accuracy."""
    # Include the two constant predictions and midpoints between score levels.
    levels = np.unique(scores)
    cuts = np.r_[levels[0], (levels[:-1] + levels[1:]) / 2,
                 np.nextafter(levels[-1], np.inf), THRESHOLD]
    positives, negatives = error.sum(), (~error).sum()
    if min(positives, negatives) == 0:
        raise ValueError("Threshold fitting needs both classes.")
    # This integer numerator avoids floating-point differences between exact ties.
    def criterion(cut):
        tp, _, _, tn = binary_counts(scores, error, cut)
        return (tp * negatives + tn * positives, -abs(cut - THRESHOLD), -cut)
    return max(cuts, key=criterion)


def evaluate_expert_scores(cases):
    """Check the held-out labels and window centres before scoring the directly trained network."""
    with (STUDY / "results/clinical_expert_held_out.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    expected = [(case_id, int(round(2000 * t)), int(label))
                for case_id, case in cases.items() for t, label in zip(case.timestamps, case.expert_good)]
    observed = [(r["case"], int(r["start_ms"]) + int(r["end_ms"]), int(r["expert_good"])) for r in rows]
    if observed != expected:
        raise ValueError("Direct-training predictions differ from the reviewed midpoint cohort.")
    scores = np.array([float(r["predicted_good_score"]) for r in rows])
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid directly supervised scores.")
    error = np.array([label == 0 for _, _, label in observed])
    tp, fp, fn, tn = binary_counts(scores, error, 0.5)
    n = error.sum()
    auc = (rankdata(-scores)[error].sum() - n * (n + 1) / 2) / (n * (~error).sum())
    print(f"Direct training: error TP/FP/FN/TN {tp}/{fp}/{fn}/{tn}, "
          f"balanced accuracy {(tp/(tp+fn) + tn/(tn+fp))/2:.3f}, AUROC {auc:.3f}")


def main():
    cases = load_cases("midpoint")
    scores = np.concatenate([case.scores for case in cases.values()])
    error = np.concatenate([~case.expert_good for case in cases.values()])
    operators = np.concatenate([np.repeat(name.split("-")[0], len(case.scores))
                                for name, case in cases.items()])
    pooled = np.zeros(4, dtype=int)
    for operator in np.unique(operators):
        test = operators == operator
        cutoff = fit_threshold(scores[~test], error[~test])
        counts = binary_counts(scores[test], error[test], cutoff)
        pooled += counts
        print(f"{operator} held out: cutoff {cutoff:.6f}, error TP/FP/FN/TN {counts.tolist()}")
    for method, counts in [("fixed", binary_counts(scores, error, THRESHOLD)), ("held-out", pooled)]:
        tp, fp, fn, tn = counts
        print(f"{method}: {counts.tolist()}, error recall {tp/(tp+fn):.3f}, "
              f"error precision {tp/(tp+fp):.3f}, balanced accuracy "
              f"{(tp/(tp+fn) + tn/(tn+fp))/2:.3f}")
    n = error.sum()
    auc = (rankdata(-scores)[error].sum() - n * (n+1)/2) / (n * (~error).sum())
    print(f"Pooled discrimination (lower score predicts error): AUROC {auc:.3f}")
    evaluate_expert_scores(cases)


if __name__ == "__main__":
    main()
