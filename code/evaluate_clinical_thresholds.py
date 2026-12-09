"""Evaluate expert-supervised threshold selection with each clinician held out in turn.

Uses only the saved scores. The original glove network and the midpoint alignment
are fixed. Lower scores predict errors. All procedures for one clinician stay in
one fold. On the other clinicians, choose the threshold with maximum pooled
balanced accuracy, breaking ties in favour of the threshold closest to 0.4.
"""
import numpy as np
from scipy.stats import rankdata

from evaluate_clinical import THRESHOLD, load_cases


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


if __name__ == "__main__":
    main()
