"""Measure agreement between clinical predictions and expert annotations.

Scores >= 0.4 indicate good performance. Assign each saved window to its midpoint
by default. Evaluate only timestamps in a reviewed segment. Within a segment,
expert error intervals include the start and exclude the end. No interpolation,
smoothing, threshold fitting or averaging across windows precedes classification.
"""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np


STUDY = Path(__file__).resolve().parents[1]
ARCHIVE = STUDY / "data/data_st_gcn.zip"
ANNOTATIONS = "data_st_gcn/annotations"
THRESHOLD = 0.4
# The digest covers the six prediction dictionaries concatenated in filename order.
PREDICTIONS_SHA256 = "c91a9b478486b8f765f1226bbbd7ba15b49f504feeeaad2614f7372a63ae5bda"
WINDOW_SCORES_SHA256 = "9e2a756d4a8758695b484a7d4499dd180b802c014dbdfed6f60e8c76f82e9bab"


@dataclass
class Case:
    """Prediction times, scores and expert labels at eligible windows of one procedure."""
    timestamps: np.ndarray
    scores: np.ndarray
    expert_good: np.ndarray
    saved_windows: int


def csv_rows(archive, case_id, kind):
    """Read a case annotation or reviewed-segment CSV from its archive member."""
    text = archive.read(f"{ANNOTATIONS}/{case_id}-{kind}.csv").decode("utf-8-sig")
    return csv.DictReader(StringIO(text))


def seconds(timestamp):
    """Convert the annotations’ minute:second timestamps to seconds from recording start."""
    minutes, sec = map(int, timestamp.split(":"))
    if minutes < 0 or not 0 <= sec < 60:
        raise ValueError(f"Invalid minute:second timestamp: {timestamp}")
    return 60 * minutes + sec


def load_cases(anchor):
    """Match each prediction to reviewed time at its start, midpoint or end."""
    cases = {}
    source = (STUDY / "data/clinical_window_scores.csv").read_bytes()
    if sha256(source).hexdigest() != WINDOW_SCORES_SHA256:
        raise ValueError("Clinical window scores differ from the verified release.")
    series = {}
    for row in csv.DictReader(StringIO(source.decode())):
        series.setdefault(row["case"], []).append((int(row["start_ms"]), int(row["end_ms"]), float(row["score"])))
    with ZipFile(ARCHIVE) as archive:
        segment_cases = {Path(n).name.removesuffix("-segments.csv") for n in archive.namelist()
                         if n.startswith(ANNOTATIONS + "/") and n.endswith("-segments.csv")}
        if series.keys() != segment_cases:
            raise ValueError("Score cases differ from the reviewed procedures.")
        for case_id, rows in series.items():
            data = np.array(rows)
            windows = data[:, :2] / 1000
            scores = data[:, 2]
            if (windows.shape != (scores.size, 2) or not np.isfinite(windows).all()
                    or not np.isfinite(scores).all() or np.any(windows[:, 0] >= windows[:, 1])
                    or np.any(np.diff(windows[:, 0]) <= 0) or np.any((scores < 0) | (scores > 1))):
                raise ValueError(f"Invalid saved windows or scores for {case_id}.")
            times = {"start": windows[:, 0], "midpoint": windows.mean(axis=1),
                     "end": windows[:, 1]}[anchor]
            reviewed = np.zeros(times.size, dtype=bool)
            segments = {}
            for row in csv_rows(archive, case_id, "segments"):
                start = seconds(row["segment_start"])
                end = seconds(row["segment_end"])
                if (start >= end or row["segment_idx"] in segments
                        or any(start < b and a < end for a, b in segments.values())):
                    raise ValueError(f"Invalid or overlapping reviewed segments for {case_id}.")
                segments[row["segment_idx"]] = (start, end)
                reviewed |= (start <= times) & (times < end)

            expert_good = np.ones(times.size, dtype=bool)
            for row in csv_rows(archive, case_id, "annotations"):
                start = seconds(row["start"])
                end = seconds(row["end"])
                lo, hi = segments[row["segment_idx"]]
                if not lo <= start < end <= hi:
                    raise ValueError(f"Error interval outside its reviewed segment for {case_id}.")
                expert_good[(start <= times) & (times < end)] = False
            cases[case_id] = Case(times[reviewed], scores[reviewed], expert_good[reviewed], scores.size)
    return cases


def counts(case):
    """Return TP, FP, FN and TN for good performance at the study threshold."""
    good = case.scores >= THRESHOLD
    return np.array([np.count_nonzero(good & case.expert_good),
                     np.count_nonzero(good & ~case.expert_good),
                     np.count_nonzero(~good & case.expert_good),
                     np.count_nonzero(~good & ~case.expert_good)])


def metrics(tp, fp, fn, digits=6, missing="NA"):
    """Format IoU, precision and recall for one class; use the missing marker for zero denominators."""
    denominators = (tp + fp + fn, tp + fp, tp + fn)
    return [f"{tp / d:.{digits}f}" if d else missing for d in denominators]


def result_rows(cases):
    """Return per-procedure counts followed by the sum over all procedures."""
    rows = [(name, case.saved_windows, counts(case)) for name, case in cases.items()]
    pooled_counts = np.sum([row[2] for row in rows], axis=0)
    rows.append(("pooled", sum(case.saved_windows for case in cases.values()), pooled_counts))
    return rows


def write_csv(rows):
    """Write both classes to standard output so the table can be saved or piped."""
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "saved_windows", "evaluable_windows", "good_tp", "good_fp", "good_fn",
                     "good_tn", "good_iou", "good_precision", "good_recall", "error_iou",
                     "error_precision", "error_recall"])
    for name, saved, (tp, fp, fn, tn) in rows:
        writer.writerow([name, saved, tp + fp + fn + tn, tp, fp, fn, tn,
                         *metrics(tp, fp, fn), *metrics(tn, fn, fp)])


def write_latex(rows, path, anchor):
    """Write the paper’s good-class table from the same counts as the CSV."""
    lines = [f"% Generated by code/evaluate_clinical.py with --anchor {anchor}.",
             r"\begin{tabular}{lrrrrrrrr}", r"\hline",
             r"Procedure & $N$ & TP & FP & FN & TN & IoU & Precision & Recall \\", r"\hline"]
    for name, _, (tp, fp, fn, tn) in rows:
        if name == "pooled":
            lines.append(r"\hline")
        label = "Pooled" if name == "pooled" else name.replace("clinician", "C").replace("patient", "P")
        scores = metrics(tp, fp, fn, digits=3, missing="--")
        values = [label, str(tp + fp + fn + tn), *map(str, (tp, fp, fn, tn)), *scores]
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_examples(cases, output):
    """Draw the C5-P2 and C2-P2 scores and align model and expert error marks on the same clock."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    fig = plt.figure(figsize=(3.55, 4.1), layout="constrained")
    panels = fig.add_gridspec(2, 1)
    for index, (name, title) in enumerate([
            ("clinician5-patient2", "(a) Clinician 5 · procedure 2"),
            ("clinician2-patient2", "(b) Clinician 2 · procedure 2")]):
        case = cases[name]
        axes = panels[index].subgridspec(2, 1, height_ratios=(3, 1), hspace=0.03)
        score_ax = fig.add_subplot(axes[0])
        label_ax = fig.add_subplot(axes[1], sharex=score_ax)
        score_ax.set_title(title, loc="left", fontsize=9)
        score_ax.plot(case.timestamps, case.scores, color="#204b67", linewidth=0.8)
        score_ax.axhline(THRESHOLD, color="#5e5e5e", linestyle="--", linewidth=0.8)
        score_ax.set(ylabel="Score", ylim=(-0.03, 1.04), yticks=[0, 0.4, 1])
        score_ax.tick_params(axis="x", bottom=False, labelbottom=False)
        for row, (mask, color) in enumerate([(case.scores < THRESHOLD, "#204b67"),
                                              (~case.expert_good, "#934420")]):
            label_ax.plot(case.timestamps[mask], np.full(mask.sum(), row), linestyle="none",
                          marker="|", color=color, markersize=6, markeredgewidth=0.95)
        label_ax.set(yticks=[0, 1], yticklabels=["Model error", "Expert error"], ylim=(-0.55, 1.55))
        label_ax.tick_params(axis="y", length=0)
        label_ax.xaxis.set_major_locator(MultipleLocator(50))
        label_ax.set_xlabel("Recording time (s)", fontsize=8)
        for ax in (score_ax, label_ax):
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=7)
        label_ax.spines["left"].set_visible(False)
    fig.savefig(output, dpi=200, metadata={"CreationDate": None} if output.suffix.lower() == ".pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", choices=["midpoint", "start", "end"], default="midpoint",
                        help="Window timestamp used for comparison (default: midpoint).")
    parser.add_argument("--figure", type=Path, help="Also write the two clinical example panels.")
    parser.add_argument("--latex-table", type=Path, help="Also write the manuscript tabular environment.")
    args = parser.parse_args()
    cases = load_cases(args.anchor)
    rows = result_rows(cases)
    write_csv(rows)
    if args.latex_table:
        write_latex(rows, args.latex_table, args.anchor)
    if args.figure:
        plot_examples(cases, args.figure)
