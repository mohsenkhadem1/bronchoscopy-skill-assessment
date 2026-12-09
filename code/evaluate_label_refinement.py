"""Audit the archived score mapping, candidate training recipes and experience discrimination.

Run `python3 code/evaluate_label_refinement.py` from the study directory. The
mapping check fits a rescaled four-feature sigmoid to full-precision saved
scores. In the held-out-operator check, standardization and all seven free
parameters use only the other operators' original windows. The 0.05 and 0.95
clipping bounds are fixed from the documented score definition in every fold.
Saved scores may already encode dataset-wide calibration in their creation.

The recipe replays use all originals and their binary experience labels. The
separate discrimination check uses training-fold standardization and binary
experience labels, with one expert and one novice operator held out per fit.
"""

import csv
import io
from collections import OrderedDict
from itertools import product
from zipfile import ZipFile

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import rankdata

from evaluate_phantom import DATA, NumpyArchiveReader, read_dictionary


class ScoreReader(NumpyArchiveReader):
    """Read the NumPy dictionary of legacy CPU or GPU scalar tensors on CPU."""

    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda data: torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return torch._utils._rebuild_tensor_v2
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        return super().find_class(module, name)


def load_windows():
    """Return four trajectory features, full-precision targets, experience labels and operator IDs."""
    with (DATA / "phantom_trials.csv").open(newline="") as stream:
        manifest = {row["trial_id"]: row for row in csv.DictReader(stream)}
    with ZipFile(DATA / "data_st_gcn.zip") as archive:
        features = read_dictionary(archive, "processed_data/features_segment_dic")
        trajectories = read_dictionary(archive, "time_series/traj_time_score_dict")
        stream = io.BytesIO(archive.read("data_st_gcn/processed_data/score_segment_aug_dict.npy"))
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("Unexpected tensor archive format")
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        if shape != () or not dtype.hasobject:
            raise ValueError("Expected a scalar object array of target tensors")
        targets = ScoreReader(stream).load().item()
    rows, scores, labels, operators = [], [], [], []
    keys = set()
    for trial, values in trajectories.items():
        row = manifest[trial]
        if row["expertise"] not in {"expert", "novice"}:
            raise ValueError(f"Unexpected expertise for {trial}")
        for i, rounded_score in enumerate(values["scores"], 1):
            key = f"{trial}_seg_{i}"
            score = targets[key].item()
            if targets[key + "_aug"].item() != score or round(score, 4) != rounded_score:
                raise ValueError(f"Score records disagree for {key}")
            rows.append(features[key])
            scores.append(score)
            labels.append(float(row["expertise"] == "expert"))
            operators.append(row["operator"])
            keys.add(key)
    if set(features) != keys or set(targets) != keys | {key + "_aug" for key in keys}:
        raise ValueError("Feature and score archives contain different windows")
    return tuple(np.asarray(column) for column in (rows, scores, labels, operators))


def standardize(features, train):
    """Scale every row with column means and standard deviations estimated on train."""
    return (features - features[train].mean(axis=0)) / features[train].std(axis=0)


def logistic_design(features):
    """Append the unpenalised intercept column to the scaled features."""
    return np.column_stack([features, np.ones(len(features))])


def calibrate(probabilities):
    """Map the empirical 5th and 95th percentiles to 0.05 and 0.95 and clip beyond them."""
    # For this archive, nearest ranks give the same limits as linear 5th/95th
    # percentiles after duplicating every window once for augmentation.
    lower, upper = np.quantile(probabilities, [0.05, 0.95], method="inverted_cdf")
    return np.clip(0.05 + 0.9 * (probabilities - lower) / (upper - lower), 0.05, 0.95)


def fitted_score(parameters, design):
    """Evaluate the clipped sigmoid with a fitted output offset and scale."""
    return np.clip(parameters[-2] + parameters[-1] * expit(design @ parameters[:-2]), 0.05, 0.95)


def fit_mapping(design, scores):
    """Estimate four feature slopes, an intercept and the output calibration against saved scores."""
    start = np.r_[np.full(design.shape[1] - 1, -0.5), 0, 0, 1]
    return least_squares(lambda p: fitted_score(p, design) - scores, start,
                         ftol=1e-13, xtol=1e-13, gtol=1e-13).x


def fit_logistic(design, labels, penalty, weights):
    """Fit weighted binary or soft labels using an L2 penalty on the slopes."""
    # Newton updates for weighted, summed soft-label cross-entropy. The last
    # column is the intercept and its coefficient receives no L2 penalty.
    ridge = np.r_[np.full(design.shape[1] - 1, penalty), 0.0]
    beta = np.zeros(design.shape[1])
    for _ in range(60):
        p = expit(design @ beta)
        gradient = design.T @ (weights * (p - labels)) + ridge * beta
        curvature = weights * p * (1 - p)
        hessian = design.T @ (curvature[:, None] * design) + np.diag(ridge)
        update = np.linalg.solve(hessian, gradient)
        beta -= update
        if np.max(np.abs(update)) < 1e-10:
            return beta
    raise RuntimeError("Logistic fit did not converge")


def replay(design, labels, rounds, previous_weight, penalty, weights):
    """Alternate logistic fits and target updates, then calibrate the final probability."""
    targets = labels.copy()
    for _ in range(rounds):
        probabilities = expit(design @ fit_logistic(design, targets, penalty, weights))
        targets = previous_weight * targets + (1 - previous_weight) * probabilities
    return calibrate(probabilities)


def pair_validation(features, labels, operators):
    """Hold out one expert and one novice at a time and compare their probabilities."""
    wins, aucs = [], []
    for expert, novice in product(np.unique(operators[labels == 1]), np.unique(operators[labels == 0])):
        train = (operators != expert) & (operators != novice)
        design = logistic_design(standardize(features, train))
        beta = fit_logistic(design[train], labels[train], 1, np.ones(train.sum()))
        p = expit(design @ beta)
        expert_scores, novice_scores = p[operators == expert], p[operators == novice]
        wins.append(expert_scores.mean() > novice_scores.mean())
        ranks = rankdata(np.r_[expert_scores, novice_scores])[:len(expert_scores)]
        n = len(expert_scores)
        aucs.append((sum(ranks) - n * (n + 1) / 2) / (n * len(novice_scores)))
    print(f"Held-out operator pairs: {sum(wins)}/{len(wins)} higher expert mean probability. "
          f"Mean within-pair window AUROC {np.mean(aucs):.6f}, range {min(aucs):.6f}-{max(aucs):.6f}.")


def errors(estimate, reference):
    difference = np.abs(estimate - reference)
    return f"MAE {difference.mean():.9g}, maximum {difference.max():.9g}"


def main():
    features, scores, labels, operators = load_windows()
    design = logistic_design(standardize(features, slice(None)))
    params = fit_mapping(design, scores)
    print(f"{len(scores)} original targets and matching augmentation targets")
    print("Recovered mapping with standardized features [weights, intercept, offset, gain]:", params)
    print("Fitted score function:", errors(fitted_score(params, design), scores))
    print("With empirical 5th/95th percentile limits:", errors(calibrate(expit(design @ params[:-2])), scores))

    # Fit all coefficients, including the two scaling parameters, using only
    # training-operator scores. This checks the recovered score function.
    held_out = np.empty_like(scores)
    for operator in np.unique(operators):
        train = operators != operator
        local_design = logistic_design(standardize(features, train))
        model = fit_mapping(local_design[train], scores[train])
        held_out[~train] = fitted_score(model, local_design[~train])
    print("Mapping fitted on other operators' targets:", errors(held_out, scores))

    uniform = np.ones(len(labels))
    class_balanced = np.where(labels == 1, 0.5 / labels.mean(), 0.5 / (1 - labels.mean()))
    for name, weights, penalty in (("uniform", uniform, 0), ("uniform", uniform, 1),
                                   ("class balanced", class_balanced, 0)):
        for previous_weight in (0.25, 0.5, 0.75):
            for rounds in (4, 8):
                estimate = replay(design, labels, rounds, previous_weight, penalty, weights)
                print(f"Experience-label replay {name}, L2={penalty}, previous-label weight={previous_weight}, "
                      f"rounds={rounds}: {errors(estimate, scores)}")

    pair_validation(features, labels, operators)


if __name__ == "__main__":
    main()
