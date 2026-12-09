"""Test whether the archived sigmoid identifies the historical refinement round count.

The thesis and paper describe logistic fits to soft labels, with a weighted
average of the previous target and the probability at each round. We compare
candidate fits on the same full-precision archived targets. The constructed
operator weights are a counterexample fitted after seeing the targets.
"""
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from evaluate_label_refinement import (
    DATA, errors, fit_mapping, load_windows, logistic_design, read_dictionary,
    replay, standardize,
)
from evaluate_stgcn_splits import partition_order


def intercept_diagnostic(labels, probabilities):
    """Compare the fitted mean probability with experience prevalence under alternative splits."""
    # With a free intercept, convergence of the weighted cross-entropy fit
    # requires sum(w*(p-y))=0. Blending y and p preserves their weighted mean.
    def discrepancy(rows):
        return np.mean(probabilities[rows] - labels[rows])

    n = len(labels)
    print(f"Mean archived unscaled probability {probabilities.mean():.9f}; "
          f"expert prevalence {labels.mean():.9f}.")
    print(f"All-window intercept residual per observation: "
          f"{discrepancy(np.arange(n)):+.9f}.")
    # Verify that the feature rows are in the order used for the glove replay.
    with ZipFile(DATA / "data_st_gcn.zip") as archive:
        trajectories = read_dictionary(archive, "time_series/traj_time_score_dict")
        keys = [f"{trial}_seg_{i}" for trial, v in trajectories.items()
                for i in range(1, len(v["scores"]) + 1)]
        glove = read_dictionary(archive, "processed_data/glove_segment_processed_aug_dic")
        if list(glove) != keys + [key + "_aug" for key in keys]:
            raise ValueError("Feature and glove rows have different order")
    for group, size in (("originals", n), ("originals and swaps", 2*n)):
        for sampler in ("torch", "sklearn", "numpy", "python"):
            train = partition_order(size, sampler, 42)[:int(0.8 * size)] % n
            print(f"Seed 42, {group}, {sampler}: intercept residual per "
                  f"training observation {discrepancy(train):+.9f}.")


def compare_penalties(design, labels, targets):
    """Tune the ridge penalty separately at each round count against the archived targets."""
    weights = np.ones(len(targets))
    for rounds in (4, 8):
        def estimated(log_penalty):
            return replay(design, labels, rounds, 0.5, np.exp(log_penalty), weights)

        # Select the L2 coefficient to minimize error against the stored score.
        # This estimates the resemblance of a recipe to the archive, not its
        # predictive performance. Features have all-window mean zero and SD one.
        optimum = minimize_scalar(
            lambda log_penalty: np.mean((estimated(log_penalty) - targets)**2),
            bounds=(-12, 7), method="bounded",
        )
        print(f"{rounds} rounds, fitted L2={np.exp(optimum.x):.6f}: "
              f"{errors(estimated(optimum.x), targets)}.")


def counterexample(design, labels, targets, operators, probabilities):
    """Hold one retrospective set of operator weights fixed while varying the round count."""
    # A[:,j] is operator j's contribution to the logistic gradient. Find the
    # nearest weights to one (squared distance summed over windows) satisfying
    # A @ w = 0. Positive weights make the recovered sigmoid a logistic optimum.
    _, group, sizes = np.unique(operators, return_inverse=True, return_counts=True)
    gradients = design * (probabilities - labels)[:, None]
    A = np.stack([gradients[group == j].sum(axis=0) for j in range(len(sizes))], axis=1)
    weighted_A = A / sizes
    weights = 1 - weighted_A.T @ np.linalg.solve(weighted_A @ A.T, A.sum(axis=1))
    if not np.all(weights > 0):
        raise ValueError("This dataset has no positive solution by this construction")
    np.testing.assert_allclose(A @ weights, 0, atol=1e-10)
    print(f"Constructed operator weights span {weights.min():.6f} to {weights.max():.6f}.")
    results = []
    for rounds in (4, 8):
        predicted = replay(design, labels, rounds, 0.5, 0, weights[group])
        print(f"{rounds} rounds, same retrospective weights: {errors(predicted, targets)}.")
        results.append(predicted)
    print(f"Maximum difference between four and eight rounds: "
          f"{np.max(np.abs(results[0] - results[1])):.3g}.")


def main():
    features, targets, labels, operators = load_windows()
    design = logistic_design(standardize(features, slice(None)))
    coefficients = fit_mapping(design, targets)[:-2]
    probabilities = expit(design @ coefficients)
    intercept_diagnostic(labels, probabilities)
    compare_penalties(design, labels, targets)
    counterexample(design, labels, targets, operators, probabilities)


if __name__ == "__main__":
    main()
