"""Replay candidate phantom splits and evaluate a fixed glove-only ridge baseline."""

import csv
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_phantom import DATA, read_dictionary


SEED = 42


def glove_features(window):
    """Summarise channels, joints and hands separately over time for the ridge baseline."""
    # Retain channels, nodes and hands. Summarise each series over its 49 frames.
    return np.concatenate([
        window.mean(axis=1).ravel(),
        window.std(axis=1).ravel(),
        np.abs(np.diff(window, axis=1)).mean(axis=1).ravel(),
    ])


def load_windows():
    """Read archive-ordered hand tensors and metadata aligned to the original windows."""
    with (DATA / "phantom_trials.csv").open(newline="") as stream:
        operators = {r["trial_id"]: r["operator"] for r in csv.DictReader(stream)}
    with ZipFile(DATA / "data_st_gcn.zip") as archive:
        windows = read_dictionary(archive, "processed_data/glove_segment_processed_aug_dic")
        trials = read_dictionary(archive, "time_series/traj_time_score_dict")
    keys = [k for k in windows if not k.endswith("_aug")]
    if list(windows) != keys + [k + "_aug" for k in keys]:
        raise ValueError("Unexpected order or missing paired augmentation in glove archive")
    if set(keys) != {f"{t}_seg_{i}" for t, trial in trials.items()
                     for i in range(1, len(trial["scores"]) + 1)}:
        raise ValueError("Mismatch between trajectory targets and original glove windows")
    trial_ids, intervals, targets = [], [], []
    for key in keys:
        trial_id, segment = key.rsplit("_seg_", 1)
        i = int(segment) - 1
        trial_ids.append(trial_id)
        intervals.append(trials[trial_id]["time_windows"][i])
        targets.append(trials[trial_id]["scores"][i])
    return (windows, np.array(targets), np.array(trial_ids),
            np.array([operators[t] for t in trial_ids]), np.array(intervals))


def overlapping_test_windows(train, test, trials, intervals):
    """Count test windows that overlap a different training window from the same trial."""
    # Require positive time overlap (beyond numerical rounding) within the same trial.
    count = 0
    for i in test:
        candidates = train[(trials[train] == trials[i]) & (train != i)]
        common = (np.minimum(intervals[candidates, 1], intervals[i, 1]) -
                  np.maximum(intervals[candidates, 0], intervals[i, 0]))
        count += np.any(common > 1e-6)
    return count


def evaluate(label, splits, features, targets, trials, operators, intervals):
    """Fit on both hand orders of training windows and score each held-out original once."""
    # Train original windows and their paired augmentations, score only held-out originals.
    observed, predicted, train_means = [], [], []
    overlap = 0
    for train, test in splits:
        n = len(targets)
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0, solver="cholesky"))
        model.fit(features[np.r_[train, train + n]], np.tile(targets[train], 2))
        observed.extend(targets[test])
        predicted.extend(model.predict(features[test]))
        train_means.extend(np.full(len(test), targets[train].mean()))
        overlap += overlapping_test_windows(train, test, trials, intervals)
        if label != "leave-one-operator-out":
            print(f"  {label} training/test originals: {len(train)}/{len(test)}, "
                  f"shared trials: {len(set(trials[train]) & set(trials[test]))}, "
                  f"shared operators: {len(set(operators[train]) & set(operators[test]))}")
    print(f"{label}: n={len(observed)}, MAE={mean_absolute_error(observed, predicted):.5f}, "
          f"RMSE={mean_squared_error(observed, predicted)**0.5:.5f}, "
          f"R2={r2_score(observed, predicted):.5f}, "
          f"training-mean MAE={mean_absolute_error(observed, train_means):.5f}, "
          f"temporally overlapping test windows={overlap}")


def main():
    windows, targets, trials, operators, intervals = load_windows()
    features = np.stack([glove_features(window) for window in windows.values()])
    ids = np.arange(len(targets))
    # Splitting the archive as-is can separate an augmentation from its source.
    archive_train, archive_test = train_test_split(np.arange(2 * len(ids)), test_size=0.2,
                                                  random_state=SEED)
    twin = (archive_test + len(ids)) % (2 * len(ids))
    in_train = np.isin(twin, archive_train)
    print(f"Ungrouped augmented split: {in_train.sum()}/{len(archive_test)} test records "
          f"have their paired original/augmentation in training; "
          f"{in_train[archive_test < len(ids)].sum()}/{sum(archive_test < len(ids))} among originals.")
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    candidates = {
        "window": [train_test_split(ids, test_size=0.2, random_state=SEED)],
        "trial": split.split(ids, groups=trials),
        "operator": split.split(ids, groups=operators),
        "leave-one-operator-out": LeaveOneGroupOut().split(ids, groups=operators),
    }
    for label, folds in candidates.items():
        evaluate(label, folds, features, targets, trials, operators, intervals)


if __name__ == "__main__":
    main()
