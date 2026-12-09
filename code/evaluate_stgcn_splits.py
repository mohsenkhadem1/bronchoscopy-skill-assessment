"""Reconstruct the archived ST-GCN forward pass and refit with explicit phantom splits."""

import argparse
import csv
import os
from pathlib import Path
from random import Random
from zipfile import ZipFile

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch import nn
from torch.nn import functional as F

from evaluate_glove_splits import DATA, SEED, load_windows, overlapping_test_windows
from evaluate_label_refinement import fit_logistic, logistic_design, standardize
from evaluate_label_refinement import load_windows as load_label_windows
from evaluate_phantom import read_dictionary
from verify_checkpoint import load_checkpoint


class SpatialGraph(nn.Module):
    """Project input channels to 64 features and aggregate adjacent nodes within each hand."""
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, 64, kernel_size=1)

    def forward(self, x, adjacency):
        return self.conv(x) @ adjacency[0]


class GraphBlock(nn.Module):
    """Apply spatial graph convolution followed by a nine-frame temporal convolution."""
    def __init__(self, channels):
        super().__init__()
        self.gcn = SpatialGraph(channels)
        self.tcn = nn.Sequential(nn.ReLU(), nn.Conv2d(64, 64, (9, 1), padding=(4, 0)))
        self.skip = channels == 64

    def forward(self, x, adjacency):
        y = self.tcn(self.gcn(x, adjacency))
        return F.relu(y + x if self.skip else y)


class GloveSTGCN(nn.Module):
    """Regress one local score per batch item from (batch, channels, frames, joints, hands)."""
    def __init__(self, adjacency):
        super().__init__()
        self.register_buffer("A", adjacency)
        self.data_bn = nn.BatchNorm1d(48)
        self.st_gcn_networks = nn.ModuleList(GraphBlock(c) for c in (3, 64, 64, 64))
        self.edge_importance = nn.ParameterList(
            nn.Parameter(torch.ones_like(adjacency)) for _ in self.st_gcn_networks
        )
        self.fc = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        n, c, t, v, hands = x.shape
        x = self.data_bn(x.permute(0, 4, 3, 1, 2).reshape(n * hands, v * c, t))
        x = x.reshape(n, hands, v, c, t).permute(0, 1, 3, 4, 2).reshape(n * hands, c, t, v)
        for block, importance in zip(self.st_gcn_networks, self.edge_importance):
            x = block(x, self.A * importance)
        pooled = x.mean(dim=(2, 3)).reshape(n, hands, 64).mean(dim=1)
        return self.fc(pooled[:, :, None, None]).flatten().sigmoid()


@torch.inference_mode()
def predict(model, data, batch_size):
    """Return CPU scores in input order using the model’s evaluation statistics."""
    model.eval()
    return torch.cat([model(row) for row in data.split(batch_size)]).cpu().numpy()


def metrics(observed, predicted):
    return (f"MAE={mean_absolute_error(observed, predicted):.5f}, "
            f"RMSE={mean_squared_error(observed, predicted)**0.5:.5f}, "
            f"R2={r2_score(observed, predicted):.5f}")


def partition_order(n, method, seed):
    """Produce the train-first permutation for the selected seeded sampler."""
    if method == "torch":
        return torch.randperm(n, generator=torch.Generator().manual_seed(seed)).numpy()
    if method == "numpy":
        return np.random.default_rng(seed).permutation(n)
    if method == "python":
        order = list(range(n))
        Random(seed).shuffle(order)
        return np.array(order)
    # sklearn's ShuffleSplit takes the test indices from the start of its permutation.
    train, test = train_test_split(np.arange(n), test_size=0.2, random_state=seed)
    return np.r_[train, test]


def checkpoint_splits(pred, targets, trials, operators, intervals):
    """Compare the saved weights across proposed sampling units and report record-level overlap."""
    n = len(targets)
    ids = np.arange(n)
    error = (pred - np.tile(targets, 2)) ** 2
    units = {
        "archive-order": np.arange(2 * n),
        "interleaved-pairs": np.c_[ids, ids + n].ravel().argsort(),
        "original-windows": ids,
        "trial": np.unique(trials, return_inverse=True)[1],
        "operator": np.unique(operators, return_inverse=True)[1],
    }
    print("Seed 42 candidate partitions; rank orders the test-minus-train MSE gap "
          "among seeds 0..999 of the same sampling method (1 = largest).")
    for label, rows in units.items():
        # Aggregate squared errors by sampling unit without weighting each unit equally.
        counts = np.bincount(rows)
        squared = np.bincount(rows, weights=error[:len(rows)])
        cut = int(0.8 * len(counts))
        for method in ("torch", "sklearn", "numpy", "python"):
            results = []
            for seed in range(1000):
                order = partition_order(len(counts), method, seed)
                train, test = order[:cut], order[cut:]
                results.append((squared[train].sum() / counts[train].sum(),
                                squared[test].sum() / counts[test].sum()))
            gaps = np.diff(results, axis=1).ravel()
            print(f"{label:<18} {method:<8} train MSE {results[SEED][0]:.6f}, "
                  f"test MSE {results[SEED][1]:.6f}, rank {1 + sum(gaps > gaps[SEED])}/1000")

    order = partition_order(2 * n, "torch", SEED)
    train, test = np.split(order, [int(0.8 * 2 * n)])
    for name, rows in (("train", train), ("test", test)):
        print(f"PyTorch seed-42 archive-order {name} records: {len(rows)}, "
              f"{metrics(targets[rows % n], pred[rows])}")
    n_test_copies = np.bincount(test % n, minlength=n)
    train_ids = ids[n_test_copies < 2]
    missing = ids[n_test_copies == 2]
    print(f"PyTorch seed-42 archive-order candidate: {sum(n_test_copies[test % n] == 1)}"
          f"/{len(test)} test entries have a training twin. Among {len(missing)} original "
          f"windows with both copies in test, "
          f"{overlapping_test_windows(train_ids, missing, trials, intervals)} overlap "
          f"a training window from the same trial.")
    for copies in range(3):
        mask = n_test_copies == copies
        print(f"Copies in test: {copies}, distinct windows: {mask.sum()}, "
              f"{metrics(targets[mask], pred[:n][mask])}")


def training_fold_scores(features, experience, train):
    """Fit and calibrate a trajectory score using only the training fold’s experience labels."""
    # Equal window weights, L2=1, unpenalized intercept. Use training windows
    # for every fit and for both probability quantiles, then apply to all rows.
    design = logistic_design(standardize(features, train))
    beta = fit_logistic(design[train], experience[train], 1, np.ones(len(train)))
    probabilities = expit(design @ beta)
    lower, upper = np.quantile(probabilities[train], [0.05, 0.95], method="inverted_cdf")
    return np.clip(0.05 + 0.9 * (probabilities - lower) / (upper - lower), 0.05, 0.95)


def fit_fold(label, train_rows, test_rows, features, targets, adjacency, args):
    """Train fresh graph and readout weights for one partition and evaluate the held-out rows."""
    # Fresh parameters and fold-specific input BN. The fixed graph topology is the
    # only checkpoint tensor used for refitting. Targets are shared by hand-swap pairs.
    torch.manual_seed(SEED)
    model = GloveSTGCN(adjacency.clone()).to(features.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    inputs = features[train_rows]
    train_scores = targets[train_rows % len(targets)]
    test_scores = targets[test_rows % len(targets)]
    labels = torch.as_tensor(train_scores, dtype=features.dtype, device=features.device)
    generator = torch.Generator().manual_seed(SEED)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(inputs), generator=generator).to(features.device)
        for batch in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(inputs[batch]), labels[batch])
            loss.backward()
            optimizer.step()
        if epoch == 1 or epoch % 25 == 0:
            print(f"{label}: epoch {epoch}/{args.epochs}", flush=True)
    pred = predict(model, features[test_rows], args.batch_size)
    mean = np.full(len(test_rows), train_scores.mean())
    print(f"{label}: training records={len(train_rows)}, test records={len(test_rows)}, "
          f"{metrics(test_scores, pred)}; training-mean predictor: {metrics(test_scores, mean)}", flush=True)


def historical_order_and_model(features, state):
    """Permute records and initialise fresh weights in sequence using the same seeded generator."""
    # Use a single global CPU RNG for both steps. Separate generators seeded
    # to 42 give the same partition but different weights and mini-batches.
    torch.manual_seed(SEED)
    order = torch.randperm(len(features))
    model = GloveSTGCN(state["A"].clone()).to(features.device)
    return order, model


def normalization_replay(features, state):
    """Reproduce first-epoch batch statistics and return the partition and ordered training indices."""
    order, model = historical_order_and_model(features, state)
    cut = int(0.8 * len(order))
    training = torch.utils.data.DataLoader(order[:cut], batch_size=32, shuffle=True)
    first_epoch = []
    with torch.no_grad():
        for indices in training:
            x = features[indices]
            n, c, t, v, hands = x.shape
            model.data_bn(x.permute(0, 4, 3, 1, 2).reshape(n * hands, v * c, t))
            first_epoch.extend(indices.tolist())

    bn = model.data_bn
    torch.testing.assert_close(bn.num_batches_tracked.cpu(), state["data_bn.num_batches_tracked"])
    saved_mean = state["data_bn.running_mean"]
    saved_std = state["data_bn.running_var"].sqrt()
    replayed_mean, replayed_std = bn.running_mean.cpu(), bn.running_var.cpu().sqrt()
    # CPU and GPU differ in summation order. Check all channels on their original scales.
    torch.testing.assert_close(replayed_mean, saved_mean, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(replayed_std, saved_std, rtol=2e-6, atol=2e-6)
    print(f"First-epoch replay: {len(first_epoch)} observations, {int(bn.num_batches_tracked)} "
          f"batches; maximum absolute errors in channel means "
          f"{(replayed_mean - saved_mean).abs().max().item():.8g} and standard deviations "
          f"{(replayed_std - saved_std).abs().max().item():.8g}.")
    saved_variance = state["data_bn.running_var"]
    print(f"Bitwise equality: means={torch.equal(replayed_mean, saved_mean)}, "
          f"variances={torch.equal(bn.running_var.cpu(), saved_variance)}.")
    # Weights on absent edges start at one and have identically zero gradient.
    # Under AdamW, their shared value therefore directly fingerprints weight decay.
    absent = state["A"] == 0
    unused = torch.cat([state[f"edge_importance.{i}"][absent] for i in range(4)])
    if not torch.all(unused == unused[0]):
        raise ValueError("The inactive edge weights should have identical weight decay")
    ulp = 1.0 - np.nextafter(np.float32(1), np.float32(0), dtype=np.float32).item()
    print(f"All {len(unused)} masked edge weights are {unused[0].item():.12f}, "
          f"{(1-unused[0].item()) / ulp:.0f} float32 steps below one.")
    correlations = []
    for name, parameter in model.named_parameters():
        if name.endswith("weight") and parameter.ndim == 4 and name.startswith("st_gcn_networks"):
            initial_weight = parameter.detach().cpu().numpy().ravel()
            correlations.append(np.corrcoef(initial_weight, state[name].numpy().ravel())[0, 1])
    print("Initial versus archived kernel correlations (spatial then temporal per block): "
          + ", ".join(f"{value:.3f}" for value in correlations))
    if sorted(first_epoch) != sorted(order[:cut].tolist()):
        raise ValueError("Replayed epoch does not cover its training partition exactly once")
    return order.tolist(), first_epoch


def write_reconstructed_manifest(path, keys, order, first_epoch):
    """Write a row per archive item with partition, hand-swapped counterpart and batch position."""
    cut = len(first_epoch)
    partition_position = np.argsort(order)
    epoch_position = {archive_index: pos for pos, archive_index in enumerate(first_epoch)}
    with path.open("w", newline="", encoding="utf-8") as stream:
        rows = csv.writer(stream, lineterminator="\n")
        rows.writerow(["archive_index", "record_key", "permutation_index", "reconstructed_partition",
                       "counterpart_archive_index", "first_epoch_position", "first_epoch_batch"])
        for archive_index, key in enumerate(keys):
            perm_index = partition_position[archive_index]
            counterpart = (archive_index + len(keys) // 2) % len(keys)
            epoch_index = epoch_position.get(archive_index)
            rows.writerow([archive_index, key, perm_index, "train" if perm_index < cut else "test",
                           counterpart, epoch_index, None if epoch_index is None else epoch_index // 32])
    print(f"Wrote {len(keys)} reconstructed assignments to {path}. All indices are zero based.")


def refit_historical(features, keys, state, epochs, rate_multiplier, shuffle_validation):
    """Fit the shared-seed configuration with full-precision targets and first-epoch input statistics."""
    # Load the archived tensor targets at their saved precision and align them by
    # the trajectory dictionary order used by evaluate_label_refinement.load_windows.
    with ZipFile(DATA / "data_st_gcn.zip") as archive:
        trajectories = read_dictionary(archive, "time_series/traj_time_score_dict")
    score_keys = [f"{trial}_seg_{i}" for trial, values in trajectories.items()
                  for i in range(1, len(values["scores"]) + 1)]
    scores = dict(zip(score_keys, load_label_windows()[1], strict=True))
    targets = torch.as_tensor([scores[key.removesuffix("_aug")] for key in keys],
                              device=features.device, dtype=features.dtype)
    order, model = historical_order_and_model(features, state)
    cut = int(0.8 * len(order))
    training = torch.utils.data.DataLoader(order[:cut], batch_size=32, shuffle=True)
    validation = torch.utils.data.DataLoader(order[cut:], batch_size=32, shuffle=shuffle_validation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    print(f"Historical refit candidate: shared seed 42, first-epoch BN, "
          f"shuffled validation={shuffle_validation}, learning rate factor at epoch 101 "
          f"{rate_multiplier}, {epochs} epochs.", flush=True)
    for epoch in range(epochs):
        if epoch == 100:
            for group in optimizer.param_groups:
                group["lr"] *= rate_multiplier
        model.train()
        # This candidate retains exactly one epoch of ordinary BN updates,
        # as found in the checkpoint. Gradients still reach its affine weights.
        if epoch > 0:
            model.data_bn.eval()
        for batch in training:
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(features[batch]), targets[batch])
            loss.backward()
            optimizer.step()
        # The validation iterator consumes a CPU base seed every epoch. If
        # shuffled, its sampler takes a further draw from the same generator.
        model.eval()
        validation_sse = torch.zeros((), device=features.device)
        with torch.inference_mode():
            for batch in validation:
                validation_sse += F.mse_loss(model(features[batch]), targets[batch], reduction="sum")
        if epoch == 0 or (epoch + 1) % 25 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, test MSE "
                  f"{validation_sse.item() / (len(keys) - cut):.7f}", flush=True)
    unused = model.edge_importance[0].detach().cpu()[state["A"] == 0]
    archived_unused = state["edge_importance.0"][state["A"] == 0]
    print(f"Inactive edge weight after refitting: {unused[0].item():.12f} "
          f"(archived {archived_unused[0].item():.12f}).")
    preds = predict(model, features, 32)
    target = targets.cpu().numpy()
    for part, index in (("train", order[:cut]), ("test", order[cut:])):
        print(f"Fresh historical reconstruction, {part}: MSE "
              f"{mean_squared_error(target[index], preds[index]):.7f}, "
              f"{metrics(target[index], preds[index])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-only", action="store_true")
    parser.add_argument("--split-diagnostics", action="store_true",
                        help="compare checkpoint residuals for candidate historical partitions")
    refit = parser.add_mutually_exclusive_group()
    refit.add_argument("--mixed-refit", action="store_true",
                       help="refit only with the candidate PyTorch split of all augmented records")
    refit.add_argument("--fold-targets", action="store_true",
                        help="fit trajectory-derived targets from each training fold instead of archive targets")
    parser.add_argument("--reconstructed-manifest", type=Path, metavar="CSV",
                        help="verify the first-epoch BN fingerprint and export inferred split indices")
    refit.add_argument("--historical-refit", action="store_true",
                       help="refit with shared seed-42 initialization, first-epoch BN and full-precision targets")
    parser.add_argument("--historical-rate-multiplier", type=float, default=0.5,
                        help="factor applied after epoch 100 of the historical refit (default: 0.5)")
    parser.add_argument("--historical-ordered-validation", action="store_true",
                        help="use an unshuffled validation iterator in the historical refit")
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1:
        parser.error("epochs and batch size must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    windows, targets, trials, operators, intervals = load_windows()
    features = torch.as_tensor(np.stack(list(windows.values())), dtype=torch.float32, device=args.device)
    state = load_checkpoint()
    if args.reconstructed_manifest:
        order, first_epoch = normalization_replay(features, state)
        write_reconstructed_manifest(args.reconstructed_manifest, list(windows), order, first_epoch)
    if args.historical_refit:
        if args.batch_size != 32:
            parser.error("the reconstructed training setup uses a batch size of 32")
        if not 0 < args.historical_rate_multiplier <= 1:
            parser.error("the historical learning-rate multiplier must be in (0, 1]")
        refit_historical(features, list(windows), state, args.epochs,
                         args.historical_rate_multiplier, not args.historical_ordered_validation)
        return
    model = GloveSTGCN(state["A"].clone())
    model.load_state_dict(state, strict=True)
    model.to(args.device)
    pred = predict(model, features[:len(targets)], args.batch_size)
    print(f"Archived checkpoint, reconstructed forward, all {len(targets)} original "
          f"windows (pooled across partitions): {metrics(targets, pred)}", flush=True)
    if args.split_diagnostics:
        for key in list(windows)[:len(targets)]:
            if not np.array_equal(windows[key][..., ::-1], windows[key + "_aug"]):
                raise ValueError(f"Paired augmentation is not a hand swap for {key}")
        swapped_pred = predict(model, features[len(targets):], args.batch_size)
        print(f"All {len(targets)} augmentations are exact hand swaps; maximum absolute "
              f"paired prediction difference: {np.max(np.abs(pred - swapped_pred)):.8g}.")
        checkpoint_splits(np.r_[pred, swapped_pred], targets, trials, operators, intervals)
    if args.checkpoint_only:
        return
    ids = np.arange(len(targets))
    by_operator = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    folds = {
        "window": train_test_split(ids, test_size=0.2, random_state=SEED),
        "operator": next(by_operator.split(ids, groups=operators)),
    }
    print(f"Using {torch.__version__}, {args.device}, seed {SEED}, "
          f"batch size {args.batch_size}, {args.epochs} epochs.", flush=True)
    if args.mixed_refit:
        order = partition_order(len(features), "torch", SEED)
        cut = int(0.8 * len(order))
        fit_fold("mixed archive-order", order[:cut], order[cut:], features, targets, state["A"], args)
        return
    if args.fold_targets:
        with (DATA / "phantom_trials.csv").open(newline="") as source:
            expertise = {row["trial_id"]: row["expertise"] for row in csv.DictReader(source)}
        experience = np.array([float(expertise[t] == "expert") for t in trials])
        with ZipFile(DATA / "data_st_gcn.zip") as archive:
            trajectory = read_dictionary(archive, "processed_data/features_segment_dic")
        trajectory_features = np.stack([trajectory[key] for key in list(windows)[:len(targets)]])
        print("Generating new scores for each fold from training-only experience labels, "
              "logistic regression and training probability percentiles.", flush=True)
    for label, (train, test) in folds.items():
        print(f"{label}: {len(set(trials[test]))} test trials, "
              f"test operators {', '.join(sorted(set(operators[test])))}", flush=True)
        truth = targets
        if args.fold_targets:
            truth = training_fold_scores(trajectory_features, experience, train)
            print(f"{label}: test target MAE versus rounded archived targets "
                  f"{mean_absolute_error(targets[test], truth[test]):.5f}", flush=True)
        fit_fold(label, np.r_[train, train + len(targets)], test, features, truth, state["A"], args)


if __name__ == "__main__":
    main()
