"""Exploratory clinician-held-out ST-GCN fitted directly to expert midpoint labels."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from torch.nn import functional as F

from clinical_windows import load_windows
from evaluate_clinical import load_cases
from evaluate_stgcn_splits import GloveSTGCN, predict
from replay_clinical_gloves import replay
from verify_checkpoint import load_checkpoint


def fit_predict(inputs, labels, train, device, adjacency):
    """Start each fold with fresh weights and balance classes using training counts only."""
    torch.manual_seed(42)
    model = GloveSTGCN(adjacency.clone()).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    features = inputs[train].to(device)
    targets = labels[train].to(device)
    weights = len(targets) / (2 * torch.bincount(targets.long(), minlength=2))
    generator = torch.Generator().manual_seed(42)
    model.train()
    for _ in range(15):
        for batch in torch.randperm(len(targets), generator=generator).split(32):
            predictions = model(features[batch])
            loss = F.binary_cross_entropy(predictions, targets[batch], weight=weights[targets[batch].long()])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return predict(model, inputs[~train].to(device), 32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="Optional restricted source ZIP instead of the published windows.")
    parser.add_argument("output", type=Path, help="Write held-out window scores as CSV.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    raw = replay(args.archive) if args.archive else load_windows()
    cases = load_cases("midpoint")

    inputs, labels, records, operators = [], [], [], []
    for name, case in cases.items():
        windows, features, _ = raw[name]
        times = windows.mean(axis=1) / 1000
        idx = np.searchsorted(windows.sum(axis=1), np.rint(case.timestamps * 2000).astype(int))
        np.testing.assert_allclose(times[idx], case.timestamps, atol=1e-10, rtol=0)
        inputs.append(features[idx])
        labels.append(case.expert_good)
        records.extend((name, start, end) for start, end in windows[idx])
        operators.extend([name.split("-")[0]] * len(idx))
    inputs = torch.cat(inputs)
    targets = torch.from_numpy(np.concatenate(labels).astype(np.float32))
    operators = np.array(operators)
    output = np.empty(len(targets))
    # Only the fixed anatomical adjacency is taken from the phantom checkpoint.
    adjacency = load_checkpoint()["A"]
    for operator in np.unique(operators):
        train = operators != operator
        output[~train] = fit_predict(inputs, targets, train, args.device, adjacency)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "start_ms", "end_ms", "expert_good", "predicted_good_score"])
        for record, label, probability in zip(records, targets.tolist(), output):
            writer.writerow([*record, int(label), f"{probability:.8f}"])
    error = targets.numpy() == 0
    detected = output < 0.5
    print("Held-out error confusion matrix [TN, FP; FN, TP]:", confusion_matrix(error, detected).tolist())
    print(f"Balanced accuracy {balanced_accuracy_score(error, detected):.3f}, AUROC {roc_auc_score(error, -output):.3f}")


if __name__ == "__main__":
    main()
