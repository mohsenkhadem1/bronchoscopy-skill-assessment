"""Load the published bilateral glove windows and replay the clinical checkpoint."""
import csv
from pathlib import Path

import numpy as np
import torch

from evaluate_clinical import STUDY
from evaluate_stgcn_splits import GloveSTGCN, predict
from verify_checkpoint import load_checkpoint


def load_windows():
    """Verify the case and time keys before pairing a tensor with a clinical score."""
    expected = {}
    with (STUDY / "data/clinical_window_scores.csv").open() as stream:
        for row in csv.DictReader(stream):
            expected.setdefault(row["case"], []).append(
                (int(row["start_ms"]), int(row["end_ms"]), float(row["score"])))
    directory = STUDY / "data/clinical"
    windows = {}
    for case, rows in expected.items():
        code = case.replace("clinician", "C").replace("patient", "P")
        with np.load(directory / f"{code}.npz", allow_pickle=False) as archive:
            bounds, features = archive["bounds_ms"], archive["features"]
        timestamps = np.array([row[:2] for row in rows], dtype=np.int64)
        np.testing.assert_array_equal(bounds, timestamps)
        if (features.dtype != np.float32 or features.shape != (len(rows), 3, 49, 16, 2)
                or not np.isfinite(features).all()):
            raise ValueError(f"Invalid glove features for {case}.")
        windows[case] = (bounds, torch.from_numpy(features), np.array([row[2] for row in rows]))
    return windows


def main():
    state = load_checkpoint()
    model = GloveSTGCN(state["A"])
    model.load_state_dict(state)
    for case, (_, inputs, reference) in load_windows().items():
        scores = predict(model, inputs, 16)
        # The distributed CSV stores four decimal places; allow half a unit plus float32 noise.
        np.testing.assert_allclose(scores, reference, atol=0.0000502, rtol=0)
        print(f"{case}: {len(scores)} windows, maximum absolute score difference "
              f"{np.max(np.abs(scores - reference)):.8f}")


if __name__ == "__main__":
    main()
