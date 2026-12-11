"""Rebuild the six clinical score series from the access-controlled bilateral glove CSVs."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from evaluate_clinical import ARCHIVE, PREDICTIONS_SHA256, STUDY
from evaluate_stgcn_splits import GloveSTGCN, predict
from verify_checkpoint import load_checkpoint

P3 = "clinician2-patient3"
P2 = "clinician2-patient2"


def read_streams(archive_path):
    """Locate the verified acquisitions by content, regardless of case or path spelling."""
    with (STUDY / "data/clinical_glove_sources.csv").open() as stream:
        pairs = {row["case"]: (row["left_sha256"], row["right_sha256"])
                 for row in csv.DictReader(stream)}
    wanted = {digest for pair in pairs.values() for digest in pair}
    arrays = {}
    with ZipFile(archive_path) as archive:
        for name in archive.namelist():
            if name.lower().endswith(("-left.csv", "-right.csv")):
                content = archive.read(name)
                digest = sha256(content).hexdigest()
                if digest in wanted:
                    arrays[digest] = np.loadtxt(BytesIO(content), delimiter=",")
    if wanted != arrays.keys():
        raise ValueError("The archive is missing one or more verified glove streams.")
    return {case: tuple(arrays[key] for key in pair) for case, pair in pairs.items()}


def saved_predictions():
    """Read the original dictionaries only after verifying their combined digest."""
    with ZipFile(ARCHIVE) as archive:
        paths = sorted(n for n in archive.namelist() if n.endswith("-predictions.npy"))
        members = [archive.read(n) for n in paths]
    if sha256(b"".join(members)).hexdigest() != PREDICTIONS_SHA256:
        raise ValueError("Unexpected archived prediction dictionaries.")
    return {Path(n).name.removesuffix("-predictions.npy"): np.load(BytesIO(blob), allow_pickle=True).item()
            for n, blob in zip(paths, members)}


def encode_hand(rows, starts):
    """Differentiate angles within each 49-frame window at the study rate of 16 Hz."""
    frames = rows[starts[:, None] + np.arange(49)]
    lo = np.maximum(np.arange(49) - 1, 0)
    hi = np.minimum(np.arange(49) + 1, 48)
    # Central body-frame rotation differences, one-sided at each window boundary.
    # Preserve the recorded quaternion signs, as in the checkpoint's training inputs.
    before = Rotation.from_quat(frames[:, lo, 1:5].reshape(-1, 4))
    after = Rotation.from_quat(frames[:, hi, 1:5].reshape(-1, 4))
    delta = (before.inv() * after).as_quat(canonical=False)
    magnitude = np.linalg.norm(delta[:, :3], axis=1)
    angle = np.degrees(2 * np.arctan2(magnitude, delta[:, 3]))
    scale = np.divide(angle, magnitude, out=np.zeros_like(angle), where=magnitude > 0)
    wrist = (delta[:, :3] * scale[:, None]).reshape(-1, 49, 3) * (16 / (hi - lo))[None, :, None]
    features = np.zeros((len(starts), 3, 49, 16), dtype=np.float32)
    features[:, :, :, 0] = wrist.transpose(0, 2, 1)
    fingers = np.gradient(frames[:, :, 5:25], axis=1) * 16
    for finger in range(5):
        base = 1 + 3 * finger
        features[:, 0, :, base] = fingers[:, :, 4 * finger]
        features[:, 2, :, base:base + 3] = fingers[:, :, 4 * finger + 1:4 * finger + 4]
    return features


def archived_starts(clock, windows):
    """Match both millisecond endpoints in original row order, including clock irregularities."""
    indexes = {}
    for index, pair in enumerate(zip(clock[:-48], clock[48:])):
        indexes.setdefault(pair, []).append(index)
    hits = [indexes.get(tuple(pair), []) for pair in windows]
    if any(len(candidates) != 1 for candidates in hits):
        raise ValueError("Each saved window must identify exactly one 49-frame span.")
    return np.array([candidates[0] for candidates in hits])


def replay(raw_archive):
    """Verify five control cases and the misassigned series before returning clinical inputs."""
    raw = read_streams(raw_archive)
    old = saved_predictions()
    if raw.keys() != old.keys():
        raise ValueError("Clinical IDs differ between the raw manifest and archived predictions.")
    state = load_checkpoint()
    model = GloveSTGCN(state["A"])
    model.load_state_dict(state)
    results = {}
    for case, record in old.items():
        windows = np.rint(np.asarray(record["time_windows"]) * 1000).astype(int)
        original = raw[P2 if case == P3 else case]
        starts = [archived_starts(hand[:, 0], windows) for hand in original]
        inputs = torch.from_numpy(np.stack([encode_hand(hand, idx) for hand, idx in zip(original, starts)], -1))
        scores = predict(model, inputs, 16)
        if np.max(np.abs(scores - np.asarray(record["scores"]))) > 0.0000502:
            raise ValueError(f"{case} failed the archived four-decimal score replay.")
        if case == P3:
            # The 124 reviewed positions end at seconds 282..364 and 500..540.
            # Both old streams reproduce the strict upper bound independently.
            ends = np.r_[282:365, 500:541] * 1000
            for hand, idx in zip(original, starts):
                if not np.array_equal(hand[:, 0].searchsorted(ends) - 1, idx + 48):
                    raise ValueError("The original C2-P3 grid differs from the reviewed positions.")
            left, right = raw[case]
            clock = left[:, 0]
            if not np.array_equal(clock, right[:, 0]) or np.any(np.diff(clock) <= 0):
                raise ValueError("C2-P3 requires a shared increasing bilateral clock.")
            last = clock.searchsorted(ends) - 1
            first = last - 48
            if first.min() < 0 or ends[-1] > clock[-1] or np.any(ends - clock[last] > 65):
                raise ValueError("C2-P3 glove coverage is insufficient for the reviewed positions.")
            windows = np.column_stack((clock[first], clock[last])).astype(int)
            inputs = torch.from_numpy(np.stack([encode_hand(hand, first) for hand in (left, right)], -1))
            scores = predict(model, inputs, 16)
        else:
            scores = record["scores"]
        results[case] = (windows, inputs, scores)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local restricted ZIP containing the clinical gloves.")
    parser.add_argument("output", type=Path, help="Destination for case IDs, window endpoints and scores.")
    parser.add_argument("--window-directory", type=Path, help="Export the preprocessed case tensors as numeric NPZ files.")
    args = parser.parse_args()
    if args.window_directory:
        args.window_directory.mkdir(parents=True, exist_ok=True)
    results = replay(args.archive)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "start_ms", "end_ms", "score"])
        for case, (windows, inputs, scores) in results.items():
            if args.window_directory:
                short_id = case.replace("clinician", "C").replace("patient", "P")
                np.savez_compressed(args.window_directory / f"{short_id}.npz",
                                    bounds_ms=windows.astype(np.int64), features=inputs.numpy())
            for (start, end), score in zip(windows, scores):
                writer.writerow((case, start, end, f"{score:.4f}"))


if __name__ == "__main__":
    main()
