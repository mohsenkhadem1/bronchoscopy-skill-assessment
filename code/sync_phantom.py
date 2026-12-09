"""Synchronise the released phantom CSV triplets to the electromagnetic tracker clock.

Input timestamps are milliseconds. Output time_s is relative to the first valid
shared sample. The raw tracker quaternion is stored in x,y,z,w order and kept
in that order in the NPZ. Glove wrist quaternions are unit-normalised before
and after interpolation; the remaining 20 glove channels are interpolated linearly.
"""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def read_numeric_csv(path: Path, columns: int) -> np.ndarray:
    """Read a headerless numeric stream and verify its schema and increasing millisecond clock."""
    with path.open(newline="") as handle:
        values = np.asarray([[float(value) for value in row] for row in csv.reader(handle)])
    if values.ndim != 2 or values.shape[1] != columns:
        raise ValueError(f"Expected {columns} columns in {path}, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite value found in {path}")
    if np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError(f"Timestamps are not strictly increasing in {path}")
    return values


def _interpolate_glove(source: np.ndarray, target_ms: np.ndarray) -> np.ndarray:
    """Interpolate wrist orientation and finger channels on the shared tracker timestamps."""
    # q and -q encode the same wrist rotation. Align adjacent samples on the
    # same hemisphere before normalized linear interpolation.
    wrist = source[:, 1:5]
    norm = np.linalg.norm(wrist, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("Glove stream contains an undefined wrist quaternion")
    wrist = wrist / norm
    flip = np.sum(wrist[1:] * wrist[:-1], axis=1) < 0
    wrist[1:] *= np.cumprod(np.where(flip, -1, 1))[:, None]
    channels = np.column_stack((wrist, source[:, 5:]))
    synced = np.column_stack([np.interp(target_ms, source[:, 0], col) for col in channels.T])
    synced[:, :4] /= np.linalg.norm(synced[:, :4], axis=1, keepdims=True)
    return synced.astype(np.float32)


def prepare_trial(emt_path: Path, left_path: Path, right_path: Path, output_path: Path) -> dict[str, float | int]:
    """Synchronise both gloves to valid tip samples and return per-trial quality measures."""
    emt = read_numeric_csv(emt_path, 8)
    left = read_numeric_csv(left_path, 25)
    right = read_numeric_csv(right_path, 25)

    quaternion_norm = np.linalg.norm(emt[:, 4:8], axis=1)
    emt_valid = (
        (np.max(np.abs(emt[:, 1:4]), axis=1) < 1e6)
        & (np.max(np.abs(emt[:, 4:8]), axis=1) < 2.0)
        & (quaternion_norm > 0.5)
        & (quaternion_norm < 1.5)
    )
    overlap_start = max(emt[0, 0], left[0, 0], right[0, 0])
    overlap_end = min(emt[-1, 0], left[-1, 0], right[-1, 0])
    keep = (emt[:, 0] >= overlap_start) & (emt[:, 0] <= overlap_end) & emt_valid
    synced_emt = emt[keep]
    if len(synced_emt) < 2:
        raise ValueError(f"Insufficient synchronized samples in {output_path.stem}")

    # An invalid sample occupies the interval up to the next timestamp.
    # Estimate that interval by the median sampling period for a trailing run.
    timestamps = emt[:, 0]
    edges = np.flatnonzero(np.diff(np.r_[False, ~emt_valid, False]))
    boundaries = np.append(timestamps, timestamps[-1] + np.median(np.diff(timestamps)))
    dropout_ms = boundaries[edges[1::2]] - boundaries[edges[::2]]

    arrays = dict(
        time_s=((synced_emt[:, 0] - synced_emt[0, 0]) / 1000.0).astype(np.float32),
        glove_left=_interpolate_glove(left, synced_emt[:, 0]),
        glove_right=_interpolate_glove(right, synced_emt[:, 0]),
        emt_position=synced_emt[:, 1:4].astype(np.float32),
        emt_quaternion=synced_emt[:, 4:8].astype(np.float32),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(temporary, **arrays)
            temporary.close()
            temporary_path.replace(output_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return {
        "emt_rows_raw": len(emt),
        "emt_invalid_rows": int(np.sum(~emt_valid)),
        "emt_dropout_fraction": float(np.mean(~emt_valid)),
        "emt_longest_dropout_s": float(np.max(dropout_ms, initial=0) / 1000.0),
        "samples_synced": len(synced_emt),
        "sensor_duration_s": float((synced_emt[-1, 0] - synced_emt[0, 0]) / 1000.0),
        "max_stream_start_skew_ms": float(max(emt[0, 0], left[0, 0], right[0, 0]) - min(emt[0, 0], left[0, 0], right[0, 0])),
        "max_stream_end_skew_ms": float(max(emt[-1, 0], left[-1, 0], right[-1, 0]) - min(emt[-1, 0], left[-1, 0], right[-1, 0])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory for synchronized NPZ files")
    args = parser.parse_args()

    with (DATA / "phantom_trials.csv").open(newline="", encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if row["emt_csv"]]

    summaries = []
    with ZipFile(DATA / "phantom_raw_sensors.zip") as archive, TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        emt, left, right = (tmp / name for name in ("emt.csv", "left.csv", "right.csv"))
        for row in rows:
            for file, key in zip((emt, left, right), ("emt_csv", "left_glove_csv", "right_glove_csv")):
                file.write_bytes(archive.read(row[key]))

            quality = prepare_trial(emt, left, right, args.output_dir / f"{row['trial_id']}.npz")
            summaries.append({"trial_id": row["trial_id"], **quality})
    with (args.output_dir / "quality.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Synchronized {len(rows)} phantom trials.")


if __name__ == "__main__":
    main()
