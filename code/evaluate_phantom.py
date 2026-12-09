"""Check archived phantom scores and compare positional references on the same windows."""

import csv
import io
import pickle
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation


DATA = Path(__file__).resolve().parents[1] / "data"
# Odd numbers of frames centred on each observation at the study's 16 Hz.
SMOOTHING_LENGTHS = (9, 17, 25)


class NumpyArchiveReader(pickle.Unpickler):
    """These legacy NumPy dictionaries only require array, dtype and scalar constructors."""

    def find_class(self, module, name):
        if module == "numpy" and name in {"ndarray", "dtype"}:
            return super().find_class(module, name)
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {"_reconstruct", "scalar"}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected constructor in phantom archive: {module}.{name}")


def read_dictionary(archive, member):
    """Read a named scalar NumPy dictionary with the restricted archive reader."""
    stream = io.BytesIO(archive.read("data_st_gcn/" + member + ".npy"))
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError(f"Unexpected NumPy version for {member}")
    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    if shape != () or not dtype.hasobject:
        raise ValueError(f"Expected a scalar object array for {member}")
    return NumpyArchiveReader(stream).load().item()


def positional_mse(position, reference):
    """Mean squared Euclidean tip distance in square millimetres over aligned frames."""
    return np.sum((position - reference) ** 2, axis=1).mean()


def heading_deviation(observed_quat, reference_quat):
    """Time-average the angle in degrees between aligned tip axes."""
    # The stored segment poses use w,x,y,z. Rotate the local heading (z-axis)
    # and trapezoidally average the angles over the 48 sample intervals.
    observed = Rotation.from_quat(observed_quat[:, [1, 2, 3, 0]]).as_matrix()[:, :, 2]
    reference = Rotation.from_quat(reference_quat[:, [1, 2, 3, 0]]).as_matrix()[:, :, 2]
    cos_angle = np.sum(observed * reference, axis=1)
    angles = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
    return np.mean((angles[1:] + angles[:-1]) * 0.5)


def excess_turn(position):
    """Sum turning beyond a right angle for eligible four-frame displacements, in radians."""
    # At 16 Hz, consecutive four-frame displacements span about 0.25 s.
    disp = np.diff(position[::4], axis=0)
    lengths = np.linalg.norm(disp, axis=1)
    keep = (lengths[:-1] >= 0.5) & (lengths[1:] >= 0.5)
    dot = np.sum(disp[:-1][keep] * disp[1:][keep], axis=1)
    cosine = dot / (lengths[:-1][keep] * lengths[1:][keep])
    turns = np.arccos(np.clip(cosine, -1, 1))
    return np.maximum(turns - np.pi / 2, 0).sum()


def backward_runs(position):
    """Count retreats exceeding 1 mm along the measured window's start-to-end chord."""
    chord = position[-1] - position[0]
    length = np.linalg.norm(chord)
    if length == 0:
        raise ValueError("The measured start and end coincide; the forward direction is undefined")
    progress = (position - position[0]) @ (chord / length)
    # A 0.001 mm deadband reproduces the archive. The original tolerance is unknown.
    decreasing = np.diff(progress) < -0.001
    boundaries = np.flatnonzero(np.diff(np.r_[False, decreasing, False]))
    retreats = progress[boundaries[::2]] - progress[boundaries[1::2]]
    return np.count_nonzero(retreats > 1.0)


def operator_auc(experts, novices):
    """Rank expert and novice operator medians; smaller deviations predict experience."""
    # A smaller reference deviation predicts expert status. Give ties half credit.
    differences = novices[None, :] - experts[:, None]
    return np.mean((differences > 0) + 0.5 * (differences == 0))


def main():
    with (DATA / "phantom_trials.csv").open(newline="") as source:
        manifest = {row["trial_id"]: row for row in csv.DictReader(source)}
    with ZipFile(DATA / "data_st_gcn.zip") as archive:
        scores = read_dictionary(archive, "time_series/traj_time_score_dict")
        segments = read_dictionary(archive, "processed_data/traj_features_segment_dic")
    if set(scores) != set(manifest):
        raise ValueError("Score and manifest trial IDs differ")

    by_operator = defaultdict(list)
    used = set()
    max_residual = np.zeros(4)
    for trial_id, trial in scores.items():
        row = manifest[trial_id]
        for i, (score, window) in enumerate(zip(trial["scores"], trial["time_windows"], strict=True), 1):
            key = f"{trial_id}_seg_{i}"
            segment = segments[key]
            used.add(key)
            if not np.allclose(window, segment["time_window"]):
                raise ValueError(f"Timestamp mismatch for {key}")
            trajectory, mppi = segment["traj_segment"], segment["mppi_segment"]
            if trajectory.shape != (49, 8) or mppi.shape != (49, 7):
                raise ValueError(f"Unexpected segment dimensions for {key}")
            observed, reference = trajectory[:, 1:4], mppi[:, :3]
            mppi_error = positional_mse(observed, reference)
            measured = [mppi_error, heading_deviation(trajectory[:, 4:], mppi[:, 3:]),
                        excess_turn(observed), backward_runs(observed)]
            difference = np.abs(np.asarray(measured) - segment["features"])
            # Angle calculations near zero are sensitive to rounding before arccos.
            if not np.all(difference <= [1e-10, 1e-6, 1e-9, 0]):
                raise ValueError(f"Stored features disagree for {key}: absolute differences {difference}")
            max_residual = np.maximum(max_residual, difference)
            smooth_errors = []
            for length in SMOOTHING_LENGTHS:
                smooth = savgol_filter(observed, length, polyorder=3, axis=0, mode="interp")
                smooth_errors.append(positional_mse(observed, smooth))
            by_operator[(row["expertise"], row["operator"])].append([score, mppi_error, *smooth_errors])
    if used != set(segments):
        raise ValueError("Unmatched trajectory windows")

    print(f"{len(scores)} trials, {len(used)} original windows. Maximum absolute discrepancies: "
          f"F1 {max_residual[0]:.3g} mm^2, F2 {max_residual[1]:.3g} degrees, "
          f"F3 {max_residual[2]:.3g} radians, F4 {max_residual[3]:.0f} runs")
    print("Operator   Windows   Q1 score   Median   Q3 score")
    references = defaultdict(list)
    for (group, operator), rows in sorted(by_operator.items()):
        values = np.asarray(rows)
        q1, median, q3 = np.quantile(values[:, 0], [0.25, 0.5, 0.75])
        print(f"{operator:<10} {len(rows):>7}   {q1:>8.4f} {median:>8.4f}   {q3:>8.4f}")
        references[group].append(np.median(values[:, 1:], axis=0))
    print("Reference    Operator-level AUC against experience (F1 alone)")
    expert, novice = np.array(references["expert"]), np.array(references["novice"])
    labels = ["MPPI", *(f"SG-{n}" for n in SMOOTHING_LENGTHS)]
    for i, label in enumerate(labels):
        print(f"{label:<12} {operator_auc(expert[:, i], novice[:, i]):.3f}")


if __name__ == "__main__":
    main()
