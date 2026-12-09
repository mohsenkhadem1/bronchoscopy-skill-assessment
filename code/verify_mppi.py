"""Replay stored reference poses from their controls and describe observed phantom motion.

Run with NumPy 2.x. The verification uses the released control sequences directly.
It checks the kinematics independently of the optimisation that selected those controls.
"""

import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "data_st_gcn.zip"
ARCHIVE_SHA256 = "93f1a16137de369d20bcb879ec7d80e210769ff969bbf4281db7b45ac45f3c37"
STEP_SECONDS = 0.06  # Table I of the manuscript
TRAJ_SUFFIX = "_optimal_traj.npy"


def insertion_axis(quaternion):
    """World direction of body z for scalar-first, body-to-world quaternions."""
    w, x, y, z = (quaternion / np.linalg.norm(quaternion, axis=1, keepdims=True)).T
    return np.column_stack(
        (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
    )


def derivative(state, control):
    """State is [position, qw, qx, qy, qz]. Controls are insertion, bend and roll."""
    v, bend, roll = control.T
    q = state[:, 3:]
    w, x, y, z = q.T
    # qdot = 0.5 * q (Hamilton product) [0, bend, 0, roll].
    dq = 0.5 * np.column_stack(
        (
            -x * bend - z * roll,
            w * bend + y * roll,
            z * bend - x * roll,
            w * roll - y * bend,
        )
    )
    return np.column_stack((v[:, None] * insertion_axis(q), dq))


def replay_steps(state, control, dt):
    """One independent fourth-order Runge--Kutta step from every supplied state."""
    k1 = derivative(state, control)
    k2 = derivative(state + dt * k1 / 2, control)
    k3 = derivative(state + dt * k2 / 2, control)
    k4 = derivative(state + dt * k3, control)
    result = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    result[:, 3:] /= np.linalg.norm(result[:, 3:], axis=1, keepdims=True)
    return result


def verify():
    # The original NumPy object files contain pickled dictionaries. Verify the exact
    # release bytes before loading any object from the archive.
    data = DATA.read_bytes()
    if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Study archive differs from the release used for this replay")
    steps = observations = trials = 0
    endpoints = within_tolerance = first_entries = 0
    max_position_error = max_rotation_error = 0.0
    limits = np.zeros(3)
    transverse_by_group = {"Expert": [], "Novice": []}
    with ZipFile(io.BytesIO(data)) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(TRAJ_SUFFIX)):
            prefix = name.removesuffix(TRAJ_SUFFIX)
            segments = {}
            for kind in ("optimal_traj", "optimal_input", "traj_seg", "turning_idx"):
                with archive.open(f"{prefix}_{kind}.npy") as f:
                    segments[kind] = np.load(f, allow_pickle=True).item()
            poses = segments["optimal_traj"]
            if (
                not poses
                or poses.keys() != segments["optimal_input"].keys()
                or poses.keys() != segments["traj_seg"].keys()
                or poses.keys() != segments["turning_idx"].keys()
            ):
                raise ValueError(f"{name}: missing segment pairs")
            transverse_length = observed_length = 0.0
            for key, pose in poses.items():
                control = segments["optimal_input"][key]
                measured = segments["traj_seg"][key]
                if pose.shape != (len(control) + 1, 7) or control.shape != (
                    len(control),
                    3,
                ):
                    raise ValueError(f"{name}: incompatible pose and control shapes")
                np.testing.assert_array_equal(pose[0], measured[0, 1:])
                np.testing.assert_allclose(
                    np.linalg.norm(pose[:, 3:], axis=1), 1, atol=1e-12, rtol=0
                )
                # The archive identifies interval boundaries but omits target positions.
                # Test whether a measured point was first reached within 3 mm at each end.
                boundaries = segments["turning_idx"][key]
                if (boundaries[0] != 0 or boundaries[-1] != len(control)
                        or np.any(np.diff(boundaries) <= 0)):
                    raise ValueError(f"{name}: invalid waypoint interval indices")
                for start, end in zip(boundaries[:-1], boundaries[1:]):
                    interval = pose[start:end + 1, :3]
                    distances = np.linalg.norm(interval[:, None] - measured[:, 1:4], axis=2)
                    near = distances[-1] <= 3
                    within_tolerance += int(near.any())
                    first_entries += int((near & (distances[:-1].min(axis=0) > 3)).any())
                    endpoints += 1
                expected = replay_steps(pose[:-1], control, STEP_SECONDS)
                dp = np.linalg.norm(expected[:, :3] - pose[1:, :3], axis=1)
                a, b = expected[:, 3:], pose[1:, 3:]
                # q and -q represent the same rotation. Chord length avoids the
                # loss of precision from arccos(dot) for nearly equal unit vectors.
                chord = np.minimum(
                    np.linalg.norm(a - b, axis=1), np.linalg.norm(a + b, axis=1)
                )
                angle = 4 * np.arcsin(chord / 2)
                if not np.all(dp < 1e-8) or not np.all(angle < 1e-10):
                    raise ValueError(f"{name}: replay exceeds tolerance")
                max_position_error = max(max_position_error, dp.max())
                max_rotation_error = max(max_rotation_error, angle.max())
                limits = np.maximum(limits, np.max(np.abs(control), axis=0))
                steps += len(control)

                # The stored EMT rows are [time, position, quaternion]. Compare
                # each displacement to the tip z-axis at the START of that interval.
                motion = np.diff(measured[:, 1:4], axis=0)
                heading = insertion_axis(measured[:-1, 4:])
                transverse_length += np.linalg.norm(
                    np.cross(motion, heading), axis=1
                ).sum()
                observed_length += np.linalg.norm(motion, axis=1).sum()
                observations += len(motion)
            group = Path(prefix).name.split("_")[0]
            transverse_by_group[group].append(transverse_length / observed_length)
            trials += 1
    if not trials:
        raise ValueError("No stored reference trials found")
    print(
        f"Replayed {steps} stored one-step transitions in {trials} trials at dt={STEP_SECONDS} s."
    )
    print(
        f"Maximum errors: {max_position_error:.3g} mm and {max_rotation_error:.3g} rad."
    )
    print(
        f"Maximum absolute insertion/bend/roll controls: {limits.tolist()} (mm/s, rad/s, rad/s)."
    )
    print(f"Waypoint intervals: {endpoints}. Ended within 3 mm of a measured point: "
          f"{within_tolerance}. First entry for at least one such point: {first_entries}.")
    print(
        f"Recorded motion: {observations} increments; transverse/total distance by trial:"
    )
    for group, fractions in transverse_by_group.items():
        lower, median, upper = np.percentile(fractions, [25, 50, 75])
        print(
            f"  {group} (n={len(fractions)}): median {median:.3f}, IQR {lower:.3f} to {upper:.3f}."
        )


if __name__ == "__main__":
    verify()
