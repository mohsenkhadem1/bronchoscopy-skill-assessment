"""Reconstruct phantom waypoint indices and independently compare all archived projections.

Indices are zero-based rows of each trial's measured trajectory. Distances are in mm.
The thresholds describe a reconstruction tested on the released trials.
"""

from zipfile import ZipFile

import numpy as np

from evaluate_phantom import DATA, read_dictionary


def waypoint_indices(position):
    """Select boundary samples using cumulative arc and straight-line displacement."""
    if len(position) < 2:
        raise ValueError("A trajectory must contain at least two samples")
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(position, axis=0), axis=1))]
    selected = [0]
    while selected[-1] < len(position) - 1:
        start = selected[-1]
        chord = np.linalg.norm(position[start + 1:] - position[start], axis=1)
        crossing = np.flatnonzero((chord >= 18) & (arc[start + 1:] - arc[start] >= 20))
        if not len(crossing):
            break
        # crossing[0] is indexed from start+1; retain the preceding sample.
        selected.append(start + max(1, int(crossing[0])))
    tail = len(position) - 2
    if tail > selected[-1] and np.linalg.norm(position[tail] - position[selected[-1]]) > 7:
        selected.append(tail)
    return np.asarray(selected)


def project_to_interval(points, polyline):
    """Nearest point on the finite 3D polyline for each measured position."""
    edges = np.diff(polyline, axis=0)
    squared_lengths = np.sum(edges**2, axis=1)
    offset = points[:, None, :] - polyline[:-1]
    dot = np.sum(offset * edges, axis=2)
    fraction = np.divide(dot, squared_lengths, out=np.zeros_like(dot), where=squared_lengths > 0)
    projected = polyline[:-1] + edges * np.clip(fraction, 0, 1)[:, :, None]
    nearest = np.sum((points[:, None, :] - projected)**2, axis=2).argmin(axis=1)
    return projected[np.arange(len(points)), nearest]


def check():
    trials = intervals = hits = samples = 0
    largest_error = 0.0
    with ZipFile(DATA / "data_st_gcn.zip") as archive:
        alignments = read_dictionary(archive, "processed_data/traj_features_trail_dic")
        for trial, alignment in alignments.items():
            prefix = f"mppi_results/{trial}_"
            measured = read_dictionary(archive, prefix + "traj_seg")[0]
            reference = read_dictionary(archive, prefix + "optimal_traj")[0][:, :3]
            cuts = read_dictionary(archive, prefix + "turning_idx")[0]
            selected = waypoint_indices(measured[:, 1:4])
            if len(selected) != len(cuts):
                raise ValueError(f"{trial}: reconstructed and archived interval counts differ")

            # Overlapping windows store many of the same measured timestamps.
            measured_windows = np.concatenate(alignment["traj_segments"])
            timestamps, unique = np.unique(measured_windows[:, 0], return_index=True)
            raw_rows = np.searchsorted(measured[:, 0], timestamps)
            np.testing.assert_array_equal(measured[raw_rows], measured_windows[unique])
            aligned = np.concatenate(alignment["mppi_segments"])[unique, :3]
            assignment = np.searchsorted(selected[1:-1], raw_rows, side="right")

            for j, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
                path = reference[a:b + 1]
                distances = np.linalg.norm(path - measured[selected[j + 1], 1:4], axis=1)
                if distances[-1] <= 3 and np.all(distances[:-1] > 3):
                    hits += 1
                else:
                    print(f"{trial}, interval {j + 1}: endpoint {distances[-1]:.6f} mm "
                          f"after {b - a} steps (minimum {distances.min():.6f} mm)")
                mask = assignment == j
                if mask.any():
                    projected = project_to_interval(measured[raw_rows[mask], 1:4], path)
                    discrepancy = np.linalg.norm(projected - aligned[mask], axis=1)
                    largest_error = max(largest_error, discrepancy.max())
                    np.testing.assert_allclose(projected, aligned[mask], atol=1e-8, rtol=0)
            samples += len(raw_rows)
            trials += 1
            intervals += len(cuts) - 1
    print(f"{trials} trials, {intervals} waypoint intervals, {hits} first entries at the final step.")
    print(f"{samples} distinct timestamped projections: maximum error {largest_error:.3g} mm.")


if __name__ == "__main__":
    check()
