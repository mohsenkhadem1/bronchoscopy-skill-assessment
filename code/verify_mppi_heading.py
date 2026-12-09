"""Isolate the heading cost by comparing matched stochastic choices across phantom trials.

In each comparison the two candidate sequences, starting nominal sequence and previous
control are identical in two trials. Subtracting the relative costs cancels all
control-only terms. The inferred costs assume the recovered two-rollout mixtures
carry essentially all the softmax weight. Both trials must prefer forward progression.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from compare_mppi_costs import BOUNDS, TEMPERATURE, decode_controls, noise_banks, study_trials
from reconstruct_waypoints import waypoint_indices
from verify_mppi import STEP_SECONDS, insertion_axis, replay_steps


@dataclass
class Choice:
    """Two candidate rollouts compared at one step, with the target expressed in local coordinates."""
    trial: str
    nominal: np.ndarray
    goal: np.ndarray
    directions: dict
    cost_gap: float


def matched_choices(filtered):
    """Group pairs from different trials that share controls and the previous insertion speed."""
    groups = defaultdict(list)
    for name, poses, measured, controls, cuts in study_trials():
        indices = waypoint_indices(measured[:, 1:4])
        points = measured[indices, 1:4]
        chords = np.diff(points, axis=0)
        arc = np.r_[0, np.cumsum(np.linalg.norm(chords, axis=1))]
        spline = CubicSpline(arc, points)
        for step, nominal, first, second, share in decode_controls(controls, filtered):
            if share <= 1e-6:
                continue
            interval = np.searchsorted(cuts, step, side="right") - 1
            chord = chords[interval]
            initial_heading = insertion_axis(poses[[cuts[interval]], 3:])[0]
            if initial_heading @ chord < -0.5 * np.linalg.norm(chord):
                continue
            target = interval + 1
            directions = {
                "spline at target": spline(arc[target], 1),
                "spline at interval start": spline(arc[interval], 1),
                "straight chord": chord,
            }
            rotation = Rotation.from_quat(poses[step, 3:], scalar_first=True)
            local_axes = {label: rotation.apply(axis / np.linalg.norm(axis), inverse=True)
                          for label, axis in directions.items()}
            goal = rotation.apply(points[target] - poses[step, :3], inverse=True)
            gap = TEMPERATURE * np.log((1 - share) / share)
            gap = gap if first < second else -gap
            previous = controls[step - 1] if step else np.zeros(3)
            key = (step, min(first, second), max(first, second), nominal.tobytes(), previous.tobytes())
            groups[key].append(Choice(name, nominal, goal, local_axes, gap))
    return groups


def candidate_paths(epsilon, nominal, first, second):
    """Integrate the two candidate rollouts from the same local-frame identity pose."""
    control = np.clip(nominal + epsilon[[first, second]], -BOUNDS, BOUNDS)
    state = np.tile([0., 0., 0., 1., 0., 0., 0.], (2, 1))
    states = []
    for action in control.transpose(1, 0, 2):
        state = replay_steps(state, action, STEP_SECONDS)
        states.append(state)
    poses = np.stack(states, axis=1)
    headings = insertion_axis(poses[:, :, 3:].reshape(-1, 4)).reshape(2, -1, 3)
    return poses[:, :, :3], headings


def geometry_costs(position, heading, choice):
    """Evaluate candidate cost differences for alternative heading definitions."""
    # The initial state is common to both candidates. Summing stages at the current
    # state and including a terminal cost with the same weights leaves precisely
    # the first through the thirtieth post-step states in the candidate difference.
    position_cost = 10 * ((position - choice.goal)**2).sum(axis=2)
    costs = {"position alone": position_cost}
    for source, tangent in choice.directions.items():
        dots = np.clip(heading @ tangent, -1., 1.)
        angle = np.arccos(dots)
        costs[f"angle, {source}"] = position_cost + 80 * angle
        if source == "spline at target":
            costs["cosine loss, spline at target"] = position_cost + 80 * (1 - dots)
            costs["squared angle, spline at target"] = position_cost + 80 * angle**2
    return {label: stages[1].sum() - stages[0].sum() for label, stages in costs.items()}


def main():
    epsilon, filtered = noise_banks()
    groups = matched_choices(filtered)
    errors = defaultdict(list)
    verified = "angle, spline at target"
    for (step, first, second, _, _), choices in groups.items():
        for a, b in combinations(choices, 2):
            if a.trial == b.trial:
                continue
            position, heading = candidate_paths(epsilon, a.nominal, first, second)
            costs_a = geometry_costs(position, heading, a)
            costs_b = geometry_costs(position, heading, b)
            observed = b.cost_gap - a.cost_gap
            for label in costs_a:
                predicted = costs_b[label] - costs_a[label]
                errors[label].append(abs(predicted - observed))
            print(f"{a.trial} / {b.trial}, step {step}, samples {first}/{second}: "
                  f"observed {observed:.8f}, calculated {costs_b[verified] - costs_a[verified]:.8f}")
    if not errors:
        raise ValueError("No matched choices could be decoded")
    print(f"{len(errors[verified])} matched cross-trial contrasts")
    for label, values in errors.items():
        print(f"{label}: mean absolute discrepancy {np.mean(values):.9g}, maximum {max(values):.9g}")
    np.testing.assert_allclose(errors[verified], 0, atol=1e-6, rtol=0)


if __name__ == "__main__":
    main()
