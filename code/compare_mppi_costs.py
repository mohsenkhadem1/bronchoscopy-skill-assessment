"""Compare candidate waypoint-controller costs with controls in the study archive.

The legacy seed-0 perturbation bank, sample indices and moving-average update are
reconstructions from the saved actions. A two-sample mixture is used only when
its reconstructed action matches in three unconstrained coordinates. This
identifies a candidate relative cost, conditional on the two samples carrying
effectively all the weight. The archive has no recorded per-sample weights.
"""

import hashlib
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import CubicSpline

from reconstruct_waypoints import waypoint_indices
from verify_mppi import STEP_SECONDS, insertion_axis, replay_steps

from verify_mppi import ARCHIVE_SHA256, DATA, TRAJ_SUFFIX

BOUNDS = np.array([25., 2.2, 4.5])
COVARIANCE = np.diag([12.5, 1.1, 2.25])
TEMPERATURE = 5.
HORIZON = 30
SAMPLES = 1000


def study_trials():
    """Yield the measured and reference poses, applied controls and waypoint boundaries for each trial."""
    content = DATA.read_bytes()
    if hashlib.sha256(content).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Study archive differs from verified release.")
    with ZipFile(BytesIO(content)) as archive:
        for path in sorted(n for n in archive.namelist() if n.endswith(TRAJ_SUFFIX)):
            prefix = path.removesuffix(TRAJ_SUFFIX)
            arrays = []
            for suffix in ("optimal_traj", "traj_seg", "optimal_input", "turning_idx"):
                with archive.open(f"{prefix}_{suffix}.npy") as stream:
                    records = np.load(stream, allow_pickle=True).item()
                if set(records) != {0}:
                    raise ValueError(f"Unexpected segment keys in {prefix}_{suffix}")
                arrays.append(records[0])
            yield prefix.split("/")[-1], *arrays


def noise_banks(seed=0, width=10):
    """Generate raw and edge-normalised moving-average perturbations in sample-major order."""
    samples = np.random.RandomState(seed).multivariate_normal(
        np.zeros(3), COVARIANCE, size=(SAMPLES, HORIZON)
    )
    averaging = np.stack(
        [np.convolve(row, np.ones(width), mode="same") for row in np.eye(HORIZON)], axis=1
    )
    averaging /= averaging.sum(axis=1, keepdims=True)
    return samples, averaging @ samples


def decode_controls(controls, filtered, allow_mixtures=True):
    """Yield (step, nominal before update, dominant index, secondary index, secondary weight).

    Stop a prefix when the archive cannot be explained within the stated tolerance.
    A nearly pure or saturated action can be compatible with multiple explanations.
    """
    nominal = np.zeros((HORIZON, 3))
    for step, observed in enumerate(controls):
        candidates = nominal[1] + filtered[:, 1]
        errors = np.linalg.norm(np.clip(candidates, -BOUNDS, BOUNDS) - observed, axis=1)
        order = np.argsort(errors)
        best = other = order[0]
        share = 0.
        if errors[best] > 1e-7:
            if not allow_mixtures or np.any(np.isclose(abs(observed), BOUNDS, rtol=0, atol=1e-10)):
                break
            # Under a two-sample hypothesis, the observed action must lie on the
            # segment joining two candidate actions in all three coordinates.
            near = order[:24]
            delta = candidates[None] - candidates[near, None]
            offset = observed - candidates[near]
            squared = (delta**2).sum(axis=2)
            squared[squared == 0] = 1
            weights = (delta * offset[:, None]).sum(axis=2) / squared
            residuals = np.linalg.norm(delta * weights[:, :, None] - offset[:, None], axis=2)
            residuals[(weights <= 0) | (weights >= 0.5)] = np.inf
            row, other = np.unravel_index(residuals.argmin(), residuals.shape)
            if residuals[row, other] > 2e-7:
                break
            best, share = near[row], weights[row, other]
        yield step, nominal.copy(), best, other, share
        nominal += (1 - share) * filtered[best] + share * filtered[other]
        nominal = nominal[np.r_[1:HORIZON, HORIZON - 1]]


def sampled_costs(pose, nominal, inputs, target, tangent, previous_insertions):
    """Relative task costs and importance correction, excluding the reversal term."""
    speed = inputs[:, :, 0]
    variation = np.abs(np.diff(speed, axis=1, prepend=previous_insertions[:, None])).sum(axis=1)
    effort = (25 * inputs[:, :, 1]**2 + 8 * inputs[:, :, 2]**2).sum(axis=1)
    correction = .1 * (nominal * inputs / COVARIANCE.diagonal()).sum(axis=(1, 2))

    state = np.broadcast_to(pose, (len(inputs), 7)).copy()
    geometry = np.zeros(len(inputs))
    for stage in range(HORIZON):
        state = replay_steps(state, inputs[:, stage], STEP_SECONDS)
        geometry += 10 * ((state[:, :3] - target)**2).sum(axis=1)
        cosine = np.clip(insertion_axis(state[:, 3:]) @ tangent, -1, 1)
        geometry += 80 * np.arccos(cosine)
    # Equal stage and terminal geometry weights: summing over post-step poses
    # gives the same differences as pre-step stage costs plus a terminal cost.
    # The omitted initial-pose cost is constant across candidate trajectories.
    return geometry + effort + 2 * variation + correction


def rollout_costs(pose, nominal, noise, target, tangent, first_prior=None):
    """Score all sampled bounded input sequences under the recovered base objective."""
    inputs = np.clip(nominal + noise, -BOUNDS, BOUNDS)
    previous = np.roll(inputs[:, -1, 0], 1)
    if first_prior is not None:
        previous[0] = first_prior
    return sampled_costs(pose, nominal, inputs, target, tangent, previous), inputs


def reference_geometry(measured):
    """Return selected waypoints and normalised cubic-spline tangents at their chord-length knots."""
    points = measured[waypoint_indices(measured[:, 1:4]), 1:4]
    knots = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    tangent = CubicSpline(knots, points)(knots, 1)
    return points, tangent / np.linalg.norm(tangent, axis=1, keepdims=True)


def compare_controls():
    """Infer pairwise cost gaps from action mixtures and compare candidate control penalties."""
    noise, filtered = noise_banks()
    starts, counts, interior_pairs = [], {}, []
    discrepancies = {key: [] for key in ("previous sampled rollout", "previous applied command",
                                          "squared insertion change", "three-channel Euclidean change")}
    for name, poses, measured, controls, cuts in study_trials():
        distances = np.abs(filtered[:, 1] - controls[0]).max(axis=1)
        winner = int(distances.argmin())
        counts[winner] = counts.get(winner, 0) + 1
        starts.append(distances[winner])
        goals, tangents = reference_geometry(measured)
        previous_terminal = 0.
        for step, nominal, best, other, share in decode_controls(controls, filtered):
            first_prior = previous_terminal
            previous_terminal = np.clip(nominal[-1, 0] + noise[-1, -1, 0], -BOUNDS[0], BOUNDS[0])
            if share <= 1e-6:
                continue
            pair = np.array([best, other])
            interval = np.searchsorted(cuts, step, side="right") - 1
            inputs = np.clip(nominal + noise[pair], -BOUNDS, BOUNDS)
            prior = np.clip(nominal[-1, 0] + noise[(pair-1) % SAMPLES, -1, 0],
                            -BOUNDS[0], BOUNDS[0])
            prior[pair == 0] = first_prior
            costs = sampled_costs(poses[step], nominal, inputs, goals[interval + 1],
                                  tangents[interval + 1], prior)
            # An alternative implementation starts every sample from the
            # last applied input. Only the first variation residual changes.
            applied = controls[step-1, 0] if step else 0.
            first_speed = inputs[:, 0, 0]
            previous_inputs = np.clip(nominal[-1] + noise[(pair - 1) % SAMPLES, -1],
                                      -BOUNDS, BOUNDS)
            previous_inputs[:, 0] = prior
            changes = np.diff(inputs, axis=1, prepend=previous_inputs[:, None])
            absolute_change = abs(changes[:, :, 0]).sum(axis=1)
            variants = {
                "previous sampled rollout": costs,
                "previous applied command": costs + 2 * (abs(first_speed-applied) - abs(first_speed-prior)),
                "squared insertion change": costs + 2 * ((changes[:, :, 0]**2).sum(axis=1) - absolute_change),
                "three-channel Euclidean change": costs + 2 * (np.linalg.norm(changes, axis=2).sum(axis=1) - absolute_change),
            }
            implied = TEMPERATURE * np.log((1-share)/share)
            interior_pairs.append(best != 0 and other != 0 and share > 1e-4)
            for key, values in variants.items():
                discrepancies[key].append(abs(implied - (values[1] - values[0])))
    print(f"{len(starts)} first controls, inferred sample counts {counts}, "
          f"maximum component discrepancy {max(starts):.3g}.")
    print(f"{len(interior_pairs)} two-sample cost-gap estimates from unsaturated control updates.")
    for label, err in discrepancies.items():
        print(f"  {label}: median absolute cost-gap discrepancy "
              f"{np.median(err):.6g}, 90th percentile {np.percentile(err, 90):.6g}.")
    clean = np.asarray(discrepancies["previous sampled rollout"])[interior_pairs]
    print(f"  {len(clean)} pairs with both sampled indices positive and secondary weight >1e-4: "
          f"median {np.median(clean):.6g}, 90th percentile {np.percentile(clean, 90):.6g}.")
    print("These inverse comparisons omit the reversal term and depend on the two-sample hypothesis.")


def reverse_interval():
    """Generate the entire first interval on which the 120-degree gate permits retraction."""
    noise, filtered = noise_banks()
    for name, poses, measured, controls, boundaries in study_trials():
        goals, tangents = reference_geometry(measured)
        direction = goals[1] - goals[0]
        cosine = direction @ insertion_axis(measured[[0], 4:])[0] / np.linalg.norm(direction)
        if cosine > -.5:
            continue
        state = measured[0, 1:].copy()
        nominal, first_prior, generated = np.zeros((HORIZON, 3)), 0., []
        # Use only the initial measured pose, reconstructed waypoints and model.
        # Read the saved commands and reference poses only after reaching the target.
        for _ in range(80):
            costs, candidates = rollout_costs(state, nominal, noise, goals[1], tangents[1], first_prior)
            weights = np.exp(-(costs - costs.min()) / TEMPERATURE)
            weights /= weights.sum()
            update = nominal + np.einsum("k,kti->ti", weights, filtered)
            nominal = update[np.r_[1:HORIZON, HORIZON-1]]
            nominal[0] = np.clip(nominal[0], -BOUNDS, BOUNDS)
            command = nominal[0].copy()
            generated.append(command)
            state = replay_steps(state[None], command[None], STEP_SECONDS)[0]
            first_prior = candidates[-1, -1, 0]
            if np.linalg.norm(state[:3] - goals[1]) <= 3:
                break
        if len(generated) != boundaries[1]:
            raise ValueError(f"{name}: predicted interval length differs")
        errors = np.max(np.abs(generated - controls[:len(generated)]), axis=0)
        end = np.linalg.norm(state[:3] - poses[len(generated), :3])
        print(f"{name}: {len(generated)} controls from initial measured pose, maxima by channel "
              f"{errors.tolist()} (mm/s, rad/s, rad/s), endpoint discrepancy {end:.3g} mm.")
        np.testing.assert_allclose(generated, controls[:len(generated)], rtol=0, atol=1e-8)


if __name__ == "__main__":
    compare_controls()
    reverse_interval()
