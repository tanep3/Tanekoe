"""Encoder-side placement and fitting, with local interpolators for decoding."""

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve

from run_trajectory import LSF_GAP, interpolate, repair_lsf

MAX_GAP = 32
MIN_GAP = 2


def hermite(keys, values, positions):
    derivatives = np.empty_like(values)
    derivatives[[0, -1]] = (values[[1, -1]] - values[[0, -2]]) / np.diff(keys)[[0, -1], None]
    derivatives[1:-1] = (values[2:] - values[:-2]) / (keys[2:] - keys[:-2])[:, None]
    return CubicHermiteSpline(keys, values, derivatives, axis=0)(positions)


def reconstruct(keys, values, length, kind):
    if kind == "linear":
        return interpolate(keys, values, length)
    positions = np.arange(length)
    if kind == "pchip":
        track = PchipInterpolator(keys, values, axis=0)(positions)
    else:
        track = hermite(keys, values, positions)
    return repair_lsf(track)


def frame_weights(recording):
    centers = np.zeros(len(recording.lsf))
    centers[recording.envelope_frames] = 1.0
    # The 32 ms scoring window covers more than its nearest 5 ms analysis frame.
    return np.where(np.convolve(centers, np.ones(7), mode="same") > 0, 1.0, 0.12)


def lsf_weights(lsf):
    edges = np.pad(lsf, ((0, 0), (1, 1)))
    edges[:, -1] = np.pi
    gaps = np.diff(edges, axis=1)
    return 0.24 / np.maximum(np.minimum(gaps[:, :-1], gaps[:, 1:]), 0.055)


def adaptive_keys(track, count, weights, min_gap=MIN_GAP, max_gap=MAX_GAP):
    """Minimize total weighted LSF error with exactly count sampled keys."""
    frames = len(track)
    gaps = np.arange(min_gap, max_gap + 1)
    gap_cost = np.full((len(gaps), frames), np.inf)
    for index, gap in enumerate(gaps):
        starts = np.arange(frames - gap)
        cost = np.zeros(len(starts))
        for offset in range(1, gap):
            fraction = offset / gap
            linear = (1 - fraction) * track[starts] + fraction * track[starts + gap]
            target = starts + offset
            cost += np.sum(weights[target] * (track[target] - linear)**2, axis=1)
        gap_cost[index, gap:] = cost

    predecessors = np.arange(frames)[None, :] - gaps[:, None]
    previous = np.full(frames, np.inf)
    previous[0] = 0.0
    steps = np.empty((count - 1, frames), dtype=np.uint8)
    for step in steps:
        costs = gap_cost + previous[np.maximum(predecessors, 0)]
        choice = np.argmin(costs, axis=0)
        step[:] = gaps[choice]
        previous = costs[choice, np.arange(frames)]
    if not np.isfinite(previous[-1]):
        raise ValueError("fixed key count is incompatible with gap bounds")
    keys = np.empty(count, dtype=int)
    keys[-1] = frames - 1
    for index in range(count - 2, -1, -1):
        keys[index] = keys[index + 1] - steps[index, keys[index + 1]]
    if keys[0] != 0:
        raise ValueError("placement did not recover the first frame")
    return keys


def interpolation_matrix(keys, length, kind):
    identity = np.eye(len(keys))
    if kind == "linear":
        basis = interpolate(keys, identity, length)
    else:
        basis = hermite(keys, identity, np.arange(length))
    return csr_matrix(basis)


def fit_lsf(matrix, target, weights):
    fitted = []
    for column, weight in enumerate(weights.T):
        weighted_transpose = matrix.T @ diags(weight)
        fitted.append(spsolve((weighted_transpose @ matrix).tocsc(),
                              weighted_transpose @ target[:, column]))
    return repair_lsf(np.column_stack(fitted))


class SpectralObjective:
    """Smooth log-spectral distortion against the uncompressed Stage 1 C shape."""

    def __init__(self, target, frames_weight):
        w = np.linspace(0.0, np.pi, 65)
        self.frequency = np.cos(w)[None, :, None]
        self.half_cos = np.cos(w / 2)[None, :]
        self.half_sin = np.sin(w / 2)[None, :]
        self.target = self.spectrum(target, gradient=False)
        self.weight = frames_weight[:, None] / frames_weight.sum()

    def spectrum(self, values, gradient):
        # P and Q are the symmetric and antisymmetric LSF polynomials with
        # their common phase removed. The squared LPC magnitude is P² + Q²
        # up to a constant that cancels in the centered log spectrum.
        angles = np.cos(values)
        factors = [self.frequency - angles[:, None, parity::2] for parity in (0, 1)]
        products = []
        for group, half in zip(factors, (self.half_cos, self.half_sin), strict=True):
            a, b, c, d, e = np.moveaxis(group, -1, 0)
            products.append(half * (a * b) * (c * d) * e)
        p, q = products
        denominator = np.maximum(p**2 + q**2, 1e-20)
        log_power = -np.log(denominator)
        log_power -= log_power.mean(axis=1, keepdims=True)
        if not gradient:
            return log_power
        jac = np.empty((*log_power.shape, values.shape[1]))
        sine = np.sin(values)
        for parity, (group, half, polynomial) in enumerate(
            zip(factors, (self.half_cos, self.half_sin), products, strict=True)
        ):
            a, b, c, d, e = np.moveaxis(group, -1, 0)
            ab, cd = a * b, c * d
            remaining = (b * cd * e, a * cd * e, ab * d * e, ab * c * e, ab * cd)
            factor = -2 * half * polynomial / denominator
            for column, other in zip(range(parity, values.shape[1], 2), remaining, strict=True):
                jac[:, :, column] = factor * other * sine[:, column, None]
        jac -= jac.mean(axis=1, keepdims=True)
        return log_power, jac

    def loss(self, track):
        spectrum, jacobian = self.spectrum(track, gradient=True)
        delta = spectrum - self.target
        radius = 0.68
        root = np.sqrt(1 + (delta / radius)**2)
        loss = np.sum(self.weight * (root - 1)) * radius**2 / delta.shape[1]
        derivative = self.weight * delta / (root * delta.shape[1])
        grad = np.einsum("nf,nfc->nc", derivative, jacobian)
        return loss, grad


def spacing_loss(values, strength):
    edges = np.pad(values, ((0, 0), (1, 1)))
    edges[:, -1] = np.pi
    violation = np.minimum(np.diff(edges, axis=1) - 3 * LSF_GAP, 0)
    loss = strength / len(values) * np.sum(violation**2)
    grad = 2 * strength / len(values) * (violation[:, :-1] - violation[:, 1:])
    return loss, grad


def fit_spectral(objective, matrix, initial, low, high):
    def loss(flat):
        values = flat.reshape(initial.shape)
        track = matrix @ values
        spectral_loss, spectral_grad = objective.loss(track)
        spacing, spacing_grad = spacing_loss(track, strength=120)
        key_spacing, key_grad = spacing_loss(values, strength=120)
        gradient = matrix.T @ (spectral_grad + spacing_grad) + key_grad
        return spectral_loss + spacing + key_spacing, gradient.ravel()

    bounds = list(zip(np.tile(np.maximum(LSF_GAP, low), len(initial)),
                      np.tile(np.minimum(np.pi - LSF_GAP, high), len(initial)), strict=True))
    result = minimize(loss, initial.ravel(), method="L-BFGS-B", jac=True, bounds=bounds,
                      options={"maxiter": 24, "ftol": 2e-7})
    if not np.isfinite(result.fun):
        raise ValueError("nonfinite spectral objective")
    return repair_lsf(result.x.reshape(initial.shape))


def refine_scalar(objective, matrix, codes, mean, radius, width, kind):
    """Search neighboring integer codes using their decoded interpolation error."""
    levels = 2**width - 1
    scale = 2 * radius / levels
    origin = mean - radius
    codes = codes.copy()
    decoded = repair_lsf(origin + codes * scale)
    track = matrix @ decoded
    stride = 2 if kind == "linear" else 4
    groups = []
    for offset in range(stride):
        keys = np.arange(offset, len(codes), stride)
        if not keys.size:
            continue
        entries = matrix[:, keys].tocoo()
        if len(np.unique(entries.row)) != len(entries.row):
            raise ValueError("coordinate group has overlapping interpolants")
        groups.append((keys, entries.row, entries.col, entries.data[:, None]))

    def key_loss(values, frames, membership, count):
        spectrum = objective.spectrum(repair_lsf(values), gradient=False)
        delta = (spectrum - objective.target[frames]) / 0.68
        loss = (np.sqrt(1 + delta**2) - 1).sum(axis=1) * objective.weight[frames, 0]
        return np.bincount(membership, weights=loss, minlength=count)

    for _ in range(2):
        for component in range(codes.shape[1]):
            for keys, frames, membership, influence in groups:
                values = decoded[keys]
                angular = origin + codes[keys] * scale
                candidates = [codes[keys, component]]
                deltas = [np.zeros_like(values)]
                losses = [key_loss(track[frames], frames, membership, len(keys))]
                for step in (-1, 1):
                    candidate = np.clip(codes[keys, component] + step, 0, levels)
                    revised = angular.copy()
                    revised[:, component] = origin[component] + candidate * scale[component]
                    delta = repair_lsf(revised) - values
                    trial = track[frames] + influence * delta[membership]
                    candidates.append(candidate)
                    deltas.append(delta)
                    losses.append(key_loss(trial, frames, membership, len(keys)))
                best = np.argmin(losses, axis=0)
                row = np.arange(len(keys))
                codes[keys, component] = np.stack(candidates)[best, row]
                delta = np.stack(deltas)[best, row]
                decoded[keys] = values + delta
                track[frames] += influence * delta[membership]
    return codes
