"""FLEURS-only absolute, weighted and interpolative predictive LSF codebooks."""

from copy import deepcopy

import numpy as np

import run_trajectory as exp1
from fitting import adaptive_keys, fit_lsf, interpolation_matrix, lsf_weights
import vq as exp2_vq

BOOK_BITS = exp2_vq.BOOK_BITS
ABS_STAGES = exp2_vq.STAGES
ANCHOR_STAGES = 4
PRED_STAGES = 4


def training_tracks(recording):
    raw, smooth, duration, _ = exp2_vq.training_track(recording)
    # Sampled and smoothed vectors support the matched Experiment 2 comparison.
    # Bounded smoothed vectors at an adaptive key spacing serve as training
    # controls for the two-sided predictor.
    keys = adaptive_keys(
        smooth, len(exp1.key_indices(len(smooth), 4)), lsf_weights(smooth),
        min_gap=1, max_gap=12,
    )
    matrix = interpolation_matrix(keys, len(smooth), "linear")
    controls = fit_lsf(matrix, smooth, lsf_weights(smooth))
    return raw, smooth, (keys, controls), duration


def nearest_weighted(examples, book, weights):
    labels = []
    for start in range(0, len(examples), 1024):
        block = examples[start:start + 1024]
        row_weights = weights[start:start + 1024]
        distance = row_weights @ (book**2).T - 2 * ((block * row_weights) @ book.T)
        labels.append(np.argmin(distance, axis=1))
    return np.concatenate(labels)


def train_stages(examples, stages, rng, weights=None):
    residual = examples.astype(np.float32)
    weights = None if weights is None else weights.astype(np.float32)
    books = []
    for _ in range(stages):
        if weights is None:
            book = exp2_vq.train_book(residual, rng)
            labels = exp2_vq.assignments(residual, book)
        else:
            # Initialize from ordinary centroids, then minimize the weighted
            # squared error with per-coordinate weighted centroids.
            book = exp2_vq.train_book(residual, rng)
            for _ in range(16):
                labels = nearest_weighted(residual, book, weights)
                totals = np.zeros(book.shape, dtype=np.float64)
                masses = np.zeros_like(totals)
                np.add.at(totals, labels, residual * weights)
                np.add.at(masses, labels, weights)
                np.divide(totals, masses, out=book, where=masses > 0)
            labels = nearest_weighted(residual, book, weights)
        books.append(book)
        residual -= book[labels]
    return np.stack(books)


def anchor_indices(count):
    return exp1.key_indices(count, 2)


def prediction(keys, decoded):
    middle = np.arange(1, len(keys) - 1, 2)
    fraction = (keys[middle] - keys[middle - 1]) / (keys[middle + 1] - keys[middle - 1])
    return middle, decoded[:-1][:len(middle)] + fraction[:, None] * np.diff(decoded, axis=0)[:len(middle)]


def encode_odd(values, predicted, books, weights, beam_width=6):
    sums = predicted[:, None, :]
    paths = np.empty((len(values), 1, 0), dtype=np.int64)
    rows = np.arange(len(values))[:, None]
    for depth, book in enumerate(books, start=1):
        candidates = (sums[:, :, None, :] + book).reshape(len(values), -1, values.shape[1])
        compared = candidates
        if depth == len(books):
            compared = exp1.repair_lsf(candidates.reshape(-1, values.shape[1])).reshape(candidates.shape)
        error = np.sum(weights[:, None, :] * (compared - values[:, None, :])**2, axis=2)
        best = np.argpartition(error, beam_width - 1, axis=1)[:, :beam_width]
        sums = candidates[rows, best]
        paths = np.concatenate((paths[rows, best // len(book)], (best % len(book))[..., None]), axis=2)
    winner = np.argmin(np.take_along_axis(error, best, axis=1), axis=1)
    return paths[np.arange(len(values)), winner]


def predictive_codes(keys, values, anchor_book, residual_book):
    anchors = anchor_indices(len(keys))
    code_a = exp2_vq.encode(values[anchors], anchor_book, lsf_weights(values[anchors]))
    middle, predicted = prediction(keys, exp2_vq.decode(code_a, anchor_book))
    if len(middle) and len(residual_book):
        code_b = encode_odd(values[middle], predicted, residual_book, lsf_weights(values[middle]))
    else:
        code_b = np.empty((len(middle), len(residual_book)), dtype=np.int64)
    return code_a, code_b


def predictive_decode(keys, code_a, code_b, anchor_book, residual_book):
    anchors = anchor_indices(len(keys))
    decoded = exp2_vq.decode(code_a, anchor_book)
    middle, predicted = prediction(keys, decoded)
    residual = residual_book[np.arange(code_b.shape[1]), code_b].sum(axis=1, dtype=np.float64)
    output = np.empty((len(keys), exp1.ORDER))
    output[anchors] = decoded
    output[middle] = exp1.repair_lsf(predicted + residual)
    return output


def train(path, eval_ids, map_work):
    rng = np.random.default_rng(exp2_vq.SEED)
    recordings = exp2_vq.fleurs_audio(path, eval_ids)
    raw, smooth, controls, durations = zip(*map_work(training_tracks, recordings), strict=True)
    examples = np.concatenate((*raw, *smooth))
    warped = examples + rng.uniform(-0.48, 0.48, (len(examples), 1)) * np.sin(examples)
    examples = np.concatenate((examples, warped))
    examples = examples[rng.choice(len(examples), min(len(examples), 24000), replace=False)]
    weight_rng = deepcopy(rng)
    plain = train_stages(examples, ABS_STAGES, rng)
    print("Trained unweighted absolute codebook", flush=True)
    weighted = train_stages(examples, ABS_STAGES, weight_rng,
                            lsf_weights(examples))
    print("Trained weighted absolute codebook", flush=True)
    anchor_book = weighted[:ANCHOR_STAGES]
    residuals, weights = [], []
    for keys, values in controls:
        anchors = anchor_indices(len(keys))
        code = exp2_vq.encode(values[anchors], anchor_book, lsf_weights(values[anchors]))
        middle, predicted = prediction(keys, exp2_vq.decode(code, anchor_book))
        residuals.append(values[middle] - predicted)
        weights.append(lsf_weights(values[middle]))
    residuals = np.concatenate(residuals)
    predicted = train_stages(residuals, PRED_STAGES, np.random.default_rng(exp2_vq.SEED + 2),
                             np.concatenate(weights))
    print("Trained two-sided prediction residual codebook", flush=True)
    return (plain, weighted, predicted), (len(durations), sum(durations), len(examples), len(residuals))
