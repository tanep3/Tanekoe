#!/usr/bin/env python3
"""Separate LSF quantization and pitch errors, then allocate a recording budget."""

import argparse
import csv
import hashlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow
import pyworld
import scipy
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "exp2"), str(HERE.parent)]

import run_trajectory as exp1
import vq as exp2_vq
from coding import key_position_bits, rice_pack, rice_unpack
from fitting import (
    MAX_GAP, SpectralObjective, adaptive_keys, fit_lsf, fit_spectral, frame_weights,
    interpolation_matrix, lsf_weights, reconstruct,
)
from run_interpolation import budget_integral, integer_symbols, scalar_decode, score_budget

import lsf_vq
import pitch

stage1 = exp1.stage1
CAP = 1200
HEADER_BITS = 48


@dataclass(frozen=True)
class Shape:
    name: str
    codec: str = "scalar"
    width: int = 5
    interval: int = 12
    assignment_weights: bool = True


C = Shape("段1 C", "full")
SAMPLE4 = Shape("実験1・等間隔の標本・4 bit scalar", "sample", 4)
SAMPLE_RAW = Shape("実験1・等間隔の標本・非量子化", "sample_raw")
EXP2_RAW = Shape("実験2・最適化キー・非量子化", "raw")
EXP2 = Shape("実験2・5 bit scalar＋絶対値 Rice")
SHAPES = (
    Shape("3 bit scalar＋絶対値 Rice", width=3),
    Shape("4 bit scalar＋絶対値 Rice", width=4),
    EXP2,
    Shape("6 bit scalar＋絶対値 Rice", width=6),
    *(Shape(f"{depth * 8} bit VQ・均一学習／均一割当", "plain", depth,
            assignment_weights=False) for depth in (1, 2, 3, 4, 5)),
    *(Shape(f"{depth * 8} bit VQ・均一学習／重み付き割当", "plain", depth)
      for depth in (4, 5)),
    *(Shape(f"{depth * 8} bit VQ・重み付き学習／割当", "weighted", depth)
      for depth in (3, 4, 5)),
    *(Shape(f"予測 VQ・アンカー 32 bit／中間 {depth * 8} bit", "predictive", depth)
      for depth in (0, 2, 3, 4)),
)
DENSER = (
    *(Shape(f"密配置 N={interval}・{width} bit scalar＋絶対値 Rice", width=width,
            interval=interval) for interval in (10, 8) for width in (3, 4)),
    Shape("密配置 N=8・24 bit 重み付き VQ", "weighted", 3, 8),
)
# Single-factor rows stay exhaustive. Very coarse or expensive shapes need
# not be crossed with all pitch settings to measure the individual effect.
RATE_SHAPES = tuple(s for s in SHAPES if (s.codec != "plain" or s.width >= 3)) + DENSER
ISOLATION = (
    (C, pitch.EXACT),
    (SAMPLE_RAW, pitch.EXACT), (SAMPLE4, pitch.EXACT),
    (SAMPLE_RAW, pitch.HZ), (SAMPLE4, pitch.HZ),
    (EXP2_RAW, pitch.EXACT), (EXP2_RAW, pitch.HZ), (EXP2, pitch.EXACT),
    (EXP2, pitch.CLEAN_EXACT),
)
CROSSES = tuple(dict.fromkeys((
    *ISOLATION,
    *((shape, pitch.HZ) for shape in (*SHAPES, *DENSER)),
    *((EXP2, p) for p in pitch.SETTINGS),
    *((shape, p) for shape in RATE_SHAPES for p in pitch.RATE_SETTINGS),
)))


@dataclass
class ShapeTrial:
    keys: np.ndarray
    trajectory: np.ndarray
    envelope: np.ndarray
    coded_integral: np.ndarray
    shape_bits: int
    position_bits: int
    envelope_lsd: float


@dataclass
class Score:
    cost: tuple
    lsd: np.ndarray
    coded_lsd: np.ndarray | None
    envelope_lsd: float
    f0_raw: np.ndarray
    f0_clean: np.ndarray
    cents_rmse: float

    @property
    def bits(self):
        # Legacy accounting with known modes, kept for baseline comparisons.
        return sum(self.cost)

    @property
    def capped_bits(self):
        # Two mode bytes, sample count and byte alignment around the fields.
        return HEADER_BITS + ((self.bits + 7) // 8) * 8


@dataclass
class Measurement:
    name: str
    samples: int
    changes: list
    scores: dict
    capped: tuple

    @property
    def seconds(self):
        return self.samples / stage1.FS


def make_shape_trials(recording, books, configs):
    track = recording.lsf
    frames = len(track)
    activity = frame_weights(recording)
    weights = lsf_weights(track) * activity[:, None]
    objective = SpectralObjective(track, activity)
    mean, radius = exp1.shared_grid(track, np.pi)
    plain, weighted, predicted = books
    fitted, trials = {}, {}
    for shape in configs:
        keys = exp1.key_indices(frames, shape.interval)
        position_bits = 0
        if shape.codec == "full":
            keys = np.arange(frames)
            decoded = track
            bits = frames * exp1.ORDER * 64
        elif shape.codec == "sample_raw":
            decoded = track[keys]
            bits = len(keys) * exp1.ORDER * 64
        elif shape.codec == "sample":
            decoded = exp1.shared_quantize(track[keys], mean, radius, shape.width)
            bits = exp1.envelope_bits(len(keys), shape.width)
        else:
            if shape.interval not in fitted:
                keys = adaptive_keys(track, len(keys), weights)
                matrix = interpolation_matrix(keys, frames, "linear")
                initial = fit_lsf(matrix, track, weights)
                controls = fit_spectral(objective, matrix, initial, mean - radius, mean + radius)
                fitted[shape.interval] = keys, controls, key_position_bits(keys, MAX_GAP)
            keys, controls, position_bits = fitted[shape.interval]
            if shape.codec == "raw":
                decoded = controls
                bits = len(keys) * exp1.ORDER * 64
            elif shape.codec == "scalar":
                codes = integer_symbols(controls, mean, radius, shape.width)
                payload, _ = rice_pack(codes, shape.width, "absolute")
                restored = rice_unpack(payload, codes.shape, shape.width, "absolute")
                np.testing.assert_array_equal(codes, restored)
                decoded = scalar_decode(restored, mean, radius, shape.width)
                bits = exp1.envelope_bits(0, 0) + 8 * len(payload)
            elif shape.codec == "predictive":
                anchor = weighted[:lsf_vq.ANCHOR_STAGES]
                residual = predicted[:shape.width]
                code_a, code_b = lsf_vq.predictive_codes(keys, controls, anchor, residual)
                decoded = lsf_vq.predictive_decode(keys, code_a, code_b, anchor, residual)
                bits = lsf_vq.BOOK_BITS * (code_a.size + code_b.size)
            else:
                book = (plain if shape.codec == "plain" else weighted)[:shape.width]
                assignment = lsf_weights(controls) if shape.assignment_weights else np.ones_like(controls)
                codes = exp2_vq.encode(controls, book, assignment)
                decoded = exp2_vq.decode(codes, book)
                bits = lsf_vq.BOOK_BITS * codes.size
        decoded = exp1.repair_lsf(decoded)
        trajectory = reconstruct(keys, decoded, frames, "linear")
        if not np.all(np.isfinite(trajectory)) or np.any(np.diff(trajectory, axis=1) <= 0):
            raise ValueError(f"{recording.name}: unstable LSF in {shape.name}")
        envelope = exp1.envelope_from_lsf(trajectory, recording.integral, recording.weights)
        integral = budget_integral(recording, keys) if shape != C else recording.integral
        trials[shape] = ShapeTrial(keys, trajectory, envelope, integral, bits, position_bits,
                                  recording.score_envelope(envelope)[0])
    return trials


def measure_recording(path, books, crosses=CROSSES, evaluate_capped=True):
    print(f"Measuring {path.name}", flush=True)
    recording = exp1.load_recording(path)
    samples, _ = sf.read(path)
    raw = recording.f0
    clean = pitch.correct_octaves(raw, samples)
    voiced = raw > 0
    np.testing.assert_array_equal(voiced, clean > 0)
    changes = [(int(i), float(raw[i]), float(clean[i])) for i in np.flatnonzero(raw != clean)]
    pitches = {}
    for config in dict.fromkeys(p for _, p in crosses):
        estimate, bits = pitch.measure(config, raw, clean)
        np.testing.assert_array_equal(voiced, estimate > 0)
        if not np.all(np.isfinite(estimate)):
            raise ValueError(f"{path.name}: non-finite decoded pitch in {config.name}")
        cents = np.sqrt(np.mean((1200 * np.log2(estimate[voiced] / raw[voiced]))**2))
        pitches[config] = estimate, bits, exp1.pitch_scores(raw, estimate), exp1.pitch_scores(clean, estimate), cents
    trials = make_shape_trials(recording, books, dict.fromkeys(s for s, _ in crosses))
    mask_bits = exp1.mask_run_bits(voiced)
    ap_bits = int(np.count_nonzero(voiced))
    binary_ap, _ = stage1.binary_aperiodicity(raw, recording.ap)
    fs_bins = np.linspace(0, stage1.FS / 2, binary_ap.shape[1])
    ap_edge = np.searchsorted(fs_bins, stage1.BAND_EDGES[-2])
    binary_ap[:, :ap_edge] = (~voiced)[:, None]
    scores = {}

    def auxiliary(shape, f0):
        trial = trials[shape]
        return score_budget(recording, trial.trajectory, f0, trial.coded_integral, binary_ap)

    for shape, config in crosses:
        trial = trials[shape]
        f0, bits, raw_score, clean_score, cents = pitches[config]
        gain_bits = len(trial.keys) * 6 + 32
        cost = trial.shape_bits, trial.position_bits, bits, mask_bits, gain_bits, ap_bits
        score = recording.input_scores(recording.synthesis_db(trial.envelope, f0))
        coded = None
        if shape != C and (shape == EXP2 or config == pitch.HZ or len(crosses) == 1):
            coded = auxiliary(shape, f0)
        scores[shape, config] = Score(cost, score, coded, trial.envelope_lsd, raw_score, clean_score, cents)
    capped = None
    if evaluate_capped:
        # Deliberately use the same input LSD as the aggregate search, but
        # select at each recording's exact byte budget before choosing quality.
        limit = int(recording.samples) * CAP // stage1.FS
        allowed = [key for key, score in scores.items()
                   if key[0] in RATE_SHAPES and key[1] in pitch.RATE_SETTINGS and score.capped_bits <= limit]
        if not allowed:
            raise ValueError(f"{path.name}: no mode at or below {CAP} bps")
        capped = min(allowed, key=lambda key: (scores[key].lsd[0], scores[key].capped_bits))
        shape, config = capped
        scores[capped].coded_lsd = auxiliary(shape, pitches[config][0])
    return Measurement(path.name, recording.samples, changes, scores, capped)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fleurs-train", type=Path,
                        default=HERE.parents[2] / "data/fleurs/ja_jp/train/0000.parquet")
    parser.add_argument("--output", type=Path, default=HERE / "results.md")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    manifest = stage1.STAGE / "eval/manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    paths = [manifest.parent / row["file"] for row in rows]
    if len(paths) != 12 or len(set(paths)) != 12 or set(paths) != set(manifest.parent.glob("*.wav")):
        raise ValueError("expected v1's 12 evaluation files")
    train_digest = digest(args.fleurs_train)
    if train_digest != exp2_vq.FLEURS_TRAIN_SHA256:
        raise ValueError("expected the official FLEURS ja_jp train Parquet")
    workers = (ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn"))
               if args.jobs > 1 else nullcontext())
    with workers as pool:
        map_work = map if pool is None else pool.map
        print("Training all codebooks before reading evaluation audio", flush=True)
        books, training = lsf_vq.train(args.fleurs_train, {int(row["fleurs_id"]) for row in rows}, map_work)
        measurements = list(map_work(partial(measure_recording, books=books), paths))

        from results_report import summarize, render

        baseline = summarize(measurements, (SAMPLE4, pitch.HZ))
        exp2 = summarize(measurements, (EXP2, pitch.HZ))
        c = summarize(measurements, (C, pitch.EXACT))
        np.testing.assert_equal(round(baseline.rate, 1), 1071.5)
        np.testing.assert_array_equal(np.round(baseline.lsd, 2), [9.24, 9.12])
        np.testing.assert_equal(round(exp2.rate, 1), 1193.1)
        np.testing.assert_array_equal(np.round(exp2.lsd, 2), [8.77, 8.64])
        np.testing.assert_array_equal(np.round(c.lsd, 2), [7.82, 7.54])

        summaries = {key: summarize(measurements, key) for key in CROSSES}
        eligible = [key for key, summary in summaries.items()
                    if key[0] in RATE_SHAPES and key[1] in pitch.RATE_SETTINGS and summary.rate <= CAP]
        best = min(eligible, key=lambda key: (summaries[key].lsd[0], summaries[key].rate))
        if summaries[best].coded_lsd is None:
            # The full search uses the same WORLD gain/AP isolation as Exp. 2.
            # Score decoded gain/AP for the winning fixed mode in a second pass.
            second_pass = list(map_work(partial(measure_recording, books=books, crosses=(best,),
                                                evaluate_capped=False), paths))
            for item, aux in zip(measurements, second_pass, strict=True):
                item.scores[best].coded_lsd = aux.scores[best].coded_lsd
            summaries[best] = summarize(measurements, best)

    provenance = {
        "manifest": digest(manifest),
        "train": train_digest,
        "books": [hashlib.sha256(book.astype("<f4").tobytes()).hexdigest() for book in books],
        "version": (f"Python {platform.python_version()}、NumPy {np.__version__}、SciPy {scipy.__version__}、"
                    f"PyWORLD {pyworld.__version__}、SoundFile {sf.__version__}、PyArrow {pyarrow.__version__}"),
    }
    args.output.write_text(render(measurements, summaries, best, eligible, training, provenance), encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    sys.modules["run_quantization"] = sys.modules[__name__]
    main()
