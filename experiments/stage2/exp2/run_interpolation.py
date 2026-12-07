#!/usr/bin/env python3
"""Reproduce Stage 2 Experiment 1 and measure interpolation and coding alternatives."""

import argparse
import csv
import hashlib
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyworld
import scipy
import soundfile as sf

from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import run_trajectory as exp1
from coding import entropy_rates, key_position_bits
from fitting import (
    MAX_GAP, MIN_GAP, SpectralObjective, adaptive_keys, fit_lsf, fit_spectral,
    frame_weights, interpolation_matrix, lsf_weights, reconstruct, refine_scalar,
)
import vq

stage1 = exp1.stage1
WIDTH = exp1.DESIGN_WIDTH
INTERVAL = exp1.DESIGN_INTERVAL


@dataclass(frozen=True)
class Setting:
    label: str
    kind: str = "linear"
    fit: str = "sample"
    adaptive: bool = False
    quantizer: str = "scalar"
    width: int = WIDTH
    interval: int = INTERVAL
    refine: bool = False


ORACLES = (
    Setting("真値・直線", quantizer="raw"),
    Setting("真値・PCHIP", "pchip", quantizer="raw"),
    Setting("真値・3 次 Hermite", "hermite", quantizer="raw"),
    Setting("LSF 二乗誤差で制御点最適化・直線", fit="lsf", quantizer="raw"),
    Setting("対 C 対数包絡で制御点最適化・直線", fit="spectral", quantizer="raw"),
    Setting("対 C 対数包絡で制御点最適化・Hermite", "hermite", "spectral", quantizer="raw"),
    Setting("適応配置・真値・直線", adaptive=True, quantizer="raw"),
)
ISOLATED = (
    Setting("実験1再現・4 bit scalar"),
    Setting("4 bit scalar・PCHIP", "pchip"),
    Setting("4 bit scalar・Hermite", "hermite"),
    Setting("4 bit scalar・LSF 誤差最適化", fit="lsf"),
    Setting("4 bit scalar・対数包絡最適化", fit="spectral"),
    Setting("4 bit scalar・適応配置", adaptive=True),
    *(Setting(f"{stages * vq.BOOK_BITS} bit 残差 VQ", quantizer="vq", width=stages)
      for stages in (3, 4, 5)),
)
COMBINED = (
    Setting("直線＋対数包絡最適化・5 bit scalar", fit="spectral", width=5),
    Setting("直線＋対数包絡最適化・6 bit scalar", fit="spectral", width=6),
    Setting("直線＋対数包絡最適化・4 bit 整数探索", fit="spectral", refine=True),
    Setting("直線＋対数包絡最適化・5 bit 整数探索", fit="spectral", width=5, refine=True),
    Setting("直線＋対数包絡最適化・6 bit 整数探索", fit="spectral", width=6, refine=True),
    Setting("Hermite＋対数包絡最適化・4 bit scalar", "hermite", "spectral"),
    Setting("適応配置＋直線＋LSF 誤差最適化・4 bit scalar", "linear", "lsf", True),
    Setting("適応配置＋直線＋対数包絡最適化・4 bit 整数探索", "linear", "spectral", True, refine=True),
    Setting("適応配置＋直線＋対数包絡最適化・4 bit scalar", "linear", "spectral", True),
    Setting("適応配置＋直線＋対数包絡最適化・5 bit scalar", "linear", "spectral", True, width=5),
    Setting("適応配置＋Hermite＋対数包絡最適化・4 bit scalar", "hermite", "spectral", True),
    Setting("適応配置＋Hermite＋対数包絡最適化・5 bit scalar", "hermite", "spectral", True, width=5),
    Setting("直線＋対数包絡最適化・40 bit 残差 VQ", fit="spectral", quantizer="vq", width=5),
    *(Setting(f"適応配置＋{name}＋対数包絡最適化・{stages * vq.BOOK_BITS} bit 残差 VQ",
              kind, "spectral", True, "vq", stages)
      for kind, name in (("linear", "直線"), ("hermite", "Hermite")) for stages in (3, 4, 5)),
)
DENSER = (
    Setting("N=8・直線＋対数包絡最適化・3 bit scalar", fit="spectral", interval=8, width=3),
    Setting("N=8・直線＋対数包絡最適化・4 bit scalar", fit="spectral", interval=8),
    Setting("N=8・直線＋LSF 誤差最適化・4 bit scalar", fit="lsf", interval=8),
    Setting("N=8・直線＋対数包絡最適化・4 bit 整数探索", fit="spectral", interval=8, refine=True),
    Setting("N=8・Hermite＋対数包絡最適化・4 bit scalar", "hermite", "spectral", interval=8),
    Setting("N=8・直線＋対数包絡最適化・24 bit 残差 VQ", fit="spectral", quantizer="vq",
            interval=8, width=3),
    Setting("N=8・直線＋対数包絡最適化・32 bit 残差 VQ", fit="spectral", quantizer="vq",
            interval=8, width=4),
)
SETTINGS = ORACLES + ISOLATED + COMBINED + DENSER


@dataclass
class Outcome:
    shape_bits: int
    position_bits: int
    other_bits: int
    score: np.ndarray
    envelope_score: float
    budget_score: np.ndarray | None
    entropy: dict = field(default_factory=dict)


def integer_symbols(values, mean, radius, width):
    levels = 2**width - 1
    span = 2 * radius
    fraction = np.divide(values - mean + radius, span, out=np.zeros_like(values), where=span > 0)
    return np.rint(np.clip(fraction, 0, 1) * levels).astype(np.int64)


def scalar_decode(symbols, mean, radius, width):
    return exp1.repair_lsf(mean + (-radius + symbols * (2 * radius / (2**width - 1))))


def pitch_track(f0):
    voiced = f0 > 0
    runs = exp1.pitch_keys(f0, INTERVAL)
    mean, radius = exp1.shared_grid(f0[voiced], exp1.PITCH_CEILING)
    values = [np.maximum(exp1.shared_quantize(f0[keys], mean, radius, exp1.PITCH_BITS),
                         exp1.PITCH_CEILING / (2**exp1.HEADER_BITS - 1)) for keys in runs]
    return exp1.interpolate_voiced(f0, runs, values), exp1.pitch_bits(sum(map(len, runs)))


def budget_integral(recording, keys):
    gain_db = 10 * np.log10(recording.integral)
    # Offset signed dB into a fixed unsigned domain for the 16-bit shared grid.
    offset = 256
    mean, radius = exp1.shared_grid(gain_db + offset, 512)
    if not np.all((gain_db + offset >= 0) & (gain_db + offset <= 512)):
        raise ValueError("gain outside fixed dB domain")
    matrix = interpolation_matrix(keys, len(gain_db), "linear")
    fitted = fit_gain(matrix, gain_db, frame_weights(recording)) + offset
    quantized = exp1.shared_quantize(fitted, mean, radius, 6)
    return 10**((np.interp(np.arange(len(gain_db)), keys, quantized) - offset) / 10)


def fit_gain(matrix, gain_db, weights):
    weighted_transpose = matrix.T @ diags(weights)
    return spsolve((weighted_transpose @ matrix).tocsc(), weighted_transpose @ gain_db)


def score_budget(recording, trajectory, f0, integral, ap):
    power = exp1.envelope_from_lsf(trajectory, integral, recording.weights)
    y = pyworld.synthesize(f0, power, ap, stage1.FS, stage1.WORLD_HOP_MS)
    y = (y[:recording.samples] * exp1.SCORE_GAIN).astype(np.float32)
    return recording.input_scores(recording.waveform_db(y))


def analyze(recording, books):
    track = recording.lsf
    frames = len(track)
    activity = frame_weights(recording)
    weights = lsf_weights(track) * activity[:, None]
    objective = SpectralObjective(track, activity)
    mean, radius = exp1.shared_grid(track, np.pi)
    f0, pitch_bits = pitch_track(recording.f0)
    voiced = recording.f0 > 0
    common_bits = pitch_bits + exp1.mask_run_bits(voiced) + np.count_nonzero(voiced)
    binary_ap, _ = stage1.binary_aperiodicity(recording.f0, recording.ap)
    fs_bins = np.linspace(0, stage1.FS / 2, binary_ap.shape[1])
    ap_edge = np.searchsorted(fs_bins, stage1.BAND_EDGES[-2])
    omitted_ap_frames = np.count_nonzero(np.any(binary_ap[voiced, :ap_edge] != 0, axis=1))
    binary_ap[:, :ap_edge] = (~voiced)[:, None]
    placements, fits, results = {}, {}, {}
    for setting in SETTINGS:
        placement = (setting.interval, setting.adaptive)
        if placement not in placements:
            keys = exp1.key_indices(frames, setting.interval)
            if setting.adaptive:
                keys = adaptive_keys(track, len(keys), weights)
            position_bits = key_position_bits(keys, MAX_GAP) if setting.adaptive else 0
            placements[placement] = (keys, position_bits, budget_integral(recording, keys))
        keys, position_bits, integral = placements[placement]
        fit = (placement, setting.kind, setting.fit)
        if fit not in fits:
            values = track[keys]
            if setting.fit != "sample":
                matrix = interpolation_matrix(keys, frames, setting.kind)
                values = fit_lsf(matrix, track, weights)
                if setting.fit == "spectral":
                    values = fit_spectral(objective, matrix, values, mean - radius, mean + radius)
            fits[fit] = values
        values = fits[fit]
        entropy = {}
        if setting.quantizer == "scalar":
            codes = integer_symbols(values, mean, radius, setting.width)
            if setting.refine:
                matrix = interpolation_matrix(keys, frames, setting.kind)
                codes = refine_scalar(objective, matrix, codes, mean, radius, setting.width, setting.kind)
            decoded = scalar_decode(codes, mean, radius, setting.width)
            if setting == ISOLATED[0]:
                baseline = exp1.repair_lsf(exp1.shared_quantize(track[keys], mean, radius, WIDTH))
                np.testing.assert_array_equal(decoded, baseline)
            shape_bits = exp1.envelope_bits(len(keys), setting.width)
            entropy = entropy_rates(codes, setting.width)
        elif setting.quantizer == "vq":
            book = books[:setting.width]
            codes = vq.encode(values, book, lsf_weights(values))
            decoded = vq.decode(codes, book)
            shape_bits = len(keys) * setting.width * vq.BOOK_BITS
        else:
            decoded = values
            shape_bits = len(keys) * exp1.ORDER * 64
        trajectory = reconstruct(keys, decoded, frames, setting.kind)
        if not np.isfinite(trajectory).all() or np.any(np.diff(trajectory, axis=1) <= 0):
            raise ValueError(f"unstable decoded LSF trajectory: {recording.name}, {setting.label}")
        power = exp1.envelope_from_lsf(trajectory, recording.integral, recording.weights)
        score = recording.input_scores(recording.synthesis_db(power, f0))
        budget_score = None
        if setting.quantizer != "raw":
            budget_score = score_budget(recording, trajectory, f0, integral, binary_ap)
        results[setting] = Outcome(
            shape_bits, position_bits, common_bits + len(keys) * 6 + 32, score,
            recording.score_envelope(power)[0], budget_score, entropy,
        )
    codec2, _ = sf.read(stage1.STAGE / "wav" / "A" / recording.name, dtype="float32")
    return results, recording.input_scores(recording.waveform_db(codec2)), omitted_ap_frames


def load_and_analyze(path, books):
    print(f"Measuring {path.name}", flush=True)
    recording = exp1.load_recording(path)
    results, codec2_score, omitted_ap_frames = analyze(recording, books)
    key_count = len(exp1.key_indices(len(recording.lsf), INTERVAL))
    return (recording.samples, key_count, results, codec2_score,
            recording.input_scores(recording.archive_db), omitted_ap_frames)


def file_digest(path):
    if path is not None:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results.md")
    parser.add_argument("--fleurs-train", type=Path,
                        help="official FLEURS ja_jp train Parquet; defaults to independent eSpeak audio")
    parser.add_argument("--jobs", type=int, default=1, help="parallel analysis workers")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    eval_dir = stage1.STAGE / "eval"
    manifest = eval_dir / "manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 12 or sorted(row["file"] for row in rows) != sorted(p.name for p in eval_dir.glob("*.wav")):
        raise ValueError("expected the 12 v1 input WAVs")
    train_path = args.fleurs_train
    train_digest = file_digest(train_path)
    if train_digest is not None and train_digest != vq.FLEURS_TRAIN_SHA256:
        raise ValueError("expected the official ja_jp train Parquet listed in results.md")
    workers = (ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn"))
               if args.jobs > 1 else nullcontext())
    with workers as pool:
        map_work = map if pool is None else pool.map
        print("Training VQ before opening evaluation audio", flush=True)
        books, *training = vq.train(train_path, {int(row["fleurs_id"]) for row in rows}, map_work)
        print(f"Trained VQ: {training[0]}, {training[-1]} vectors", flush=True)
        paths = [eval_dir / row["file"] for row in rows]
        measurements = list(map_work(partial(load_and_analyze, books=books), paths))
    sample_counts, key_counts, measurements, codec2, stage1_c, omitted_ap_frames = zip(*measurements, strict=True)
    samples, lsf_keys = sum(sample_counts), sum(key_counts)
    import report

    baseline = report.summarize(ISOLATED[0], measurements, samples / stage1.FS)
    np.testing.assert_array_equal(np.round(baseline.score, 2), [9.24, 9.12])
    if round(baseline.rate, 1) != 1071.5 or lsf_keys != 1430:
        raise ValueError(f"Experiment 1 rate did not reproduce: {baseline.rate}, {lsf_keys} keys")
    np.testing.assert_array_equal(np.round(np.mean(codec2, axis=0), 2), [9.32, 8.47])
    version = (f"Python {platform.python_version()}、NumPy {np.__version__}、SciPy {scipy.__version__}、"
               f"PyWORLD {pyworld.__version__}、SoundFile {sf.__version__}（libsndfile {sf.__libsndfile_version__}）")
    provenance = {
        "manifest": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "books": hashlib.sha256(books.astype("<f4").tobytes()).hexdigest(),
        "train": train_digest,
        "version": version,
    }
    report_text = report.render(measurements, rows, training, provenance, sample_counts, lsf_keys, codec2, stage1_c,
                                (ORACLES, ISOLATED, COMBINED, DENSER), sum(omitted_ap_frames))
    args.output.write_text(report_text, encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
