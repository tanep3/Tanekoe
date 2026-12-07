"""Pitch track experiments. Source analysis and fitting run only at the encoder."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from coding import BitReader, BitWriter, unzigzag, zigzag
from fitting import interpolation_matrix
from run_interpolation import fit_gain, pitch_track
import run_trajectory as exp1

LOG_ORIGIN = 32.0
LOG_RANGE = np.log2(exp1.PITCH_CEILING / LOG_ORIGIN)


@dataclass(frozen=True)
class Setting:
    name: str
    kind: str
    interval: int = 12
    steps: int = 96
    tolerance: int = 0
    clean: bool = False


HZ = Setting("Hz・N=12・6 bit", "hz")
EXACT = Setting("WORLD 全枠・非量子化", "raw")
CLEAN_EXACT = Setting("オクターブ補正・全枠", "raw", clean=True)
SETTINGS = (
    HZ,
    Setting("log F0・N=12・6 bit", "log6"),
    Setting("log F0・N=12・6 bit・補正", "log6", clean=True),
    *(Setting(f"log F0・N={gap}・25 cent・Rice", "fixed", gap, 48) for gap in (6, 4, 3, 2, 1)),
    Setting("log F0・N=2・12.5 cent・Rice", "fixed", 2),
    Setting("log F0・N=1・12.5 cent・Rice", "fixed", 1),
    Setting("log F0・N=2・25 cent・Rice・補正", "fixed", 2, 48, clean=True),
    *(Setting(f"log F0・適応・閾値 {tol} cent・Rice", "adaptive", tolerance=tol)
      for tol in (120, 80, 50, 30, 18)),
    Setting("log F0・適応・閾値 50 cent・Rice・補正", "adaptive", tolerance=50, clean=True),
    Setting("句＋アクセントのみ", "phrase", 0),
    Setting("句＋アクセント＋残差・N=12", "phrase"),
    Setting("句＋アクセント＋残差・N=6", "phrase", 6),
    Setting("句＋アクセント＋残差・N=3", "phrase", 3),
)
RATE_SETTINGS = tuple(s for s in SETTINGS if s.kind != "phrase" or s.interval)


def periodicity(signal, centers, f0):
    lag = exp1.stage1.FS / f0
    offsets = np.arange(-100, 101, dtype=float)
    domain = np.arange(len(signal))
    left = np.interp(centers[:, None] + offsets - lag[:, None] / 2, domain, signal)
    right = np.interp(centers[:, None] + offsets + lag[:, None] / 2, domain, signal)
    left -= left.mean(axis=1, keepdims=True)
    right -= right.mean(axis=1, keepdims=True)
    return (left * right).sum(axis=1) / np.maximum(
        np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1), 1e-20,
    )


def correct_octaves(f0, signal):
    """Change only large, locally discordant jumps with periodic waveform support."""
    voiced = np.flatnonzero(f0 > 0)
    log = np.log2(f0[voiced])
    center = np.median(log)
    # Estimate local context from voiced frames in a +/- 450 ms window.
    # The recording median is a guard when context is sparse.
    vicinity = np.where(np.abs(log - center) <= 0.62, log, np.nan)
    context = np.full(len(log), center)
    for i, frame in enumerate(voiced):
        nearby = vicinity[(np.abs(voiced - frame) <= 90) & np.isfinite(vicinity)]
        if len(nearby) >= 8:
            context[i] = np.median(nearby)
    deviation = log - context
    candidate = f0[voiced] * 2**(-np.sign(deviation))
    suspect = ((np.abs(deviation) >= 0.73) & (np.abs(np.abs(deviation) - 1) <= 0.30)
               & (candidate >= 45) & (candidate <= 550))
    result = f0.copy()
    if np.any(suspect):
        frames = voiced[suspect]
        step = int(exp1.stage1.FS * exp1.stage1.WORLD_HOP_MS / 1000)
        filtered = sosfiltfilt(butter(3, 1300, fs=exp1.stage1.FS, output="sos"), signal)
        before = periodicity(filtered, frames * step, f0[frames])
        after = periodicity(filtered, frames * step, candidate[suspect])
        accept = (after >= 0.55) & (after >= before - 0.06)
        result[frames[accept]] = candidate[suspect][accept]
    return result


def quantized_log6(f0, interval):
    if not np.any(f0 > 0):
        return f0.copy(), 0
    voiced = f0 > 0
    log = np.zeros_like(f0)
    log[voiced] = np.log2(f0[voiced] / LOG_ORIGIN)
    mean, radius = exp1.shared_grid(log[voiced], LOG_RANGE)
    runs = exp1.pitch_keys(f0, interval)
    values = [exp1.shared_quantize(log[keys], mean, radius, 6) for keys in runs]
    estimate = exp1.interpolate_voiced(f0, runs, values)
    estimate[voiced] = LOG_ORIGIN * np.exp2(estimate[voiced])
    return estimate, exp1.pitch_bits(sum(map(len, runs)))


def adaptive_indices(values, tolerance):
    """Split an interpolated segment at its largest error until within tolerance."""
    keys = [0]
    pending = [(0, len(values) - 1)]
    while pending:
        start, stop = pending.pop()
        if stop - start > 1:
            positions = np.arange(start + 1, stop)
            interpolated = np.interp(positions, [start, stop], values[[start, stop]])
            error = np.abs(values[positions] - interpolated)
            peak = int(np.argmax(error))
            if error[peak] > tolerance:
                point = int(positions[peak])
                pending.extend(((point, stop), (start, point)))
                continue
        if stop > start:
            keys.append(stop)
    return np.array(keys)


def put_gamma(writer, value):
    width = int(value).bit_length()
    writer.put(0, width - 1)
    writer.put(value, width)


def get_gamma(reader):
    leading = 0
    while not reader.get(1):
        leading += 1
    return (1 << leading) + reader.get(leading)


def put_rice(writer, mapped, shift):
    writer.put(0, int(mapped) >> shift)
    writer.put(1, 1)
    writer.put(int(mapped) & ((1 << shift) - 1), shift)


def get_rice(reader, shift):
    quotient = 0
    while not reader.get(1):
        quotient += 1
    return unzigzag((quotient << shift) + reader.get(shift))


def key_codes(target, keys, steps, low, high):
    fitted = target[keys]
    if len(keys) < len(target):
        matrix = interpolation_matrix(keys, len(target), "linear")
        fitted = fit_gain(matrix, target, np.ones(len(target)))
    return np.rint(fitted * steps).clip(low, high).astype(int)


def encode_runs(segments, config, signed=False):
    low = -256 if signed else 0
    width = 9 if signed else int(np.ceil(LOG_RANGE * config.steps)).bit_length()
    high = low + (1 << width) - 1
    adaptive = config.kind == "adaptive"
    keys = [(adaptive_indices(values, config.tolerance / 1200) if adaptive
             else exp1.key_indices(len(values), config.interval)) for values in segments]
    codes = [key_codes(values, indexes, config.steps, low, high)
             for values, indexes in zip(segments, keys, strict=True)]
    diffs = [zigzag(np.diff(code)) for code in codes]
    mapped = np.concatenate(diffs) if diffs else np.empty(0, dtype=int)
    costs = [np.sum(mapped >> k) + (k + 1) * len(mapped) for k in range(8)]
    shift = int(np.argmin(costs))
    writer = BitWriter()
    writer.put(shift, 3)
    for indexes, code, delta in zip(keys, codes, diffs, strict=True):
        writer.put(code[0] - low, width)
        for gap, symbol in zip(np.diff(indexes), delta, strict=True):
            if adaptive:
                put_gamma(writer, gap)
            put_rice(writer, symbol, shift)
    payload = writer.pack()
    restored = decode_runs(payload, [len(values) for values in segments], config, signed)
    for run, indexes, code in zip(restored, keys, codes, strict=True):
        np.testing.assert_array_equal(run, np.interp(np.arange(len(run)), indexes, code) / config.steps)
    return restored, len(payload) * 8


def decode_runs(payload, lengths, config, signed):
    low = -256 if signed else 0
    width = 9 if signed else int(np.ceil(LOG_RANGE * config.steps)).bit_length()
    reader = BitReader(payload)
    shift = reader.get(3)
    restored = []
    for length in lengths:
        keys = [0]
        codes = [reader.get(width) + low]
        while keys[-1] < length - 1:
            gap = get_gamma(reader) if config.kind == "adaptive" else config.interval
            stop = keys[-1] + gap
            if config.kind == "adaptive" and stop >= length:
                raise ValueError("pitch key exceeds its voiced run")
            keys.append(min(stop, length - 1))
            codes.append(codes[-1] + get_rice(reader, shift))
        restored.append(np.interp(np.arange(length), keys, codes) / config.steps)
    return restored


def phrase_runs(voiced):
    phrases = []
    for start, stop in exp1.voiced_runs(voiced):
        if phrases and start - phrases[-1][1] < 32:
            phrases[-1] = phrases[-1][0], stop
        else:
            phrases.append((start, stop))
    return phrases


PHRASE_WIDTHS = (10, 7, 7, 4, 2)
ACCENT_WIDTH = np.array([0.13, 0.23, 0.36, 0.55])


def accent_curve(positions, center, width):
    return np.maximum(1 - np.abs(positions - center / 15) / ACCENT_WIDTH[width], 0)


def decode_phrase(reader, positions):
    base, slope, accent, center, width = [reader.get(bits) for bits in PHRASE_WIDTHS]
    return (base + (slope - 64) * positions + (accent - 64) * accent_curve(positions, center, width)) / 192


def phrase_track(log, voiced):
    writer = BitWriter()
    phrases = phrase_runs(voiced)
    curves = []
    for start, stop in phrases:
        positions = np.linspace(0, 1, stop - start)
        mask = voiced[start:stop]
        target = log[start:stop][mask]
        best_error, best = np.inf, None
        for center in range(16):
            for width in range(len(ACCENT_WIDTH)):
                accent = accent_curve(positions, center, width)
                design = np.column_stack((np.ones(len(positions)), positions, accent))[mask]
                parameters = np.linalg.lstsq(design, target, rcond=None)[0]
                codes = np.rint(parameters * 192).astype(int)
                codes = np.clip(codes, [0, -64, -64], [1023, 63, 63])
                error = np.sum((design @ (codes / 192) - target)**2)
                if error < best_error:
                    best_error, best = error, (*codes + np.array([0, 64, 64]), center, width)
        for value, bits in zip(best, PHRASE_WIDTHS, strict=True):
            writer.put(value, bits)
        curves.append(positions)
    payload = writer.pack()
    reader = BitReader(payload)
    estimate = np.zeros_like(log)
    for (start, stop), positions in zip(phrases, curves, strict=True):
        estimate[start:stop] = decode_phrase(reader, positions)
    return estimate, len(payload) * 8


def measure(config, raw, cleaned):
    target = cleaned if config.clean else raw
    voiced = target > 0
    if config.kind == "raw":
        return target, int(voiced.sum()) * 64
    if config.kind == "hz":
        return pitch_track(target)
    if config.kind == "log6":
        return quantized_log6(target, config.interval)
    log = np.zeros_like(target)
    log[voiced] = np.log2(target[voiced] / LOG_ORIGIN)
    estimate = np.zeros_like(log)
    bits = 0
    if config.kind == "phrase":
        estimate, bits = phrase_track(log, voiced)
    if config.interval:
        runs = list(exp1.voiced_runs(voiced))
        residual = log - estimate
        restored, residual_bits = encode_runs(
            [residual[start:stop] for start, stop in runs], config, signed=config.kind == "phrase",
        )
        for (start, stop), run in zip(runs, restored, strict=True):
            estimate[start:stop] += run
        bits += residual_bits
    estimate[voiced] = LOG_ORIGIN * np.exp2(estimate[voiced])
    estimate[~voiced] = 0
    return estimate, bits
