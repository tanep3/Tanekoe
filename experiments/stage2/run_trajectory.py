#!/usr/bin/env python3
"""Measure Stage 2 trajectory interpolation, shared ranges, and envelope rate."""

import argparse
import csv
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyworld as world
import scipy
import soundfile as sf

STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE.parent / "stage1"))
import run_abcd as stage1

INTERVALS = (1, 2, 3, 4, 6, 8, 12, 16)
WIDTHS = (3, 4, 5, 6)
HEADER_BITS = 16
PITCH_BITS = 6
PITCH_CEILING = 1024
COMPARISON_INTERVAL = 8
DESIGN_INTERVAL = 12
DESIGN_WIDTH = 4
# Match Stage 1's common gain when scoring its archived 32-bit float audio.
SCORE_GAIN = 0.90812961
LSF_GAP = np.pi / (stage1.FS / 2)  # 1 Hz
ORDER = stage1.LPC_ORDER


def lpc_to_lsf(coefficients):
    extended = np.append(coefficients, 0)
    p = np.polydiv(extended + extended[::-1], [1, 1])[0]
    q = np.polydiv(extended - extended[::-1], [1, -1])[0]
    roots_p, roots_q = np.roots(p), np.roots(q)
    angles_p = np.sort(np.angle(roots_p[roots_p.imag > 0]))
    angles_q = np.sort(np.angle(roots_q[roots_q.imag > 0]))
    if angles_p.size != ORDER // 2 or angles_q.size != ORDER // 2:
        raise ValueError("wrong number of LSFs")
    lsf = np.column_stack((angles_p, angles_q)).ravel()
    if lsf[0] <= 0 or lsf[-1] >= np.pi or np.any(np.diff(lsf) <= 0):
        raise ValueError("LSFs do not interleave")
    return lsf


def lsf_to_lpc(lsf):
    polynomials = []
    for angles, real_root in ((lsf[:, ::2], -1), (lsf[:, 1::2], 1)):
        polynomial = np.broadcast_to([1.0, -real_root], (len(lsf), 2)).copy()
        # The conjugate unit-circle roots form 1 - 2*cos(angle)*z^-1 + z^-2.
        for angle in angles.T:
            expanded = np.pad(polynomial, ((0, 0), (0, 2)))
            expanded[:, 1:-1] -= 2 * np.cos(angle[:, None]) * polynomial
            expanded[:, 2:] += polynomial
            polynomial = expanded
        polynomials.append(polynomial)
    return (polynomials[0] + polynomials[1])[:, :-1] / 2


def envelope_from_lsf(lsf, integral, weights):
    fft_size = 2 * (weights.size - 1)
    power = 1 / np.abs(np.fft.rfft(lsf_to_lpc(lsf), n=fft_size, axis=1))**2
    return power * (integral / np.sum(power * weights, axis=1))[:, None]


def db_spectrum(power, floor):
    return 10 * np.log10(np.maximum(power, floor))


def telephone_bins(fft_size):
    frequencies = np.fft.rfftfreq(fft_size, 1 / stage1.FS)
    return (frequencies >= 300) & (frequencies <= 3400)


def band_lsd(delta_db, telephone):
    return np.array([stage1.lsd(delta_db), stage1.lsd(delta_db[:, telephone])])


@dataclass
class Recording:
    name: str
    samples: int
    f0: np.ndarray
    lsf: np.ndarray
    ap: np.ndarray
    integral: np.ndarray
    weights: np.ndarray
    active: np.ndarray
    envelope_frames: np.ndarray
    floor: float
    input_db: np.ndarray
    archive_db: np.ndarray
    envelope_db: np.ndarray
    world_envelope_db: np.ndarray

    def envelope_scores(self, lsf):
        power = envelope_from_lsf(lsf, self.integral, self.weights)
        return self.score_envelope(power)

    def score_envelope(self, power):
        delta_db = 10 * np.log10(power[self.envelope_frames]) - self.envelope_db
        return band_lsd(delta_db, telephone_bins(2 * (self.weights.size - 1)))

    def synthesis_db(self, power, f0):
        y = world.synthesize(f0, power, self.ap, stage1.FS, stage1.WORLD_HOP_MS)
        y = (y[:self.samples] * SCORE_GAIN).astype(np.float32)
        return self.waveform_db(y)

    def waveform_db(self, y):
        power = stage1.spectral_power(stage1.frames(y)[self.active])
        return db_spectrum(power, self.floor)

    def input_scores(self, output_db):
        return band_lsd(output_db - self.input_db, telephone_bins(stage1.METRIC_FFT))


def load_recording(path):
    info = sf.info(path)
    if (info.samplerate, info.channels, info.subtype) != (stage1.FS, 1, "PCM_16"):
        raise ValueError(f"{path.name}: expected 8 kHz mono PCM_16 input")
    pcm, _ = sf.read(path, dtype="int16")
    x = pcm.astype(np.float64) / 32768
    archive, archive_fs = sf.read(stage1.STAGE / "wav" / "C" / path.name, dtype="float32")
    if archive_fs != stage1.FS or archive.shape != x.shape:
        raise ValueError(f"{path.name}: unexpected Stage 1 C archive format")

    f0, world_envelope, ap = stage1.world_analysis(x)
    lpc = stage1.lpc_coefficients(world_envelope)
    lsf = np.stack([lpc_to_lsf(frame) for frame in lpc])
    if not np.allclose(lsf_to_lpc(lsf), lpc, atol=1e-9, rtol=1e-8):
        raise ValueError(f"{path.name}: LPC/LSF round trip failed")
    weights = np.ones(world_envelope.shape[1])
    weights[[0, -1]] = 0.5
    integral = np.sum(world_envelope * weights, axis=1)
    c_power = envelope_from_lsf(lsf, integral, weights)

    reference = stage1.frames(x * SCORE_GAIN)
    energy = np.mean(reference**2, axis=1)
    active = energy >= energy.max() * 10**(stage1.ACTIVITY_DB / 10)
    reference_power = stage1.spectral_power(reference[active])
    floor = reference_power.max() * 10**(stage1.FLOOR_DB / 10)
    centers = np.flatnonzero(active) * stage1.METRIC_HOP + stage1.WINDOW.size // 2
    step = stage1.FS * stage1.WORLD_HOP_MS / 1000
    envelope_frames = np.rint(centers / step).astype(int)
    archive_power = stage1.spectral_power(stage1.frames(archive)[active])
    return Recording(
        path.name, x.size, f0, lsf, ap, integral, weights, active, envelope_frames, floor,
        db_spectrum(reference_power, floor), db_spectrum(archive_power, floor),
        10 * np.log10(c_power[envelope_frames]), 10 * np.log10(world_envelope[envelope_frames]),
    )


def key_indices(length, interval, phase=0):
    keys = np.arange(phase, length, interval)
    if phase:
        keys = np.insert(keys, 0, 0)
    if keys[-1] != length - 1:
        keys = np.append(keys, length - 1)
    return keys


def interpolate(keys, values, length):
    positions = np.arange(length)
    return np.column_stack([np.interp(positions, keys, column) for column in values.T])


def voiced_runs(voiced):
    edges = np.flatnonzero(np.diff(np.r_[False, voiced, False]))
    return zip(edges[::2], edges[1::2])


def pitch_keys(f0, interval):
    return [start + key_indices(stop - start, interval)
            for start, stop in voiced_runs(f0 > 0)]


def interpolate_voiced(f0, runs, values):
    estimate = np.zeros_like(f0)
    for keys, key_values in zip(runs, values):
        start, stop = keys[0], keys[-1] + 1
        estimate[start:stop] = np.interp(np.arange(start, stop), keys, key_values)
    return estimate


def pitch_scores(reference, estimate):
    voiced = reference > 0
    x, y = reference[voiced], estimate[voiced]
    correlation = np.corrcoef(x, y)[0, 1]
    rmse = np.sqrt(np.mean((x - y)**2))
    return np.array([correlation, rmse])


def uint_grid(values, lower, upper, bits):
    levels = 2**bits - 1
    span = upper - lower
    fraction = np.divide(values - lower, span, out=np.zeros_like(values), where=span > 0)
    codes = np.rint(np.clip(fraction, 0, 1) * levels).astype(np.uint16)
    return lower + codes * (span / levels)


def shared_grid(track, ceiling):
    # Send a rounded mean, then an outward-rounded bound around that decoded mean.
    mean = uint_grid(track.mean(axis=0), 0, ceiling, HEADER_BITS)
    scale = ceiling / (2**HEADER_BITS - 1)
    radius = np.ceil(np.max(np.abs(track - mean), axis=0) / scale) * scale
    if np.any(radius > ceiling):
        raise ValueError("shared radius exceeds its header range")
    return mean, radius


def shared_quantize(values, mean, radius, bits):
    return mean + uint_grid(values - mean, -radius, radius, bits)


def repair_lsf(lsf):
    # Clip in shifted coordinates to reserve a gap at both ends and between LSFs.
    gaps = LSF_GAP * np.arange(ORDER)
    shifted = np.maximum.accumulate(lsf - gaps, axis=1)
    return np.clip(shifted, LSF_GAP, np.pi - ORDER * LSF_GAP) + gaps


def envelope_bits(key_count, width):
    return key_count * ORDER * width + 2 * ORDER * HEADER_BITS


def pitch_bits(key_count):
    return key_count * PITCH_BITS + 2 * HEADER_BITS


def mask_run_bits(voiced):
    run_starts = np.r_[0, np.flatnonzero(np.diff(voiced)) + 1, len(voiced)]
    # Signal the initial state, then gamma-code positive lengths of alternating runs.
    return 1 + sum(2 * int(length).bit_length() - 1 for length in np.diff(run_starts))


def sharing_stats(tracks):
    pooled = np.concatenate(tracks)
    centered = [track - track.mean(axis=0) for track in tracks]
    residuals = np.concatenate(centered)
    # A constant within a recording cannot change either within-recording statistic.
    for track, residual in zip(tracks, centered):
        np.testing.assert_allclose(track.var(axis=0), residual.var(axis=0), atol=1e-12)
        np.testing.assert_allclose(np.ptp(track, axis=0), np.ptp(residual, axis=0), atol=1e-12)
    return np.column_stack((
        pooled.var(axis=0), residuals.var(axis=0), np.ptp(pooled, axis=0),
        np.ptp(residuals, axis=0), np.median([np.ptp(track, axis=0) for track in tracks], axis=0),
        np.ptp(np.stack([track.mean(axis=0) for track in tracks]), axis=0),
    ))


@dataclass
class Measurements:
    baseline: np.ndarray
    archive: np.ndarray
    archive_distance: np.ndarray
    b_to_c: float
    interpolation: list
    pitch: list
    quantization: list
    absolute_lsf: list
    candidate_scores: np.ndarray


def measure(recording, global_lsf_bounds, global_pitch_bounds):
    lsf, f0 = recording.lsf, recording.f0
    voiced = f0 > 0
    if np.any(f0[voiced] > PITCH_CEILING):
        raise ValueError(f"{recording.name}: F0 outside its 16-bit header domain")
    lsf_mean, lsf_radius = shared_grid(lsf, np.pi)
    pitch_mean, pitch_radius = shared_grid(f0[voiced], PITCH_CEILING)
    c_power = envelope_from_lsf(lsf, recording.integral, recording.weights)
    c_db = recording.synthesis_db(c_power, f0)
    baseline = recording.input_scores(c_db)
    telephone = telephone_bins(stage1.METRIC_FFT)
    archive_distance = band_lsd(c_db - recording.archive_db, telephone)
    b_to_c = stage1.lsd(recording.envelope_db - recording.world_envelope_db)

    interpolation_results, pitch_results, quant_results, range_comparison = [], [], [], []
    candidate_scores = None
    for interval in INTERVALS:
        keys = key_indices(len(lsf), interval)
        values = lsf[keys]
        linear = interpolate(keys, values, len(lsf))
        previous = keys[np.searchsorted(keys, np.arange(len(lsf)), side="right") - 1]
        hold_scores = recording.envelope_scores(lsf[previous])
        power = envelope_from_lsf(linear, recording.integral, recording.weights)
        linear_scores = recording.score_envelope(power)
        phase_scores = [linear_scores]
        for phase in range(1, interval):
            phase_keys = key_indices(len(lsf), interval, phase)
            phase_track = interpolate(phase_keys, lsf[phase_keys], len(lsf))
            phase_scores.append(recording.envelope_scores(phase_track))
        synthesis = c_db if interval == 1 else recording.synthesis_db(power, f0)
        delta = recording.input_scores(synthesis) - baseline
        synthesis_distance = band_lsd(synthesis - c_db, telephone)
        interpolation_results.append(
            (linear_scores, hold_scores, delta, synthesis_distance, np.mean(phase_scores, axis=0))
        )

        runs = pitch_keys(f0, interval)
        pitch_values = [f0[run] for run in runs]
        pitch_linear = interpolate_voiced(f0, runs, pitch_values)
        quant_pitch = [np.maximum(shared_quantize(values, pitch_mean, pitch_radius, PITCH_BITS),
                                  PITCH_CEILING / (2**HEADER_BITS - 1))
                       for values in pitch_values]
        pitch_quantized = interpolate_voiced(f0, runs, quant_pitch)
        absolute_pitch = [uint_grid(values, *global_pitch_bounds, PITCH_BITS)
                          for values in pitch_values]
        pitch_absolute = interpolate_voiced(f0, runs, absolute_pitch)
        naive = np.interp(np.arange(f0.size), keys, f0[keys])
        naive[~voiced] = 0
        pitch_results.append((
            pitch_scores(f0, pitch_linear), pitch_scores(f0, naive),
            pitch_scores(f0, pitch_quantized), pitch_scores(f0, pitch_absolute),
            sum(len(run) for run in runs),
            np.count_nonzero(voiced & (naive == 0)),
        ))

        per_width = []
        for width in WIDTHS:
            quantized = shared_quantize(values, lsf_mean, lsf_radius, width)
            repaired = repair_lsf(quantized)
            repair_count = np.count_nonzero(np.any(np.abs(repaired - quantized) > 1e-12, axis=1))
            restored = interpolate(keys, repaired, len(lsf))
            shape_scores = recording.envelope_scores(restored)
            per_width.append((shape_scores, repair_count))
            if interval == COMPARISON_INTERVAL:
                absolute = uint_grid(values, *global_lsf_bounds, width)
                absolute_scores = recording.envelope_scores(
                    interpolate(keys, repair_lsf(absolute), len(lsf))
                )
                range_comparison.append(absolute_scores)
            if (interval, width) == (DESIGN_INTERVAL, DESIGN_WIDTH):
                power = envelope_from_lsf(restored, recording.integral, recording.weights)
                combined = recording.synthesis_db(power, pitch_quantized)
                candidate_scores = recording.input_scores(combined)
        quant_results.append((len(keys), per_width))
    return Measurements(
        baseline, recording.input_scores(recording.archive_db), archive_distance, b_to_c,
        interpolation_results, pitch_results, quant_results, range_comparison, candidate_scores,
    )


def table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "|:--|" + "--:|" * (len(headers) - 1),
    ]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def format_bands(scores, signed=False):
    spec = "+.2f" if signed else ".2f"
    return " / ".join(format(value, spec) for value in scores)


def format_pitch(scores):
    correlation, rmse = scores
    return f"{correlation:.4f} / {rmse:.2f}"


def render_report(recordings, measured, manifest, medians):
    durations = np.array([recording.samples / stage1.FS for recording in recordings])
    seconds = durations.sum()
    frames = np.array([len(recording.f0) for recording in recordings])
    voiced = np.array([np.count_nonzero(recording.f0 > 0) for recording in recordings])
    run_bits = np.array([mask_run_bits(recording.f0 > 0) for recording in recordings])
    baseline = np.mean([result.baseline for result in measured], axis=0)
    archive = np.mean([result.archive for result in measured], axis=0)
    archive_distance = max(result.archive_distance[0] for result in measured)
    b_to_c = np.mean([result.b_to_c for result in measured])
    interpolation = np.mean([result.interpolation for result in measured], axis=0)
    design = INTERVALS.index(DESIGN_INTERVAL)
    comparison = INTERVALS.index(COMPARISON_INTERVAL)

    report = f"""# Tanekoe 段2 実験1　軌跡圧縮と録音ごとの共有パラメータ

評価セット v1 の日本語 {len(recordings)} 発話、計 {seconds:.2f} 秒。各 WAV を一つの録音とし、録音ごとに共有値を計算した。段1の C と同じ 8 kHz PCM、WORLD の 5 ms 分析、10 次 LSF、合成器を使用した。

## 段1 C との対応

| 入力 WAV に対する LSD (dB) | 全帯域 | 300–3400 Hz |
|:--|--:|--:|
| 段1の保存 C WAV を再採点 | {archive[0]:.2f} | {archive[1]:.2f} |
| 今回の C 再合成（N=1・非量子化） | {baseline[0]:.2f} | {baseline[1]:.2f} |

[段1の結果](../stage1/results.md)の C は 7.82 / 7.54 dB。今回の C と保存 C の出力同士の全帯域 LSD は、最大の録音でも {archive_distance:.2e} dB。段1で 3.28 dB だった B と C の合成前の全帯域包絡 LSD も、今回の再計算で {b_to_c:.2f} dB だった。

合成音の採点は段1と同じ 32 ms Hann 窓、10 ms ホップ、512 点 FFT、入力の最大フレームパワーから 35 dB 以内の評価マスク、入力最大ビンパワーから 70 dB 下の共通フロアを使用した。共通ゲイン {SCORE_GAIN:.8f} と合成出力の float32 化も揃えた。包絡 LSD は段1の B・C 包絡比較と同じ手順で、入力の評価窓の中心に最も近い WORLD フレームを採り、パワーの dB 差をフロアなしで比較した。どちらも各フレームの周波数方向 RMS を求め、録音内で平均してから録音間を等重みで平均した。

## LSF 軌跡の間引き（非量子化）

録音の先頭から N フレーム刻みでキーを取り、末尾も残した。キー間は LSF 各成分を線形補間するか、直前のキーを保持した。合成時は元の F0・非周期性・フレームごとの包絡積分値を共通にした。各欄は全帯域 / 300–3400 Hz の順。Δ は入力 WAV に対する LSD が今回の C から何 dB 増減したかを表す。

段1の評価窓は 10 ms 間隔なので、最寄りの WORLD フレームは 1 個おきになる。固定のキー配置では N=2 の評価点がすべてキーの間にあり、N=3 では一部がキーと重なる。影響を見るため、先頭・末尾を必ず残したままキーの周期を 0〜N−1 フレーム分ずらし、同じ評価窓で採点した全位相平均も載せた。以降の量子化と費用は先頭起点の固定配置。

"""
    rows = []
    for interval, (linear, hold, delta, output_distance, phase_mean) in zip(INTERVALS, interpolation):
        rows.append((interval, interval * stage1.WORLD_HOP_MS, format_bands(linear),
                     format_bands(hold), format_bands(phase_mean), format_bands(output_distance),
                     format_bands(delta, True)))
    report += table(
        ("N", "間隔 (ms)", "対 C 包絡 LSD・線形", "対 C 包絡 LSD・保持", "対 C 包絡 LSD・全位相線形",
         "対 C 合成音 LSD・線形", "対入力の Δ・線形"),
        rows,
    )

    pitch_metrics = np.array([
        np.mean([item.pitch[index][:4] for item in measured], axis=0)
        for index in range(len(INTERVALS))
    ])
    pitch_counts = np.array([[item.pitch[index][4] for item in measured]
                             for index in range(len(INTERVALS))])
    pitch_zero = np.array([sum(item.pitch[index][5] for item in measured)
                           for index in range(len(INTERVALS))])
    pitch_rates = pitch_bits(pitch_counts).sum(axis=1) / seconds
    rows = []
    for index, interval in enumerate(INTERVALS):
        linear, naive, quantized, _ = pitch_metrics[index]
        rows.append((interval, format_pitch(linear), format_pitch(naive), pitch_zero[index],
                     format_pitch(quantized), pitch_counts[index].sum(), f"{pitch_rates[index]:.1f}"))
    report += f"""

## F0 軌跡の間引き

元の WORLD 有声区間ごとに先頭と末尾を残し、区間内で N フレーム刻みのキーから Hz 単位で線形補間した。有声・無声は元のマスクを使った。比較の全域補間は、LSF と同じ録音全体のキーで無声の 0 Hz も混ぜて線形補間し、最後に同じマスクを適用した。元の WORLD F0 が正の {voiced.sum():,} フレーム上で、録音ごとに Pearson 相関 r と RMSE を求め、録音間を等重みで平均した。6 bit は有声区間内で補間する前にキーを共有範囲で量子化した条件。キー数と bps は全録音分で、F0 の bps は録音ごとの 32 bit ヘッダー込み、有声・無声マスク別。

"""
    report += table(
        ("N", "有声区間内 r / RMSE (Hz)", "全域 r / RMSE (Hz)", "全域の有声内 0 Hz (件)",
         "有声区間内 6 bit r / RMSE (Hz)", "有声キー数", "F0 (bps)"),
        rows,
    )

    hz_per_rad = stage1.FS / (2 * np.pi)
    lsf_stats = sharing_stats([recording.lsf * hz_per_rad for recording in recordings])
    f0_stats = sharing_stats([recording.f0[recording.f0 > 0, None] for recording in recordings])
    report += """

## 録音ごとの平均と範囲の共有

全録音をまとめたフレーム重み付きの分散と最大−最小幅を、絶対値と「各録音の平均を引いた残差」で比較した。LSF は無声を含む全フレーム、F0 は有声のみ。LSF の角周波数は Hz に換算した。録音内では平均を引いても分散と最大−最小幅は同じ（全録音で数値確認済み）。中央値の列は録音ごとに別の範囲を送る場合の幅の目安で、録音内の最大−最小幅を録音間で中央値にした。平均の幅は録音ごとの平均値の最大−最小。

"""
    rows = []
    for name, (raw_var, residual_var, raw_span, residual_span, local_span, mean_span) in zip(
        [f"LSF {index}" for index in range(1, ORDER + 1)] + ["F0"],
        np.vstack([lsf_stats, f0_stats]),
    ):
        rows.append((
            name, f"{raw_var:.0f} → {residual_var:.0f}", f"{1 - residual_var / raw_var:.1%}",
            f"{raw_span:.1f} → {residual_span:.1f}", f"{1 - residual_span / raw_span:+.1%}",
            f"{local_span:.1f}", f"{mean_span:.1f}",
        ))
    report += table(
        ("成分", "全体の分散 (Hz²)", "分散減", "全体の幅 (Hz)", "幅の減少率",
         "録音内の幅の中央値 (Hz)", "平均の幅 (Hz)"),
        rows,
    )

    lsf_counts = np.array([[item.quantization[index][0] for item in measured]
                           for index in range(len(INTERVALS))])
    quant_lsd = np.empty((len(INTERVALS), len(WIDTHS), 2))
    repair = np.empty((len(INTERVALS), len(WIDTHS)), dtype=int)
    for index in range(len(INTERVALS)):
        for column in range(len(WIDTHS)):
            results = [item.quantization[index][1][column] for item in measured]
            quant_lsd[index, column] = np.mean([scores for scores, _ in results], axis=0)
            repair[index, column] = sum(count for _, count in results)
    rows = []
    for index, interval in enumerate(INTERVALS):
        cells = []
        for column, width in enumerate(WIDTHS):
            rate = envelope_bits(lsf_counts[index], width).sum() / seconds
            cells.append(f"{rate:.1f} / {quant_lsd[index, column, 0]:.2f}")
        rows.append((interval, interval * stage1.WORLD_HOP_MS, lsf_counts[index].sum(), *cells))

    report += f"""

## 包絡トラックの概算ビット費用

各録音の各成分に平均 16 bit と残差の最大絶対値 16 bit を割り当て、平均は丸め、半幅は復号平均から測って外側に丸めた。ヘッダーの固定範囲は LSF が 0–π rad、F0 が 0–1024 Hz。各キーの残差を復号平均の両側の対称範囲で等間隔に量子化した。LSF は量子化後、順序と両端を 1 Hz 以上離して補間した。F0 は正値を保つため微小な正値を下限にした。

表の各セルは **LSF 形状トラックの bps / 対 C の全帯域包絡 LSD (dB)**。録音あたり {envelope_bits(0, 0)} bit の共有ヘッダーと、末尾込みの実キー数 × 10 成分 × 量子化 bit 数を足し、全 WAV の秒数で割った。ヘッダーは平均 {len(recordings) * envelope_bits(0, 0) / seconds:.1f} bps。フレーム数、N、量子化幅は既知としてキー位置の費用を省き、フレーム利得とコンテナ費用は別とした。量子化と復号は数値で実施し、費用はシリアライズ前のビット積算。

"""
    report += table(
        ("N", "間隔 (ms)", "LSF キー数", *(f"{width} bit / 成分" for width in WIDTHS)),
        rows,
    )

    absolute_lsd = np.mean([item.absolute_lsf for item in measured], axis=0)
    rows = []
    for column, width in enumerate(WIDTHS):
        rows.append((width, f"{absolute_lsd[column, 0]:.2f}", f"{quant_lsd[comparison, column, 0]:.2f}",
                     f"{repair[comparison, column] / lsf_counts[comparison].sum():.1%}"))
    report += f"""

同じ v1 の全録音から成分ごとの絶対値の最小・最大を求め、復号側がその範囲を既知とする比較も行った。下表は N={COMPARISON_INTERVAL} の対 C 全帯域包絡 LSD (dB)。両条件とも量子化後に間隔を補正した。絶対値側の範囲は採点素材から求めており、新しい録音向けの固定範囲としては未検証。録音別の範囲は {envelope_bits(0, 0)} bit/録音の費用がある。

"""
    report += table(
        ("bit / 成分", "全録音共通の絶対値範囲", "録音別の共有範囲", "録音別で補正したキー"),
        rows,
    )

    _, _, shared_pitch, absolute_pitch = pitch_metrics[comparison]
    report += f"""

同じ比較を F0 の N={COMPARISON_INTERVAL}・{PITCH_BITS} bit で行うと、全録音共通の絶対値範囲は r / RMSE が {format_pitch(absolute_pitch)}、録音別の共有範囲は {format_pitch(shared_pitch)} だった。F0 の共有ヘッダーは平均 {len(recordings) * 2 * HEADER_BITS / seconds:.1f} bps。

## 1200 bps の見通し

F0 は各有声区間のキーで {PITCH_BITS} bit とした。有声・無声のマスクは全フレームに 1 bit ずつ持つ場合と、開始状態 1 bit に続いて有声・無声が交互に続く区間の長さを Elias ガンマ符号（長さ L ごとに 2⌊log₂ L⌋＋1 bit）で持つ場合を比較した。利得は LSF と同じキーで 6 bit/キー＋32 bit/録音、非周期性は段1 D で有声時に変化した 3000–4000 Hz 帯の二値だけを 1 bit/有声フレームと仮定した。利得と非周期性の符号化は費用の試算。下表は録音長を分母にした bps で、全体平均を表示する。残りは 1200 bps から合計を引いた値で、コンテナや追加の励起情報の予算となる。

"""
    budget_rows, candidate = [], None
    budget_options = ((COMPARISON_INTERVAL, 4, False), (DESIGN_INTERVAL, DESIGN_WIDTH, False),
                      (DESIGN_INTERVAL, DESIGN_WIDTH, True), (16, 5, False))
    for interval, width, run_length in budget_options:
        index = INTERVALS.index(interval)
        bits = np.array([
            envelope_bits(lsf_counts[index], width), pitch_bits(pitch_counts[index]),
            run_bits if run_length else frames, lsf_counts[index] * 6 + 32, voiced,
        ])
        rates = bits.sum(axis=1) / seconds
        total = rates.sum()
        budget_rows.append((interval, width, "区間長" if run_length else "1 bit/フレーム",
                            *(f"{rate:.1f}" for rate in rates),
                            f"{total:.1f}", f"{1200 - total:+.1f}"))
        if (interval, width, run_length) == (DESIGN_INTERVAL, DESIGN_WIDTH, True):
            candidate = (total, bits.sum(axis=0) / durations)
    report += table(
        ("N", "LSF bit / 成分", "マスク方式", "LSF", "F0", "有声・無声", "利得", "非周期性", "合計", "残り"),
        budget_rows,
    )

    width_index = WIDTHS.index(DESIGN_WIDTH)
    candidate_total, file_rates = candidate
    dense_rate, sparse_rate = envelope_bits(lsf_counts[[0, design]], DESIGN_WIDTH).sum(axis=1) / seconds
    shape_savings = 1 - sparse_rate / dense_rate
    candidate_scores = np.mean([item.candidate_scores for item in measured], axis=0)
    candidate_delta = candidate_scores - baseline
    linear, _, delta, _, _ = interpolation[design]
    comparison_linear, hold, _, _, _ = interpolation[comparison]
    lsf_variance_reduction = 1 - lsf_stats[:, 1].sum() / lsf_stats[:, 0].sum()
    f0_variance_reduction = 1 - f0_stats[0, 1] / f0_stats[0, 0]
    pitch_linear, pitch_naive, _, _ = pitch_metrics[comparison]
    range_increases = np.count_nonzero(lsf_stats[:, 3] > lsf_stats[:, 2])

    report += f"""

- N={DESIGN_INTERVAL}（{DESIGN_INTERVAL * stage1.WORLD_HOP_MS} ms）・{DESIGN_WIDTH} bit/成分と区間長マスクの組み合わせは **{candidate_total:.1f} bps**。録音別の平均は {file_rates.min():.1f}–{file_rates.max():.1f} bps で、{np.count_nonzero(file_rates <= 1200)}/{len(recordings)} 本が 1200 bps 以下だった。{DESIGN_WIDTH} bit での LSF 形状の費用は N=1 から {shape_savings:.1%} 減った。包絡 LSD は間引きだけで {linear[0]:.2f} dB、{DESIGN_WIDTH} bit 化込みで {quant_lsd[design, width_index, 0]:.2f} dB。間引きだけの合成音では対入力の全帯域 LSD が C から {delta[0]:+.2f} dB 増えた。LSF と F0 を表の配分で近似し、元のフレームごとの利得・非周期性で合成した場合の対入力 LSD は {format_bands(candidate_scores)} dB（C との差 {format_bands(candidate_delta, True)} dB）だった。1200 bps 以内の配分は見える。この配分での音質は、利得と励起も制限した合成と試聴で確認する必要がある。
- 録音ごとの中心化で、全体の LSF 分散の成分和は {lsf_variance_reduction:.1%}、F0 分散は {f0_variance_reduction:.1%} 減った。LSF {ORDER} 成分中 {range_increases} 成分で残差を全録音共通にした場合の最大−最小幅が広がった。録音別の範囲で量子化した N={COMPARISON_INTERVAL}・{DESIGN_WIDTH} bit の包絡 LSD は共通範囲の {absolute_lsd[width_index, 0]:.2f} dB から {quant_lsd[comparison, width_index, 0]:.2f} dB へ改善した。今回比較した幅では、録音別にすることで 1 bit/成分を削りつつ LSD を維持できた例はなかった。N={COMPARISON_INTERVAL} の 3 bit では量子化による LSF の接近・順序違反で {repair[comparison, 0]} キーに補正が必要だった。
- 直前の LSF を保持すると N={COMPARISON_INTERVAL} の包絡 LSD は {hold[0]:.2f} dB で、線形補間の {comparison_linear[0]:.2f} dB より悪かった。F0 の全域補間では無声の 0 Hz が有声側に混ざり、同じ N で RMSE は {pitch_naive[1]:.2f} Hz に達した。有声区間内に限った場合は {pitch_linear[1]:.2f} Hz だった。
- v1 は発話別の中央 F0 が {min(medians)}–{max(medians)} Hz と低〜中域に偏り、高い声をカバーしない。短い日本語の単独発話で測ったので、長い録音や話者交代を含む録音で必要な共有範囲とヘッダー費用は未検証。F0 の正解は WORLD の分析値で、聴取による評価は未実施。

## 再実行

リポジトリのルートで `.venv/bin/python experiments/stage2/run_trajectory.py` を実行するとこのファイルが再生成される。Python 環境が別の場所にある場合は、その Python のパスを使う。別名で出力するには `--output /path/to/results.md` を指定する。入力には段1の `eval/` と、照合用の `wav/C/` を使う。

Python {platform.python_version()}、NumPy {np.__version__}、SciPy {scipy.__version__}、PyWORLD {world.__version__}、SoundFile {sf.__version__}（libsndfile {sf.__libsndfile_version__}）。評価セット v1 の manifest SHA-256 は `{stage1.digest(manifest)}`。
"""
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STAGE / "results.md")
    args = parser.parse_args()
    eval_dir = stage1.STAGE / "eval"
    manifest = eval_dir / "manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 12 or sorted(row["file"] for row in rows) != sorted(
        path.name for path in eval_dir.glob("*.wav")
    ):
        raise ValueError("expected the 12 input WAVs listed in the v1 manifest")

    recordings = []
    for row in rows:
        print(f"Analyzing {row['file']}", flush=True)
        recordings.append(load_recording(eval_dir / row["file"]))
    all_lsf = np.concatenate([recording.lsf for recording in recordings])
    all_pitch = np.concatenate([recording.f0[recording.f0 > 0] for recording in recordings])
    lsf_bounds = (all_lsf.min(axis=0), all_lsf.max(axis=0))
    pitch_bounds = (all_pitch.min(), all_pitch.max())
    measured = []
    for recording in recordings:
        print(f"Measuring {recording.name}", flush=True)
        measured.append(measure(recording, lsf_bounds, pitch_bounds))
    medians = [int(row["median_f0_hz"]) for row in rows]
    args.output.write_text(render_report(recordings, measured, manifest, medians), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
