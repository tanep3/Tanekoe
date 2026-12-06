#!/usr/bin/env python3
"""Run the Stage 1 A–D reconstruction experiment and regenerate its report."""

import argparse
import csv
import hashlib
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyworld as world
import scipy
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import resample_poly


STAGE = Path(__file__).resolve().parent
CONDITIONS = "ABCD"
FS = 8_000
WORLD_HOP_MS = 5
WORLD_F0_FLOOR = 60
WORLD_F0_CEIL = 500
LPC_ORDER = 10
BAND_EDGES = (0, 500, 1000, 2000, 3000, 4000)
CODEC2_FRAME = 320
CODEC2_DELAY = 160
WINDOW = np.hanning(256)
METRIC_HOP = 80
METRIC_FFT = 512
ACTIVITY_DB = -35
FLOOR_DB = -70


@dataclass
class Case:
    name: str
    median_f0: int
    reference: np.ndarray
    audio: dict[str, np.ndarray]
    f0: np.ndarray
    envelope_lsd: np.ndarray
    voiced_bands: np.ndarray


def codec2_round_trip(pcm, bin_dir):
    # One guard frame lets us retain the last input samples after delay removal.
    padded = np.pad(pcm, (0, CODEC2_FRAME + (-pcm.size % CODEC2_FRAME)))
    bits = subprocess.run(
        [bin_dir / "c2enc", "1200", "-", "-"],
        input=padded.tobytes(), stdout=subprocess.PIPE, check=True,
    ).stdout
    if len(bits) != padded.size // CODEC2_FRAME * 6:
        raise ValueError("Codec2 1200 did not emit 48 bits per frame")
    raw = subprocess.run(
        [bin_dir / "c2dec", "1200", "-", "-"],
        input=bits, stdout=subprocess.PIPE, check=True,
    ).stdout
    decoded = np.frombuffer(raw, dtype=np.int16)
    if decoded.size != padded.size:
        raise ValueError("Codec2 decoded sample count does not match its input")
    return decoded[CODEC2_DELAY:CODEC2_DELAY + pcm.size].astype(np.float64) / 32768


def world_analysis(x):
    f0, time = world.dio(
        x, FS, f0_floor=WORLD_F0_FLOOR, f0_ceil=WORLD_F0_CEIL,
        frame_period=WORLD_HOP_MS,
    )
    f0 = world.stonemask(x, f0, time, FS)
    envelope = world.cheaptrick(x, f0, time, FS, f0_floor=WORLD_F0_FLOOR)
    fft_size = 2 * (envelope.shape[1] - 1)

    # D4C's voicing test assumes a Nyquist frequency of at least 7900 Hz.
    # Keep frame times and bin spacing unchanged, then retain the 8 kHz grid.
    interpolated = resample_poly(x, 2, 1)
    ap = world.d4c(interpolated, f0, time, 2 * FS, fft_size=2 * fft_size)
    return f0, envelope, ap[:, :envelope.shape[1]].copy(order="C")


def lpc_coefficients(envelope):
    """Fit an all-pole spectrum to each WORLD power envelope."""
    ac = np.fft.irfft(envelope, axis=1)[:, :LPC_ORDER + 1]
    ac = ac / ac[:, :1]
    # A relative diagonal load keeps the recursion stable on narrow spectra.
    ac[:, 0] += 1e-8
    error = ac[:, 0].copy()
    lpc = np.ones((len(envelope), 1))
    for order in range(1, LPC_ORDER + 1):
        residual = np.sum(lpc * ac[:, order:0:-1], axis=1)
        reflection = -residual / error
        if np.any(np.abs(reflection) >= 1) or not np.isfinite(reflection).all():
            raise ValueError(f"unstable LPC fit at order {order}")
        lpc = np.pad(lpc, ((0, 0), (0, 1)))
        lpc += reflection[:, None] * lpc[:, ::-1]
        error *= 1 - reflection**2
    return lpc


def lsf_round_trip(coefficients):
    """Convert a stable even-order LPC filter to LSFs and back."""
    extended = np.append(coefficients, 0)
    symmetric = extended + extended[::-1]
    antisymmetric = extended - extended[::-1]
    p = np.polydiv(symmetric, [1, 1])[0]
    q = np.polydiv(antisymmetric, [1, -1])[0]
    roots_p, roots_q = np.roots(p), np.roots(q)
    lsf_p = np.sort(np.angle(roots_p[roots_p.imag > 0]))
    lsf_q = np.sort(np.angle(roots_q[roots_q.imag > 0]))
    if lsf_p.size != LPC_ORDER // 2 or lsf_q.size != LPC_ORDER // 2:
        raise ValueError("wrong number of LSFs")
    lsf = np.column_stack((lsf_p, lsf_q)).ravel()
    if np.any(np.diff(lsf) <= 0):
        raise ValueError("LSFs do not interleave")

    def unit_circle_polynomial(frequencies, real_root):
        upper_roots = np.exp(1j * frequencies)
        return np.poly(np.r_[real_root, upper_roots, upper_roots.conj()]).real

    p = unit_circle_polynomial(lsf[::2], -1)
    q = unit_circle_polynomial(lsf[1::2], 1)
    return (p + q)[:-1] / 2


def lsf_envelope(envelope):
    lpc = lpc_coefficients(envelope)
    reconstructed = np.stack([lsf_round_trip(frame) for frame in lpc])
    if not np.allclose(reconstructed, lpc, atol=1e-9, rtol=1e-8):
        raise ValueError("LPC/LSF round trip failed")
    fft_size = 2 * (envelope.shape[1] - 1)
    power = 1 / np.abs(np.fft.rfft(reconstructed, n=fft_size, axis=1))**2
    # Match the integral of the WORLD envelope so the fit varies its shape only.
    weights = np.ones(envelope.shape[1])
    weights[[0, -1]] = 0.5
    power *= (np.sum(envelope * weights, axis=1)
              / np.sum(power * weights, axis=1))[:, None]
    return power


def binary_aperiodicity(f0, ap):
    fft_size = 2 * (ap.shape[1] - 1)
    frequencies = np.fft.rfftfreq(fft_size, 1 / FS)
    edges = np.searchsorted(frequencies, BAND_EDGES)
    edges[-1] = frequencies.size  # Include Nyquist in the last band.
    result = np.empty_like(ap)
    voiced_frames = f0 > 0
    voiced_counts = []
    for start, stop in zip(edges[:-1], edges[1:]):
        band = slice(start, stop)
        voiced = voiced_frames & (np.mean(ap[:, band]**2, axis=1) < 0.5)
        result[:, band] = (~voiced)[:, None]
        voiced_counts.append(np.count_nonzero(voiced))
    return result, np.array(voiced_counts)


def run_case(path, median_f0, bin_dir):
    info = sf.info(path)
    if (info.samplerate, info.channels, info.subtype) != (FS, 1, "PCM_16"):
        raise ValueError(f"{path.name}: expected 8 kHz mono PCM_16 input")
    pcm, _ = sf.read(path, dtype="int16")
    x = pcm.astype(np.float64) / 32768
    audio = {"A": codec2_round_trip(pcm, bin_dir)}
    f0, envelope, ap = world_analysis(x)
    fitted = lsf_envelope(envelope)
    binary_ap, voiced_bands = binary_aperiodicity(f0, ap)
    for condition, spectrum, excitation in (
        ("B", envelope, ap), ("C", fitted, ap), ("D", fitted, binary_ap),
    ):
        audio[condition] = world.synthesize(f0, spectrum, excitation, FS, WORLD_HOP_MS)[:x.size]
    for condition, y in audio.items():
        if y.shape != x.shape or not np.isfinite(y).all() or not np.any(y):
            raise ValueError(f"{path.name} {condition}: invalid synthesis output")
    envelope_lsd = np.sqrt(np.mean((10 * np.log10(fitted / envelope))**2, axis=1))
    return Case(path.name, median_f0, x, audio, f0, envelope_lsd, voiced_bands)


def frames(x):
    return np.lib.stride_tricks.sliding_window_view(x, WINDOW.size)[::METRIC_HOP] * WINDOW


def spectral_power(windowed):
    return np.abs(np.fft.rfft(windowed, n=METRIC_FFT, axis=1))**2


def lsd(delta_db):
    return np.mean(np.sqrt(np.mean(delta_db**2, axis=1)))


def score(case, gain):
    reference = frames(case.reference * gain)
    energy = np.mean(reference**2, axis=1)
    active = energy >= energy.max() * 10**(ACTIVITY_DB / 10)
    reference_power = spectral_power(reference[active])
    floor = reference_power.max() * 10**(FLOOR_DB / 10)
    reference_db = 10 * np.log10(np.maximum(reference_power, floor))
    freq = np.fft.rfftfreq(METRIC_FFT, 1 / FS)
    telephone = (freq >= 300) & (freq <= 3400)
    scores, spectra_db = [], {}
    for condition in CONDITIONS:
        output = frames(case.audio[condition])[active]
        power = spectral_power(output)
        spectra_db[condition] = 10 * np.log10(np.maximum(power, floor))
        delta_db = spectra_db[condition] - reference_db
        rms_db = 10 * np.log10(np.mean(output**2) / np.mean(energy[active]))
        scores.append((lsd(delta_db), lsd(delta_db[:, telephone]), rms_db))

    centers = np.flatnonzero(active) * METRIC_HOP + WINDOW.size // 2
    world_frames = np.rint(centers / (FS * WORLD_HOP_MS / 1000)).astype(int)
    pairs = (
        lsd(spectra_db["C"] - spectra_db["B"]),
        lsd(spectra_db["D"] - spectra_db["C"]),
        np.mean(case.envelope_lsd[world_frames]),
    )
    return scores, pairs, np.count_nonzero(active)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_report(cases, gain, bin_dir, manifest):
    scored = [score(case, gain) for case in cases]
    scores = np.array([entry[0] for entry in scored])
    pair_means = np.mean([entry[1] for entry in scored], axis=0)
    active_counts = [entry[2] for entry in scored]
    mean = scores.mean(axis=0)
    voiced = sum(np.count_nonzero(case.f0 > 0) for case in cases)
    voiced_bands = np.sum([case.voiced_bands for case in cases], axis=0)
    sample_count = sum(case.reference.size for case in cases)
    f0_bounds = min(case.median_f0 for case in cases), max(case.median_f0 for case in cases)
    names = ("Codec2 1200 bps", "WORLD", "WORLD + LPC/LSF 10次", "C + 帯域別二値励起")
    report = f"""# Tanekoe 段1 非量子化切り分け実験 A〜D

評価セット v1 の日本語 {len(cases)} ファイル（計 {sample_count / FS:.2f} 秒）。全条件で同じ 8 kHz mono PCM を使用した。

## 条件別の平均

主指標の LSD は小さい方が基準入力に近い。各ファイル内で対象フレームを平均し、ファイル間は等重みで平均した。水準差は符号付きで、0 dB が同じ RMS を表す。

| 条件 | LSD 全帯域 (dB) ↓ | LSD 300–3400 Hz (dB) ↓ | RMS 水準差 (dB) |
|:--|--:|--:|--:|"""
    for condition, name, (full, telephone, rms) in zip(CONDITIONS, names, mean):
        report += f"\n| {condition} {name} | {full:.2f} | {telephone:.2f} | {rms:+z.2f} |"

    report += """

## ファイル別内訳

各条件欄は全帯域 LSD / 300–3400 Hz LSD / RMS 水準差（すべて dB）。Δ は全帯域 LSD の差。

| ファイル | 中央 F0 (Hz) | 評価フレーム | A | B | C | D | Δ C−B | Δ D−C |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|"""
    for case, count, values in zip(cases, active_counts, scores):
        cells = " | ".join(f"{full:.2f} / {telephone:.2f} / {rms:+z.2f}"
                           for full, telephone, rms in values)
        delta_bc, delta_cd = np.diff(values[1:, 0])
        report += (f"\n| {case.name} | {case.median_f0} | {count} | {cells} |"
                   f" {delta_bc:+z.3f} | {delta_cd:+z.3f} |")

    transitions = ((0, 1, "A→B", "Codec2 から非量子化 WORLD への方式全体の差"),
                   (1, 2, "B→C", "包絡の 10 次 LPC/LSF 近似の影響"),
                   (2, 3, "C→D", "帯域別二値励起への置き換えの影響"))
    report += "\n\n## 観察\n"
    for before, after, label, description in transitions:
        delta = scores[:, after, 0] - scores[:, before, 0]
        telephone_delta = mean[after, 1] - mean[before, 1]
        report += (f"\n- **{label}**　{description}。全帯域 {delta.mean():+z.3f} dB、"
                   f"300–3400 Hz {telephone_delta:+z.3f} dB。全帯域 LSD が増えたファイルは "
                   f"{np.count_nonzero(delta > 0)}/{len(cases)}。")
    report += f"""
- 出力同士の全帯域 LSD は B・C 間が {pair_means[0]:.2f} dB、C・D 間が {pair_means[1]:.2f} dB。B・C の合成前の包絡同士では {pair_means[2]:.2f} dB。出力同士と包絡同士の距離も、入力の評価フレームに対応する時刻で集計した。
- D の帯域別有声率（WORLD の F0 が正の {voiced:,} フレームを分母）は、"""
    report += "、".join(f"{lo}–{hi} Hz で {count / voiced:.1%}"
                         for lo, hi, count in zip(BAND_EDGES[:-1], BAND_EDGES[1:], voiced_bands))
    report += f"""。

## 実験条件と測定方法

- A は `c2enc` と `c2dec` の 1200 モード（320 サンプルごとに 48 bit、既定の後処理）。末尾をゼロでフレーム境界まで埋めてガードフレームを 1 個追加した。復号後は固定遅延 160 サンプル（20 ms）を補正し、入力サンプル数に揃えた。
- B は PyWORLD の DIO、StoneMask、CheapTrick、D4C、合成器。5 ms 間隔、DIO の探索範囲は {WORLD_F0_FLOOR}–{WORLD_F0_CEIL} Hz。D4C のみ入力を `resample_poly(x, 2, 1)` で 16 kHz に補間し、同じ F0 と時刻で推定した非周期性の 0–4 kHz ビンを用いた。F0・包絡の分析と合成は 8 kHz で行った。B〜D は入力サンプル数で末尾を切った。 [PyWORLD の 8 kHz に関する説明](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder#notice)・[回避策](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder/issues/54)
- C は B のパワー包絡を逆 FFT して得た自己相関に Levinson–Durbin 法を適用した。対角負荷は正規化した 0 次自己相関に 1e-8。10 次 LPC → 浮動小数点 LSF → LPC と往復し、全極パワー包絡を再構成した。包絡の全帯域積分を各フレームで B に合わせた。F0 と非周期性は B と共通。 [包絡からの LPC/LSF 推定の例](https://www.isca-archive.org/icslp_2002/nguyen02f_icslp.pdf)
- D は C の F0 と包絡を使い、非周期性の振幅比の二乗を帯域内で単純平均した。F0 が正で平均が 0.5 未満ならその帯域の非周期性を 0（有声）、それ以外は 1（無声）に置換した。二値の帯域別励起を WORLD 合成器で試す MELP 風の条件。 [WORLD 合成器の非周期性処理](https://github.com/mmorise/World/blob/master/src/synthesis.cpp)
- 評価には 32 ms Hann 窓、10 ms ホップ、512 点 FFT を使った。入力の最大フレームパワーから {abs(ACTIVITY_DB)} dB 以内を全条件共通の評価フレームとし、各ファイルの評価対象における入力最大 FFT ビンパワーより {abs(FLOOR_DB)} dB 下を共通フロアにした。各フレームで対数パワー差の二乗平均平方根を求め、そのフレーム平均を LSD とした。RMS 水準差は同じ窓掛け済み評価フレームの出力対入力の RMS 比を dB にした。
- WAV は 8 kHz mono の 32 bit float。試聴用のクリップ回避のため、全条件・全ファイルに共通のゲイン {gain:.8f}（{20 * np.log10(gain):+.2f} dB）を適用した。採点用の入力も同じゲインで換算した。

## 失敗した試行と評価セットの制限

- **8 kHz 直結の D4C は失敗**。予備試験では、有声判定のほぼ全フレームで全ビンの非周期性が 0.999 を超えた。D4C の有声・無声判定は 7900 Hz までの累積パワーを参照し、8 kHz 入力のナイキスト周波数を超える。採点した B〜D には上記の回避策を共通に適用した。 [WORLD の D4C 実装](https://github.com/mmorise/World/blob/master/src/d4c.cpp)
- FLEURS 日本語 validation 由来の 12 発話で、F0 はおおむね 76〜170 Hz の低〜中域に偏る。manifest の発話別中央 F0 の実測範囲は {f0_bounds[0]}〜{f0_bounds[1]} Hz。高い声を含まないため、この結果の適用範囲は今回の評価セットに限られる。LSD はスペクトルの差を測る。聞き取りやすさと自然さの主観評価は今回未実施。

## 再実行

リポジトリのルートから `.venv/bin/python experiments/stage1/run_abcd.py` を実行する。`wav/A/`〜`wav/D/` と `results.md` を再生成する。別の出力先には `--output-dir`、別の Codec2 バイナリの場所には `--codec2-bin-dir` を指定できる。

既定の Codec2 バイナリ保存先は `/tmp/codec2/build/src`。再ビルド時は drowe67/codec2 の `310777b1c6f1af0bc7c72f5b32f80f6fd9136962` を `/tmp/codec2` にチェックアウトし、`cmake -S /tmp/codec2 -B /tmp/codec2/build -DCMAKE_BUILD_TYPE=Release` と `cmake --build /tmp/codec2/build --target c2enc c2dec` を使う。

Python {platform.python_version()}、NumPy {np.__version__}、SciPy {scipy.__version__}、PyWORLD {world.__version__}、SoundFile {sf.__version__}（libsndfile {sf.__libsndfile_version__}）。

| ファイル | SHA-256 |
|:--|:--|
| `eval/manifest.csv` | `{digest(manifest)}` |
| `c2enc` | `{digest(bin_dir / 'c2enc')}` |
| `c2dec` | `{digest(bin_dir / 'c2dec')}` |
"""
    library = bin_dir / "libcodec2.so"
    if library.is_file():
        report += f"| `libcodec2.so` | `{digest(library)}` |\n"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec2-bin-dir", type=Path, default=Path("/tmp/codec2/build/src"))
    parser.add_argument("--output-dir", type=Path, default=STAGE)
    args = parser.parse_args()
    eval_dir = STAGE / "eval"
    manifest = eval_dir / "manifest.csv"
    destination = args.output_dir.resolve()
    if destination.is_relative_to(eval_dir):
        parser.error("--output-dir must be outside eval/")
    bin_dir = args.codec2_bin_dir.resolve()

    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    inputs = sorted(eval_dir.glob("*.wav"))
    if len(rows) != 12 or sorted(row["file"] for row in rows) != [path.name for path in inputs]:
        raise ValueError("expected the 12 input WAVs listed in the v1 manifest")
    f0_medians = {row["file"]: int(row["median_f0_hz"]) for row in rows}
    cases = []
    for path in inputs:
        print(f"Running A–D for {path.name}", flush=True)
        try:
            cases.append(run_case(path, f0_medians[path.name], bin_dir))
        except Exception as exc:
            raise RuntimeError(f"Stage 1 failed for {path.name}: {exc}") from exc

    peak = max(np.max(np.abs(y)) for case in cases for y in case.audio.values())
    gain = min(1.0, 0.99 / peak)
    for case in cases:
        for condition in CONDITIONS:
            # Match the representation on disk before scoring.
            case.audio[condition] = (case.audio[condition] * gain).astype(np.float32)
    report = render_report(cases, gain, bin_dir, manifest)
    for condition in CONDITIONS:
        directory = destination / "wav" / condition
        directory.mkdir(parents=True, exist_ok=True)
        for case in cases:
            wavfile.write(directory / case.name, FS, case.audio[condition])
    (destination / "results.md").write_text(report, encoding="utf-8")
    print(f"Wrote {len(cases) * len(CONDITIONS)} WAVs and {destination / 'results.md'}")


if __name__ == "__main__":
    main()
