"""評価キットのセルフテスト: 自明なケースで指標の計算が正しいことを確認する。

使い方:
    python selftest.py                    # 基本チェック（外部データ不要）
    python selftest.py --eval-dir <dir>   # eval セットの manifest との照合も行う
    python selftest.py --out selftest_report.txt   # 結果をファイルにも残す

確認すること（結果の記録は README.md の「指標の検証記録」）:
  A. 同一ファイル同士: LSD = 0、F0 相関 = 1、RMSE = 0
  B. 一定ゲイン ±6.0206 dB: LSD がちょうど 6.0206 dB になる（対数スペクトル距離の定義確認）
  C. 遅延挿入: 整列ありなら LSD ≈ 0、整列なしなら大きい（遅れ推定の向き・量の確認）
  D. 既知の F0 の合成音声: 抽出誤差が数 cent、オクターブ誤差がほぼ 0
  E. F0 を +2 semitones シフト: bias ≈ +200 cent、相関 ≈ 1（F0 指標の縮尺確認）
  F. 抑揚を反転: 相関 ≈ -1（相関が自明に 1 になっていないことの確認）
  G. 無音・短尺・サンプルレート不一致で落ちないこと
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.signal import lfilter, resample_poly

import audio

FS = 8000
FORMANTS = [(500.0, 80.0, 1.0), (1500.0, 100.0, 0.7), (2500.0, 150.0, 0.45), (3500.0, 200.0, 0.25)]


def synth_vowel(fs, f0_hz, dur_s=2.0, hop_ms=5.0, formants=FORMANTS, noise=0.02, seed=0):
    """既知の F0 軌跡を持つ母音風信号と真値の F0 を返す。

    励振は帯域制限された高調波合成（位相は連続）で作る。サンプル格子にパルスを置く方法は
    パルス間隔が標本化の誤差（±0.5 サンプル）で揺らぎ、本当に周期性が乱れた信号になるため
    使わない。
    """
    n = int(fs * dur_s)
    t = np.arange(n) / fs
    n_frames = int(dur_s * 1000.0 / hop_ms) + 1
    t_frames = np.arange(n_frames) * hop_ms / 1000.0
    src_f0 = np.asarray(f0_hz, dtype=float)
    if src_f0.ndim == 0:
        contour = np.full(n_frames, float(src_f0))
    else:  # 与えられた輪郭をフレーム時刻に線形補間して伸縮する
        contour = np.interp(t_frames, np.linspace(0.0, t_frames[-1], len(src_f0)), src_f0)
    f0_at_t = np.interp(t, t_frames, contour)
    phase = np.cumsum(2.0 * np.pi * f0_at_t / fs)
    n_harm = max(1, int(0.95 * fs / 2.0 / np.max(contour)))
    src = np.zeros(n)
    for k in range(1, n_harm + 1):
        src += np.cos(k * phase) / k                     # のこぎり波（1/k 減衰）
    y = src
    for f, bw, gain in formants:
        r = np.exp(-np.pi * bw / fs)
        theta = 2.0 * np.pi * f / fs
        y = lfilter([gain * (1 - r * np.cos(theta))], [1.0, -2.0 * r * np.cos(theta), r * r], y)
    y = y / np.abs(y).max()
    rng = np.random.default_rng(seed)
    y = y + rng.normal(0.0, noise, n)
    truth = np.interp(np.arange(len(audio.f0_track(y, fs)[0])) * hop_ms / 1000.0, t_frames, contour)
    return y, truth


def lsd_of(ref, test, fs=FS, align=False, **kw):
    lag = audio.estimate_lag(ref, test, fs)[0] if align else 0
    r, t = audio.apply_lag(ref, test, lag)
    p_ref, freqs = audio.stft_power(r, fs)
    p_test, _ = audio.stft_power(t, fs)
    mask = audio.speech_frame_mask(p_ref)
    return float(np.mean(audio.lsd_per_frame(p_ref[mask], p_test[mask], freqs, **kw)))


def f0_metrics(ref, test, fs=FS, align=False, **kw):
    lag = audio.estimate_lag(ref, test, fs)[0] if align else 0
    r, t = audio.apply_lag(ref, test, lag)
    return audio.f0_compare(audio.f0_track(r, fs)[0], audio.f0_track(t, fs)[0])


def main(argv=None):
    ap = argparse.ArgumentParser(description="評価キットのセルフテスト")
    ap.add_argument("--eval-dir", type=Path, default=None,
                    help="eval セット（*.wav と manifest.csv）を指定すると F0 の照合も行う")
    ap.add_argument("--out", type=Path, default=None, help="結果をテキストファイルにも書く")
    args = ap.parse_args(argv)

    results = []

    def check(name, expected, measured, ok, note=""):
        results.append((name, expected, measured, "PASS" if ok else "FAIL", note))

    speech, _ = synth_vowel(FS, 110.0)
    speech = np.tile(speech, 3)                      # 6 s

    # A. 同一ファイル同士
    m = f0_metrics(speech, speech)
    same_lsd = lsd_of(speech, speech)
    check("A1 同一信号の LSD", "0.0000 dB", f"{same_lsd:.6f} dB", abs(same_lsd) < 1e-9)
    check("A2 同一信号の F0 相関", "1.0000", f"{m['corr']:.6f}", abs(m["corr"] - 1.0) < 1e-9)
    check("A3 同一信号の F0 RMSE", "0.0 cent", f"{m['rmse_cents']:.4f}", m["rmse_cents"] < 1e-6)
    check("A4 同一信号の VUV 不一致", "0.0 %", f"{100 * m['vuv_err']:.4f}", m["vuv_err"] < 1e-9)

    # B. 一定ゲイン（LSD はレベル差に効く。10log10(0.25) = -6.0206 dB）
    for gain_db, label in [(-6.0206, "B1 -6.0206 dB（振幅 0.5 倍）"), (6.0206, "B2 +6.0206 dB（振幅 2 倍）")]:
        g = 10.0 ** (gain_db / 20.0)
        v = lsd_of(speech, speech * g)
        check(label, "6.0206 dB", f"{v:.6f} dB", abs(v - 6.0206) < 0.01)

    # C. 遅延挿入と整列
    delay = int(0.020 * FS)                          # 20 ms
    delayed = np.concatenate([np.zeros(delay), speech])
    lag, peak = audio.estimate_lag(speech, delayed, FS)
    v_aligned = lsd_of(speech, delayed, align=True)
    v_raw = lsd_of(speech, delayed, align=False)
    check("C1 遅延 20 ms の推定ラグ", "+160 サンプル", f"{lag} サンプル (peak {peak:.3f})",
          lag == delay)
    check("C2 遅延を整列した後の LSD", "≈0 dB", f"{v_aligned:.4f} dB", v_aligned < 0.05)
    check("C3 整列しない場合の LSD", "大きい（>1 dB）", f"{v_raw:.4f} dB", v_raw > 1.0)

    # D. 既知の F0 の抽出精度
    cents_all, oct_all, vaf = [], [], []
    for f0 in (60.0, 75.0, 100.0, 130.0, 165.0, 200.0, 300.0):
        y, tr = synth_vowel(FS, f0)
        est, _ = audio.f0_track(y, FS)
        both = (est > 0) & (tr > 0)
        e = np.abs(1200.0 * np.log2(est[both] / tr[both]))
        cents_all.append(np.median(e))
        oct_all.append(100.0 * np.mean(e > 600.0))
        vaf.append(100.0 * np.mean(est > 0))
    med = float(np.median(cents_all))
    worst_oct = float(np.max(oct_all))
    check("D1 既知 F0 の抽出誤差（中央値）", "< 10 cent",
          f"{med:.1f} cent（F0 60–300 Hz の 7 条件、有声率 {min(vaf):.0f}–{max(vaf):.0f}%）",
          med < 10.0)
    check("D2 オクターブ誤差率（最悪条件）", "< 2 %", f"{worst_oct:.2f} %", worst_oct < 2.0)

    # E. F0 を +2 semitones（1200*log2(2^(2/12)) = 200 cent）
    base = 110.0 * (1.0 + 0.08 * np.sin(2.0 * np.pi * np.arange(400) / 400.0 * 2.0))
    a, _ = synth_vowel(FS, base, dur_s=2.0, seed=1)
    b, _ = synth_vowel(FS, base * 2.0 ** (2.0 / 12.0), dur_s=2.0, seed=1)
    m = f0_metrics(a, b)
    check("E1 +2 semitones の F0 バイアス", "+200.0 cent", f"{m['bias_cents']:+.1f} cent",
          abs(m["bias_cents"] - 200.0) < 10.0)
    check("E2 +2 semitones の F0 相関", "≈1.0", f"{m['corr']:.4f}", m["corr"] > 0.99)
    check("E3 +2 semitones の F0 RMSE", "≈200 cent", f"{m['rmse_cents']:.1f} cent",
          abs(m["rmse_cents"] - 200.0) < 15.0)

    # F. 抑揚を反転（負の対照）
    rise = np.linspace(100.0, 160.0, 400)
    fall = np.linspace(160.0, 100.0, 400)
    m = f0_metrics(synth_vowel(FS, rise, seed=2)[0], synth_vowel(FS, fall, seed=2)[0])
    check("F1 抑揚を反転した場合の F0 相関", "≈-1.0", f"{m['corr']:.4f}", m["corr"] < -0.9)

    # G. 境界系（落ちなければよい）
    silence = np.zeros(FS)
    m = f0_metrics(speech, silence)
    v = lsd_of(speech, silence)
    g_ok = np.isfinite(v) and np.isnan(m["corr"]) and m["n_both"] == 0
    check("G1 無声との比較（LSD は有限値、F0 は n/a）", "クラッシュしない",
          f"LSD {v:.1f} dB / F0 相関 n/a（両者有声 0 フレーム）", bool(g_ok))
    short = speech[: int(0.05 * FS)]                # 50 ms（LSD 窓 32 ms より短い）
    try:
        f0_metrics(short, short)
        lsd_of(short, short)
        ok = True
        note = "50 ms の入力で例外なし"
    except Exception as exc:  # noqa: BLE001 - 例外の種類を問わず検出したい
        ok, note = False, f"例外: {exc}"
    check("G2 短い入力", "クラッシュしない", note, ok)
    try:
        up = resample_poly(speech, 2, 1)
        x = audio.match_rate(up, 2 * FS, FS)
        v = lsd_of(speech, x)
        ok = np.isfinite(v)
        note = (f"16 kHz → 8 kHz で評価し LSD {v:.2f} dB"
                "（往復リサンプルのアンチエイリアスで完全な 0 にはならない）")
    except Exception as exc:  # noqa: BLE001
        ok, note = False, f"例外: {exc}"
    check("G3 サンプルレート不一致", "クラッシュしない（有限値）", note, ok and v < 3.0)

    # H. eval セットの manifest との照合（任意）。manifest の median_f0_hz は別実装で
    #    作られた参考値なので、桁が合っているかの確認として使う（一致を要求しない）。
    if args.eval_dir is not None:
        man = args.eval_dir / "manifest.csv"
        if man.is_file():
            rows = []
            for r in csv.DictReader(open(man, encoding="utf-8")):
                path = args.eval_dir / r["file"]
                if not path.is_file():
                    continue
                x, fs = audio.load_wav(path)
                est, _ = audio.f0_track(x, fs)
                vaf = 100.0 * float(np.mean(est > 0))
                med = float(np.median(est[est > 0])) if (est > 0).any() else float("nan")
                rows.append((r["file"], float(r["median_f0_hz"]), med, vaf))
            abs_err = np.array([abs(m - ref) for _, ref, m, _ in rows])
            n_within = int(np.sum(abs_err < 10.0))
            check("H1 manifest の median_f0_hz との差（中央値）", "< 10 Hz（参考値との桁の確認）",
                  f"{np.nanmedian(abs_err):.2f} Hz、±10 Hz 以内 {n_within}/{len(rows)} ファイル",
                  np.nanmedian(abs_err) < 10.0)
            worst = int(np.nanargmax(abs_err))
            fn, ref, med, vaf = rows[worst]
            check("H2 一致しなかったファイル（参考）", "低声は推定器間でも不一致になる",
                  f"{fn}: manifest {ref:.0f} Hz / 抽出 {med:.1f} Hz（有声率 {vaf:.0f}%）", True)

    # 表示と保存
    name_w = max(len(r[0]) for r in results)
    lines = ["評価キット セルフテスト", "=" * 72,
             f"{'チェック':{name_w}s}  {'期待値':<24s} {'測定値':<28s} 結果",
             "-" * 72]
    for name, exp, got, verdict, _ in results:
        lines.append(f"{name:{name_w}s}  {exp:<24s} {got:<28s} {verdict}")
    n_fail = sum(1 for r in results if r[3] == "FAIL")
    lines += ["-" * 72, f"{len(results)} 項目中 {len(results) - n_fail} 項目合格、{n_fail} 項目不合格"]
    text = "\n".join(lines)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"\n{args.out} に書いた")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
