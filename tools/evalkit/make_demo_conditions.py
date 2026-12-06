"""動作デモ用の条件 WAV を作る（実コーデック出力ではない点に注意）。

eval セットの参照 WAV から、評価キットの動作確認に使う人工的な劣化条件を生成する。
ツールの確認用の「それらしい条件」であり、Tanekoe の出力でも Codec2 の出力でもない。
実験で使うときは各条件フォルダに本物の処理出力を置くこと。

条件（いずもも 8 kHz mono PCM_16 で書き出す）:
  world_full    WORLD の分析再合成（スペクトル包絡・F0 は元のまま）
  world_f0p2    同じ再合成で F0 のみ +2 semitones（F0 指標の検証用、バイアス +200 cent になるはず）
  env_coarse    スペクトル包絡を 20 ms / 40 ビンに粗くした再合成（低ビットレート帯域包絡の模擬）
  lp3000        3 kHz 低域通過（MUSHRA のアンカー相当の波形ベース劣化）
  noise_snr15   白雑音を SNR 15 dB で加算

使い方:
    python make_demo_conditions.py --ref-dir <eval> --out-root <demo/conditions>
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

import audio

WORLD_APERIODICITY = 0.05  # pyworld の d4c は 8 kHz で 1.0（完全ノイズ）に退化するため一定値を使う
ENV_FRAMES_MS = 20.0       # env_coarse の包絡フレーム間隔
ENV_BINS = 40              # env_coarse の包絡ビン数
F0_SHIFT_RATIO = 2.0 ** (2.0 / 12.0)  # +2 semitones


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="デモ用の劣化条件 WAV を生成する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--ref-dir", type=Path, required=True, help="参照 WAV のフォルダ")
    p.add_argument("--out-root", type=Path, required=True, help="<out-root>/ref と条件別フォルダを作る")
    p.add_argument("--pattern", default="*.wav")
    p.add_argument("--seed", type=int, default=1, help="雑音のシード")
    p.add_argument("--skip-world", action="store_true", help="pyworld を使う条件を省く")
    return p.parse_args(argv)


def _world_analyze(x, fs):
    """WORLD の分析（F0 は評価キット自身の推定を使う）。

    F0 を evalkit の抽出器に揃えておくことで、world_full は「F0 を変えない再合成」
    になり、F0 相関がほぼ 1 に伸びる（指標の一貫性の確認になる）。
    """
    import pyworld as pw  # 任意依存: WORLD 系の条件だけ使う
    f0, _ = audio.f0_track(x, fs)
    t = np.arange(len(f0)) * audio.F0_HOP_MS / 1000.0
    sp = pw.cheaptrick(x, f0, t, fs)
    return f0, sp


def _world_synthesize(f0, sp, fs):
    import pyworld as pw
    ap = np.full_like(sp, WORLD_APERIODICITY)
    return pw.synthesize(f0, sp, ap, fs, frame_period=5.0)


def _coarsen_envelope(sp, frame_ms=ENV_FRAMES_MS, n_bins=ENV_BINS):
    """スペクトル包絡を時間・周波数の両軸で粗くしてから元の解像度に戻す。

    sp は 5 ms 間隔のパワースペクトル包絡 (n_frames, n_freq)。
    """
    n_frames, n_freq = sp.shape
    hop = max(1, int(round(frame_ms / 5.0)))
    t_src = np.arange(0, n_frames, hop)
    t_dst = np.arange(n_frames)
    f_src = np.linspace(0.0, 1.0, n_bins)
    f_dst = np.linspace(0.0, 1.0, n_freq)
    # 周波数方向を間引く → 時間方向を間引く → 周波数方向へ戻す（すべて線形補間）
    low = np.stack([np.interp(f_src, f_dst, row) for row in sp])
    coarse = np.stack([np.interp(t_dst, t_src, low[t_src, j]) for j in range(n_bins)], axis=1)
    return np.stack([np.interp(f_dst, f_src, row) for row in coarse])


def lowpass(x, fs, cutoff_hz, order=6):
    sos = butter(order, cutoff_hz, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def add_noise(x, snr_db, rng):
    n = rng.normal(0.0, 1.0, len(x))
    n *= np.sqrt(np.mean(np.square(x)) / np.mean(np.square(n))) * 10.0 ** (-abs(snr_db) / 20.0)
    return x + n


def main(argv=None):
    args = parse_args(argv)
    files = sorted(p for p in args.ref_dir.glob(args.pattern) if p.is_file())
    if not files:
        raise SystemExit(f"参照 WAV が見つからない: {args.ref_dir}")

    if not args.skip_world:
        try:
            import pyworld  # noqa: F401
        except ImportError:
            print("警告: pyworld がないため WORLD 系の条件を省く", file=sys.stderr)
            args.skip_world = True

    ref_out = args.out_root / "ref"
    ref_out.mkdir(parents=True, exist_ok=True)
    for f in files:
        sf.write(ref_out / f.name, *audio.load_wav(f), subtype="PCM_16")

    rng = np.random.default_rng(args.seed)
    manifest = []
    for f in files:
        x, fs = audio.load_wav(f)
        conditions = {"lp3000": lowpass(x, fs, 3000.0), "noise_snr15": add_noise(x, 15.0, rng)}
        if not args.skip_world:
            f0, sp = _world_analyze(x, fs)
            conditions["world_full"] = _world_synthesize(f0, sp, fs)
            conditions["world_f0p2"] = _world_synthesize(f0 * F0_SHIFT_RATIO, sp, fs)
            conditions["env_coarse"] = _world_synthesize(f0, _coarsen_envelope(sp), fs)
        for name, y in conditions.items():
            out = args.out_root / name
            out.mkdir(parents=True, exist_ok=True)
            sf.write(out / f.name, np.clip(y, -1.0, 1.0), fs, subtype="PCM_16")
            manifest.append({"file": f.name, "condition": name, "samples": len(y), "dur_s": round(len(y) / fs, 3)})

    # 参照より長い/短い条件ができるのは正常（整列と長さ揃えの確認になる）
    man_path = args.out_root / "demo_conditions.csv"
    with open(man_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "condition", "samples", "dur_s"])
        w.writeheader()
        w.writerows(manifest)
    print(f"{len(files)} ファイル × {len(set(m['condition'] for m in manifest))} 条件を {args.out_root} に書いた")
    print(f"明細: {man_path}")


if __name__ == "__main__":
    main()
