"""客観指標ツール: 参照 WAV と条件別 WAV フォルダ群から LSD と F0 相関を計算する。

使い方（例）:
    python compute_metrics.py --root demo/conditions --out-dir demo/metrics

入力レイアウト（--root を使う場合）:
    <root>/ref/*.wav            参照（オリジナル）
    <root>/<条件名>/*.wav        各条件の処理出力。参照と同じファイル名を持つこと

出力:
    metrics_by_file.csv   ファイル × 条件の明細
    metrics_summary.csv   条件別の平均 ± 標準偏差
    metrics.md            上記 2 つの Markdown テーブル
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

import audio


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="参照 WAV と条件別 WAV フォルダ群から LSD / F0 相関を計算する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--root", type=Path, help="ref/ と条件別サブフォルダを置いたルート")
    p.add_argument("--ref-subdir", default="ref", help="--root 配下の参照フォルダ名")
    p.add_argument("--ref-dir", type=Path, help="--root を使わないときの参照フォルダ")
    p.add_argument("--condition", action="append", default=[], metavar="NAME=PATH",
                   help="--root を使わないときの条件（複数回指定可）")
    p.add_argument("--pattern", default="*.wav", help="対象ファイルのグロブ")
    p.add_argument("--out-dir", type=Path, default=Path("metrics_out"), help="出力先")
    p.add_argument("--name", default="metrics", help="出力ファイルの接頭辞")

    g = p.add_argument_group("整列")
    g.add_argument("--no-align", action="store_true", help="遅れ推定を行わない")
    g.add_argument("--max-lag-ms", type=float, default=40.0, help="探索する遅れの上限 (ms)")

    g = p.add_argument_group("LSD")
    g.add_argument("--lsd-window-ms", type=float, default=audio.LSD_WINDOW_MS)
    g.add_argument("--lsd-hop-ms", type=float, default=audio.LSD_HOP_MS)
    g.add_argument("--lsd-fmin", type=float, default=0.0, help="LSD に使う下限周波数 (Hz)")
    g.add_argument("--lsd-fmax", type=float, default=0.0, help="LSD に使う上限周波数 (Hz)、0 でナイキスト")
    g.add_argument("--silence-db", type=float, default=audio.LSD_SILENCE_DB,
                   help="参照がこの dB 以上下がるフレームを無音として除外")
    g.add_argument("--level-align", choices=["none", "rms"], default="none",
                   help="rms: 評価前に test の RMS を ref に合わせる（レベル差を LSD から除外）")

    g = p.add_argument_group("F0")
    g.add_argument("--f0-min", type=float, default=audio.F0_MIN_HZ)
    g.add_argument("--f0-max", type=float, default=audio.F0_MAX_HZ)
    g.add_argument("--f0-hop-ms", type=float, default=audio.F0_HOP_MS)
    g.add_argument("--f0-window-ms", type=float, default=audio.F0_WINDOW_MS)
    g.add_argument("--voicing-thresh", type=float, default=audio.F0_VOICING_THRESH,
                   help="YIN の CMND しきい値（小さいほど有声判定が厳しい）")
    g.add_argument("--f0-median-frames", type=int, default=audio.F0_MEDIAN_FRAMES,
                   help="F0 軌跡のメディアン平滑幅（フレーム数、1 で無効）")
    return p.parse_args(argv)


def resolve_inputs(args):
    """(参照フォルダ, [(条件名, フォルダ)]) を決める。"""
    if args.root is not None:
        ref_dir = args.root / args.ref_subdir
        conds = [(d.name, d) for d in sorted(args.root.iterdir())
                 if d.is_dir() and d.name != args.ref_subdir]
        return ref_dir, conds
    if args.ref_dir is None or not args.condition:
        raise SystemExit("--root か、--ref-dir と --condition の両方を指定してください")
    conds = []
    for item in args.condition:
        if "=" not in item:
            raise SystemExit(f"--condition は NAME=PATH 形式で指定してください: {item}")
        name, path = item.split("=", 1)
        conds.append((name, Path(path)))
    return args.ref_dir, conds


def eval_pair(ref, test, fs, args):
    """参照 1 本と test 1 本の指標を dict で返す。"""
    test = audio.match_rate(test, fs, fs)
    lag, align_corr = (0, 0.0) if args.no_align else audio.estimate_lag(
        ref, test, fs, max_lag_ms=args.max_lag_ms)
    ref, test = audio.apply_lag(ref, test, lag)

    if args.level_align == "rms":
        r_rms = float(np.sqrt(np.mean(np.square(ref))))
        t_rms = float(np.sqrt(np.mean(np.square(test))))
        if t_rms > 0 and r_rms > 0:
            test = test * (r_rms / t_rms)

    p_ref, freqs = audio.stft_power(ref, fs, args.lsd_window_ms, args.lsd_hop_ms)
    p_test, _ = audio.stft_power(test, fs, args.lsd_window_ms, args.lsd_hop_ms)
    fmax = args.lsd_fmax if args.lsd_fmax > 0 else None
    mask = audio.speech_frame_mask(p_ref, args.silence_db)
    lsd = float(np.mean(audio.lsd_per_frame(p_ref[mask], p_test[mask], freqs,
                                            args.lsd_fmin, fmax))) if mask.any() else float("nan")

    f0_ref, _ = audio.f0_track(ref, fs, args.f0_hop_ms, args.f0_window_ms,
                               args.f0_min, args.f0_max, args.voicing_thresh,
                               audio.F0_SILENCE_DB, args.f0_median_frames)
    f0_test, _ = audio.f0_track(test, fs, args.f0_hop_ms, args.f0_window_ms,
                                args.f0_min, args.f0_max, args.voicing_thresh,
                                audio.F0_SILENCE_DB, args.f0_median_frames)
    f0m = audio.f0_compare(f0_ref, f0_test)

    return {
        "lsd_db": lsd,
        "f0_corr": f0m["corr"],
        "f0_rmse_cents": f0m["rmse_cents"],
        "f0_bias_cents": f0m["bias_cents"],
        "vuv_err_pct": 100.0 * f0m["vuv_err"] if not math.isnan(f0m["vuv_err"]) else float("nan"),
        "lag_ms": 1000.0 * lag / fs,
        "align_corr": align_corr,
        "n_frames_lsd": int(mask.sum()),
        "n_both_f0": f0m["n_both"],
    }


def run(args):
    ref_dir, conds = resolve_inputs(args)
    files = sorted(p for p in ref_dir.glob(args.pattern) if p.is_file())
    if not files:
        raise SystemExit(f"参照 WAV が見つからない: {ref_dir}/{args.pattern}")
    if not conds:
        raise SystemExit(f"条件フォルダが見つからない: {args.root}")

    rows, missing = [], []
    for f in files:
        ref, fs = audio.load_wav(f)
        for name, cdir in conds:
            path = cdir / f.name
            if not path.is_file():
                missing.append((f.name, name))
                continue
            test, _ = audio.load_wav(path)
            m = eval_pair(ref, test, fs, args)
            rows.append({"file": f.name, "condition": name, **m})

    if not rows:
        raise SystemExit("評価できるファイル・条件の組がない")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, [c for c, _ in conds])
    write_csv(rows, summary, args)
    write_markdown(rows, summary, args, missing)
    print_report(summary, missing)


FIELDS = ["file", "condition", "lsd_db", "f0_corr", "f0_rmse_cents", "f0_bias_cents",
          "vuv_err_pct", "lag_ms", "align_corr", "n_frames_lsd", "n_both_f0"]


def write_csv(rows, summary, args):
    with open(args.out_dir / f"{args.name}_by_file.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    with open(args.out_dir / f"{args.name}_summary.csv", "w", newline="", encoding="utf-8") as fh:
        fields = ["condition", "n_files", "lsd_db_mean", "lsd_db_sd", "f0_corr_mean", "f0_corr_sd",
                  "f0_rmse_cents_mean", "f0_bias_cents_mean", "vuv_err_pct_mean", "lag_ms_mean"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for s in summary:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in s.items()
                        if k in fields})


def summarize(rows, order):
    """条件ごとの平均・標準偏差（不偏標準偏差）をまとめる。"""
    out = []
    for cond in order:
        sub = [r for r in rows if r["condition"] == cond]
        if not sub:
            continue
        vals = lambda k: np.array([r[k] for r in sub], dtype=float)
        out.append({
            "condition": cond,
            "n_files": len(sub),
            "lsd_db_mean": float(np.nanmean(vals("lsd_db"))),
            "lsd_db_sd": float(np.nanstd(vals("lsd_db"), ddof=1)) if len(sub) > 1 else 0.0,
            "f0_corr_mean": float(np.nanmean(vals("f0_corr"))),
            "f0_corr_sd": float(np.nanstd(vals("f0_corr"), ddof=1)) if len(sub) > 1 else 0.0,
            "f0_rmse_cents_mean": float(np.nanmean(vals("f0_rmse_cents"))),
            "f0_bias_cents_mean": float(np.nanmean(vals("f0_bias_cents"))),
            "vuv_err_pct_mean": float(np.nanmean(vals("vuv_err_pct"))),
            "lag_ms_mean": float(np.mean(vals("lag_ms"))),
        })
    return out


def _fmt(v, nd=2, scale=1.0):
    return "n/a" if (isinstance(v, float) and math.isnan(v)) else f"{v * scale:.{nd}f}"


def table(header, body):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return lines


def print_report(summary, missing):
    print("\n".join(table(["条件", "LSD (dB) ↓", "F0 相関 ↑", "F0 RMSE (cent) ↓", "VUV 不一致 (%) ↓"],
                          [[s["condition"], f"{_fmt(s['lsd_db_mean'])} ± {_fmt(s['lsd_db_sd'])}",
                            f"{_fmt(s['f0_corr_mean'], 3)} ± {_fmt(s['f0_corr_sd'], 3)}",
                            _fmt(s["f0_rmse_cents_mean"], 1), _fmt(s["vuv_err_pct_mean"], 1)]
                           for s in summary])))
    for fn, cond in missing:
        print(f"警告: {cond}/{fn} が無いためスキップ", file=sys.stderr)


def write_markdown(rows, summary, args, missing):
    conds = [s["condition"] for s in summary]
    files = sorted({r["file"] for r in rows})
    idx = {(r["file"], r["condition"]): r for r in rows}

    lines = [ "# 客観指標（LSD / F0 相関）", "",
              f"- 参照: `{args.ref_dir if args.ref_dir is not None else args.root / args.ref_subdir}`",
              f"- 条件数: {len(conds)}、ファイル数: {len(files)}",
              f"- 設定: LSD 窓 {args.lsd_window_ms:g} ms / ホップ {args.lsd_hop_ms:g} ms / "
              f"帯域 {args.lsd_fmin:g}–{args.lsd_fmax if args.lsd_fmax > 0 else 'ナイキスト'} Hz、"
              f"F0 {args.f0_min:g}–{args.f0_max:g} Hz / ホップ {args.f0_hop_ms:g} ms / "
              f"窓 {args.f0_window_ms:g} ms、しきい値 {args.voicing_thresh:g}、"
              f"メディアン平滑 {args.f0_median_frames} フレーム、"
              f"整列 {'なし' if args.no_align else f'あり（±{args.max_lag_ms:g} ms）'}、"
              f"レベル整合 {args.level_align}", "",
              "↓ は小さいほど良い、↑ は大きいほど良い。LSD は dB。", "" ]

    lines += ["## 条件別サマリ", ""]
    lines += table(["条件", "LSD (dB) ↓", "F0 相関 ↑", "F0 RMSE (cent) ↓",
                    "F0 バイアス (cent)", "VUV 不一致 (%) ↓", "遅れ (ms)", "ファイル数"],
                   [[s["condition"], f"{_fmt(s['lsd_db_mean'])} ± {_fmt(s['lsd_db_sd'])}",
                     f"{_fmt(s['f0_corr_mean'], 3)} ± {_fmt(s['f0_corr_sd'], 3)}",
                     _fmt(s["f0_rmse_cents_mean"], 1), _fmt(s["f0_bias_cents_mean"], 1),
                     _fmt(s["vuv_err_pct_mean"], 1), _fmt(s["lag_ms_mean"]), s["n_files"]]
                    for s in summary])

    for key, title, nd in [("lsd_db", "ファイル別 LSD (dB) ↓", 2),
                           ("f0_corr", "ファイル別 F0 相関 ↑", 3)]:
        lines += ["", f"## {title}", ""]
        body = [[f] + [_fmt(idx[(f, c)][key], nd) for c in conds] for f in files]
        mean_row = ["**平均**"] + [_fmt(s[key + "_mean"], nd) for s in summary]
        lines += table(["ファイル"] + conds, body + [mean_row])

    if missing:
        lines += ["", "## 欠損ファイル（スキップ）", ""]
        lines += [f"- `{c}/{f}`" for f, c in missing]

    out = args.out_dir / f"{args.name}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
