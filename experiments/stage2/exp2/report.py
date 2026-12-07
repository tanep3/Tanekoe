"""Render the experiment measurements and rate comparisons."""

from dataclasses import dataclass

import numpy as np

from run_trajectory import envelope_bits, format_bands, stage1, table


@dataclass
class Summary:
    rate: float
    position_rate: float
    other_rate: float
    score: np.ndarray
    budget_score: np.ndarray | None
    envelope_score: float


CODERS = (
    ("absolute", 1, "絶対値 Rice"),
    ("absolute", 2, "絶対値 Huffman"),
    ("delta", 1, "差分 Rice"),
    ("delta", 2, "差分 Huffman"),
)


def summarize(setting, measurements, seconds, coder=None):
    items = [recording[setting] for recording in measurements]
    other = sum(item.other_bits for item in items) / seconds
    position = sum(item.position_bits for item in items) / seconds
    shape = sum(item.shape_bits for item in items) / seconds
    if coder is not None:
        mode, col, _ = coder
        shape = sum(item.entropy[mode][col] + envelope_bits(0, 0) for item in items) / seconds
    return Summary(
        shape + position + other, position, other,
        np.mean([item.score for item in items], axis=0),
        np.mean([item.budget_score for item in items], axis=0) if items[0].budget_score is not None else None,
        np.mean([item.envelope_score for item in items]),
    )


def coded_options(setting):
    return (None, *CODERS) if setting.quantizer == "scalar" else (None,)


def name(setting, coder):
    return setting.label if coder is None else f"{setting.label}＋{coder[2]}"


def result_row(label, summary, baseline):
    tested = summary.budget_score is not None
    return (
        label, f"{summary.rate:.1f}", f"{summary.position_rate:.1f}", format_bands(summary.score),
        f"{summary.score[0] - baseline.score[0]:+.2f}", f"{summary.envelope_score:.2f}",
        format_bands(summary.budget_score) if tested else "—",
    )


def effect(delta):
    if delta < -0.005:
        return f"{-delta:.2f} dB 改善"
    if delta > 0.005:
        return f"+{delta:.2f} dB 悪化"
    return "ほぼ同等"


def render(measurements, rows, training, provenance, sample_counts, lsf_keys, codec2, stage1_c, groups, omitted_ap_frames):
    oracles, isolated, combined, denser = groups
    baseline_setting = isolated[0]
    seconds = sum(sample_counts) / stage1.FS
    lo, hi = min(int(row["median_f0_hz"]) for row in rows), max(int(row["median_f0_hz"]) for row in rows)
    source, count, duration, vectors = training
    mean_codec2 = np.mean(codec2, axis=0)
    stage1_c = np.mean(stage1_c, axis=0)
    options = {
        (setting, coder): summarize(setting, measurements, seconds, coder)
        for group in groups for setting in group for coder in coded_options(setting)
    }
    baseline = options[baseline_setting, None]
    eligible = [key for key, result in options.items() if result.budget_score is not None and result.rate <= 1200]
    best_key = min(eligible, key=lambda key: (options[key].score[0], options[key].rate))
    best_base_keys = min((key for key in eligible if key[0] not in denser),
                         key=lambda key: (options[key].score[0], options[key].rate))
    best_budget_key = min(eligible, key=lambda key: (options[key].budget_score[0], options[key].rate))
    best, best_same, best_budget = (options[key] for key in (best_key, best_base_keys, best_budget_key))
    recovered = baseline.score[0] - best.score[0]
    recovered_fraction = recovered / (baseline.score[0] - stage1_c[0])
    if best_key == best_base_keys:
        best_text = (f"同じ {lsf_keys} キーの条件が、N=8 の追加比較を含めても最良だった。"
                     f"全帯域で基準から {recovered:.2f} dB 改善し、")
    else:
        best_text = (f"N=8 も含めた最良は **{name(*best_key)}**。"
                     f"**{best.rate:.1f} bps、{format_bands(best.score)} dB**。"
                     f"全帯域で基準から {recovered:.2f} dB 改善し、")
    best_text += (f"段1 C（{stage1_c[0]:.2f} dB）との差 "
                  f"{baseline.score[0] - stage1_c[0]:.2f} dB の **{recovered_fraction:.0%}** を回復した。")
    per_recording = [
        summarize(best_key[0], [measurement], count / stage1.FS, best_key[1])
        for measurement, count in zip(measurements, sample_counts, strict=True)
    ]
    under = sum(result.rate <= 1200 for result in per_recording)
    improved = sum(result.score[0] < measurement[baseline_setting].score[0]
                   for result, measurement in zip(per_recording, measurements, strict=True))
    intro = f"""# Tanekoe 段2 実験2　補間・制御点・配置・量子化

評価セット v1 の日本語 {len(rows)} 発話、計 {seconds:.2f} 秒で比較した。実験1の基準は **{baseline.rate:.1f} bps、LSD {format_bands(baseline.score)} dB** と再現した。

- 実験1と同じキー総数での最良は **{name(*best_base_keys)}**。**{best_same.rate:.1f} bps、{format_bands(best_same.score)} dB**。
- {best_text}
- Codec2 1200 bps の段1保存 WAV を再採点すると **{format_bands(mean_codec2)} dB**。最良条件の差は **{format_bands(best.score - mean_codec2, signed=True)} dB**（最良 − Codec2）。
- 利得と非周期性も表の配分で近似した場合、補助採点の最良は **{name(*best_budget_key)}** で **{best_budget.rate:.1f} bps、{format_bands(best_budget.budget_score)} dB**。実験1再現条件の補助採点は {format_bands(baseline.budget_score)} dB。

## 採点と費用

LSD は対入力の全帯域 / 300–3400 Hz。8 kHz PCM、WORLD 5 ms、10 次 LSF、共通ゲイン 0.90812961、32 ms Hann 窓、10 ms ホップ、512 点 FFT、段1の −35 dB 活動マスクと −70 dB フロアを実験1の実装から再利用した。録音内でフレーム平均し、録音間は等重み。bps は全録音のビット数を全録音の秒数で割った。候補選択は平均 **1200 bps 以下で全帯域 LSD 最小**、同点なら低 bps。最良条件は録音別では {under}/{len(rows)} 発話が 1200 bps 以下、{improved}/{len(rows)} 発話で全帯域 LSD が改善した。[実験1の結果](../results.md)

主採点は実験1の 9.24 dB と同様、F0 だけを全条件で N=12・6 bit の有声区間内補間に統一し、WORLD のフレーム利得・非周期性を使用した。合計 bps には実験1と同じく、F0・有声無声の区間長マスク・6 bit/LSF キーの利得（録音ごとに 32 bit の共有値）・3000–4000 Hz の有声フレーム当たり 1 bit を含む。補助採点では対数利得を同じ LSF キー配置で当てはめ、6 bit 量子化して直線補間し、非周期性は 3000–4000 Hz に段1 D の二値化を使い、下の帯域は有声時に周期的とした。v1 では下の帯域を送らないことで段1 D と異なる有声フレームが {omitted_ap_frames} 枠あった。最良条件の内訳は LSF {best.rate - best.other_rate - best.position_rate:.1f} bps、位置 {best.position_rate:.1f} bps、残りのトラック {best.other_rate:.1f} bps。録音長・方式は既知としており、コンテナは含まない。

## 1–3. 曲線、制御点、キー配置

N=12 の等間隔は 60 ms。真値のキーは WORLD 分析由来の各フレームの LSF。PCHIP では成分ごとの単調性を保つ傾き、3 次 Hermite では隣接キーから求める傾きを使った。補間後は LSF の順序と 1 Hz 以上の間隔を確保した。

制御点は全 5 ms フレームを対象に、線形最小二乗で重み付き LSF 誤差を減らす方法と、そこからさらにゲインを除いた対 C 対数包絡の擬 Huber 損失を下げる方法を測った。重みは採点窓が覆う範囲と、LSF 二乗誤差では隣接 LSF の近さから決めた。対数包絡の探索は L-BFGS-B で最大 24 反復。整数探索を併記した条件では、量子化したキーから補間し直し、隣の符号に変更して同じ損失が下がるかを 2 周調べた。復号はキー値の補間と間隔補正で済む。

適応配置は固定配置と各録音のキー数を揃え（全 {lsf_keys} キー、両端込み）、区間幅 2–32 フレームの候補から、真値の直線補間での全軌跡の重み付き LSF 二乗誤差が最小になる配置を動的計画法で求めた。中間キーは直前のキーとのフレーム差を 5 bit で送り、末尾は録音長から復元した。未量子化行の bps は、比較のためキー値を float64 で保存した場合の費用。

"""
    headers = ("条件", "合計 bps", "位置 bps", "対入力 LSD (dB)", "対基準 Δ (dB)",
               "対 C 包絡 LSD (dB)", "利得・非周期性も近似した LSD (dB)")
    body = table(headers, [result_row(setting.label, options[setting, None], baseline) for setting in oracles])
    body += """

## 1–4. 量子化した単独比較

scalar は実験1と同じ録音別の平均・半幅（計 320 bit）から復元する。VQ は 10 成分を一緒に扱う残差 VQ で、各段 256 エントリー。復号は段ごとの表引きと加算、LSF 間隔補正。符号化では幅 6 のビーム探索を使用した。モデルは復号側に固定で共有する（全 5 段で 51,200 バイト、float32）。
"""
    if provenance["train"] is None:
        body += (
            "\nFLEURS 日本語 train の音声はこの環境から取得できなかったため、"
            "評価素材と話者を共有しない規則合成音で学習した。"
            "この測定の VQ は合成音由来のコードブックでの結果で、実話者の日本語による学習効果は未測定。\n"
        )
    else:
        body += (
            "\n公式 FLEURS の train と dev/test は話者分離されている。"
            "使用した Parquet と v1 で文 ID の交差がないことも確認した。"
            "[FLEURS データカード](https://huggingface.co/datasets/google/fleurs/blob/main/README.md)\n"
        )
    body += (
        f"\n学習素材は **{source}**、{count} 本、{duration:.2f} 秒。"
        f"8 kHz の分析枠、平滑化枠、単調な周波数ワープによる拡張から {vectors:,} ベクトルを使用した。"
        "コードブックは v1 音声を開く前に作成した。\n\n"
    )
    body += table(headers, [result_row(setting.label, options[setting, None], baseline) for setting in isolated])
    body += """

## 5. 差分とエントロピー実測

scalar の整数符号をそのまま符号化した場合と、キー間の符号差を使った場合を比較した。差分の先頭キーは固定幅。Rice は録音・成分ごとに実際の長さが最小になるパラメータを 3 bit で送る。Huffman は録音内の全成分で共通の正準符号を使い、符号長表を送る。実測列は、それらの付帯情報とバイト末尾のパディングを含む LSF ペイロードから算出し、整数列の完全一致を全件確認した。H0 は録音・成分別の実測頻度から求めた理想費用（差分は先頭キー込み、符号表の費用は別）。F0、利得、マスク、非周期性と LSF の 320 bit ヘッダーは同じ費用を加算した。可逆なので合成音 LSD は符号化前後で同じ。

"""
    raw_entropy = [item[baseline_setting].entropy for item in measurements]
    entropy_rows = []
    for mode, label in (("absolute", "絶対値"), ("delta", "キー間差分")):
        ideal, rice, huff = np.sum([entry[mode] for entry in raw_entropy], axis=0) / seconds
        rice_total, huff_total = (options[baseline_setting, coder].rate for coder in CODERS if coder[0] == mode)
        entropy_rows.append((label, f"{ideal:.1f}", f"{rice:.1f}", f"{huff:.1f}",
                             f"{rice_total:.1f}", f"{huff_total:.1f}", format_bands(baseline.score)))
    body += table(
        ("4 bit scalar の符号", "H0 bps", "Rice 実測 bps", "Huffman 実測 bps",
         "Rice 合計 bps", "Huffman 合計 bps", "対入力 LSD (dB)"),
        entropy_rows,
    )
    body += """

## 組み合わせ

各条件に最小 bps の符号化を採用した。Δ は実験1再現からの全帯域差。予算を超える条件も比較に残した。N=8 は削減分で LSF キーを増やす追加比較で、F0 の配置と費用は N=12 のまま。

"""
    combination_rows = []
    for setting in combined + denser:
        coder = min(coded_options(setting), key=lambda candidate: options[setting, candidate].rate)
        combination_rows.append(result_row(name(setting, coder), options[setting, coder], baseline))
    body += table(headers, combination_rows)
    body += "\n\n最良条件の録音別結果。\n\n"
    body += table(
        ("録音", "合計 bps", "対入力 LSD (dB)", "実験1再現 LSD (dB)", "Codec2 LSD (dB)"),
        [(row["file"], f"{result.rate:.1f}", format_bands(result.score),
          format_bands(measurement[baseline_setting].score), format_bands(codec_score))
         for row, result, measurement, codec_score in zip(rows, per_recording, measurements, codec2, strict=True)],
    )
    body += f"""

## 所見

- 真値のまま直線を PCHIP に替えると全帯域で {effect(options[oracles[1], None].score[0] - options[oracles[0], None].score[0])}、Hermite では {effect(options[oracles[2], None].score[0] - options[oracles[0], None].score[0])}。4 bit での差は PCHIP が {effect(options[isolated[1], None].score[0] - baseline.score[0])}、Hermite が {effect(options[isolated[2], None].score[0] - baseline.score[0])}。
- 等間隔の制御点最適化は 4 bit のまま、LSF 二乗誤差で {effect(options[isolated[3], None].score[0] - baseline.score[0])}、対数包絡で {effect(options[isolated[4], None].score[0] - baseline.score[0])}。適応配置単独は {options[isolated[5], None].position_rate:.1f} bps の追加で {effect(options[isolated[5], None].score[0] - baseline.score[0])}。
- 40 bit 残差 VQ 単独は 4 bit scalar と同じ 40 bit/キーで、共有範囲ヘッダー分の {baseline.rate - options[isolated[8], None].rate:.1f} bps を節約し、全帯域 LSD は {effect(options[isolated[8], None].score[0] - baseline.score[0])}。
- 基準の固定幅との合計レートの差は、差分 Rice が {options[baseline_setting, CODERS[2]].rate - baseline.rate:+.1f} bps、差分 Huffman が {options[baseline_setting, CODERS[3]].rate - baseline.rate:+.1f} bps。絶対値を差分にすると H0 は {entropy_rows[0][1]} → {entropy_rows[1][1]} bps。
- v1 は発話別の中央 F0 が **{lo}–{hi} Hz** と低〜中域に偏り、高い声をカバーしない。短い単独発話での同一セット内の方式比較であり、最良条件の選択も v1 上で行った。聴感と長い録音での性能は未評価。

## 再実行

リポジトリのルートで `OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/stage2/exp2/run_interpolation.py` を実行する。別の場所に Python 環境がある場合はその実行パスを使う。並列化する場合は `--jobs 3` を追加する。既定の学習には eSpeak NG の共有ライブラリと日本語データ（Ubuntu では `libespeak-ng1` と `espeak-ng-data`）を使用する。別の経路として `--fleurs-train /path/to/train.parquet` に公式スナップショットを渡すと FLEURS の train で学習する（PyArrow が必要）。別名に出力するには `--output /path/to/results.md` を指定する。[FLEURS 公式日本語 train の Parquet](https://huggingface.co/datasets/google/fleurs/blob/86d16aee3bf3cff25a23a354882b8e36a721f9b1/ja_jp/train-00000-of-00001.parquet)

{provenance["version"]}。評価 manifest SHA-256 は `{provenance["manifest"]}`。VQ コードブック（little-endian float32）SHA-256 は `{provenance["books"]}`。
"""
    if provenance["train"]:
        body += f"学習 Parquet SHA-256 は `{provenance['train']}`。\n"
    return intro + body
