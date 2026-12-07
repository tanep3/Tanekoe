"""Generate the Experiment 3 report from the measured recording-level data."""

from dataclasses import dataclass

import numpy as np

from run_trajectory import format_bands, format_pitch, stage1, table
from run_quantization import C, CAP, DENSER, EXP2, ISOLATION, SAMPLE4, SAMPLE_RAW, SHAPES
import pitch


@dataclass
class Summary:
    rate: float
    component_rates: np.ndarray
    lsd: np.ndarray
    coded_lsd: np.ndarray | None
    envelope_lsd: float
    f0_raw: np.ndarray
    f0_clean: np.ndarray
    cents_rmse: float
    compliant: int


def summarize(recordings, key=None, capped=False):
    items = [r.scores[r.capped if capped else key] for r in recordings]
    seconds = sum(r.seconds for r in recordings)
    rates = np.sum([score.cost for score in items], axis=0) / seconds
    bits = [score.capped_bits if capped else score.bits for score in items]
    compliant = sum(bit <= int(r.samples) * CAP // stage1.FS
                    for bit, r in zip(bits, recordings, strict=True))
    auxiliary = [item.coded_lsd for item in items]
    return Summary(
        sum(bits) / seconds, rates, np.mean([item.lsd for item in items], axis=0),
        np.mean(auxiliary, axis=0) if all(score is not None for score in auxiliary) else None,
        float(np.mean([item.envelope_lsd for item in items])),
        np.mean([item.f0_raw for item in items], axis=0),
        np.mean([item.f0_clean for item in items], axis=0),
        float(np.mean([item.cents_rmse for item in items])), compliant,
    )


def bands(value):
    return "—" if value is None else format_bands(value)


def signed_delta(value):
    return f"{value:+.2f}" if abs(value) >= 0.005 else "0.00"


def score_row(name, result):
    return (name, f"{result.rate:.1f}", bands(result.lsd), format_pitch(result.f0_raw),
            bands(result.coded_lsd))


def describe(key):
    shape, config = key
    return f"{shape.name} / {config.name}"


def render(recordings, summaries, best, eligible, training, provenance):
    c = summaries[C, pitch.EXACT]
    original = summaries[SAMPLE4, pitch.HZ]
    no_quantization = summaries[SAMPLE_RAW, pitch.EXACT]
    exp2 = summaries[EXP2, pitch.HZ]
    optimum = summaries[best]
    capped = summarize(recordings, capped=True)
    shape_only = summaries[best[0], pitch.HZ]
    f0_only = summaries[EXP2, best[1]]
    original_residual = original.lsd[0] - no_quantization.lsd[0]
    quant_penalty = summaries[SAMPLE4, pitch.EXACT].lsd[0] - no_quantization.lsd[0]
    pitch_penalty = summaries[SAMPLE_RAW, pitch.HZ].lsd[0] - no_quantization.lsd[0]
    interaction = original_residual - quant_penalty - pitch_penalty
    gain = exp2.lsd[0] - optimum.lsd[0]
    capped_gain = exp2.lsd[0] - capped.lsd[0]
    seconds = sum(r.seconds for r in recordings)
    frame_changes = sum(len(r.changes) for r in recordings)
    affected = sum(bool(r.changes) for r in recordings)
    most_changed = max(recordings, key=lambda r: len(r.changes))
    lo = min(r.scores[r.capped].capped_bits / r.seconds for r in recordings)
    hi = max(r.scores[r.capped].capped_bits / r.seconds for r in recordings)
    nfiles = len(recordings)
    ntrain, duration, absolute_vectors, predicted_vectors = training
    best_vq = min((s for s in SHAPES if s.codec in ("plain", "weighted", "predictive")
                   and summaries[s, pitch.HZ].rate <= CAP), key=lambda s: summaries[s, pitch.HZ].lsd[0])
    best_vq_score = summaries[best_vq, pitch.HZ]
    vq40 = {s.codec if s.assignment_weights else "uniform": summaries[s, pitch.HZ]
            for s in SHAPES if s.codec in ("plain", "weighted") and s.width == 5}
    hz = summaries[EXP2, pitch.HZ]
    log = summaries[EXP2, pitch.SETTINGS[1]]
    log_clean = summaries[EXP2, pitch.SETTINGS[2]]
    only_model = next(s for s in pitch.SETTINGS if s.kind == "phrase" and s.interval == 0)
    model_score = summaries[EXP2, only_model]
    adaptive80 = next(p for p in pitch.SETTINGS if p.kind == "adaptive" and p.tolerance == 80 and not p.clean)
    fixed2 = next(p for p in pitch.SETTINGS if p.kind == "fixed" and p.interval == 2 and p.steps == 48 and not p.clean)
    a80_score, f2_score = summaries[EXP2, adaptive80], summaries[EXP2, fixed2]
    sorted_eligible = sorted(eligible, key=lambda key: (summaries[key].lsd[0], summaries[key].rate))

    report = [
        "# Tanekoe 段2 実験3　LSF 量子化と F0 近似",
        "",
        f"- 平均 1200 bps 以下で全帯域 LSD が最小の固定方式は **{describe(best)}**。"
        f" **{optimum.rate:.1f} bps、{bands(optimum.lsd)} dB、F0 r / RMSE {format_pitch(optimum.f0_raw)}**。",
        f"- 録音ごとの総量を 1200 bps で制限し、方式とサンプル数のヘッダーも含めると、"
        f" **{capped.rate:.1f} bps、{bands(capped.lsd)} dB、F0 r / RMSE {format_pitch(capped.f0_raw)}**。"
        f" **{capped.compliant}/{nfiles} 本**で上限を守った。",
        f"- 実験1で標本の間引き後に残った量子化と F0 近似の差は **{original_residual:+.2f} dB**。"
        f" 実験2の固定方式を起点とした今回の回復は、固定方式で **{gain:.2f} dB**"
        f"（元の差の **{gain / original_residual:.0%}** 相当）、録音別制御で **{capped_gain:.2f} dB**"
        f"（**{capped_gain / original_residual:.0%}** 相当）。",
        "",
        "## 採点とビット費用",
        "",
        f"評価音声は v1 の {nfiles} 発話、計 {seconds:.2f} 秒。段1と同じ入力 WAV を 8 kHz にそろえ、"
        "共通ゲイン、32 ms Hann 窓、10 ms ホップ、512 点 FFT、−35 dB 活動マスク、−70 dB フロアを再利用した。"
        "対入力 LSD は全帯域 / 300–3400 Hz。主採点は実験1・2に合わせて元の WORLD フレーム利得と非周期性を共通にした。"
        "補助 LSD は同じ LSF キーで近似した対数利得と、3000–4000 Hz 帯の二値の非周期性を使った合成音の値。"
        "録音内で平均した指標を録音間で等重みにした。bps は合計ビット数を合計秒数で割った。"
        "F0 は WORLD の元分析が有声としたフレームで測り、Pearson r と RMSE（Hz）を示す。差と割合は丸め前の値から計算した。"
        "cent RMSE も同じフレームで計算した。有声・無声マスクは全条件で共通。"
        " [段1](../../stage1/results.md) [実験1](../results.md) [実験2](../exp2/results.md)",
        "",
        "合計 bps には LSF、キー位置、F0、マスクの区間長、利得（32 bit と各 LSF キー 6 bit）、"
        "有声フレームあたり 1 bit の非周期性を含む。Rice とキー位置はバイト化した長さ、固定幅トラックは整数ビット積算。"
        "固定方式の比較は実験2に合わせてサンプル数と方式を既知とした。録音別制御は 32 bit のサンプル数、"
        "LSF と F0 の方式各 8 bit、録音末尾のバイト境界まで加算した。外部コンテナや共有コードブックの伝送費用は範囲外。"
        "非量子化の行は float64 を格納する費用を表示した比較用の上限。段1 C は品質参照として表示した。",
        "",
        "## 1. 実験1の +0.6 dB を分解",
        "",
        table(("LSF / F0", "合計 bps", "対入力 LSD (dB)", "F0 r / RMSE", "補助 LSD (dB)"),
              (score_row(describe(key), summaries[key]) for key in ISOLATION)),
        "",
        f"段1 C から等間隔の非量子化 LSF に間引いた差は {no_quantization.lsd[0] - c.lsd[0]:+.2f} dB。"
        f" 間引き後の条件で LSF を 4 bit にする単独効果は {quant_penalty:+.2f} dB、"
        f" F0 を 60 ms・6 bit にする単独効果は {pitch_penalty:+.2f} dB、"
        f" 両変更の交互作用は {interaction:+.2f} dB だった。",
        "",
        "## 2. LSF 量子化のみ変更",
        "",
        "F0 を Hz の N=12・6 bit に固定。LSF の位置と最適化は実験2の最良条件を使い、密配置だけキー数を増やした。"
        "絶対値 VQ は 256 ベクトルの段を重ねた。重み付き学習は隣接 LSF 間隔が狭い点を重く数え、"
        "歪みを成分別重み付き二乗誤差として割当と重心を更新した。"
        "同じ学習ベクトルと乱数初期状態を使い、均一学習で割当だけを重み付けする条件も測った。"
        "予測 VQ は偶数番および末尾を先に 32 bit で復号し、その前後のアンカーを時間で線形補間した予測に"
        " 中間キーの残差表を加える。残差 0 bit の行は予測だけ。"
        " VQ の割当は幅 6 のビーム探索、復号は表引き、加算、補間と間隔補正。",
        "",
        table(("LSF", "合計 bps", "LSF bps", "対入力 LSD (dB)", "対 C 包絡 LSD (dB)", "F0 r / RMSE",
               "補助 LSD (dB)"),
              ((s.name, f"{r.rate:.1f}", f"{r.component_rates[0]:.1f}", bands(r.lsd),
                f"{r.envelope_lsd:.2f}", format_pitch(r.f0_raw), bands(r.coded_lsd))
               for s in (*SHAPES, *DENSER) for r in [summaries[s, pitch.HZ]])),
        "",
        f"平均 1200 bps 以下の VQ 最良は {best_vq.name} の {best_vq_score.rate:.1f} bps、"
        f" {bands(best_vq_score.lsd)} dB。実験2の 5 bit scalar との差は"
        f" {best_vq_score.lsd[0] - exp2.lsd[0]:+.2f} dB、レート差は {best_vq_score.rate - exp2.rate:+.1f} bps。"
        f"同じ 40 bit VQ で、均一学習・均一割当から割当だけを重み付けした変化は"
        f" {vq40['plain'].lsd[0] - vq40['uniform'].lsd[0]:+.2f} dB、学習にも重みを入れた変化は"
        f" {signed_delta(vq40['weighted'].lsd[0] - vq40['plain'].lsd[0])} dB。"
        f"均一学習・重み付き割当の FLEURS 版は {vq40['plain'].lsd[0]:.2f} dB で、"
        "実験2の同方式で報告された eSpeak NG 版は 8.82 dB。"
        "最適化済み LSF の時系列差分は実験2で費用が増えたため、scalar は絶対値 Rice に固定した。",
        "",
        f"VQ は指定の FLEURS 日本語 train から seed 20261207 で選んだ {ntrain} 本、{duration:.2f} 秒で学習した。"
        "FLEURS の公式資料が話者を分離していると記載する train / validation を使用した。train ファイルを SHA-256 で照合し、"
        "全 train の文 ID と v1 の文 ID の不一致を確認した。Parquet と v1 manifest には比較できる話者 ID がないため、"
        "話者分離は指定の分割に依拠する。評価 WAV を開く前に学習を終了した。"
        f"絶対値 VQ は 8 kHz 分析の LSF、平滑化 LSF、周波数ワープから {absolute_vectors:,} 個、"
        f"予測残差 VQ は同じ学習音声の平滑化枠から適応配置と LSF 最小二乗で得た"
        f" 制御点 {predicted_vectors:,} 個の中間残差で学習した。"
        "共有表は 1 段 10 KiB（256 × 10 × float32）。方式ごとに使用段数分の表を復号側に保持する。"
        " [FLEURS データカード](https://huggingface.co/datasets/google/fleurs/blob/86d16aee3bf3cff25a23a354882b8e36a721f9b1/README.md#dataset-description)"
        " [論文 §2.1](https://simran-khanuja.github.io/assets/fleurs_slt.pdf#page=2)",
        "",
        "## 3. F0 近似のみ変更",
        "",
        "LSF を実験2の最良条件に固定した。N=12・6 bit の Hz と log F0 は有声区間ごとに両端を含む同じキーと"
        " 16 bit の平均・半幅を使い、量子化と補間のドメインだけを変更した。"
        "固定刻み・適応の Rice 条件は log F0 の制御点を最小二乗で当てはめ、"
        " 共通の 25 cent または 12.5 cent 刻みで量子化した。"
        "適応は区間内の最大補間誤差を閾値以下にするまで分割し、12.5 cent 刻みで量子化する。"
        "有声区間の初値を固定幅、区間内の量子化コード差を Rice、適応時の位置間隔を Elias ガンマ符号で送った。"
        "F0 では区間内の同じ物理量を予測しており、LSF 制御点の差分とは独立の測定。",
        "",
        "句候補は 160 ms 以上の無声区間で分け、log F0 の緩やかな基準線と局所の三角アクセントを"
        " 句あたり 30 bit の係数で表した。中心は 16 通り、幅は 4 通りから探索した。"
        "句＋残差はこれに有声区間内の量子化された log F0 残差を加えた。"
        "句検出と関数形を固定した、藤崎モデルの発想に沿う簡易比較。",
        "",
        f"オクターブ補正は録音全体の中央値と前後 450 ms の有声値を参照し、約 1 オクターブ離れた値で"
        f" 波形の周期性が閾値を満たす場合に 2 倍または半分にした。変更は {affected}/{nfiles} 本の {frame_changes} 枠で、"
        f"最多は {most_changed.name} の {len(most_changed.changes)} 枠。"
        "補正後の分析列に対する r / RMSE は、補正で動かした点を元 WORLD に対する誤差と区別するため併記した。"
        "補正の単独効果を測るため、WORLD の包絡と非周期性は元の F0 で分析した値を共通に使った。"
        "両分析列とも人手で検証した F0 の正解を含まない。",
        "",
        table(("F0", "合計 bps", "F0 bps", "対入力 LSD (dB)", "元 WORLD r / RMSE",
               "元 WORLD cent RMSE", "補正列 r / RMSE", "補助 LSD (dB)"),
              ((p.name, f"{r.rate:.1f}", f"{r.component_rates[2]:.1f}", bands(r.lsd), format_pitch(r.f0_raw),
                f"{r.cents_rmse:.1f}", format_pitch(r.f0_clean), bands(r.coded_lsd))
               for p in (*pitch.SETTINGS, pitch.EXACT, pitch.CLEAN_EXACT) for r in [summaries[EXP2, p]])),
        "",
        f"同じビット数の log 化で全帯域 LSD は {log.lsd[0] - hz.lsd[0]:+.2f} dB、"
        f" 元 WORLD への RMSE は {signed_delta(log.f0_raw[1] - hz.f0_raw[1])} Hz。"
        f" 補正を加えたときの変化は log 化のみから {signed_delta(log_clean.lsd[0] - log.lsd[0])} dB。"
        f" 句＋アクセントのみは F0 に {model_score.component_rates[2]:.1f} bps で、"
        f" 合成音 LSD は {model_score.lsd[0]:.2f} dB、元 WORLD への RMSE は {model_score.f0_raw[1]:.2f} Hz。",
        "",
        "## 4. 組み合わせと録音ごとの上限",
        "",
        f"固定方式は {len(eligible)} 通りが全体平均 1200 bps 以下だった。"
        "組み合わせ探索では 8 / 16 bit の絶対値 VQ と句パラメータのみの F0 を省き、個別表に残した。"
        "下表はその上位 8 通りで、全帯域 LSD、同点なら bps の順に並べた。"
        "録音別制御では同じ候補集合から、最初に各録音の合計ビット数を"
        " floor(1200 × サンプル数 / 8000) 以下に絞り、その中で同じ基準で選んだ。"
        "入力 WAV を使うエンコーダ側探索で、復号には方式ごとの表引きと補間を使う。"
        "v1 上の方式選択および同じ LSD を使った録音別最適化である。",
        "",
        table(("方式", "合計 bps", "対入力 LSD (dB)", "F0 r / RMSE", "補助 LSD (dB)", "上限内"),
              ((*score_row(name, result), f"{result.compliant}/{nfiles}")
               for name, result in [("実験2の最良固定方式", exp2),
                                    *((describe(key), summaries[key]) for key in sorted_eligible[:8]),
                                    ("録音別制御（ヘッダー込み）", capped)])),
        "",
        f"固定方式の回復 {gain:.2f} dB の内訳を実験2から一つずつ変えると、"
        f" LSF 側のみ {exp2.lsd[0] - shape_only.lsd[0]:+.2f} dB、"
        f" F0 側のみ {exp2.lsd[0] - f0_only.lsd[0]:+.2f} dB、"
        f" 同時変更の交互作用 {gain - (2 * exp2.lsd[0] - shape_only.lsd[0] - f0_only.lsd[0]):+.2f} dB。"
        f" 段1 C までに残る全帯域差は {optimum.lsd[0] - c.lsd[0]:+.2f} dB（固定方式）、"
        f" {capped.lsd[0] - c.lsd[0]:+.2f} dB（録音別制御）。"
        "元の +0.6 dB に対する割合は実験2からの回復量の目安で、異なる LSF 配置と F0 条件の差を含む。"
        f" 固定方式のレートは LSF が {exp2.component_rates[0]:.1f} → {optimum.component_rates[0]:.1f} bps、"
        f"F0 が {exp2.component_rates[2]:.1f} → {optimum.component_rates[2]:.1f} bps。",
        "",
        f"録音別制御のレート範囲は {lo:.1f}–{hi:.1f} bps。"
        "下表の固定方式と録音別制御はいずれも録音ヘッダーと末尾パディング込み。",
        "",
        table(("録音", "固定方式 bps", "制御後 bps", "使用 / 上限 (bit)", "対入力 LSD (dB)", "補助 LSD (dB)",
               "元 WORLD F0 r / RMSE", "選択した方式"),
              ((r.name, f"{r.scores[best].capped_bits / r.seconds:.1f}", f"{s.capped_bits / r.seconds:.1f}",
                f"{s.capped_bits} / {int(r.samples) * CAP // stage1.FS}",
                bands(s.lsd), bands(s.coded_lsd), format_pitch(s.f0_raw), describe(r.capped))
               for r in recordings for s in [r.scores[r.capped]])),
        "",
        "## 所見",
        "",
        "F0 がずれると倍音列の周波数が動き、短時間スペクトルをビンごとに比較する LSD に差が出る。"
        f" 実験2の LSF を固定し、F0 だけを元の全枠に戻したときの LSD 差は"
        f" {summaries[EXP2, pitch.EXACT].lsd[0] - exp2.lsd[0]:+.2f} dB。"
        f" 予算内の最良固定方式では元 WORLD との RMSE が {exp2.f0_raw[1]:.2f} →"
        f" {optimum.f0_raw[1]:.2f} Hz、cent RMSE が {exp2.cents_rmse:.1f} → {optimum.cents_rmse:.1f} cent。"
        "同じ LSF では、適応 80 cent の F0 RMSE は"
        f" {a80_score.f0_raw[1]:.2f} Hz で固定 10 ms の {f2_score.f0_raw[1]:.2f} Hz より小さく、"
        f" 全帯域 LSD は {a80_score.lsd[0]:.2f} dB で固定 10 ms の {f2_score.lsd[0]:.2f} dB より大きかった。"
        "F0 誤差と短時間スペクトルのずれは、方式の順位が一致しない場合がある。"
        "アクセントの自然さ、オクターブ補正の聴こえ方、LSD 差に対応する音の劣化は試聴で未検証。",
        "",
        "評価セット v1 は manifest の発話別 F0 中央値が 76–164 Hz で、低〜中域に偏る。"
        "高い声での F0 近似、オクターブ補正、レート制御は未検証。"
        "短い日本語発話を使った測定のため、長い録音での上限下の品質や句パラメータの挙動も未検証。",
        "",
        "## 再実行",
        "",
        "ルートから `OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/stage2/exp3/run_quantization.py --jobs 3`。"
        "既定の学習入力は `data/fleurs/ja_jp/train/0000.parquet`。"
        " `--fleurs-train` で同じファイルを別の場所から指定できる。"
        " `--output` で別ファイルに保存する。既定の出力はこの `results.md`。",
        "",
        f"{provenance['version']}。",
        "",
        f"- v1 manifest SHA-256 `{provenance['manifest']}`",
        f"- FLEURS train SHA-256 `{provenance['train']}`",
        *(f"- {name}コードブック SHA-256（little-endian float32） `{digest}`"
          for name, digest in zip(("均一", "重み付き", "予測残差"), provenance["books"], strict=True)),
        "",
    ]
    return "\n".join(report)
