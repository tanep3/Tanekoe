"""評価キット共通の音声処理（読み込み・整列・LSD・F0）。

指標の定義と実装上の決め事は README.md の「指標の定義」を参照。
numpy / scipy / soundfile のみに依存する（F0 は自前の YIN 実装）。
"""
from __future__ import annotations

import numpy as np
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import resample_poly

# 既定の分析パラメータ（8 kHz モノラル話音を想定）
LSD_WINDOW_MS = 32.0     # LSD の窓長（2の冪に切り上げる）
LSD_HOP_MS = 8.0         # LSD のフレーム間隔
LSD_SILENCE_DB = 60.0    # 参照が最も大きなフレームよりこの dB 下回れば無音とみなし除外
LSD_FLOOR_REL = 1e-10    # パワースペクトルの下限（参照の最大ビン比 -100 dB）
F0_HOP_MS = 5.0          # F0 のフレーム間隔
F0_WINDOW_MS = 50.0      # F0 の窓長（fmin で 2.5 周期以上を確保）
F0_MIN_HZ = 50.0         # F0 探索下限（低声の男性・70 Hz 前後を拾うため 50）
F0_MAX_HZ = 400.0        # F0 探索上限
F0_VOICING_THRESH = 0.15 # YIN の CMND しきい値（これ未満の極小点を有声とする）
F0_MEDIAN_FRAMES = 5     # F0 軌跡のメディアン平滑幅（孤立したオクターブ誤差を落とす）
F0_SILENCE_DB = 45.0     # フレーム RMS が最大値よりこの dB 下回れば無音（F0=0）


def load_wav(path):
    """WAV を float64 モノラルで読む。多チャンネルはチャンネル平均に落とす。"""
    x, fs = sf.read(str(path), dtype="float64", always_2d=True)
    return x.mean(axis=1), int(fs)


def match_rate(x, fs, target_fs):
    """サンプルレートが違うときだけ多相フィルタでリサンプルする。"""
    if fs == target_fs:
        return x
    g = np.gcd(int(fs), int(target_fs))
    return resample_poly(x, int(target_fs) // g, int(fs) // g)


def _next_pow2(n):
    return 1 << int(np.ceil(np.log2(max(int(n), 1))))


def _envelope(x, fs, win_ms=16.0, hop_ms=1.0):
    """フレーム RMS エンベロープ（累積和で O(N)）。整列用の粗い時間解像。"""
    win = max(1, int(round(fs * win_ms / 1000.0)))
    hop = max(1, int(round(fs * hop_ms / 1000.0)))
    if len(x) < win:
        return np.sqrt(np.mean(np.square(x))) * np.ones(1)
    c = np.concatenate([[0.0], np.cumsum(np.square(x))])
    starts = np.arange((len(x) - win) // hop + 1) * hop
    return np.sqrt((c[starts + win] - c[starts]) / win)


def estimate_lag(ref, test, fs, max_lag_ms=40.0, hop_ms=1.0):
    """エンベロープ相互相関で test の遅れを推定する。

    位相を保存しない（ボコーダ・コーデック出力）でも遅れが拾えるよう、
    波形ではなく RMS エンベロープのピアソン相関を使う。

    戻り値の lag は「test を lag サンプルだけ前へずらすと ref に合う」量。
    lag > 0 は test が ref より遅れていることを意味する。
    """
    er = _envelope(ref, fs, hop_ms=hop_ms)
    et = _envelope(test, fs, hop_ms=hop_ms)
    n = min(len(er), len(et))
    if n < 3:
        return 0, 0.0
    er, et = er[:n] - er[:n].mean(), et[:n] - et[:n].mean()
    max_lag = int(round(max_lag_ms / hop_ms))
    # 区間ごとの二乗和を累積和で引けるようにしておく（ラグごとに正規化するため）
    cr = np.concatenate([[0.0], np.cumsum(np.square(er))])
    ct = np.concatenate([[0.0], np.cumsum(np.square(et))])

    lags = np.arange(-max_lag, max_lag + 1)
    corr = np.empty(len(lags))
    for i, lag in enumerate(lags):
        # lag>0: test が ref より lag だけ遅れている（= test を前にずらせば合う）
        a = er[: n - lag] if lag >= 0 else er[-lag:]
        b = et[lag:] if lag >= 0 else et[: n + lag]
        m = min(len(a), len(b))
        er_range = (0, m) if lag >= 0 else (-lag, -lag + m)
        et_range = (lag, lag + m) if lag >= 0 else (0, m)
        er_pow = max(cr[er_range[1]] - cr[er_range[0]], 0.0)
        et_pow = max(ct[et_range[1]] - ct[et_range[0]], 0.0)
        denom = np.sqrt(er_pow * et_pow)
        corr[i] = (a[:m] * b[:m]).sum() / denom if denom > 0 else 0.0

    k = int(corr.argmax())
    peak = float(corr[k])
    # 放物線補間でホップ間の遅れを補う
    shift = 0.0
    if 0 < k < len(lags) - 1:
        y0, y1, y2 = corr[k - 1], corr[k], corr[k + 1]
        den = 2.0 * (2.0 * y1 - y0 - y2)
        if abs(den) > 1e-30:
            shift = float(np.clip((y2 - y0) / den, -1.0, 1.0))
    lag_env = lags[k] + shift
    lag_samples = int(round(lag_env * fs * hop_ms / 1000.0))
    return lag_samples, peak


def apply_lag(ref, test, lag):
    """推定した遅れを test に適用し、両者を共通長に切り詰める。"""
    if lag >= 0:
        test = test[lag:]
        ref = ref[: len(test)]
    else:
        ref = ref[-lag:]
        test = test[: len(ref)]
    n = min(len(ref), len(test))
    return ref[:n], test[:n]


def frame_signal(x, win, hop):
    """x を win サンプル・hop 間隔のフレーム行列 (n_frames, win) にする。"""
    if len(x) < win:
        x = np.concatenate([x, np.zeros(win - len(x))])
    return sliding_window_view(x, win)[::hop]


def stft_power(x, fs, win_ms=LSD_WINDOW_MS, hop_ms=LSD_HOP_MS):
    """Hann 窓 STFT のパワースペクトル (n_frames, n_bins) と周波数軸を返す。"""
    n_fft = _next_pow2(round(fs * win_ms / 1000.0))
    hop = max(1, int(round(fs * hop_ms / 1000.0)))
    frames = frame_signal(x, n_fft, hop)
    window = np.hanning(n_fft + 1)[:-1]
    spec = np.fft.rfft(frames * window, axis=1)
    return np.square(np.abs(spec)), np.fft.rfftfreq(n_fft, 1.0 / fs)


def speech_frame_mask(p_ref, silence_db=LSD_SILENCE_DB):
    """参照フレームのパワーが silence_db 以上下がる（無音）フレームを除外する。"""
    e = p_ref.sum(axis=1)
    peak = e.max() if len(e) else 0.0
    if peak <= 0:
        return np.zeros(len(e), dtype=bool)
    return 10.0 * np.log10(np.maximum(e, 1e-300) / peak) > -abs(silence_db)


def lsd_per_frame(p_ref, p_test, freqs, fmin=0.0, fmax=None, floor_rel=LSD_FLOOR_REL):
    """フレームごとの LSD (dB)。

    LSD_t = sqrt( (1/K) * sum_k (10log10 P_ref[t,k] - 10log10 P_test[t,k])^2 )
    （Gray & Markel の対数スペクトル距離。K は fmin..fmax のビン数）
    """
    if fmax is None:
        fmax = freqs[-1]
    band = (freqs >= fmin) & (freqs <= fmax)
    if not band.any():
        raise ValueError(f"LSD の周波数範囲にビンがない: {fmin}..{fmax} Hz")
    pr, pt = p_ref[:, band], p_test[:, band]
    floor = max(float(pr.max()), 1e-300) * floor_rel
    l_ref = 10.0 * np.log10(np.maximum(pr, floor))
    l_test = 10.0 * np.log10(np.maximum(pt, floor))
    return np.sqrt(np.mean(np.square(l_ref - l_test), axis=1))


def _median_smooth_voiced(f0, width=F0_MEDIAN_FRAMES):
    """有声フレームの F0 を前後有声フレームの中央値で置き換える（孤立したオクターブ誤差を除去）。"""
    if width <= 1 or len(f0) == 0:
        return f0
    k = width // 2
    win = sliding_window_view(np.pad(f0, (k, k)), width)
    voiced = f0 > 0
    out = f0.copy()
    if voiced.any():
        w = np.where(win[voiced] > 0, win[voiced], np.nan)
        out[voiced] = np.nanmedian(w, axis=1)
    return out


def f0_track(x, fs, hop_ms=F0_HOP_MS, win_ms=F0_WINDOW_MS, fmin=F0_MIN_HZ, fmax=F0_MAX_HZ,
             thresh=F0_VOICING_THRESH, silence_db=F0_SILENCE_DB, median_frames=F0_MEDIAN_FRAMES):
    """YIN（de Cheveigné & Kawahara 2002）による F0 軌跡。無声フレームは 0。

    戻り値は (f0, periodicity)。periodicity は選択ラグの CMND 値（小さいほど周期的）。
    """
    hop = max(1, int(round(fs * hop_ms / 1000.0)))
    win = max(4, int(round(fs * win_ms / 1000.0)))
    tau_min = max(2, int(np.floor(fs / fmax)))
    tau_max = int(np.ceil(fs / fmin))
    if tau_max >= win - 2:
        raise ValueError(f"F0 窓が短すぎる: win_ms={win_ms} では fmin={fmin} Hz を解析できない")

    # フレーム中心を i*hop に合わせる
    pad = win // 2
    xp = np.concatenate([np.zeros(pad), x, np.zeros(win - pad)])
    frames = frame_signal(xp, win, hop)
    n = len(frames)

    # 差分関数 d(tau) = sum (x[j] - x[j+tau])^2 を累積和 + FFT 自己相関で一括計算
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(np.square(frames), axis=1)], axis=1)
    taus = np.arange(tau_max + 1)
    e1 = c[:, win - np.minimum(taus, win - 1)]
    e2 = c[:, win][:, None] - c[:, np.minimum(taus, win)]
    n_fft = _next_pow2(2 * win)
    spec = np.fft.rfft(frames, n_fft, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), n_fft, axis=1)[:, : tau_max + 1]
    d = np.maximum(e1 + e2 - 2.0 * ac, 0.0)

    # 累積平均正規化（CMND）
    dp = np.empty_like(d)
    dp[:, 0] = 1.0
    dp[:, 1:] = d[:, 1:] * taus[None, 1:] / np.maximum(np.cumsum(d[:, 1:], axis=1), 1e-30)

    seg = dp[:, tau_min:]
    mid = seg[:, 1:-1]
    is_min = (mid < seg[:, :-2]) & (mid <= seg[:, 2:])
    below = is_min & (mid < thresh)
    idx = np.where(below.any(axis=1), below.argmax(axis=1), -1)  # しきい値未満の最初の極小
    voiced = idx >= 0
    idx = np.where(voiced, idx, mid.argmin(axis=1)) + 1  # ない場合は大域最小
    rows = np.arange(n)
    dip = seg[rows, idx]

    # 放物線補間でラグを精密化
    y0 = seg[rows, np.clip(idx - 1, 0, seg.shape[1] - 1)]
    y2 = seg[rows, np.clip(idx + 1, 0, seg.shape[1] - 1)]
    den = 2.0 * (2.0 * dip - y0 - y2)
    safe = np.abs(den) > 1e-30
    shift = np.where(safe, (y2 - y0) / np.where(safe, den, 1.0), 0.0)
    tau = (idx + tau_min) + np.clip(shift, -1.0, 1.0)

    f0 = np.where(voiced, fs / np.maximum(tau, 1e-9), 0.0)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    if n and rms.max() > 0:
        f0[20.0 * np.log10(np.maximum(rms / rms.max(), 1e-30)) < -abs(silence_db)] = 0.0
    return _median_smooth_voiced(f0, median_frames), dip


def f0_compare(f0_ref, f0_test):
    """F0 軌跡同士の比較指標を返す。

    corr         : 両者が有声のフレームでのピアソン相関（F0 相関）
    rmse_cents   : 同じフレームでの対数誤差 RMS（1200 log2(test/ref)）
    bias_cents   : 同じフレームでの符号付き平均（正なら test が高く聞こえる）
    vuv_err      : どちらかが有声のフレームのうち判定が不一致の割合
    n_both       : 両者有声のフレーム数
    """
    f0_ref = np.asarray(f0_ref, dtype=float)
    f0_test = np.asarray(f0_test, dtype=float)
    n = min(len(f0_ref), len(f0_test))
    r, t = f0_ref[:n], f0_test[:n]
    vr, vt = r > 0, t > 0
    both = vr & vt
    either = vr | vt
    out = {"corr": float("nan"), "rmse_cents": float("nan"), "bias_cents": float("nan"),
           "vuv_err": float("nan"), "n_both": int(both.sum()), "n_frames": int(n)}
    if either.sum():
        out["vuv_err"] = float((vr ^ vt).sum() / either.sum())
    if both.sum() >= 2 and np.std(r[both]) > 0 and np.std(t[both]) > 0:
        out["corr"] = float(np.corrcoef(r[both], t[both])[0, 1])
    if both.sum():
        cents = 1200.0 * np.log2(t[both] / r[both])
        out["rmse_cents"] = float(np.sqrt(np.mean(np.square(cents))))
        out["bias_cents"] = float(np.mean(cents))
    return out
