#!/usr/bin/env python3
"""Stage 2 exp.4: LF glottal excitation vs impulse excitation (A/B).

Question (Tane's hypothesis): if the voiced excitation waveform is shaped
like the real glottal flow derivative (LF model) instead of a plain impulse
train (the sinusoidal-vocoder style buzzer), does the sound improve even
when everything else is held fixed?

Design -- exactly one variable:
  * Analysis is shared: stage-1 WORLD analysis (DIO + StoneMask F0,
    CheapTrick envelope, D4C aperiodicity via the 16 kHz workaround).
  * No quantization anywhere (the point is to isolate the excitation).
  * Condition X: impulse-train excitation.
  * Condition Y: LF-model glottal pulse train excitation.
  * Both go through the SAME custom synthesizer: the periodic part is a
    pulse-synchronous sum of per-frame minimum-phase envelope responses
    (power-weighted by 1 - ap); the aperiodic part is white noise filtered
    by sqrt(envelope * ap), with an identical noise signal for X and Y.
    Only the pulse waveform differs.
  * Level control: a raw pulse-response sum has an F0-dependent level law,
    so each path's per-frame power is matched to the power implied by the
    shared envelope (periodic share 1 - ap_bar, aperiodic share ap_bar,
    ap_bar = envelope-weighted mean ap of the frame). One global constant
    mapping envelope power to signal power is calibrated once against the
    pyworld.synthesize anchor over all 12 files and then fixed. Level is
    therefore an experimental control, identical in construction for X
    and Y; the excitation waveform shape is the only free variable.
  * Tilt handling for Y: the LF pulse has its own spectral tilt, and the
    CheapTrick envelope already contains the average source contribution,
    so feeding LF pulses straight in would double-count the tilt. The Y
    envelope is therefore divided by the LF pulse's normalised magnitude
    spectrum |P(f/F0)| / |P(1)| (compensation clamped to a factor of 64 in
    amplitude as a purely numerical guard), which removes the systematic
    tilt difference while keeping the pulse's time-domain shape and phase
    structure.
  * Anchor: pyworld.synthesize output (condition W) is written to the
    scratch dir so the README can show the custom X is a faithful stand-in
    for stock WORLD synthesis. W is not a deliverable condition.
"""

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pyworld as world
import soundfile as sf
from scipy.optimize import brentq
from scipy.signal import fftconvolve, resample_poly

FS = 8_000
HOP_MS = 5
HOP = FS * HOP_MS // 1000  # 40 samples
F0_FLOOR = 60
F0_CEIL = 500

# LF shape as fractions of the period. Chosen for a standard modal voice
# (Fant's Rd ~= 1.0 region): Rg = 1/(2*tp) ~= 1.35, Rk = (te-tp)/tp ~= 0.35,
# Ra = ta ~= 0.06.
LF_TP = 0.370
LF_TE = 0.500
LF_TA = 0.060
COMP_CLAMP = 64.0  # numerical guard on the tilt compensation (amplitude)

EXP4 = Path(__file__).resolve().parent
EVAL_DIR = EXP4.parent.parent / "stage1" / "eval"

PWR_WIN = 256  # frame-power measurement window (samples)


def world_analysis(x):
    """Stage-1 recipe, verbatim: DIO+StoneMask, CheapTrick, D4C at 16 kHz."""
    f0, time = world.dio(
        x, FS, f0_floor=F0_FLOOR, f0_ceil=F0_CEIL, frame_period=HOP_MS)
    f0 = world.stonemask(x, f0, time, FS)
    envelope = world.cheaptrick(x, f0, time, FS, f0_floor=F0_FLOOR)
    fft_size = 2 * (envelope.shape[1] - 1)
    interpolated = resample_poly(x, 2, 1)
    ap = world.d4c(interpolated, f0, time, 2 * FS, fft_size=2 * fft_size)
    return f0, envelope, ap[:, :envelope.shape[1]].copy(order="C")


def build_lf_pulse(n_grid=8192):
    """Unit-period LF glottal-flow-derivative pulse E(u), u in [0, 1).

    Segment 1 (opening/closing): E0 * exp(alpha*u) * sin(wg*u), wg = pi/tp.
    Segment 2 (return phase):    -(Ee/(eps*ta)) * (exp(-eps*(u-te))
                                 - exp(-eps*(1-te))), with Ee = 1.
    eps is fixed by continuity at te, alpha by the zero-net-area condition
    (the flow returns to its starting value over one period).
    Returns (u_grid, E, nu_grid, |P(nu)|) with nu in cycles per period.
    """
    tp, te, ta = LF_TP, LF_TE, LF_TA
    wg = np.pi / tp
    eps = brentq(lambda e: e * ta + np.exp(-e * (1 - te)) - 1.0, 1.0, 2000.0)
    s_te = np.sin(wg * te)
    e_len = 1.0 - te
    area2 = -((1.0 - np.exp(-eps * e_len)) / eps
              - e_len * np.exp(-eps * e_len)) / (eps * ta)

    def area1(alpha):
        e0 = -1.0 / (np.exp(alpha * te) * s_te)
        num = np.exp(alpha * te) * (alpha * s_te - wg * np.cos(wg * te)) + wg
        return e0 * num / (alpha ** 2 + wg ** 2)

    alpha = brentq(lambda a: area1(a) + area2, -30.0, 30.0)
    e0 = -1.0 / (np.exp(alpha * te) * s_te)

    u = (np.arange(n_grid) + 0.5) / n_grid
    pulse = np.empty(n_grid)
    m1 = u < te
    pulse[m1] = e0 * np.exp(alpha * u[m1]) * np.sin(wg * u[m1])
    t2 = u[~m1]
    pulse[~m1] = -(np.exp(-eps * (t2 - te)) - np.exp(-eps * e_len)) / (eps * ta)

    nfft = 65536
    pmag = np.abs(np.fft.rfft(pulse, nfft)) / n_grid
    nu = np.fft.rfftfreq(nfft, d=1.0 / n_grid)
    return u, pulse, nu, pmag


def find_pulses(f0_frames, n_samples):
    """Pulse positions by phase accumulation over the interpolated F0.

    Voicing is frame-based (as in WORLD): interpolation runs only inside
    each maximal run of voiced frames, so no sub-floor F0 values appear
    at voiced/unvoiced boundaries.
    """
    pulses = []  # (position, local period in samples)
    d = np.diff(np.r_[False, f0_frames > 0, False].astype(np.int8))
    for fs_, fe in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        s0 = fs_ * HOP
        s1 = min(fe * HOP, n_samples)
        if s1 <= s0:
            continue
        centers = (np.arange(fs_, fe) + 0.5) * HOP
        f0_s = np.interp(np.arange(s0, s1), centers, f0_frames[fs_:fe])
        ph = np.cumsum(f0_s) / FS
        cross = np.where(np.diff(np.r_[0.0, np.floor(ph)]) > 0)[0]
        for j in cross:
            pulses.append((s0 + int(j), FS / f0_s[int(j)]))
    return pulses


def minphase_ir(power):
    """Minimum-phase impulse response whose magnitude is sqrt(power)."""
    fft_size = 2 * (len(power) - 1)
    logamp = 0.5 * np.log(np.maximum(power, 1e-12))
    cep = np.fft.irfft(logamp, fft_size)
    cm = np.zeros(fft_size)
    cm[0] = cep[0]
    cm[1:fft_size // 2] = 2 * cep[1:fft_size // 2]
    cm[fft_size // 2] = cep[fft_size // 2]
    return np.fft.ifft(np.exp(np.fft.fft(cm))).real


def synth_periodic(pulse_list, envelope, ap, comp):
    """Pulse-synchronous sum of per-frame minimum-phase responses.

    pulse_list: list of (position, waveform). comp is None (condition X)
    or a (frames, bins) amplitude divisor removing the LF tilt (Y).
    """
    n_frames, n_bins = envelope.shape
    fft_size = 2 * (n_bins - 1)
    n_samples = n_frames * HOP
    out = np.zeros(n_samples + fft_size + HOP + int(FS / 40) + 2)
    by_frame = {}
    for pos, wave in pulse_list:
        by_frame.setdefault(pos // HOP, []).append((pos, wave))
    max_seg = HOP + int(FS / 40) + 4
    for i in range(n_frames):
        plist = by_frame.get(i)
        if not plist:
            continue
        power = envelope[i] * (1.0 - ap[i])
        if comp is not None:
            power = power / comp[i] ** 2
        h = minphase_ir(power)
        seg = np.zeros(max_seg)
        base = i * HOP
        for pos, wave in plist:
            off = pos - base
            seg[off:off + len(wave)] += wave
        conv = fftconvolve(seg, h)
        out[base:base + len(conv)] += conv
    return out[:n_samples]


def synth_aperiodic(noise, envelope, ap):
    """White noise shaped by sqrt(envelope * ap), frame-wise OLA."""
    n_frames, n_bins = envelope.shape
    fft_size = 2 * (n_bins - 1)
    n_samples = n_frames * HOP
    win = np.hanning(fft_size)
    out = np.zeros(n_samples + fft_size)
    wsum = np.zeros(n_samples + fft_size)
    for i in range(n_frames):
        s0 = i * HOP
        seg = noise[s0:s0 + fft_size]
        if len(seg) < fft_size:
            seg = np.pad(seg, (0, fft_size - len(seg)))
        spec = np.fft.rfft(seg * win)
        mag = np.sqrt(np.maximum(envelope[i] * ap[i], 0.0))
        seg2 = np.fft.irfft(spec * mag, fft_size) * win
        out[s0:s0 + fft_size] += seg2
        wsum[s0:s0 + fft_size] += win ** 2
    return (out / np.maximum(wsum, 1e-8))[:n_samples]


def pulse_waveforms(pulses, kind, lf):
    """Attach to each pulse its excitation waveform (delta or LF)."""
    u_grid, pulse, nu_grid, pmag = lf
    scale = 1.0 / np.interp(1.0, nu_grid, pmag)
    out = []
    for pos, period in pulses:
        if kind == "delta":
            out.append((pos, np.ones(1)))
        else:
            n_p = max(2, int(round(period)))
            u = (np.arange(n_p) + 0.5) / n_p
            out.append((pos, np.interp(u, u_grid, pulse) * scale))
    return out


def comp_frames(f0_frames, envelope, lf):
    """Per-frame LF tilt compensation (amplitude divisor per bin)."""
    _, _, nu_grid, pmag = lf
    p1 = np.interp(1.0, nu_grid, pmag)
    n_frames, n_bins = envelope.shape
    fft_size = 2 * (n_bins - 1)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / FS)
    comp = np.ones((n_frames, n_bins))
    for i, f0 in enumerate(f0_frames):
        if f0 <= 0:
            continue
        c = np.interp(freqs / f0, nu_grid, pmag) / p1
        comp[i] = np.clip(c, 1.0 / COMP_CLAMP, COMP_CLAMP)
    return comp


def frame_power(x, n_frames):
    """Per-frame power on the WORLD frame grid (Hann 256, hop HOP)."""
    win = np.hanning(PWR_WIN)
    xp = np.pad(x, PWR_WIN // 2)
    out = np.zeros(n_frames)
    for i in range(n_frames):
        seg = xp[i * HOP:i * HOP + PWR_WIN]
        if len(seg) < PWR_WIN:
            seg = np.pad(seg, (0, PWR_WIN - len(seg)))
        out[i] = np.sum(seg ** 2 * win) / np.sum(win)
    return out


def smooth(v, k=5):
    if len(v) < k:
        return v
    ker = np.ones(k) / k
    return np.convolve(np.pad(v, k // 2, mode="edge"), ker, mode="valid")


def apply_gain(x, gains, n):
    """Multiply signal x by per-frame gains interpolated per sample."""
    centers = (np.arange(len(gains)) + 0.5) * HOP
    g = np.interp(np.arange(n), centers, gains,
                  left=gains[0], right=gains[-1])
    return x[:n] * g[:n]


def rms_db(a, b):
    return 20.0 * np.log10(
        np.sqrt(np.mean(a ** 2)) / np.sqrt(np.mean(b ** 2)))


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--scratch", type=Path, required=True,
                     help="scratch dir for the pyworld anchor (condition W)")
    args = ap_.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    (EXP4 / "wav" / "X").mkdir(parents=True, exist_ok=True)
    (EXP4 / "wav" / "Y").mkdir(parents=True, exist_ok=True)

    lf = build_lf_pulse()
    files = sorted(EVAL_DIR.glob("eval-*.wav"))

    # Pass 1: analysis + anchor; calibrate the envelope->power constant.
    cache = {}
    num = 0.0
    den = 0.0
    for path in files:
        x, fs_in = sf.read(path)
        assert fs_in == FS, (path, fs_in)
        x = np.ascontiguousarray(x, dtype=np.float64)
        f0, envelope, ap = world_analysis(x)
        w = world.synthesize(f0, envelope, ap, FS)
        w = np.pad(w, (0, max(0, len(x) - len(w))))[:len(x)]
        sf.write(args.scratch / path.name, w.astype(np.float32), FS,
                 subtype="FLOAT")
        pw = frame_power(w, len(f0))
        cache[path.name] = (x, f0, envelope, ap, w)
        num += float(np.sum(pw))
        den += float(np.sum(np.mean(envelope, axis=1)))
    const = num / den
    print("envelope->power constant C =", const, flush=True)

    # Pass 2: synthesis with per-frame power matching.
    results = {}
    for path in files:
        x, f0, envelope, ap, w = cache[path.name]
        n = len(x)
        n_frames = len(f0)
        pulses = find_pulses(f0, n)
        noise = np.random.default_rng(
            zlib.crc32(path.name.encode())).standard_normal(n + 4096)
        aper_raw = synth_aperiodic(noise, envelope, ap)
        comp = comp_frames(f0, envelope, lf)
        per_x_raw = synth_periodic(pulse_waveforms(pulses, "delta", lf),
                                   envelope, ap, None)
        per_y_raw = synth_periodic(pulse_waveforms(pulses, "lf", lf),
                                   envelope, ap, comp)

        p_tgt = const * np.mean(envelope, axis=1)
        ap_bar = (np.sum(envelope * ap, axis=1)
                  / np.maximum(np.sum(envelope, axis=1), 1e-12))
        tiny = 1e-20
        outs = {}
        for key, raw in (("X", per_x_raw), ("Y", per_y_raw)):
            p_raw = frame_power(raw, n_frames)
            g = np.sqrt(p_tgt * (1.0 - ap_bar) / np.maximum(p_raw, tiny))
            g = np.where(p_raw > tiny, np.clip(smooth(g), 0.0, 8.0), 1.0)
            outs[key] = apply_gain(raw, g, n)
        p_ap_raw = frame_power(aper_raw, n_frames)
        g_ap = np.sqrt(p_tgt * ap_bar / np.maximum(p_ap_raw, tiny))
        g_ap = np.where(p_ap_raw > tiny, np.clip(smooth(g_ap), 0.0, 8.0), 1.0)
        aper = apply_gain(aper_raw, g_ap, n)

        def fit(a):
            return np.pad(a, (0, max(0, n - len(a))))[:n]

        sig_x = fit(outs["X"] + aper)
        sig_y = fit(outs["Y"] + aper)
        sf.write(EXP4 / "wav" / "X" / path.name,
                 sig_x.astype(np.float32), FS, subtype="FLOAT")
        sf.write(EXP4 / "wav" / "Y" / path.name,
                 sig_y.astype(np.float32), FS, subtype="FLOAT")
        results[path.name] = {
            "rms_db_X_vs_ref": rms_db(sig_x, x),
            "rms_db_Y_vs_ref": rms_db(sig_y, x),
            "rms_db_W_vs_ref": rms_db(w, x),
            "n_pulses": len(pulses),
        }
        print(path.name, "pulses", len(pulses),
              "rmsX %.2f rmsY %.2f rmsW %.2f" % (
                  results[path.name]["rms_db_X_vs_ref"],
                  results[path.name]["rms_db_Y_vs_ref"],
                  results[path.name]["rms_db_W_vs_ref"]), flush=True)

    (EXP4 / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False))
    print("done")


if __name__ == "__main__":
    main()
