"""Tanekoe dictionary groundwork v2: vowel-anchored formant scale.

Measurement only (no speaker clustering, no synthesis). Re-measures the
SAME 2,549 speakers as v1 (speaker_features.csv) with a formant-scale
estimator restricted to steady vowel-like frames, comparing like vowels
with like:

  - steady frames: voiced, inside voiced runs >= 11 frames (edges
    trimmed), F0-stable (rolling std of log F0 < 0.03), spectrally
    stable (mean |delta log envelope| 200-4000 Hz < FLUX_MAX dB),
    frame RMS >= 0.4 x median voiced-frame RMS of the clip.
  - per steady frame: F1/F2 = strongest local maxima of the CheapTrick
    envelope in the F1 / F2 bands, parabolic-interpolated -> continuous
    values (no log-grid quantisation, hence no banding).
  - pass 1: frames are grouped into 5 vowel-like classes by k-means in
    a scale-invariant space (d = logF2 - logF1, w = logF1 - speaker
    median logF1). Per speaker x class, median logF1/logF2 is compared
    with corpus references (median across speakers) -> per-class log
    scale; speaker log scale = median over classes.
  - pass 2: frames are shifted by the pass-1 scale and re-classified
    by k-means in absolute (logF1, logF2) space; scales recomputed.
  - both passes are scored by split-half reliability (clip halves,
    identical partition for every estimator); the better pass is
    adopted as formant_scale_v2. Both scores are printed for the
    README. The v1 (LTAS peak) split-half baseline is computed from
    the v1 checkpoint envelopes (/tmp/tk_features/rows.jsonl).

Per-clip RECORDING QUALITY is also measured (for later sample
selection in dictionary building): SNR estimated from non-speech
segments (head/tail silence when present, else a low power
percentile), clipping (share of samples at >= 0.999 full scale) and
silence ratio. Quality describes the recording environment only;
voice aperiodicity (fricatives, breathiness) lives in speech frames
and is never counted as noise. Per-clip values go to
clip_quality.csv; speaker medians are merged into
speaker_features_v2.csv.

client_id is used only internally (speaker/clip selection identical to
v1 via importing the v1 builder). Outputs carry SPK serial numbers.

Usage:
  build_speaker_features_v2.py run [--budget-sec N] [--workers 4]
                                   [--limit N] [--flux F]
  build_speaker_features_v2.py finalize
  build_speaker_features_v2.py scatter
"""
import argparse, csv, importlib.util, json, math, sys, time, warnings
warnings.filterwarnings("ignore")
from collections import Counter
from pathlib import Path

import numpy as np

csv.field_size_limit(2**31 - 1)
JA = Path("/home/muse/Downloads/cv-corpus/cv-corpus-27.0-2026-09-11/ja")
CLIPS = JA / "clips"
WORK = Path("/tmp/tk_features_v2")
FRAMES = WORK / "frames"
OUT = Path("/home/muse/dev/Tanekoe/experiments/dictionary/speaker_features")
V1_WORK = Path("/tmp/tk_features")
SEED = 20261207
MAX_ANALYZE_SEC = 12.0
MIN_VOICED_FRAMES = 30
FLUX_MAX = 1.4          # dB, power-weighted mean |delta log-env|
# (was 0.8 with an unweighted bin mean: that metric is dominated
# by log-domain jitter in low-energy bins -- median ~2.7 dB even
# on run-interior F0-stable frames -- and passed only ~0.03% of
# voiced frames, starving the whole run. See README_v2.)
F0_STD_MAX = 0.03       # rolling std of log F0 over +-3 frames
RUN_MIN = 11            # voiced run length (frames, 5 ms each)
RUN_MARGIN = 3
ENERGY_FRAC = 0.4
MIN_CLASS_FRAMES = 12   # per speaker x class, full data
MIN_CLASS_FRAMES_HALF = 8
N_CLASSES = 5

_spec = importlib.util.spec_from_file_location(
    "v1builder", OUT / "build_speaker_features.py")
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)


def target_speakers():
    """The 2,549 v1 speakers with identical clip picks."""
    keep = set()
    with open(OUT / "speaker_features.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            keep.add(r["spk_no"])
    spk = [s for s in v1.load_speakers() if s["spk_no"] in keep]
    spk.sort(key=lambda s: s["spk_no"])
    return spk


# ---------------------------------------------------------------- run
def clip_quality(x, fs):
    """Recording-environment quality of one clip (waveform as analysed,
    i.e. first MAX_ANALYZE_SEC seconds). See README_v2 for assumptions.

    Noise power comes ONLY from non-speech segments: frames in the
    first/last 0.5 s that sit below the clip's median frame power
    (method 'headtail'); if too few such frames exist, the 10th
    percentile of frame powers is used instead (method 'percentile',
    tends to underestimate SNR when a clip has no real silence).
    Speech power is the mean power of frames >= 10 dB above the noise
    estimate. Voice-internal aperiodicity is part of the speech
    frames and is never counted as noise.
    """
    dur = len(x) / fs
    clip_ratio = float(np.mean(np.abs(x) >= 0.999)) if len(x) else 0.0
    fl = int(round(0.025 * fs))
    nfr = len(x) // fl
    if nfr < 8:
        return {"duration_s": round(dur, 2), "snr_db": "",
                "snr_method": "tooshort",
                "clip_ratio_pct": round(100.0 * clip_ratio, 4),
                "clip_flag": bool(clip_ratio > 0.0001),
                "silence_ratio": ""}
    fr = x[: nfr * fl].reshape(nfr, fl)
    power = np.mean(fr * fr, axis=1)
    med = float(np.median(power))
    edge = np.concatenate([power[:20], power[-20:]])
    cand = edge[edge < med]
    if len(cand) >= 8:
        noise = float(np.median(cand))
        method = "headtail"
    else:
        noise = float(np.percentile(power, 10))
        method = "percentile"
    noise = max(noise, 1e-10)
    speech = power[power >= noise * 10.0]
    if len(speech) >= 5:
        p_speech = float(np.mean(speech))
    else:
        k = max(1, nfr // 4)
        p_speech = float(np.mean(np.sort(power)[-k:]))
    snr = 10.0 * math.log10(max(p_speech - noise, 1e-12) / noise)
    snr = min(snr, 80.0)
    silence_ratio = float(np.mean(power <= noise * 2.0))
    return {"duration_s": round(dur, 2), "snr_db": round(snr, 1),
            "snr_method": method,
            "clip_ratio_pct": round(100.0 * clip_ratio, 4),
            "clip_flag": bool(clip_ratio > 0.0001),
            "silence_ratio": round(silence_ratio, 3)}


def measure_clip_v2(path, flux_max=FLUX_MAX):
    import soundfile as sf
    import pyworld as pw
    from scipy.ndimage import uniform_filter1d, label as cc_label
    x, fs = sf.read(str(CLIPS / path), dtype="float64", always_2d=True)
    x = np.ascontiguousarray(x.mean(axis=1))
    if len(x) > int(MAX_ANALYZE_SEC * fs):
        x = np.ascontiguousarray(x[: int(MAX_ANALYZE_SEC * fs)])
    qual = clip_quality(x, fs)
    f0, t = pw.harvest(x, fs)
    voiced = f0 > 0
    if int(voiced.sum()) < MIN_VOICED_FRAMES:
        return {"quality": qual, "frames": None}
    sp = pw.cheaptrick(x, f0, t, fs)
    env_db = 10.0 * np.log10(np.maximum(sp, 1e-30))
    freqs = np.linspace(0.0, fs / 2.0, sp.shape[1])
    bw = float(freqs[1] - freqs[0])
    ksm = max(3, int(round(70.0 / bw)) | 1)
    env_s = uniform_filter1d(env_db, size=ksm, axis=1, mode="nearest")
    n = len(f0)
    # frame RMS aligned to pyworld frame times
    fp = float(t[1] - t[0]) if n > 1 else 0.005
    half = max(1, int(round(fp * fs / 2)))
    centers = np.minimum((t * fs).astype(int), len(x) - 1)
    cs = np.concatenate([[0.0], np.cumsum(x * x)])
    lo = np.maximum(centers - half, 0)
    hi = np.minimum(centers + half, len(x))
    rms = np.sqrt(np.maximum(cs[hi] - cs[lo], 0.0) / np.maximum(hi - lo, 1))
    # voiced runs with margins
    run_ok = np.zeros(n, dtype=bool)
    lab, nruns = cc_label(voiced)
    for r in range(1, nruns + 1):
        idx = np.flatnonzero(lab == r)
        if len(idx) >= RUN_MIN:
            run_ok[idx[RUN_MARGIN:-RUN_MARGIN]] = True
    # F0 stability: rolling std of log F0 over 7-frame windows
    lf = np.where(voiced, np.log(np.maximum(f0, 1e-6)), 0.0)
    pad = np.pad(lf, 3, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 7)
    std7 = win.std(axis=1)
    vpad = np.pad(voiced.astype(float), 3, mode="edge")
    vwin = np.lib.stride_tricks.sliding_window_view(vpad, 7)
    stable = (std7 < F0_STD_MAX) & (vwin.sum(axis=1) == 7)
    # spectral flux (200-4000 Hz), per frame = max of neighbours.
    # Power-weighted mean |d env|: bins carry weight proportional to
    # their CheapTrick linear power, so the flux tracks change of the
    # energetically relevant envelope shape instead of log-domain
    # jitter in near-empty bins. Measured on run-interior, F0-stable,
    # energetic frames (the frames this filter exists to keep):
    # median 1.20 dB weighted vs 2.71 dB unweighted; other voiced
    # frames: 3.62 dB weighted. See README_v2 (funnel diagnosis).
    band = (freqs >= 200.0) & (freqs <= 4000.0)
    pw_band = np.maximum(sp[:, band], 1e-30)
    wgt = pw_band / pw_band.sum(axis=1, keepdims=True)
    d = (np.abs(np.diff(env_s[:, band], axis=0)) *
         (0.5 * (wgt[:-1] + wgt[1:]))).sum(axis=1)
    flux = np.zeros(n)
    flux[:-1] = np.maximum(flux[:-1], d)
    flux[1:] = np.maximum(flux[1:], d)
    energy_ok = rms >= ENERGY_FRAC * float(np.median(rms[voiced]))
    steady = run_ok & stable & (flux < flux_max) & energy_ok & voiced
    idxs = np.flatnonzero(steady)
    if len(idxs) == 0:
        return {"quality": qual,
                "frames": {"f1": np.zeros(0, np.float32),
                           "f2": np.zeros(0, np.float32),
                           "n_voiced": int(voiced.sum()), "n_steady": 0}}
    # local maxima mask along frequency
    pk = np.zeros_like(env_s, dtype=bool)
    pk[:, 1:-1] = (env_s[:, 1:-1] > env_s[:, :-2]) & \
                  (env_s[:, 1:-1] >= env_s[:, 2:])

    def refine(ti, k):
        y0, y1, y2 = env_s[ti, k - 1], env_s[ti, k], env_s[ti, k + 1]
        den = (y0 - 2.0 * y1 + y2)
        delta = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        delta = float(np.clip(delta, -1.0, 1.0))
        return (k + delta) * bw

    f1s, f2s = [], []
    for ti in idxs:
        cand = np.flatnonzero(pk[ti]) + 0  # bin indices of local maxima
        if len(cand) == 0:
            continue
        cf = cand * bw
        m1 = (cf >= 200.0) & (cf <= 1100.0)
        if not m1.any():
            continue
        c1 = cand[m1]
        k1 = int(c1[np.argmax(env_s[ti, c1])])
        f1 = refine(ti, k1)
        lo2 = max(850.0, f1 * 1.2)
        m2 = (cf >= lo2) & (cf <= 3400.0)
        if not m2.any():
            continue
        c2 = cand[m2]
        k2 = int(c2[np.argmax(env_s[ti, c2])])
        f2 = refine(ti, k2)
        if 180.0 <= f1 <= 1150.0 and 650.0 <= f2 <= 3600.0 \
                and f2 >= f1 * 1.15:
            f1s.append(f1)
            f2s.append(f2)
    return {"quality": qual,
            "frames": {"f1": np.array(f1s, dtype=np.float32),
                       "f2": np.array(f2s, dtype=np.float32),
                       "n_voiced": int(voiced.sum()),
                       "n_steady": int(len(idxs))}}


def measure_speaker_v2(task):
    f1_all, f2_all, cidx = [], [], []
    meta = []
    for ci, p in enumerate(task["clips"]):
        try:
            r = measure_clip_v2(p, task.get("flux", FLUX_MAX))
        except Exception:
            r = None
        if r is None:
            meta.append({"path": p, "ok": False, "quality": None})
            continue
        fr = r["frames"]
        if fr is None:
            meta.append({"path": p, "ok": False, "quality": r["quality"]})
            continue
        f1_all.append(fr["f1"])
        f2_all.append(fr["f2"])
        cidx.append(np.full(len(fr["f1"]), ci, dtype=np.int16))
        meta.append({"path": p, "ok": True, "n_frames": int(len(fr["f1"])),
                     "n_voiced": fr["n_voiced"], "n_steady": fr["n_steady"],
                     "quality": r["quality"]})
    outp = FRAMES / f"{task['spk_no']}.npz"
    np.savez_compressed(
        outp,
        f1=np.concatenate(f1_all) if f1_all else np.zeros(0, np.float32),
        f2=np.concatenate(f2_all) if f2_all else np.zeros(0, np.float32),
        clip_idx=np.concatenate(cidx) if cidx else np.zeros(0, np.int16))
    return {"spk_no": task["spk_no"], "clips": meta}


def cmd_run(args):
    from multiprocessing import Pool
    FRAMES.mkdir(parents=True, exist_ok=True)
    meta_file = WORK / "meta.jsonl"
    done = set()
    if meta_file.exists():
        for line in open(meta_file, encoding="utf-8"):
            done.add(json.loads(line)["spk_no"])
    speakers = target_speakers()
    todo = [s for s in speakers if s["spk_no"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"targets={len(speakers)} done={len(done)} todo={len(todo)}",
          flush=True)
    t0 = time.time()
    nspk = 0
    with open(meta_file, "a", encoding="utf-8") as fout, \
            Pool(args.workers) as pool:
        for res in pool.imap_unordered(measure_speaker_v2, todo, chunksize=2):
            fout.write(json.dumps(res) + "\n")
            fout.flush()
            nspk += 1
            if nspk % 100 == 0:
                el = time.time() - t0
                print(f"speakers={nspk} elapsed={el:.0f}s "
                      f"rate={nspk/max(el,1):.2f} spk/s", flush=True)
            if args.budget_sec and (time.time() - t0) > args.budget_sec:
                print("budget reached; stopping", flush=True)
                pool.terminate()
                break
    print(f"run finished: new={nspk}", flush=True)


# ------------------------------------------------------------ finalize
def kmeans(X, k, seed, iters=200, restarts=3):
    best = None
    for r in range(restarts):
        rng = np.random.default_rng(seed + 1000 * r)
        idx = [int(rng.integers(len(X)))]
        d2 = ((X - X[idx[0]]) ** 2).sum(1)
        for _ in range(k - 1):
            tot = d2.sum()
            if tot <= 0:
                idx.append(int(rng.integers(len(X))))
                continue
            j = int(rng.choice(len(X), p=d2 / tot))
            idx.append(j)
            d2 = np.minimum(d2, ((X - X[j]) ** 2).sum(1))
        C = X[idx].copy()
        lab = np.zeros(len(X), dtype=int)
        for _ in range(iters):
            dist = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
            new_lab = dist.argmin(1)
            newC = C.copy()
            for j in range(k):
                m = new_lab == j
                if m.any():
                    newC[j] = X[m].mean(0)
            if np.array_equal(new_lab, lab) and np.allclose(newC, C):
                C, lab = newC, new_lab
                break
            C, lab = newC, new_lab
        inertia = float(((X - C[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, C)
    return best[1]


def assign(X, C):
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1).argmin(1)


def class_scales(med1, med2, ref1, ref2):
    """med*: per-class medians (log) for one speaker; returns log scale
    and number of classes used, or (nan, 0)."""
    ls = []
    for c in range(len(ref1)):
        if np.isfinite(med1[c]) and np.isfinite(med2[c]):
            ls.append(0.5 * ((med1[c] - ref1[c]) + (med2[c] - ref2[c])))
    if not ls:
        return float("nan"), 0
    return float(np.median(ls)), len(ls)


def per_class_medians(lab, l1, l2, min_frames):
    med1 = np.full(N_CLASSES, np.nan)
    med2 = np.full(N_CLASSES, np.nan)
    for c in range(N_CLASSES):
        m = lab == c
        if int(m.sum()) >= min_frames:
            med1[c] = float(np.median(l1[m]))
            med2[c] = float(np.median(l2[m]))
    return med1, med2


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return float("nan"), 0
    return float(np.corrcoef(a[m], b[m])[0, 1]), int(m.sum())


def spearman(a, b):
    from scipy.stats import rankdata
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return float("nan")
    return float(np.corrcoef(rankdata(a[m]), rankdata(b[m]))[0, 1])


def cmd_finalize(args):
    speakers = target_speakers()
    spk_order = [s["spk_no"] for s in speakers]
    # ---- load v2 frames
    F = {}
    for s in speakers:
        p = FRAMES / f"{s['spk_no']}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        F[s["spk_no"]] = (z["f1"].astype(np.float64),
                          z["f2"].astype(np.float64),
                          z["clip_idx"].astype(int))
    print(f"speakers with frames: {len(F)} / {len(spk_order)}")
    # ---- pass 1: scale-invariant (d, w) classification
    rng = np.random.default_rng(SEED)
    pool_d, pool_w = [], []
    L = {}   # spk -> (logf1, logf2, clip_idx)
    for no, (f1, f2, ci) in F.items():
        if len(f1) == 0:
            continue
        l1, l2 = np.log(f1), np.log(f2)
        L[no] = (l1, l2, ci)
        m1 = float(np.median(l1))
        d, w = l2 - l1, l1 - m1
        take = rng.choice(len(l1), size=min(300, len(l1)), replace=False)
        pool_d.append(d[take])
        pool_w.append(w[take])
    pool = np.column_stack([np.concatenate(pool_d), np.concatenate(pool_w)])
    mu, sd = pool.mean(0), pool.std(0)
    C1 = kmeans((pool - mu) / sd, N_CLASSES, SEED)
    # per speaker x class medians (full + halves), pass 1
    def medians_for(l1, l2, min_frames):
        if len(l1) == 0:
            return (np.full(N_CLASSES, np.nan),) * 2
        m1 = float(np.median(l1))
        X = np.column_stack([(l2 - l1 - mu[0]) / sd[0],
                             (l1 - m1 - mu[1]) / sd[1]])
        lab = assign(X, C1)
        return per_class_medians(lab, l1, l2, min_frames)
    full1, half1 = {}, {}
    for no, (l1, l2, ci) in L.items():
        full1[no] = medians_for(l1, l2, MIN_CLASS_FRAMES)
        for h, sel in (("a", ci % 2 == 0), ("b", ci % 2 == 1)):
            half1.setdefault(h, {})[no] = medians_for(
                l1[sel], l2[sel], MIN_CLASS_FRAMES_HALF)
    def refs_from(med_dict):
        ref1 = np.full(N_CLASSES, np.nan)
        ref2 = np.full(N_CLASSES, np.nan)
        for c in range(N_CLASSES):
            v1_ = [med_dict[no][0][c] for no in med_dict
                   if np.isfinite(med_dict[no][0][c])]
            v2_ = [med_dict[no][1][c] for no in med_dict
                   if np.isfinite(med_dict[no][1][c])]
            if len(v1_) >= 80:
                ref1[c] = float(np.median(v1_))
                ref2[c] = float(np.median(v2_))
        return ref1, ref2
    ref1_1, ref2_1 = refs_from(full1)
    def scales_from(med_dict, r1, r2):
        out = {}
        for no, (m1, m2) in med_dict.items():
            ls, nc = class_scales(m1, m2, r1, r2)
            out[no] = (ls, nc)
        return out
    sc1 = scales_from(full1, ref1_1, ref2_1)
    sc1a = scales_from(half1["a"], ref1_1, ref2_1)
    sc1b = scales_from(half1["b"], ref1_1, ref2_1)
    # ---- pass 2: shift by pass-1 scale, classify in absolute space
    pool2 = []
    for no, (l1, l2, ci) in L.items():
        ls = sc1[no][0]
        if not np.isfinite(ls):
            continue
        take = rng.choice(len(l1), size=min(300, len(l1)), replace=False)
        pool2.append(np.column_stack([l1[take] - ls, l2[take] - ls]))
    pool2 = np.concatenate(pool2)
    mu2, sd2 = pool2.mean(0), pool2.std(0)
    C2 = kmeans((pool2 - mu2) / sd2, N_CLASSES, SEED + 7)
    def medians2_for(l1, l2, ls1, min_frames):
        if len(l1) == 0 or not np.isfinite(ls1):
            return (np.full(N_CLASSES, np.nan),) * 2
        X = np.column_stack([(l1 - ls1 - mu2[0]) / sd2[0],
                             (l2 - ls1 - mu2[1]) / sd2[1]])
        lab = assign(X, C2)
        return per_class_medians(lab, l1 - ls1, l2 - ls1, min_frames)
    full2, half2 = {}, {}
    for no, (l1, l2, ci) in L.items():
        full2[no] = medians2_for(l1, l2, sc1[no][0], MIN_CLASS_FRAMES)
        for h, sel in (("a", ci % 2 == 0), ("b", ci % 2 == 1)):
            ls1h = (sc1a if h == "a" else sc1b)[no][0]
            half2.setdefault(h, {})[no] = medians2_for(
                l1[sel], l2[sel], ls1h, MIN_CLASS_FRAMES_HALF)
    ref1_2, ref2_2 = refs_from(full2)
    def scales2_from(med_dict, base):
        out = {}
        for no, (m1, m2) in med_dict.items():
            res, nc = class_scales(m1, m2, ref1_2, ref2_2)
            b = base[no][0]
            out[no] = ((b + res) if np.isfinite(res) and np.isfinite(b)
                       else float("nan"), nc)
        return out
    sc2 = scales2_from(full2, sc1)
    sc2a = scales2_from(half2["a"], sc1a)
    sc2b = scales2_from(half2["b"], sc1b)
    # ---- split-half scores for both passes
    def half_arrays(sc_a, sc_b):
        nos = [no for no in spk_order if no in sc_a and no in sc_b]
        a = np.array([sc_a[no][0] for no in nos])
        b = np.array([sc_b[no][0] for no in nos])
        return nos, a, b
    report = {}
    for name, (sa, sb) in (("pass1", (sc1a, sc1b)), ("pass2", (sc2a, sc2b))):
        nos, a, b = half_arrays(sa, sb)
        r, n = pearson(a, b)
        report[name] = {"pearson_log": r, "spearman_log": spearman(a, b),
                        "mad_log": float(np.nanmean(np.abs(a - b))),
                        "n": n}
        print(f"v2 {name}: split-half pearson(log)={r:.3f} "
              f"spearman={report[name]['spearman_log']:.3f} "
              f"mean|dlog|={report[name]['mad_log']:.4f} n={n}")
    adopted = "pass2" if report["pass2"]["pearson_log"] >= \
        report["pass1"]["pearson_log"] else "pass1"
    print("adopted:", adopted)
    sc_full = sc2 if adopted == "pass2" else sc1
    sc_a = sc2a if adopted == "pass2" else sc1a
    sc_b = sc2b if adopted == "pass2" else sc1b
    # normalise: corpus median speaker = 1.0
    all_ls = np.array([sc_full[no][0] for no in spk_order if no in sc_full])
    med_ls = float(np.nanmedian(all_ls))
    def to_scale(ls):
        return float(np.exp(ls - med_ls)) if np.isfinite(ls) else float("nan")
    def fmt_scale(ls):
        v = to_scale(ls)
        return round(v, 3) if np.isfinite(v) else ""
    # ---- v1 split-half baseline from v1 checkpoint envelopes
    from scipy.signal import argrelextrema
    kern = np.ones(5) / 5.0
    GRID = v1.GRID
    def band_peak(e, lo, hi):
        es = np.convolve(e, kern, mode="same")
        m = (GRID >= lo) & (GRID <= hi)
        idx = np.where(m)[0]
        seg = es[m]
        pk = argrelextrema(seg, np.greater, order=3)[0]
        j = pk[np.argmax(seg[pk])] if len(pk) else int(np.argmax(seg))
        return float(GRID[idx[j]])
    rows1 = {}
    for line in open(V1_WORK / "rows.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["clips"]:
            rows1[r["spk_no"]] = r
    env_full, env_a, env_b = {}, {}, {}
    for no, r in rows1.items():
        envs = [np.array(c["env"]) for c in r["clips"]]
        env_full[no] = np.mean(envs, axis=0)
        ea = [e for i, e in enumerate(envs) if i % 2 == 0]
        eb = [e for i, e in enumerate(envs) if i % 2 == 1]
        if ea:
            env_a[no] = np.mean(ea, axis=0)
        if eb:
            env_b[no] = np.mean(eb, axis=0)
    p1m = float(np.median([band_peak(e, 250, 1100) for e in env_full.values()]))
    p2m = float(np.median([band_peak(e, 1100, 3200) for e in env_full.values()]))
    def v1_scale(env):
        return math.sqrt((band_peak(env, 250, 1100) / p1m) *
                         (band_peak(env, 1100, 3200) / p2m))
    raw_full = {no: v1_scale(e) for no, e in env_full.items()}
    med_raw = float(np.median(list(raw_full.values())))
    v1s = {no: v / med_raw for no, v in raw_full.items()}
    v1a = {no: v1_scale(e) / med_raw for no, e in env_a.items()}
    v1b = {no: v1_scale(e) / med_raw for no, e in env_b.items()}
    nos_v1 = [no for no in spk_order if no in v1a and no in v1b]
    a1 = np.log([v1a[no] for no in nos_v1])
    b1 = np.log([v1b[no] for no in nos_v1])
    r_v1, n_v1 = pearson(a1, b1)
    print(f"v1 split-half: pearson(log)={r_v1:.3f} "
          f"spearman={spearman(a1, b1):.3f} "
          f"mean|dlog|={float(np.mean(np.abs(a1 - b1))):.4f} n={n_v1}")
    # ---- per-clip recording quality -> clip_quality.csv + aggregates
    clip_rows = []
    qagg = {}
    meta_file = WORK / "meta.jsonl"
    if meta_file.exists():
        for line in open(meta_file, encoding="utf-8"):
            m = json.loads(line)
            for c in m["clips"]:
                q = c.get("quality")
                if not q:
                    continue
                clip_rows.append({
                    "spk_no": m["spk_no"], "clip": Path(c["path"]).name,
                    "duration_s": q["duration_s"], "snr_db": q["snr_db"],
                    "snr_method": q["snr_method"],
                    "clip_ratio_pct": q["clip_ratio_pct"],
                    "clip_flag": int(bool(q["clip_flag"])),
                    "silence_ratio": q["silence_ratio"]})
        clip_rows.sort(key=lambda r: (r["spk_no"], r["clip"]))
        with open(OUT / "clip_quality.csv", "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(clip_rows[0].keys()))
            w.writeheader()
            w.writerows(clip_rows)
        by_spk = {}
        for r in clip_rows:
            by_spk.setdefault(r["spk_no"], []).append(r)
        for no, rs in by_spk.items():
            snrs = [float(r["snr_db"]) for r in rs if r["snr_db"] != ""]
            sils = [float(r["silence_ratio"]) for r in rs
                    if r["silence_ratio"] != ""]
            qagg[no] = {
                "quality_snr_median_db": (round(float(np.median(snrs)), 1)
                                          if snrs else ""),
                "quality_clip_ratio_mean_pct": round(
                    float(np.mean([r["clip_ratio_pct"] for r in rs])), 4),
                "quality_any_clipping": int(any(r["clip_flag"] for r in rs)),
                "quality_silence_median": (round(float(np.median(sils)), 3)
                                           if sils else ""),
            }
        snrs_all = [float(r["snr_db"]) for r in clip_rows
                    if r["snr_db"] != ""]
        print(f"clip quality: {len(clip_rows)} clips, "
              f"SNR median={np.median(snrs_all):.1f} dB "
              f"p5={np.percentile(snrs_all,5):.1f} "
              f"p95={np.percentile(snrs_all,95):.1f}, "
              f"headtail={np.mean([r['snr_method']=='headtail' for r in clip_rows]):.2f}, "
              f"clips with clipping={np.mean([r['clip_flag'] for r in clip_rows]):.3f}")
    # ---- merge with v1 CSV and write v2 CSV
    v1rows = {}
    with open(OUT / "speaker_features.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v1rows[r["spk_no"]] = r
    out_rows = []
    for no in spk_order:
        r = v1rows[no]
        l1l2 = L.get(no)
        out_rows.append({
            "spk_no": no, "gender": r["gender"],
            "n_clips_validated": r["n_clips_validated"],
            "n_clips_measured": r["n_clips_measured"],
            "f0_median_hz": r["f0_median_hz"],
            "log_f0_median": r["log_f0_median"],
            "spectral_tilt_db_per_oct": r["spectral_tilt_db_per_oct"],
            "band_aperiodicity": r["band_aperiodicity"],
            "formant_scale_v1": r["formant_scale"],
            "formant_peak_f1_v1_hz": r["formant_peak_f1_hz"],
            "formant_peak_f2_v1_hz": r["formant_peak_f2_hz"],
            "formant_scale_v1_half_a": (round(v1a[no], 3) if no in v1a else ""),
            "formant_scale_v1_half_b": (round(v1b[no], 3) if no in v1b else ""),
            "formant_scale_v2_pass1": (fmt_scale(sc1[no][0])
                                       if no in sc1 else ""),
            "formant_scale_v2": (fmt_scale(sc_full[no][0])
                                 if no in sc_full else ""),
            "formant_scale_v2_half_a": (fmt_scale(sc_a[no][0])
                                        if no in sc_a else ""),
            "formant_scale_v2_half_b": (fmt_scale(sc_b[no][0])
                                        if no in sc_b else ""),
            "n_steady_frames_v2": (int(len(l1l2[0])) if l1l2 else 0),
            "n_vowel_classes_v2": (sc_full[no][1] if no in sc_full else ""),
            "quality_snr_median_db": qagg.get(no, {}).get(
                "quality_snr_median_db", ""),
            "quality_clip_ratio_mean_pct": qagg.get(no, {}).get(
                "quality_clip_ratio_mean_pct", ""),
            "quality_any_clipping": qagg.get(no, {}).get(
                "quality_any_clipping", ""),
            "quality_silence_median": qagg.get(no, {}).get(
                "quality_silence_median", ""),
        })
    cols = list(out_rows[0].keys())
    with open(OUT / "speaker_features_v2.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)
    # ---- summary metrics
    def arr(key):
        return np.array([float(r[key]) for r in out_rows
                         if r[key] != ""], dtype=float)
    for key in ("formant_scale_v1", "formant_scale_v2"):
        v = arr(key)
        out_n = int(((v > 1.8) | (v < 0.65)).sum())
        print(f"{key}: n={len(v)} median={np.median(v):.3f} "
              f"p5={np.percentile(v,5):.3f} p95={np.percentile(v,95):.3f} "
              f"outliers(>1.8 or <0.65)={out_n} unique(3dp)="
              f"{len(np.unique(np.round(v,3)))}")
        top = Counter(np.round(v, 2)).most_common(1)[0]
        print(f"   most common 0.01-bin: {top[0]} x{top[1]} "
              f"({100.0*top[1]/len(v):.1f}% of speakers)")
    for key in ("formant_scale_v1", "formant_scale_v2"):
        f_ = [float(r[key]) for r in out_rows
              if r["gender"] == "female_feminine" and r[key] != ""]
        m_ = [float(r[key]) for r in out_rows
              if r["gender"] == "male_masculine" and r[key] != ""]
        print(f"{key}: female median={np.median(f_):.3f} (n={len(f_)}) "
              f"male median={np.median(m_):.3f} (n={len(m_)}) "
              f"ratio={np.median(f_)/np.median(m_):.3f}")
    both = [(float(r["log_f0_median"]), float(r["formant_scale_v1"]),
             float(r["formant_scale_v2"])) for r in out_rows
            if r["formant_scale_v2"] != ""]
    if both:
        B = np.array(both)
        print("corr(log_f0, formant_scale_v2) =",
              round(float(np.corrcoef(B[:, 0], B[:, 2])[0, 1]), 3))
        print("corr(formant_scale_v1, formant_scale_v2) =",
              round(float(np.corrcoef(B[:, 1], B[:, 2])[0, 1]), 3))
        print("corr(log_f0, formant_scale_v1) =",
              round(float(np.corrcoef(B[:, 0], B[:, 1])[0, 1]), 3))
    # class centroids (adopted pass, absolute Hz, corpus-normalised space)
    if adopted == "pass2":
        cen = C2 * sd2 + mu2
        print("pass2 class centroids (F1 Hz, F2 Hz) in normalised space:")
    else:
        cen = C1 * sd + mu
        print("pass1 class centroids (d, w) standardised-space back-proj:")
    for c in range(N_CLASSES):
        if adopted == "pass2":
            print(f"  class {c}: F1={math.exp(cen[c][0]):.0f} "
                  f"F2={math.exp(cen[c][1]):.0f}  "
                  f"refF1={math.exp(ref1_2[c]):.0f} refF2={math.exp(ref2_2[c]):.0f}")
    print("frames total:", sum(len(v[0]) for v in L.values()))
    print("speakers with v2 scale:",
          sum(1 for r in out_rows if r["formant_scale_v2"] != ""))
    np.savez_compressed(WORK / "calib.npz", C1=C1, mu=mu, sd=sd,
                        C2=C2, mu2=mu2, sd2=sd2,
                        ref1_1=ref1_1, ref2_1=ref2_1,
                        ref1_2=ref1_2, ref2_2=ref2_2,
                        adopted=np.array([adopted]))


def cmd_scatter(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(OUT / "speaker_features_v2.csv",
                                    encoding="utf-8")))
    rows = [r for r in rows if r["formant_scale_v2"] != ""]
    groups = [("(none)", "0.65", 0.30, 1), ("male_masculine", "#3a6fd8", 0.55, 2),
              ("female_feminine", "#d94f70", 0.55, 3)]
    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=150)
    for name, color, alpha, z in groups:
        if name == "(none)":
            sub = [r for r in rows if r["gender"] not in
                   ("female_feminine", "male_masculine")]
        else:
            sub = [r for r in rows if r["gender"] == name]
        if not sub:
            continue
        ax.scatter([float(r["log_f0_median"]) for r in sub],
                   [float(r["formant_scale_v2"]) for r in sub],
                   s=5, c=color, alpha=alpha, zorder=z,
                   label=f"{name} (n={len(sub)})")
    ticks = [80, 100, 120, 150, 180, 220, 270, 330]
    ax.set_xticks([math.log(t) for t in ticks])
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel("Median F0 (Hz, log scale)")
    ax.set_ylabel("Formant scale v2 (corpus median = 1.0)")
    ax.set_title(f"Common Voice ja 27.0 speakers: F0 vs formant scale v2 "
                 f"(n={len(rows)})")
    ax.grid(True, alpha=0.3)
    ax.legend(markerscale=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "scatter_f0_formant_v2.png")
    print("saved", OUT / "scatter_f0_formant_v2.png")
    # histogram for banding check
    fig2, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150, sharex=True,
                              sharey=True)
    for axx, key, ttl in ((axes[0], "formant_scale_v1", "v1 (LTAS peaks)"),
                          (axes[1], "formant_scale_v2", "v2 (vowel-anchored)")):
        v = [float(r[key]) for r in rows if r[key] != ""]
        axx.hist(v, bins=np.arange(0.4, 2.21, 0.02), color="#3a6fd8")
        axx.set_title(ttl)
        axx.set_xlabel("formant scale")
        axx.grid(True, alpha=0.3)
    axes[0].set_ylabel("speakers")
    fig2.tight_layout()
    fig2.savefig(OUT / "hist_formant_v1_v2.png")
    print("saved", OUT / "hist_formant_v1_v2.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--budget-sec", type=int, default=0)
    pr.add_argument("--workers", type=int, default=4)
    pr.add_argument("--limit", type=int, default=0)
    pr.add_argument("--flux", type=float, default=FLUX_MAX)
    pr.set_defaults(fn=cmd_run)
    pf = sub.add_parser("finalize")
    pf.set_defaults(fn=cmd_finalize)
    ps = sub.add_parser("scatter")
    ps.set_defaults(fn=cmd_scatter)
    a = ap.parse_args()
    if a.cmd == "run":
        # pass flux override into tasks via module-level default
        FLUX_MAX = a.flux
        for s in []:
            pass
        # tasks read task['flux'] if present; inject via wrapper below
        orig = measure_speaker_v2
        def wrapped(task, _o=orig, _f=a.flux):
            task = dict(task)
            task["flux"] = _f
            return _o(task)
        measure_speaker_v2 = wrapped
    a.fn(a)
