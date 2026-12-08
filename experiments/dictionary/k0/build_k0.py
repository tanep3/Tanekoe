#!/usr/bin/env python3
"""Tanekoe dictionary K0: one global-average prototype voice.

No clustering, no quantisation. The spectral envelope of every steady
vowel-like frame of a clean, broad speaker sample is normalised by the
speaker's formant scale (v2), averaged per vowel class (per speaker
first, then across speakers with equal weight), and stored as five
class-average log envelopes (prototype.npz). The eval set v1 is then
re-synthesised with each frame's envelope replaced by its vowel
class's average envelope (re-warped to the utterance's own estimated
scale, level-matched per frame to the original envelope). F0,
aperiodicity, gain contour and timing stay from the original WORLD
analysis. Class choice is made encoder-side from the original
analysis: this measures the ceiling of the averaged material, not a
bitstream. See README.md.

Usage:
  build_k0.py prototype   build prototype.npz + prototype_stats.json
  build_k0.py encode      eval v1 -> wav/ (needs prototype.npz)
  build_k0.py score       stage-1-ruler LSD for A/B/C/D/F/G + K0
"""
import argparse, csv, importlib.util, json, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SF_DIR = HERE.parent / "speaker_features"
STAGE1 = HERE.parents[1] / "stage1"
EXP3_WAV = HERE.parents[1] / "stage2" / "exp3" / "wav"
WORK = Path("/tmp/tk_k0")
SEED_SAMPLE = 20261210
SNR_MIN = 35.0
MIN_CLASSES_SPK = 4
MIN_FRAMES_SPK = 200
SAMPLE_N = 400
GRID_F = np.logspace(np.log10(50.0), np.log10(12000.0), 1024)
LOG_G = np.log(GRID_F)
STAGE1_GAIN = 0.90812961  # common gain of the stage-1 A-D WAVs (results.md)
UTT_MIN_CLASS_FRAMES = 8
REPORTED = {  # published anchors, for ruler verification only
    "A": (9.32, 8.47), "B": (7.07, 6.84), "C": (7.82, 7.54),
    "D": (7.82, 7.53), "F": (8.27, 8.04), "G": (8.30, 8.07),
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v2 = load_module("sfv2", SF_DIR / "build_speaker_features_v2.py")
abcd = load_module("run_abcd", STAGE1 / "run_abcd.py")


# ------------------------------------------------------- shared F1/F2 pick
def pick_f1f2_matrix(env_s, freqs):
    """v2's peak picking, factored to work on a whole envelope matrix.

    env_s: (n_frames, n_bins) smoothed log envelope (dB). Returns
    (f1, f2, valid) arrays. Identical bands/refinement to
    build_speaker_features_v2.measure_clip_v2.
    """
    bw = float(freqs[1] - freqs[0])
    pk = np.zeros_like(env_s, dtype=bool)
    pk[:, 1:-1] = (env_s[:, 1:-1] > env_s[:, :-2]) & \
                  (env_s[:, 1:-1] >= env_s[:, 2:])

    def refine(ti, k):
        y0, y1, y2 = env_s[ti, k - 1], env_s[ti, k], env_s[ti, k + 1]
        den = (y0 - 2.0 * y1 + y2)
        delta = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        delta = float(np.clip(delta, -1.0, 1.0))
        return (k + delta) * bw

    n = env_s.shape[0]
    f1a = np.zeros(n); f2a = np.zeros(n); valid = np.zeros(n, dtype=bool)
    for ti in range(n):
        cand = np.flatnonzero(pk[ti])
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
            f1a[ti] = f1; f2a[ti] = f2; valid[ti] = True
    return f1a, f2a, valid


def env_on_grid(env_rows_db, freqs):
    """Resample log-envelope rows (native linear grid) onto LOG_G."""
    m = freqs >= 25.0
    u = np.log(freqs[m])
    return np.stack([np.interp(LOG_G, u, row) for row in env_rows_db[:, m]])


# -------------------------------------------- v2 measure + envelope capture
def measure_clip_k0(path, flux_max=None):
    """Copy of v2.measure_clip_v2 (same constants, same steady-frame
    rules) that additionally returns the valid frames' log envelopes
    resampled onto the common log-frequency grid. `path` is a full
    path. Frame selection is verified against the v2 checkpoints.
    """
    import soundfile as sf
    import pyworld as pw
    from scipy.ndimage import uniform_filter1d, label as cc_label
    if flux_max is None:
        flux_max = v2.FLUX_MAX
    x, fs = sf.read(str(path), dtype="float64", always_2d=True)
    x = np.ascontiguousarray(x.mean(axis=1))
    if len(x) > int(v2.MAX_ANALYZE_SEC * fs):
        x = np.ascontiguousarray(x[: int(v2.MAX_ANALYZE_SEC * fs)])
    f0, t = pw.harvest(x, fs)
    voiced = f0 > 0
    if int(voiced.sum()) < v2.MIN_VOICED_FRAMES:
        return {"frames": None}
    sp = pw.cheaptrick(x, f0, t, fs)
    env_db = 10.0 * np.log10(np.maximum(sp, 1e-30))
    freqs = np.linspace(0.0, fs / 2.0, sp.shape[1])
    bw = float(freqs[1] - freqs[0])
    ksm = max(3, int(round(70.0 / bw)) | 1)
    env_s = uniform_filter1d(env_db, size=ksm, axis=1, mode="nearest")
    n = len(f0)
    fp = float(t[1] - t[0]) if n > 1 else 0.005
    half = max(1, int(round(fp * fs / 2)))
    centers = np.minimum((t * fs).astype(int), len(x) - 1)
    cs = np.concatenate([[0.0], np.cumsum(x * x)])
    lo = np.maximum(centers - half, 0)
    hi = np.minimum(centers + half, len(x))
    rms = np.sqrt(np.maximum(cs[hi] - cs[lo], 0.0) / np.maximum(hi - lo, 1))
    run_ok = np.zeros(n, dtype=bool)
    lab, nruns = cc_label(voiced)
    for r in range(1, nruns + 1):
        idx = np.flatnonzero(lab == r)
        if len(idx) >= v2.RUN_MIN:
            run_ok[idx[v2.RUN_MARGIN:-v2.RUN_MARGIN]] = True
    lf = np.where(voiced, np.log(np.maximum(f0, 1e-6)), 0.0)
    pad = np.pad(lf, 3, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 7)
    std7 = win.std(axis=1)
    vpad = np.pad(voiced.astype(float), 3, mode="edge")
    vwin = np.lib.stride_tricks.sliding_window_view(vpad, 7)
    stable = (std7 < v2.F0_STD_MAX) & (vwin.sum(axis=1) == 7)
    band = (freqs >= 200.0) & (freqs <= 4000.0)
    pw_band = np.maximum(sp[:, band], 1e-30)
    wgt = pw_band / pw_band.sum(axis=1, keepdims=True)
    d = (np.abs(np.diff(env_s[:, band], axis=0)) *
         (0.5 * (wgt[:-1] + wgt[1:]))).sum(axis=1)
    flux = np.zeros(n)
    flux[:-1] = np.maximum(flux[:-1], d)
    flux[1:] = np.maximum(flux[1:], d)
    energy_ok = rms >= v2.ENERGY_FRAC * float(np.median(rms[voiced]))
    steady = run_ok & stable & (flux < flux_max) & energy_ok & voiced
    idxs = np.flatnonzero(steady)
    if len(idxs) == 0:
        return {"frames": {"f1": np.zeros(0), "f2": np.zeros(0),
                           "env_grid": np.zeros((0, len(GRID_F)), np.float32),
                           "n_voiced": int(voiced.sum()), "n_steady": 0}}
    f1a, f2a, valid = pick_f1f2_matrix(env_s, freqs)
    keep = idxs[valid[idxs]]
    env_grid = env_on_grid(env_db[keep], freqs).astype(np.float32) \
        if len(keep) else np.zeros((0, len(GRID_F)), np.float32)
    return {"frames": {"f1": f1a[keep], "f2": f2a[keep],
                       "env_grid": env_grid,
                       "n_voiced": int(voiced.sum()),
                       "n_steady": int(len(idxs))}}


# ------------------------------------------------------- pass-1 replication
def replicate_pass1():
    """Rebuild v2 finalize's pass-1 objects (centroids, references,
    per-speaker log scales) from the checkpoints, bit-consistently."""
    speakers = v2.target_speakers()
    spk_order = [s["spk_no"] for s in speakers]
    F = {}
    for no in spk_order:
        z = np.load(v2.FRAMES / f"{no}.npz")
        F[no] = (z["f1"].astype(np.float64), z["f2"].astype(np.float64),
                 z["clip_idx"].astype(int))
    rng = np.random.default_rng(v2.SEED)
    pool_d, pool_w, L = [], [], {}
    for no, (f1, f2, ci) in F.items():
        if len(f1) == 0:
            continue
        l1, l2 = np.log(f1), np.log(f2)
        L[no] = (l1, l2, ci)
        m1 = float(np.median(l1))
        d, w = l2 - l1, l1 - m1
        take = rng.choice(len(l1), size=min(300, len(l1)), replace=False)
        pool_d.append(d[take]); pool_w.append(w[take])
    pool = np.column_stack([np.concatenate(pool_d), np.concatenate(pool_w)])
    mu, sd = pool.mean(0), pool.std(0)
    C1 = v2.kmeans((pool - mu) / sd, v2.N_CLASSES, v2.SEED)

    def medians_for(l1, l2, min_frames):
        if len(l1) == 0:
            return (np.full(v2.N_CLASSES, np.nan),) * 2
        m1 = float(np.median(l1))
        X = np.column_stack([(l2 - l1 - mu[0]) / sd[0],
                             (l1 - m1 - mu[1]) / sd[1]])
        lab = v2.assign(X, C1)
        return v2.per_class_medians(lab, l1, l2, min_frames)

    full1 = {no: medians_for(l1, l2, v2.MIN_CLASS_FRAMES)
             for no, (l1, l2, ci) in L.items()}

    def refs_from(med_dict):
        ref1 = np.full(v2.N_CLASSES, np.nan)
        ref2 = np.full(v2.N_CLASSES, np.nan)
        for c in range(v2.N_CLASSES):
            v1_ = [med_dict[no][0][c] for no in med_dict
                   if np.isfinite(med_dict[no][0][c])]
            v2_ = [med_dict[no][1][c] for no in med_dict
                   if np.isfinite(med_dict[no][1][c])]
            if len(v1_) >= 80:
                ref1[c] = float(np.median(v1_))
                ref2[c] = float(np.median(v2_))
        return ref1, ref2

    ref1, ref2 = refs_from(full1)
    sc1 = {no: v2.class_scales(m[0], m[1], ref1, ref2)
           for no, m in full1.items()}
    all_ls = np.array([sc1[no][0] for no in spk_order if no in sc1])
    med_ls = float(np.nanmedian(all_ls))
    return {"speakers": speakers, "spk_order": spk_order, "mu": mu,
            "sd": sd, "C1": C1, "ref1": ref1, "ref2": ref2,
            "sc1": sc1, "med_ls": med_ls}


def check_scales_vs_csv(rep):
    rows = {r["spk_no"]: r for r in csv.DictReader(
        open(SF_DIR / "speaker_features_v2.csv", encoding="utf-8"))}
    diffs = []
    for no, (ls, _nc) in rep["sc1"].items():
        if not np.isfinite(ls) or not rows[no]["formant_scale_v2"]:
            continue
        diffs.append(abs(float(np.exp(ls - rep["med_ls"]))
                         - float(rows[no]["formant_scale_v2"])))
    return {"n_compared": len(diffs),
            "max_abs_diff": float(np.max(diffs)) if diffs else None,
            "mean_abs_diff": float(np.mean(diffs)) if diffs else None}


# ------------------------------------------------------------- prototype
def measure_speaker_task(task):
    no, clips = task
    f1_all, f2_all, env_all = [], [], []
    for p in clips:
        r = measure_clip_k0(v2.CLIPS / p)  # errors propagate on purpose
        fr = r["frames"]
        if fr is None or len(fr["f1"]) == 0:
            continue
        f1_all.append(fr["f1"]); f2_all.append(fr["f2"])
        env_all.append(fr["env_grid"])
    if not f1_all:
        return (no, np.zeros(0), np.zeros(0),
                np.zeros((0, len(GRID_F)), np.float32))
    return (no, np.concatenate(f1_all), np.concatenate(f2_all),
            np.concatenate(env_all))


def cmd_prototype(args):
    from multiprocessing import Pool
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep = replicate_pass1()
    chk = check_scales_vs_csv(rep)
    print(f"pass-1 replication vs CSV: {chk}", flush=True)
    if chk["max_abs_diff"] is None or chk["max_abs_diff"] > 0.002:
        print("WARNING: replicated scales diverge from the CSV; "
              "continuing but flagging in stats", flush=True)
    rows = {r["spk_no"]: r for r in csv.DictReader(
        open(SF_DIR / "speaker_features_v2.csv", encoding="utf-8"))}
    pool_spk = []
    for no, r in rows.items():
        if not r["quality_snr_median_db"] or not r["formant_scale_v2"]:
            continue
        if float(r["quality_snr_median_db"]) < SNR_MIN:
            continue
        if int(r["n_vowel_classes_v2"]) < MIN_CLASSES_SPK:
            continue
        if int(r["n_steady_frames_v2"]) < MIN_FRAMES_SPK:
            continue
        ls = rep["sc1"].get(no, (float("nan"), 0))[0]
        if not np.isfinite(ls):
            continue
        pool_spk.append(no)
    pool_spk.sort()
    rng = np.random.default_rng(SEED_SAMPLE)
    take = rng.choice(len(pool_spk), size=min(SAMPLE_N, len(pool_spk)),
                      replace=False)
    sample = sorted(pool_spk[i] for i in take)
    clips_of = {s["spk_no"]: s["clips"] for s in rep["speakers"]}
    tasks = [(no, clips_of[no]) for no in sample]
    print(f"pool={len(pool_spk)} sample={len(sample)} "
          f"clips={sum(len(c) for _, c in tasks)}", flush=True)
    results = {}
    with Pool(4) as pool:
        for i, res in enumerate(pool.imap_unordered(measure_speaker_task,
                                                    tasks, chunksize=2)):
            results[res[0]] = res
            if (i + 1) % 100 == 0:
                print(f"measured {i + 1}/{len(tasks)} "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)
    # accumulate: per speaker x class mean of scale-normalised envelopes,
    # then equal-weight mean across speakers
    mu, sd, C1 = rep["mu"], rep["sd"], rep["C1"]
    class_sum = np.zeros((v2.N_CLASSES, len(GRID_F)))
    class_spk_n = np.zeros(v2.N_CLASSES, dtype=int)
    class_frame_n = np.zeros(v2.N_CLASSES, dtype=int)
    mismatch = []
    total_frames = 0
    for no in sample:
        _, f1, f2, env_grid = results[no]
        z = np.load(v2.FRAMES / f"{no}.npz")
        if len(f1) != len(z["f1"]):
            mismatch.append((no, int(len(f1)), int(len(z["f1"]))))
        if len(f1) == 0:
            continue
        total_frames += len(f1)
        ls = rep["sc1"][no][0]
        s_rel = float(np.exp(ls - rep["med_ls"]))
        l1, l2 = np.log(f1), np.log(f2)
        m1 = float(np.median(l1))
        X = np.column_stack([(l2 - l1 - mu[0]) / sd[0],
                             (l1 - m1 - mu[1]) / sd[1]])
        lab = v2.assign(X, C1)
        shift = np.log(s_rel)
        env_norm = np.stack([np.interp(LOG_G + shift, LOG_G, row)
                             for row in env_grid])
        for c in range(v2.N_CLASSES):
            m = lab == c
            if m.sum() == 0:
                continue
            class_sum[c] += env_norm[m].mean(axis=0)
            class_spk_n[c] += 1
            class_frame_n[c] += int(m.sum())
    proto = np.full_like(class_sum, np.nan)
    for c in range(v2.N_CLASSES):
        if class_spk_n[c] > 0:
            proto[c] = class_sum[c] / class_spk_n[c]
    if total_frames == 0 or len(mismatch) > max(2, len(sample) // 20):
        raise RuntimeError(
            f"frame extraction diverged from v2: total_frames={total_frames} "
            f"mismatches={len(mismatch)}/{len(sample)}; refusing to save")
    np.savez_compressed(
        HERE / "prototype.npz",
        grid_freqs=GRID_F, class_env_db=proto,
        class_speaker_counts=class_spk_n, class_frame_counts=class_frame_n,
        mu=mu, sd=sd, centroids=C1, ref_logf1=rep["ref1"],
        ref_logf2=rep["ref2"], med_ls=rep["med_ls"],
        sample_spk=np.array(sample),
        sample_log_scale=np.array([rep["sc1"][no][0] for no in sample]))
    stats = {
        "seed_sample": SEED_SAMPLE, "snr_min_db": SNR_MIN,
        "min_classes_spk": MIN_CLASSES_SPK, "min_frames_spk": MIN_FRAMES_SPK,
        "pool_speakers": len(pool_spk), "sample_speakers": len(sample),
        "sample_gender": Counter(rows[no]["gender"] for no in sample),
        "sample_snr_db": {
            "min": min(float(rows[no]["quality_snr_median_db"]) for no in sample),
            "median": float(np.median([float(rows[no]["quality_snr_median_db"]) for no in sample])),
            "max": max(float(rows[no]["quality_snr_median_db"]) for no in sample)},
        "sample_clips": int(sum(len(c) for _, c in tasks)),
        "total_valid_frames": int(total_frames),
        "class_speaker_counts": class_spk_n.tolist(),
        "class_frame_counts": class_frame_n.tolist(),
        "ref_f1_hz": np.exp(rep["ref1"]).round(1).tolist(),
        "ref_f2_hz": np.exp(rep["ref2"]).round(1).tolist(),
        "scale_replication_check": chk,
        "frame_count_mismatches_vs_v2_checkpoints": mismatch[:20],
        "n_mismatch_speakers": len(mismatch),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (HERE / "prototype_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------- encode
def utterance_scale(path, proto):
    """Estimate one utterance's formant scale with the v2 machinery."""
    r = measure_clip_k0(path)
    fr = r["frames"]
    if fr is None or len(fr["f1"]) == 0:
        return 1.0, 0, 0, 0.0
    l1, l2 = np.log(fr["f1"]), np.log(fr["f2"])
    m1 = float(np.median(l1))
    X = np.column_stack([(l2 - l1 - proto["mu"][0]) / proto["sd"][0],
                         (l1 - m1 - proto["mu"][1]) / proto["sd"][1]])
    lab = v2.assign(X, proto["centroids"])
    for minf in (UTT_MIN_CLASS_FRAMES, 3):
        med1, med2 = v2.per_class_medians(lab, l1, l2, minf)
        ls, nc = v2.class_scales(med1, med2, proto["ref_logf1"],
                                 proto["ref_logf2"])
        if np.isfinite(ls):
            return float(np.exp(ls - float(proto["med_ls"]))), nc, len(l1), m1
    return 1.0, 0, len(l1), m1


def cmd_encode(args):
    import pyworld as world
    import soundfile as sf
    from scipy.io import wavfile
    from scipy.ndimage import uniform_filter1d
    z = np.load(HERE / "prototype.npz")
    proto = {"mu": z["mu"], "sd": z["sd"], "centroids": z["centroids"],
             "ref_logf1": z["ref_logf1"], "ref_logf2": z["ref_logf2"],
             "med_ls": float(z["med_ls"]), "class_env_db": z["class_env_db"]}
    out_dir = HERE / "wav"
    out_dir.mkdir(exist_ok=True)
    eval_dir = STAGE1 / "eval"
    stats = {}
    for path in sorted(eval_dir.glob("*.wav")):
        pcm, _ = sf.read(path, dtype="int16")
        x = pcm.astype(np.float64) / 32768
        f0, envelope, ap = abcd.world_analysis(x)
        s_u, nc_u, n_steady, m1_u = utterance_scale(path, proto)
        env_db = 10.0 * np.log10(np.maximum(envelope, 1e-30))
        freqs = np.linspace(0.0, 4000.0, envelope.shape[1])
        bw = float(freqs[1] - freqs[0])
        ksm = max(3, int(round(70.0 / bw)) | 1)
        env_s = uniform_filter1d(env_db, size=ksm, axis=1, mode="nearest")
        f1a, f2a, valid = pick_f1f2_matrix(env_s, freqs)
        n = len(f0)
        voiced = f0 > 0
        cls = np.full(n, -1, dtype=int)   # -1: keep original envelope
        if n_steady:
            l1 = np.log(np.maximum(f1a, 1e-6))
            l2 = np.log(np.maximum(f2a, 1e-6))
            # utterance w reference: median logF1 of its steady frames
            X = np.column_stack([
                (l2 - l1 - proto["mu"][0]) / proto["sd"][0],
                (l1 - m1_u - proto["mu"][1]) / proto["sd"][1]])
            lab = v2.assign(X, proto["centroids"])
            cls[voiced & valid] = lab[voiced & valid]
        # temporal fill inside voiced runs (nearest valid class)
        i = 0
        while i < n:
            if not voiced[i]:
                i += 1
                continue
            j = i
            while j < n and voiced[j]:
                j += 1
            run = cls[i:j]
            good = np.flatnonzero(run >= 0)
            if len(good):
                for k in range(len(run)):
                    if run[k] < 0:
                        run[k] = run[good[np.argmin(np.abs(good - k))]]
                cls[i:j] = run
            i = j
        sp_new = envelope.copy()
        logf = np.log(np.maximum(freqs, 25.0))
        wts = np.ones(envelope.shape[1]); wts[[0, -1]] = 0.5
        n_replaced = 0
        for ti in range(n):
            c = cls[ti]
            if c < 0:
                continue
            pdb = np.interp(logf - np.log(s_u), LOG_G,
                            proto["class_env_db"][c])
            pw_new = 10.0 ** (pdb / 10.0)
            scale = (np.sum(envelope[ti] * wts)
                     / max(np.sum(pw_new * wts), 1e-30))
            sp_new[ti] = pw_new * scale
            n_replaced += 1
        y = world.synthesize(f0, sp_new, ap, abcd.FS,
                             abcd.WORLD_HOP_MS)[:x.size]
        if not np.isfinite(y).all() or not np.any(y):
            raise RuntimeError(f"{path.name}: invalid synthesis")
        y = (y * STAGE1_GAIN).astype(np.float32)
        wavfile.write(out_dir / path.name, abcd.FS, y)
        stats[path.name] = {
            "utterance_scale": round(s_u, 4), "scale_classes_used": nc_u,
            "steady_frames": n_steady, "frames_total": int(n),
            "frames_voiced": int(voiced.sum()),
            "frames_replaced": int(n_replaced),
            "class_counts": Counter(cls[cls >= 0].tolist())}
        print(f"{path.name}: scale={s_u:.3f} classes={nc_u} "
              f"replaced={n_replaced}/{int(voiced.sum())} voiced", flush=True)
    (HERE / "encode_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8")


# ----------------------------------------------------------------- score
WIN = np.hanning(256)
HOP = 80
FFT = 512


def _frames(x):
    return np.lib.stride_tricks.sliding_window_view(x, WIN.size)[::HOP] * WIN


def score_pair(ref, y):
    rf = _frames(ref)
    energy = np.mean(rf ** 2, axis=1)
    active = energy >= energy.max() * 10 ** (-35 / 10)
    rp = np.abs(np.fft.rfft(rf[active], n=FFT, axis=1)) ** 2
    floor = rp.max() * 10 ** (-70 / 10)
    rdb = 10 * np.log10(np.maximum(rp, floor))
    yf = _frames(y)[active]
    yp = np.abs(np.fft.rfft(yf, n=FFT, axis=1)) ** 2
    ydb = 10 * np.log10(np.maximum(yp, floor))
    d = ydb - rdb
    freqs = np.fft.rfftfreq(FFT, 1 / 8000)
    tel = (freqs >= 300) & (freqs <= 3400)
    lsd_full = float(np.mean(np.sqrt(np.mean(d ** 2, axis=1))))
    lsd_tel = float(np.mean(np.sqrt(np.mean(d[:, tel] ** 2, axis=1))))
    rms_db = float(10 * np.log10(np.mean(yf ** 2) / np.mean(energy[active])))
    return lsd_full, lsd_tel, rms_db


def cmd_score(args):
    import soundfile as sf
    eval_dir = STAGE1 / "eval"
    cond_dirs = {"A": STAGE1 / "wav" / "A", "B": STAGE1 / "wav" / "B",
                 "C": STAGE1 / "wav" / "C", "D": STAGE1 / "wav" / "D",
                 "F": EXP3_WAV / "F", "G": EXP3_WAV / "G",
                 "K0": HERE / "wav"}
    rows = []
    for path in sorted(eval_dir.glob("*.wav")):
        pcm, _ = sf.read(path, dtype="int16")
        # stage-1 convention: the reference carries the same common gain
        # as the condition WAVs (run_abcd.score). With a raw reference
        # the -70 dB floor sits relatively higher and LSD reads ~0.1 dB
        # low; the gained reference reproduces the published A-D and
        # exp3 anchors exactly.
        ref = pcm.astype(np.float64) / 32768 * STAGE1_GAIN
        for name, d in cond_dirs.items():
            f = d / path.name
            if not f.exists():
                continue
            y, _ = sf.read(f, dtype="float64")
            full, tel, rms = score_pair(ref, y[:len(ref)])
            rows.append({"file": path.name, "condition": name,
                         "lsd_full": round(full, 3), "lsd_tel": round(tel, 3),
                         "rms_db": round(rms, 3)})
    with open(HERE / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "condition", "lsd_full",
                                           "lsd_tel", "rms_db"])
        w.writeheader(); w.writerows(rows)
    print(f"{'cond':<5}{'LSD full':>9}{'LSD tel':>9}{'RMS dB':>8}  reported")
    for name in cond_dirs:
        vals = [r for r in rows if r["condition"] == name]
        if not vals:
            continue
        mf = np.mean([r["lsd_full"] for r in vals])
        mt = np.mean([r["lsd_tel"] for r in vals])
        mr = np.mean([r["rms_db"] for r in vals])
        rep = REPORTED.get(name)
        reps = f"{rep[0]:.2f}/{rep[1]:.2f}" if rep else "-"
        print(f"{name:<5}{mf:>9.2f}{mt:>9.2f}{mr:>8.2f}  {reps}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["prototype", "encode", "score"])
    args = ap.parse_args()
    {"prototype": cmd_prototype, "encode": cmd_encode,
     "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
