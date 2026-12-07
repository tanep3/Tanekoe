"""Tanekoe dictionary groundwork: Common Voice ja 27.0 speaker features.

Measurement only (no synthesis). For each eligible speaker (validated.tsv,
>=10 clips), measure up to 3 clips at the NATIVE sample rate with pyworld:
  - log-F0 median (harvest, voiced frames)
  - spectral tilt (CheapTrick mean log envelope slope, dB/oct)
  - band aperiodicity (D4C mean over voiced frames, <=8 kHz; D4C is never
    run at 8 kHz because it degenerates there)
  - mean log envelope on a log-frequency grid (kept for formant estimation)
Formant scale is estimated in finalize mode from LTAS peaks: the strongest
envelope peaks in the F1 region (250-1100 Hz) and F2 region (1100-3200 Hz)
of each speaker's mean envelope, as ratios to the corpus medians, combined
geometrically and normalized so the corpus median speaker is 1.0. An
envelope-warp index (best log-frequency shift vs the corpus-median
envelope) is also computed and kept as a reference column; validation
showed it does NOT track formant position on this corpus (see README).

client_id is used only for internal speaker grouping / deterministic
ordering. Outputs carry serial speaker numbers (SPK-0001...), never
client_id.

Usage:
  build_speaker_features.py run [--budget-sec N] [--workers 4]
  build_speaker_features.py finalize
  build_speaker_features.py scatter
"""
import argparse, csv, hashlib, json, math, os, random, sys, time, warnings
warnings.filterwarnings("ignore")
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

csv.field_size_limit(2**31 - 1)
JA = Path("/home/muse/Downloads/cv-corpus/cv-corpus-27.0-2026-09-11/ja")
CLIPS = JA / "clips"
WORK = Path("/tmp/tk_features")
OUT = Path("/home/muse/dev/Tanekoe/experiments/dictionary/speaker_features")
SEED = 20261207
MIN_CLIPS = 10
MAX_CLIPS_PER_SPK = 3
MAX_ANALYZE_SEC = 12.0
MIN_VOICED_FRAMES = 30
GRID = np.exp(np.linspace(math.log(100.0), math.log(8000.0), 160))  # log-freq grid (Hz)
TILT_LO, TILT_HI = 300.0, 6000.0
AP_MAX_HZ = 8000.0


def cid_hash(cid):
    return hashlib.sha256(cid.encode()).hexdigest()


def load_speakers():
    rows = list(csv.DictReader(open(JA / "validated.tsv", encoding="utf-8"), delimiter="\t"))
    durs = {}
    with open(JA / "clip_durations.tsv", encoding="utf-8") as f:
        rd = csv.DictReader(f, delimiter="\t")
        for r in rd:
            durs[r["clip"]] = int(r["duration[ms]"]) / 1000.0
    by = defaultdict(list)
    for r in rows:
        by[r["client_id"]].append(r)
    speakers = []
    for cid, rs in by.items():
        if len(rs) < MIN_CLIPS:
            continue
        g = Counter(r["gender"] for r in rs if r["gender"])
        gender = g.most_common(1)[0][0] if g else ""
        rng = random.Random(int(cid_hash(cid)[:8], 16) ^ SEED)
        paths = sorted(r["path"] for r in rs)
        rng.shuffle(paths)
        picked, fallback = [], []
        for p in paths:
            d = durs.get(p, 0.0)
            if 2.5 <= d <= 12.0:
                picked.append(p)
            else:
                fallback.append(p)
            if len(picked) >= MAX_CLIPS_PER_SPK:
                break
        if len(picked) < MAX_CLIPS_PER_SPK:
            picked += fallback[: MAX_CLIPS_PER_SPK - len(picked)]
        speakers.append({"cid": cid, "n_validated": len(rs), "gender": gender,
                         "clips": picked})
    speakers.sort(key=lambda s: cid_hash(s["cid"]))
    for i, s in enumerate(speakers, 1):
        s["spk_no"] = f"SPK-{i:04d}"
    return speakers


def measure_clip(path):
    import soundfile as sf
    import pyworld as pw
    x, fs = sf.read(str(CLIPS / path), dtype="float64", always_2d=True)
    x = np.ascontiguousarray(x.mean(axis=1))
    if len(x) > int(MAX_ANALYZE_SEC * fs):
        x = np.ascontiguousarray(x[: int(MAX_ANALYZE_SEC * fs)])
    f0, t = pw.harvest(x, fs)
    voiced = f0 > 0
    if int(voiced.sum()) < MIN_VOICED_FRAMES:
        return None
    sp = pw.cheaptrick(x, f0, t, fs)
    ap = pw.d4c(x, f0, t, fs)
    freqs = np.linspace(0.0, fs / 2.0, sp.shape[1])
    # mean spectral envelope over voiced frames -> dB on log grid
    mean_sp = sp[voiced].mean(axis=0)
    env_db = np.interp(np.log(GRID), np.log(np.maximum(freqs, 1.0)),
                       10.0 * np.log10(np.maximum(mean_sp, 1e-30)))
    # spectral tilt: slope of env_db vs log2(f), 300-6000 Hz
    m = (GRID >= TILT_LO) & (GRID <= TILT_HI)
    tilt = float(np.polyfit(np.log2(GRID[m]), env_db[m], 1)[0])
    # band aperiodicity: mean over voiced frames, bins <= 8 kHz
    mb = freqs <= AP_MAX_HZ
    ap_mean = float(ap[voiced][:, mb].mean())
    return {"log_f0_med": float(np.median(np.log(f0[voiced]))),
            "tilt": tilt, "ap": ap_mean, "env": env_db.tolist(),
            "n_voiced": int(voiced.sum())}


def measure_speaker(task):
    out = {"spk_no": task["spk_no"], "gender": task["gender"],
           "n_validated": task["n_validated"], "clips": []}
    for p in task["clips"]:
        try:
            r = measure_clip(p)
        except Exception:
            r = None
        if r is not None:
            out["clips"].append(r)
    return out


def cmd_run(args):
    from multiprocessing import Pool
    WORK.mkdir(parents=True, exist_ok=True)
    done_file = WORK / "rows.jsonl"
    done = set()
    if done_file.exists():
        for line in open(done_file, encoding="utf-8"):
            done.add(json.loads(line)["spk_no"])
    speakers = load_speakers()
    todo = [s for s in speakers if s["spk_no"] not in done]
    print(f"eligible={len(speakers)} done={len(done)} todo={len(todo)}", flush=True)
    t0 = time.time()
    n_clips = 0
    with open(done_file, "a", encoding="utf-8") as fout, Pool(args.workers) as pool:
        for res in pool.imap_unordered(measure_speaker, todo, chunksize=4):
            fout.write(json.dumps(res) + "\n")
            fout.flush()
            n_clips += len(res["clips"])
            n_done = len(done) + 1
            done.add(res["spk_no"])
            if n_done % 100 == 0:
                el = time.time() - t0
                print(f"speakers={n_done} clips={n_clips} elapsed={el:.0f}s "
                      f"rate={n_clips/max(el,1):.2f} clips/s", flush=True)
            if args.budget_sec and (time.time() - t0) > args.budget_sec:
                print("budget reached; stopping", flush=True)
                pool.terminate()
                break
    print(f"run finished: speakers_done={len(done)}", flush=True)


def cmd_finalize(args):
    rows = [json.loads(l) for l in open(WORK / "rows.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["clips"]]
    envs = np.array([np.mean([c["env"] for c in r["clips"]], axis=0) for r in rows])
    ref = np.median(envs, axis=0)
    g = np.log(GRID)
    win = (GRID >= 200.0) & (GRID <= 5500.0)
    ks = np.arange(0.80, 1.2501, 0.0025)
    # --- envelope warp index (reference only; see README for validation) ---
    warps = []
    for i, r in enumerate(rows):
        e = envs[i]
        best_k, best_c = 1.0, -2.0
        for k in ks:
            es = np.interp(g[win], g + math.log(k), e)
            c = np.corrcoef(es, ref[win])[0, 1]
            if c > best_c:
                best_c, best_k = c, float(k)
        warps.append((best_k, best_c))
    med_k = float(np.median([w[0] for w in warps]))
    # --- formant scale: LTAS peak ratios (F1/F2 regions), corpus median = 1 ---
    from scipy.signal import argrelextrema
    kern = np.ones(5) / 5.0

    def band_peak(e, lo, hi):
        es = np.convolve(e, kern, mode="same")
        m = (GRID >= lo) & (GRID <= hi)
        idx = np.where(m)[0]
        seg = es[m]
        pk = argrelextrema(seg, np.greater, order=3)[0]
        j = pk[np.argmax(seg[pk])] if len(pk) else int(np.argmax(seg))
        return float(GRID[idx[j]])

    p1 = np.array([band_peak(e, 250.0, 1100.0) for e in envs])
    p2 = np.array([band_peak(e, 1100.0, 3200.0) for e in envs])
    ratio = np.sqrt((p1 / np.median(p1)) * (p2 / np.median(p2)))
    ratio /= np.median(ratio)
    results = []
    for i, r in enumerate(rows):
        logf0 = float(np.median([c["log_f0_med"] for c in r["clips"]]))
        results.append({
            "spk_no": r["spk_no"], "gender": r["gender"],
            "n_clips_validated": r["n_validated"],
            "n_clips_measured": len(r["clips"]),
            "f0_median_hz": round(float(np.exp(logf0)), 1),
            "log_f0_median": round(logf0, 4),
            "formant_scale": round(float(ratio[i]), 3),
            "formant_peak_f1_hz": round(float(p1[i]), 0),
            "formant_peak_f2_hz": round(float(p2[i]), 0),
            "envelope_warp_index": round(warps[i][0] / med_k, 3),
            "warp_corr": round(float(warps[i][1]), 3),
            "spectral_tilt_db_per_oct": round(float(np.median([c["tilt"] for c in r["clips"]])), 2),
            "band_aperiodicity": round(float(np.mean([c["ap"] for c in r["clips"]])), 4),
        })
    results.sort(key=lambda r: r["spk_no"])
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["spk_no", "gender", "n_clips_validated", "n_clips_measured",
            "f0_median_hz", "log_f0_median", "formant_scale",
            "formant_peak_f1_hz", "formant_peak_f2_hz",
            "envelope_warp_index", "warp_corr",
            "spectral_tilt_db_per_oct", "band_aperiodicity"]
    with open(OUT / "speaker_features.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(results)
    np.savez_compressed(WORK / "final_envelopes.npz", envs=envs,
                        spk=np.array([r["spk_no"] for r in results]))
    print(f"finalized speakers={len(results)} median_raw_k={med_k:.4f}")

    def summ(key, sub=None):
        v = np.array([r[key] for r in (sub or results)], dtype=float)
        return {q: round(float(np.percentile(v, p)), 3)
                for q, p in (("p5", 5), ("p25", 25), ("median", 50), ("p75", 75), ("p95", 95))}

    print("n by gender:", Counter(r["gender"] or "(none)" for r in results))
    for key in ("f0_median_hz", "formant_scale", "spectral_tilt_db_per_oct", "band_aperiodicity"):
        print(key, summ(key))
    for gname in ("female_feminine", "male_masculine"):
        sub = [r for r in results if r["gender"] == gname]
        if sub:
            print(gname, "f0", summ("f0_median_hz", sub), "scale", summ("formant_scale", sub))
    lf = np.array([r["log_f0_median"] for r in results])
    fs_ = np.array([r["formant_scale"] for r in results])
    print("corr(log_f0, formant_scale) =", round(float(np.corrcoef(lf, fs_)[0, 1]), 3))


def cmd_scatter(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(OUT / "speaker_features.csv", encoding="utf-8")))
    groups = [("(none)", "0.65", 0.30, 1), ("male_masculine", "#3a6fd8", 0.55, 2),
              ("female_feminine", "#d94f70", 0.55, 3)]
    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=150)
    for name, color, alpha, z in groups:
        if name == "(none)":
            sub = [r for r in rows if r["gender"] not in ("female_feminine", "male_masculine")]
        else:
            sub = [r for r in rows if r["gender"] == name]
        if not sub:
            continue
        ax.scatter([float(r["log_f0_median"]) for r in sub],
                   [float(r["formant_scale"]) for r in sub],
                   s=5, c=color, alpha=alpha, zorder=z,
                   label=f"{name} (n={len(sub)})")
    ticks = [80, 100, 120, 150, 180, 220, 270, 330]
    ax.set_xticks([math.log(t) for t in ticks])
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel("Median F0 (Hz, log scale)")
    ax.set_ylabel("Formant scale (corpus median = 1.0)")
    ax.set_title(f"Common Voice ja 27.0 speakers: F0 vs formant scale (n={len(rows)})")
    ax.grid(True, alpha=0.3)
    ax.legend(markerscale=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "scatter_f0_formant.png")
    print("saved", OUT / "scatter_f0_formant.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--budget-sec", type=int, default=0)
    pr.add_argument("--workers", type=int, default=4)
    pr.set_defaults(fn=cmd_run)
    pf = sub.add_parser("finalize")
    pf.set_defaults(fn=cmd_finalize)
    ps = sub.add_parser("scatter")
    ps.set_defaults(fn=cmd_scatter)
    a = ap.parse_args()
    a.fn(a)
