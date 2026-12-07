"""eval2 (high voices) builder for Tanekoe, from Common Voice ja 27.0.

- F0 measured with pyworld.harvest at the NATIVE sample rate (task rule:
  D4C degenerates at 8 kHz, so measurement never happens at 8 kHz).
- Output format follows eval v1: 8 kHz int16 mono WAV, leading/trailing
  silence trimmed, max 10 s, RMS normalized to 0.07.
- client_id is used only for speaker-disjoint selection; the manifest
  carries serial speaker numbers, never raw client_id.
"""
import csv, hashlib, random, re
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import pyworld as pw

csv.field_size_limit(2**31 - 1)
JA = Path("/home/muse/Downloads/cv-corpus/cv-corpus-27.0-2026-09-11/ja")
CLIPS = JA / "clips"
OUT = Path("/home/muse/dev/Tanekoe/experiments/stage1/eval2")
TARGET_FS, TARGET_RMS = 8000, 0.07
EXCLUDE_TEXT_RE = re.compile(r"[！!?？]")
random.seed(20261207)


def load_tsv(name):
    with open(JA / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def harvest_median_f0(x, fs):
    f0, _t = pw.harvest(np.ascontiguousarray(x, dtype=np.float64), fs)
    v = f0[f0 > 0]
    if v.size < 30:
        return float("nan"), 0.0
    return float(np.median(v)), float(v.size / f0.size)


def trim_silence(x, fs):
    win = int(fs * 0.020)
    hop = int(fs * 0.010)
    if len(x) < win:
        return x
    c = np.concatenate([[0.0], np.cumsum(np.square(x))])
    starts = np.arange((len(x) - win) // hop + 1) * hop
    rms = np.sqrt((c[starts + win] - c[starts]) / win)
    if rms.max() <= 0:
        return x
    db = 20.0 * np.log10(np.maximum(rms / rms.max(), 1e-30))
    keep = np.where(db > -35.0)[0]
    if keep.size == 0:
        return x
    pad = int(fs * 0.050)
    return x[max(0, starts[keep[0]] - pad): min(len(x), starts[keep[-1]] + win + pad)]


def main():
    rows = []
    for split in ("test.tsv", "dev.tsv"):
        for r in load_tsv(split):
            r["_split"] = split.replace(".tsv", "")
            rows.append(r)
    by_spk = {}
    for r in rows:
        by_spk.setdefault(r["client_id"], []).append(r)
    cand = []
    for spk, rs in by_spk.items():
        rs = [r for r in rs if not EXCLUDE_TEXT_RE.search(r["sentence"])]
        if not rs:
            continue
        cand.append(random.choice(rs))
    cand.sort(key=lambda r: 0 if r["gender"] == "female_feminine" else 1)
    print(f"candidate speakers: {len(cand)}", flush=True)
    measured = []
    for i, r in enumerate(cand):
        if len(measured) >= 40 and i >= 500:
            break
        if i >= 900:
            break
        p = CLIPS / r["path"]
        try:
            x, fs = sf.read(str(p), dtype="float64", always_2d=True)
        except Exception:
            continue
        x = np.ascontiguousarray(x.mean(axis=1))
        dur = len(x) / fs
        if not (2.5 <= dur <= 11.0):
            continue
        if np.mean(np.abs(x) >= 0.999) > 0:
            continue
        f0, vr = harvest_median_f0(x, fs)
        if f0 != f0 or vr < 0.25:
            continue
        if f0 >= 182.0:
            measured.append({"row": r, "f0": f0, "fs": fs, "dur_src": dur})
            print("  hit %d: %s F0 %.1f Hz (%s)" % (len(measured), r["path"], f0, r["_split"]), flush=True)
    print(f"measured >=182 Hz: {len(measured)}", flush=True)
    bands = [(182, 200), (200, 220), (220, 240), (240, 260), (260, 290), (290, 1000)]
    chosen = []
    for lo, hi in bands:
        pool = [m for m in measured if lo <= m["f0"] < hi]
        pool.sort(key=lambda m: -m["dur_src"])
        chosen.extend(pool[:2])
    chosen = chosen[:12]
    chosen.sort(key=lambda m: m["f0"])
    print(f"chosen: {len(chosen)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for idx, m in enumerate(chosen, 1):
        r = m["row"]
        x, fs = sf.read(str(CLIPS / r["path"]), dtype="float64", always_2d=True)
        x = x.mean(axis=1)
        if fs != TARGET_FS:
            g = np.gcd(int(fs), TARGET_FS)
            y = resample_poly(x, TARGET_FS // g, int(fs) // g)
        else:
            y = x
        y = trim_silence(y, TARGET_FS)
        y = y[: TARGET_FS * 10]
        rms = float(np.sqrt(np.mean(np.square(y))))
        y = y * (TARGET_RMS / rms)
        name = f"eval2-{idx:02d}.wav"
        outp = OUT / name
        sf.write(str(outp), y, TARGET_FS, subtype="PCM_16")
        sha = hashlib.sha256(outp.read_bytes()).hexdigest()
        manifest.append({"file": name, "source_clip": r["path"], "split": r["_split"],
                         "speaker_no": f"SPK-{idx:02d}", "median_f0_hz": round(m["f0"], 1),
                         "f0_measured_fs": m["fs"], "dur_s": round(len(y) / TARGET_FS, 2),
                         "sha256": sha, "text": r["sentence"]})
        print("  %s: F0 %.1f Hz, %.2f s" % (name, m["f0"], len(y) / TARGET_FS), flush=True)
    fields = ["file", "source_clip", "split", "speaker_no", "median_f0_hz",
              "f0_measured_fs", "dur_s", "sha256", "text"]
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(manifest)
    print(f"wrote {len(manifest)} files -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
