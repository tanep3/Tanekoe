# Speaker features v2 — formant scale estimator rebuild

Common Voice ja 27.0, speakers with >=10 validated clips (target 2,549).
Built by `build_speaker_features_v2.py` (run / finalize / scatter).
v1 files are untouched; this is the v2 companion set.

## Why v2 exists

The v1 formant-scale estimator was not usable: split-half reliability
Pearson(log) = 0.279, only 87 distinct values (heavy discretisation
striping in the scatter), gender medians nearly identical (ratio 1.057).
v2 restricts estimation to steady vowel-like frames and compares the
same vowel class against the same vowel class.

## Method

- Per clip (native sample rate): WORLD harvest F0 + CheapTrick envelope.
- Steady frames: voiced runs >= 11 frames (edges trimmed), rolling
  log-F0 std < 0.03, frame RMS >= 0.4 x median voiced RMS, and low
  spectral flux (see "the flux bug" below).
- Per steady frame: F1/F2 = strongest local maxima of the envelope in
  the F1/F2 bands, parabolic-interpolated (continuous values).
- Pass 1: frames classified into 5 vowel-like classes by k-means in a
  scale-invariant space (log F2 - log F1, log F1 - median log F1).
  Per speaker x class median log F1/F2 vs corpus class references ->
  per-class log scale; speaker scale = median over classes.
- Pass 2: frames shifted by the pass-1 scale, reclassified in absolute
  log F1/F2 space, scales recomputed. Both passes scored by split-half
  reliability; the better pass is adopted as `formant_scale_v2`.
  (This run: pass 1 adopted.)
- Per-clip recording quality is measured in the same pass
  (`clip_quality.csv`): SNR from head/tail silence when present, else a
  low power percentile; clipping share; silence ratio. Quality
  describes the recording environment only — voice aperiodicity is not
  counted as noise.

## The flux bug (why the first v2 run starved)

The first v2 run produced almost no steady frames: 2,200 of 2,549
speakers had 0 frames; 1,438 frames in total. Funnel diagnosis showed
the spectral-flux gate was the killer. The metric — unweighted mean
|delta log envelope| over 200-4000 Hz — is dominated by jitter in
low-energy bins: it measured bin noise, not vowel-shape change. Even
frames that passed every other gate had median flux 2.71 dB against a
0.8 dB threshold.

Fix: flux is now the CheapTrick linear-power-weighted mean |delta
envelope|, threshold FLUX_MAX = 1.4 dB (keeps ~56% of steady
candidates, ~7% of other voiced frames). Validation on 50 speakers:
median 476 frames/speaker, no empty speakers. Full run: 1,413,102
steady frames, 2,545 of 2,549 speakers received a scale.

A second, unrelated bug was fixed during finalize: `to_scale()`
returned an empty string for non-finite scales while call sites
applied `round()` to its result; a `fmt_scale()` wrapper now handles
the empty-cell convention.

## Results (measured, as-is)

| metric | v1 | v2 |
|---|---|---|
| split-half Pearson (log scale) | 0.279 | **0.476** (pass1) |
| split-half Spearman | 0.285 | 0.478 |
| split-half mean |dlog| | 0.187 | 0.153 |
| distinct values (3 dp) | 87 | 742 |
| female / male median scale | 1.028 / 0.973 (1.057) | 1.058 / 0.962 (1.100) |
| corr(log F0, scale) | 0.087 | 0.226 |
| corr(v1, v2) | — | 0.20 |

Distribution of formant_scale_v2: n=2545, median 1.000, p5 0.667,
p95 1.304. Fixed-bound outliers (>1.8 or <0.65): 79 speakers (v1: 45).
Note the outlier comparison is confounded: v1's estimator was
compressed toward the centre, so fewer of its values crossed the
bounds; v2 spreads wider, partly real variation, partly noise.

Recording quality (7,647 clips): SNR median 42.9 dB, p5 25.6 dB,
p95 68.1 dB; 0.2% of clips contain clipping. The corpus is cleaner
than assumed; quality tiers can be set from this distribution.

## Known limits

- Reliability 0.476 is moderate, not strong. The formant axis is
  usable as a secondary clustering axis, not as the primary one
  (the F0 axis remains the solid one).
- The v2 scatter shows a floor band around scale 0.60-0.70 in the
  high-F0 cloud. A scale of 0.62 would mean a vocal tract ~60% longer
  than average, outside plausible human variation (roughly +/-20%),
  so this band is an estimator artifact — most likely formant
  mis-tracking where high F0 leaves harmonics too sparse to sample
  the envelope. Speakers in the band should be trimmed or flagged
  (e.g. by class coverage, `n_vowel_classes_v2`) before clustering.
- 4 of 2,549 speakers received no scale (insufficient class coverage).
- Coverage is still the >=10-clip population measured for v1
  (2,549 of 4,831 target speakers); the remaining speakers can be
  measured with the same script.

## Files

- `speaker_features_v2.csv` — per-speaker features: v1 columns,
  v2 scales (adopted, pass1, split halves), steady-frame and class
  counts, per-speaker quality aggregates. Speaker IDs are serial
  numbers (SPK-####); no raw client_id.
- `clip_quality.csv` — per-clip SNR / clipping / silence.
- `scatter_f0_formant_v2.png`, `hist_formant_v1_v2.png`.
- No corpus audio is included anywhere in this repository.
