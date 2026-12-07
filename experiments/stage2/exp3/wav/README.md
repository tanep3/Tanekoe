# Exp3 listening WAVs

Both folders contain all 12 eval recordings as 8 kHz mono float32 WAVs
with the original filenames and sample counts.

| Folder | Exp3 configuration | Rate (bps) | Reported LSD (dB) | Saved WAV LSD (dB) |
| --- | --- | ---: | ---: | ---: |
| `F/` | Best fixed mode, 4-bit scalar LSF with absolute Rice and log F0 at N=2 with 25-cent steps and Rice | 1177.7 | 8.27 / 8.04 | 8.2703 / 8.0398 |
| `G/` | Rate control using the mode selected for each recording in the exp3 report | 1144.1 | 8.30 / 8.07 | 8.3048 / 8.0730 |

LSD is full band / 300–3400 Hz. The WAVs use the main scoring synthesis
from [exp3](../results.md), with the original WORLD frame gain and
aperiodicity. Each saved WAV was read back and scored against its eval
input using exp3's scorer, with equal weight per recording. All 12 G
recordings meet the 1200 bps cap including headers and byte padding.

Float WAV preserves five samples above nominal full scale, one in F and
four in G. The largest absolute sample is 1.0291.
