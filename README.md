# Tanekoe（たねこえ）

Voice2QR の音声コーデック Codec2（1200 bps）を、日本語の音質で上回ることを目指す独自ボコーダ。

「通信のためのボコーダ」ではなく「記録のためのボコーダ」として設計する。録音全体を参照できること、話者の特性を録音単位で共有できること、ビット配分を時間方向に変動できること——記録媒体ならではの自由を、古典的なパラメトリック音声符号化の理論で使い切る。

## 状況

- 段1（非量子化の切り分け実験 A〜D）完了：`experiments/stage1/results.md`
  - Codec2 1200 の LSD 9.32 dB に対し、非量子化 WORLD は 7.07 dB、スペクトル包絡を 10 次 LSF に近似すると 7.82 dB（包絡表現のコストは約 +0.75 dB）
  - 評価キット（客観指標＋ブラインド聴取パック生成）は `tools/evalkit/`
- 段2（記録媒体専用設計の探索）に進む

## 開発

- コードブックの学習材料は Mozilla Common Voice（日本語、CC0）を予定
- 評価音声の一部に FLEURS（CC-BY 4.0）を使用。詳細は `experiments/stage1/eval/README.md`

## 先行研究・参考文献

辞書式（共有辞書から素材を選んで変形する方式）には先行研究の系譜がある。本プロジェクトの構想は2026年12月に独立した着想として生まれ、開発途中で下記の先行研究を発見した。基本原理の新規性は主張しない。詳細と各文献との関係は [docs/REFERENCES.md](docs/REFERENCES.md) に整理している。

- Lee & Cox (2002), "A segmental speech coder based on a concatenative TTS", Speech Communication 38, pp. 89–100. DOI: 10.1016/S0167-6393(01)00045-0
- Halaly & Bistritz (2008), "A phonetic vocoder with adaptation to selectable speaker codebooks", Proc. EUSIPCO 2008.
- Ramasubramanian & Harish (2006), "An unified unit-selection framework for ultra low bit-rate speech coding", Proc. Interspeech 2006. DOI: 10.21437/Interspeech.2006-61
- Ramasubramanian & Harish (2009), "Ultra low bit-rate speech coding based on unit-selection with joint spectral-residual quantization", Proc. Interspeech 2009, pp. 2615–2618. DOI: 10.21437/Interspeech.2009-688
- Ramasubramanian & Doddala (2015), "Ultra Low Bit-Rate Speech Coding", Springer. DOI: 10.1007/978-1-4939-1341-1
