# 先行研究・参考文献

Tanekoe の「辞書式」——符号器と復号器で共有する有限の素材辞書から単位を選び、原音に合わせて変形して再合成する方式——には、学術研究に先行する系譜がある。本書はその関係を明示するために置く。先人への敬意と、技術的な誠実さのためである。

## 経緯と方針

- 辞書式の構想は、本プロジェクトの設計文書（2026年12月7日）で独立に着想したものである。開発途中の2026年12月9日に類似の先行研究を調査し、下記の系譜を発見した。
- 基本原理について、新規性や世界初を主張しない。同時に、当初からこれらの論文に基づいて実装したかのような記述もしない。
- 論文は参考であり、設計の権威ではない。Tanekoe の目的に合う知見だけを取り入れ、採用するかどうかは比較実験で決める。各論文の数値（ビットレート、歪み、主観評価）はその実験条件のもとでの値であり、本プロジェクトの目標値ではない。
- 論文を参照することと、その論文のコード・モデル・データを利用することは別問題である。利用する場合は別途ライセンスを確認する。

状態の凡例：

- **書誌照合済み**：出版社・学会等の原典情報で書誌を確認した
- **本文入手済み**：全文を入手した（精読の進み具合は各項に記す）
- **採用**：実装に取り入れた（取り入れた時点で、対応する設計書・コードの説明に出典を追記する）

## 文献

### 組み立てと時間伸縮

**Ki-Seung Lee, Richard V. Cox (2002). "A segmental speech coder based on a concatenative TTS." Speech Communication, Vol. 38, pp. 89–100. Elsevier.**
DOI: [10.1016/S0167-6393(01)00045-0](https://doi.org/10.1016/S0167-6393(01)00045-0)

- 関係：音声区間を連結型 TTS の単位で符号化する segmental coder。単位の選択と接続、時間長の変換の扱いが、辞書式の組み立て工程の先行研究にあたる。
- 状態：書誌照合済み。本文未入手。

### 複数 Base と声質変形

**Israel Halaly, Yuval Bistritz (2008). "A phonetic vocoder with adaptation to selectable speaker codebooks." Proc. EUSIPCO 2008, Lausanne.**
[学会公開 PDF](https://www.eurasip.org/Proceedings/Eusipco/Eusipco2008/papers/1569101074.pdf)

- 関係：話者音素コードブックの集合から最適なものを選び、スペクトルワーピングで原音話者へ適応させる phonetic vocoder。符号器が各コードブックで合成可能な音声と原音を比較（analysis-by-synthesis）して選択する点も含め、複数 Base の選択と声質変形の先行研究にあたる。
- 状態：本文入手済み（精読中）。未採用。

**Israel Halaly, Yuval Bistritz (2008). "A phonetic vocoder with scalable adaptation to speaker codebooks."**
[所属機関の書誌ページ](https://cris.tau.ac.il/en/publications/a-phonetic-vocoder-with-scalable-adaptation-to-speaker-codebooks/)

- 関係：上記の続編。適応の自由度と精度、記述量の関係を扱う。
- 状態：書誌の存在を確認。本文未入手。

### 可変長辞書と素材選択

**V. Ramasubramanian, D. Harish (2006). "An unified unit-selection framework for ultra low bit-rate speech coding." Proc. Interspeech 2006, paper 2028.**
DOI: [10.21437/Interspeech.2006-61](https://doi.org/10.21437/Interspeech.2006-61)

- 関係：固定長と可変長の単位選択を統一する枠組みと、動的計画法による探索。可変長辞書と素材選択の先行研究にあたる。
- 状態：書誌照合済み。本文未入手。

**V. Ramasubramanian, D. Harish (2009). "Ultra low bit-rate speech coding based on unit-selection with joint spectral-residual quantization: No transmission of any residual information." Proc. Interspeech 2009, pp. 2615–2618.**
DOI: [10.21437/Interspeech.2009-688](https://doi.org/10.21437/Interspeech.2009-688)

- 関係：大規模な単位データベースから、スペクトルと励振残差の複合尺度で単位を選び、選ばれた単位自身の残差で合成することで、残差情報を伝送しない方式。辞書の拡充によって補正の記述量を減らす考え方の先行研究にあたる。なお、同論文の残差は LPC 励振残差であり、Tanekoe の包絡補正残差とは対象が異なる。
- 状態：本文入手済み（精読中）。未採用。

### 参考書

**V. Ramasubramanian, Harish Doddala (2015). "Ultra Low Bit-Rate Speech Coding." SpringerBriefs in Electrical and Computer Engineering, Springer.**
DOI: [10.1007/978-1-4939-1341-1](https://doi.org/10.1007/978-1-4939-1341-1)

- 関係：セグメント量子化、unit selection、残差の取り扱いを体系的に扱う参考書。
- 状態：書誌照合済み。未入手。
