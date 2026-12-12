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

### 組み立て合成の明瞭性と文脈依存性（2026年12月12日調査）

2026年12月12日、連結型／単位選択合成の先行研究を一次文献中心に調査した（調査の動機：Base B 汎用バンクの組み立てで文頭モーラの崩壊と特定モーラの混同が観察され、包絡ベクトルの拡張では改善しなかったため）。以下はその引用である。いずれも「採用」ではなく、設計判断の材料として参照する段階にある。

**Andrew J. Hunt, Alan W. Black (1996). "Unit selection in a concatenative speech synthesis system using a large speech database." Proc. ICASSP-96.**
[原論文 PDF](https://www.ee.columbia.edu/~dpwe/e6820/papers/HuntB96-speechsynth.pdf)

- 関係：単位選択の古典。候補は目標と同一の phoneme identity を持つ単位に硬く制限され、target cost は音響距離ではなく前後 phoneme の distinctive features・pitch・duration・power の記号的 subcost（20–30 個）の加重和、join cost は連結点の cepstral distance・log power 差・pitch 差のみで、元々連続した単位は join cost 0。本プロジェクトの現行選択（包絡 fit を主基準とし、実例の元の文脈を捨てる設計）との差分が最も大きい文献。
- 状態：本文入手済み。

**Alan W. Black, Paul Taylor (1997). "Automatically clustering similar units for unit selection in speech synthesis." Proc. Eurospeech.**
[原論文 PDF](https://www.cs.cmu.edu/~awb/papers/ES97units.pdf)

- 関係：phone ごとに CART で文脈質問を学習し、「どの文脈が音響を分けるかは音ごとに違う」ことを示した。文脈メタデータを一律ではなく選択的に使う設計の根拠。
- 状態：本文入手済み。

**Alan W. Black, Kevin A. Lenzo (2001). "Optimal data selection for unit selection synthesis." Proc. SSW.**
[原論文 PDF](http://isca-archive.org/ssw_2001/black01_ssw.pdf)

- 関係：greedy set-cover による文選択。diphone coverage は少量の文で足りる一方、全特徴×全文脈の coverage は不可能な規模になる。「文の数ではなく、単位×文脈の格子で数える」という在庫監査（inventory audit）の考え方の出典。
- 状態：本文入手済み。

**John Kominek, Alan W. Black (2004). "The CMU Arctic speech databases." Proc. SSW-5.**
[原論文 PDF](https://www.isca-archive.org/ssw_2004/kominek04b_ssw.pdf)

- 関係：約1,200文の phonetically balanced コーパス設計の実例。コーパス規模と品質の関係（Kominek の学位論文では corpus size と MCD の log-linear な関係）も併せて参照。
- 状態：本文入手済み（学位論文は要旨確認）。

**T. Lambert et al. (2007). "How (not) to select your voice corpus: Random selection vs. phonologically balanced." Proc. SSW-6.**
[原論文 PDF](https://www.isca-archive.org/ssw_2007/lambert07_ssw.pdf)

- 関係：上記 coverage 主義への反証。自動 annotation のみを使う条件では、phonologically balanced 選択より random 選択の方が良い声になったと報告。coverage-driven な増補は、切断・ラベルの品質が条件になる。
- 状態：本文入手済み。

**S. Yokomizo, T. Nose, T. Kobayashi (2010). "Evaluation of prosodic contextual factors for HMM-based speech synthesis." Proc. Interspeech 2010.**
[原論文 PDF](https://www.isca-archive.org/interspeech_2010/yokomizo10_interspeech.pdf)

- 関係：日本語 HTS の full-context label（アクセント句のモーラ数・核からの距離・品詞・呼気段落・文長までを含む）の因子評価。文脈因子の価値は予測対象（スペクトル／F0／duration）ごとに違うことを示した。文脈メタデータの項目設計の参照。
- 状態：本文入手済み。

**M. Cernak, P. Motlíček, P. N. Garner (2013). "On the (un)importance of the contextual factors in HMM-based speech synthesis and coding." Proc. ICASSP 2013.**
[原論文 PDF](https://publications.idiap.ch/attachments/papers/2013/Cernak_ICASSP_2013.pdf)

- 関係：phonetic context が最大要因であること、合成では current syllable と utterance context が word/phrase context より重要であること。「広い文脈は不要」という coding の結論を合成に流用できないという区別が要点。
- 状態：本文入手済み。

**K. Hashimoto et al. (2013). "Context labels based on 'bunsetsu' for HMM-based speech synthesis of Japanese." Proc. SSW-8.**
[原論文 PDF](https://www.isca-archive.org/ssw_2013/hashimoto13_ssw.pdf)

- 関係：日本語の文節ベース文脈ラベルの提案と、従来 HTS label の問題点の整理。
- 状態：本文入手済み。

**Cécile Fougeron, Patricia A. Keating (1997). "Articulatory strengthening at edges of prosodic domains." Journal of the Acoustical Society of America, 101(6), 3728–3740.**
[原論文 PDF](http://linguistics.ucla.edu/people/keating/FougeronKeating1997.pdf)

- 関係：domain-initial strengthening（領域頭強化）。韻律領域の左端の子音は調音が累積的に強く・長くなり、時間だけ合わせても強さは再現しない。文頭モーラの崩壊への機構的な説明と、文頭由来の実例を別集団として扱う根拠。日本語での確認は Onaka (2003) 等（Cho 2015 の総覧経由、原論文未読）。
- 状態：本文入手済み。

**Jianguo Gao, Takayuki Arai (2018). "F0 perturbation in a 'pitch-accent' language." Proc. TAL 2018.**
[原論文 PDF](https://www.isca-archive.org/tal_2018/gao18_tal.pdf)

- 関係：日本語の発話頭の有声破裂音はしばしば音響的に無声化し、文中では有声であるという報告。文頭の特別扱いの傍証。
- 状態：書誌照合済み（要旨・索引経由）。

**Oriana Kilbourn-Ceron, Morgan Sonderegger (2017). "Boundary phenomena and variability in Japanese high vowel devoicing." Natural Language & Linguistic Theory.**
[原論文 PDF](https://shotam.github.io/LING712_prosody_papers/KilbournCeron_2018.pdf)

**James Tanner, Morgan Sonderegger, Francisco Torreira (2019). "Durational evidence that Tokyo Japanese vowel devoicing is not gradient reduction." Frontiers in Psychology.**
[原論文](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2019.00821/full)

- 関係：日本語の高母音無声化の環境依存性と変動（韻律境界・頻度・速度）、および範疇的過程を支持する持続時間の証拠。無声化したモーラと有声の同ラベル実例は交換不可能であり、ラベル分割の根拠になる。
- 状態：本文入手済み。

**S. Sano (2019). "The distribution of singleton/geminate consonants in spoken Japanese and its relation to preceding/following vowels." Proc. ICPhS 2019.**
[原論文 PDF](https://assta.org/proceedings/ICPhS2019Microsite/pdf/full-paper_55.pdf)

- 関係：促音対立の主手がかりは constriction duration（geminate は singleton の2–3倍）であり、長さの情報は隣接母音にも漏れる。伸縮で対立を作り消しできることへの警告と、促音・長母音への伸縮の硬い上限の根拠。
- 状態：本文入手済み。

**Esther Klabbers, Raymond Veldhuis (2001). "Reducing audible spectral discontinuities." IEEE Transactions on Speech and Audio Processing, 9(1).**
[原論文 PDF](https://ris.utwente.nl/ws/files/6630441/reducing.pdf)

- 関係：連結点の可聴不連続は F0・phase・spectral envelope の mismatch が原因で母音・半母音で最も顕著。彼らは不連続を平滑化ではなく context-sensitive diphone の追加（＝文脈に合った単位の追加）で減らした。join cost は「正しい音かどうか」を原理的に測れないことの傍証でもある。
- 状態：本文入手済み。

**J. Vepa, P. Taylor, S. King (2002). "New objective distance measures for spectral discontinuities in concatenative speech synthesis."**
[原論文 PDF](http://www.cstr.ed.ac.uk/downloads/publications/2002/vepa_tts02.pdf)

- 関係：spectral distance と聴取評定の相関の検証。「全ケースで働く単一の距離尺度は存在しない」という結論の出典。join cost の尺度選定を一般則として固定しないための留保。
- 状態：本文入手済み。

**Alain de Cheveigné, Hideki Kawahara (1998). "A model of vowel perception based on missing feature theory." ATR Technical Report TR-H-0252.**
[原論文 PDF](https://results.atr.jp/35th/techreport/TR-H-0252/TR-H-0252.pdf)

- 関係：母音の同一性は spectral envelope とよく相関するという前提の出典。裏返せば、子音の同一性（burst、VOT、formant transition、鼻音の anti-formant、無声区間）は envelope に乗らない手がかりに依存し、静的 cepstrum は遷移を捨てる設計である（dynamic cepstrum の提案動機も同じ）。包絡距離が音素同一性の代理指標として構造的に弱いことの根拠。
- 状態：書誌照合済み。
