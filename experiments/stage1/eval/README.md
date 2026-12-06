# 評価セット v1

- 出典: FLEURS（Google）日本語 validation 分割。ライセンス CC-BY 4.0
- 12発話を 8 kHz mono に変換し、無音トリム＋RMS正規化したもの。詳細は manifest.csv
- 既知の制限: 話者の F0 中央値が 76〜164 Hz に偏り、高い声（女性の標準域）を含まない。
  FLEURS の gender ラベルは実測 F0 と一致しなかったため、manifest には実測 F0 を記録した
