"""ブラインド聴取パック生成ツール: 条件名を隠して聴取フォルダと評価シートを作る。

使い方（例）:
    python make_listening_pack.py --root demo/conditions --out demo/listening --seed 12345

出力（listening_pack/ だけを聴取者に渡す。対応表はパックの外に出る）:
    <out>/listening_pack/
        index.md           聴取手順・評定軸の定義
        rating_sheet.md    記入用シート（4 軸 × 5 段階）
        rating_sheet.csv   同じ内容の CSV（集計しやすい）
        R01.wav ...        各アイテムの参照（--no-reference で省く）
        S01_a.wav ...      匿名化した刺激（条件名はファイル名から分からない）
    <out>/KEY_do_not_share.csv   対応表（token → ファイル, 条件）
    <out>/pack_manifest.json     シード・条件・アイテム構成

_blind のためにしていること:
  - 刺激ファイル名を S<アイテム>_<記号> に付け替え、記号とアイテム順をシード付きでシャッフル
  - WAV を書き直してコピーし、元ファイルのメタデータチャンクを残さない
  - 書き出し時刻をすべて固定して、処理順がタイムスタンプで漏れないようにする
  - 対応表をパック外の別ファイルに置く（listening_pack/ だけを渡せば見えない）
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf

import audio

AXES = [
    ("intelligibility", "明瞭性", "聞き取りやすさ。音素の区別がつくか、聞き漏らしないか。"),
    ("naturalness", "自然性", "音の自然さ。機械音・歪み・不自然なつなぎ目のなさ。"),
    ("speaker_similarity", "個人性", "話者の声質・人となりが参照と同じに感じられるか。"),
    ("emotion", "感情再現性", "抑揚・強弱・話し方の感情や雰囲気が参照通りに伝わるか。"),
]
SCALE = ["1: とても悪い", "2: 悪い", "3: 普通", "4: 良い", "5: とても良い"]
FIXED_MTIME = 1000000000  # 2001-09-09 UTC（タイムスタンプから条件を推測させないため固定）


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="条件別 WAV を匿名化し、ブラインド聴取パックと評価シートを生成する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--root", type=Path, help="<root>/ref と条件別サブフォルダ")
    p.add_argument("--ref-subdir", default="ref")
    p.add_argument("--ref-dir", type=Path, help="--root を使わないときの参照フォルダ")
    p.add_argument("--condition", action="append", default=[], metavar="NAME=PATH",
                   help="--root を使わないときの条件（複数回指定可）")
    p.add_argument("--out", type=Path, required=True, help="出力先（この下に listening_pack/ を作る）")
    p.add_argument("--pattern", default="*.wav")
    p.add_argument("--seed", type=int, default=None,
                   help="シャッフルのシード（省略時は自動生成し manifest に記録）")
    p.add_argument("--conditions", default="", help="使う条件をカンマ区切りで限定（空で全部）")
    p.add_argument("--max-items", type=int, default=0, help="アイテム数を上限に制限（0 で全部）")
    p.add_argument("--no-reference", action="store_true",
                   help="参照 WAV をパックに入れない（絶対評価・MOS 方式）")
    p.add_argument("--anchor", action="store_true",
                   help="参照自身を匿名刺激として 1 本混ぜる（評定者の一貫性確認用）")
    p.add_argument("--key-name", default="KEY_do_not_share.csv", help="対応表のファイル名")
    p.add_argument("--force", action="store_true", help="出力先があっても上書きする")
    return p.parse_args(argv)


def resolve_inputs(args):
    if args.root is not None:
        ref_dir = args.root / args.ref_subdir
        conds = [(d.name, d) for d in sorted(args.root.iterdir())
                 if d.is_dir() and d.name != args.ref_subdir]
    elif args.ref_dir is not None and args.condition:
        ref_dir = args.ref_dir
        conds = []
        for item in args.condition:
            if "=" not in item:
                raise SystemExit(f"--condition は NAME=PATH 形式で指定してください: {item}")
            name, path = item.split("=", 1)
            conds.append((name, Path(path)))
    else:
        raise SystemExit("--root か、--ref-dir と --condition の両方を指定してください")
    if args.conditions:
        keep = [c.strip() for c in args.conditions.split(",") if c.strip()]
        missing = set(keep) - {n for n, _ in conds}
        if missing:
            raise SystemExit(f"指定した条件が見つからない: {sorted(missing)}")
        conds = [(n, d) for n, d in conds if n in keep]
    return ref_dir, conds


def write_anonymized(src, dst):
    """WAV を読み直して書き出す（元のメタデータチャンクを引き継がない）。"""
    x, fs = audio.load_wav(src)
    subtype = sf.info(str(src)).subtype
    if subtype not in ("PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"):
        subtype = "PCM_16"
    sf.write(str(dst), x, fs, subtype=subtype)
    dst.chmod(0o644)
    os.utime(dst, (FIXED_MTIME, FIXED_MTIME))


def _balanced_order(names, counts, rng, tries=64):
    """各記号（a, b, c ...）に各条件ができるだけ均等に割れる並びを選ぶ。

    アイテム数が数十件だと単純シャッフルでは特定の記号に条件が偏りやすく、
    「d はいつも同じ音がする」と気付かれるとブラインドが崩れる。そこで、
    ランダムな並びを候補として複数作り、これまでの割り当て数が最も平らになるものを採る。
    counts は (記号の位置, 条件名) → 割り当て済み回数。
    """
    best, best_score = None, None
    for _ in range(tries):
        order = list(names)
        rng.shuffle(order)
        score = sum(counts[(k, name)] for k, name in enumerate(order))
        if best_score is None or score < best_score:
            best, best_score = order, score
    return best


def build_plan(args):
    """アイテム（参照ファイル）と刺激の割り当てを作る。"""
    ref_dir, conds = resolve_inputs(args)
    files = sorted(p for p in ref_dir.glob(args.pattern) if p.is_file())
    if not files:
        raise SystemExit(f"参照 WAV が見つからない: {ref_dir}/{args.pattern}")
    seed = args.seed if args.seed is not None else random.SystemRandom().getrandbits(31)
    rng = random.Random(seed)

    # 条件ごとに存在するファイルだけを刺激にする（欠損は警告的に記録）
    items = []
    for f in files:
        stimuli = [(name, d / f.name) for name, d in conds if (d / f.name).is_file()]
        if not stimuli:
            continue
        items.append({"ref": f, "stimuli": stimuli})
    skipped = [(f.name, name) for f in files for name, d in conds if not (d / f.name).is_file()]
    if args.max_items > 0:
        items = items[: args.max_items]

    order = list(range(len(items)))
    rng.shuffle(order)                                   # アイテムの提示順
    counts = defaultdict(int)                            # (記号の位置, 条件名) → 割り当て済み回数
    plan = []
    for new_i, orig_i in enumerate(order, start=1):
        it = items[orig_i]
        entries = [(name, path, False) for name, path in it["stimuli"]]
        if args.anchor:
            entries.append(("__anchor__", it["ref"], True))
        names = [name for name, _, _ in entries]
        if len(set(names)) == len(names):                # 同一アイテム内で条件が重複していないなら均等化
            by_name = {name: e for e, name in zip(entries, names)}
            ordered = _balanced_order(names, counts, rng)
            entries = [by_name[n] for n in ordered]
            for k, n in enumerate(ordered):
                counts[(k, n)] += 1
        else:
            rng.shuffle(entries)
        tokens = []
        for k, (name, path, is_anchor) in enumerate(entries):
            tokens.append({"token": f"S{new_i:02d}_{chr(ord('a') + k)}",
                           "condition": name, "source": str(path), "anchor": is_anchor})
        plan.append({"item": new_i, "ref": it["ref"], "stimuli": tokens})
    return {"seed": seed, "ref_dir": str(ref_dir), "conditions": [n for n, _ in conds],
            "items": plan, "skipped": skipped}


def write_audio(plan, args, pack):
    for it in plan["items"]:
        if not args.no_reference:
            write_anonymized(it["ref"], pack / f"R{it['item']:02d}.wav")
        for s in it["stimuli"]:
            write_anonymized(Path(s["source"]), pack / f"{s['token']}.wav")


def write_key(plan, args, out_dir):
    path = out_dir / args.key_name
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["token", "item", "reference_file", "condition", "is_reference_anchor"])
        for it in plan["items"]:
            for s in it["stimuli"]:
                w.writerow([s["token"], it["item"], it["ref"].name, s["condition"],
                            int(s["anchor"])])


def write_sheet(plan, args, pack):
    items = plan["items"]
    ref_note = "" if args.no_reference else "（参照: 同じ番号の R**.wav）"
    lines = ["# 聴取評価シート", "",
             f"- 聴取者番号: ________　聴取日: ____/____/____",
             f"- アイテム数: {len(items)}、刺激数: {sum(len(i['stimuli']) for i in items)}",
             "- 各刺激について 4 軸を 1〜5 で評定してください（1 が最も悪い、5 が最も良い）", ""]
    for _, label, desc in AXES:
        lines.append(f"  - **{label}**: {desc}")
    lines += ["", "評定は直感で構いません。聞き取れない・判断できない軸は 3（普通）ではなく "
              "その旨を備考欄に書いてください。", ""]
    for it in items:
        lines += [f"## アイテム {it['item']:02d}{ref_note}", ""]
        if not args.no_reference:
            lines += [f"参照音: `R{it['item']:02d}.wav` を先に聞いてから各刺激を聞いてください。", ""]
        for s in it["stimuli"]:
            lines += [f"### `{s['token']}.wav`", "",
                      "| 評定軸 | " + " | ".join(str(i) for i in range(1, 6)) + " |",
                      "|---|" + "---|" * 5]
            for _, label, _ in AXES:
                lines.append(f"| {label} | ☐ | ☐ | ☐ | ☐ | ☐ |")
            lines.append("| 備考 |  |  |  |  |  |")
            lines.append("")
    (pack / "rating_sheet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with open(pack / "rating_sheet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["token", "item"] + [label for _, label, _ in AXES] + ["備考"])
        for it in items:
            for s in it["stimuli"]:
                w.writerow([s["token"], it["item"]] + [""] * (len(AXES) + 1))


def write_index(plan, args, pack):
    items = plan["items"]
    lines = ["# 聴取パックの使い方", "",
             "## 準備", "",
             "- ヘッドフォンを使い、可能なら静かな部屋で聴取してください",
             "- 音量は聴取中に変えないでください（変えた場合は備考欄に）", "",
             "## 手順", ""]
    if args.no_reference:
        lines += [f"1. `rating_sheet.md`（または `rating_sheet.csv`）を開く",
                  "2. 刺激 `S**_*.wav` を上から順に聞き、その場で 4 軸を評定する"]
    else:
        lines += [f"1. `rating_sheet.md`（または `rating_sheet.csv`）を開く",
                  "2. アイテムごとに、まず `R**.wav`（参照）を聞く",
                  "3. 続けて同じアイテムの `S**_*.wav` をすべて聞き、それぞれ 4 軸を評定する",
                  "4. 参照は何度聞き直しても構いません"]
    lines += ["", "## 評定軸（4 軸とも 1〜5）", ""]
    lines += [f"- **{label}**: {desc}" for _, label, desc in AXES]
    lines += ["", "目安: " + " / ".join(SCALE), "",
              "## 注意", "",
              "- どのファイルがどの条件かは教えていません（ブラインド）。当てようとしなくて構いません",
              "- 聞き飽きたら休憩してください。1 セッションは 30 分程度に抑えるのが無難です",
              "- `rating_sheet.csv` に記入した場合は、ファイルごと返送してください", ""]
    (pack / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    out_dir = args.out
    pack = out_dir / "listening_pack"
    if pack.exists():
        if not args.force:
            raise SystemExit(f"出力先が既にある: {pack}（消してよいなら --force）")
        shutil.rmtree(pack)
    pack.mkdir(parents=True)

    plan = build_plan(args)
    write_audio(plan, args, pack)
    write_sheet(plan, args, pack)
    write_index(plan, args, pack)
    write_key(plan, args, out_dir)
    (out_dir / "pack_manifest.json").write_text(
        json.dumps({"seed": plan["seed"], "ref_dir": plan["ref_dir"],
                    "conditions": plan["conditions"], "with_reference": not args.no_reference,
                    "anchor": args.anchor, "skipped": plan["skipped"],
                    "items": [{"item": it["item"], "reference_file": it["ref"].name,
                               "stimuli": [{"token": s["token"], "condition": s["condition"]}
                                           for s in it["stimuli"]]} for it in plan["items"]]},
                  ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    n_stim = sum(len(it["stimuli"]) for it in plan["items"])
    print(f"聴取パック: {pack}（{len(plan['items'])} アイテム / {n_stim} 刺激）")
    print(f"対応表（聴取者に見せない）: {out_dir / args.key_name}")
    print(f"シード: {plan['seed']}")
    for fn, cond in plan["skipped"]:
        print(f"警告: {cond}/{fn} が無いため刺激から外した", file=sys.stderr)


if __name__ == "__main__":
    main()
