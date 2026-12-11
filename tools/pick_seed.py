#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pick_seed.py —— 从 manifest.csv 里分层挑一批"种子图"，单独放一个目录，
让人在 Qt 标注页里只标这一小批（画框成本可控），训出种子模型后再去自动打标全量。

为什么单独一个目录，而不是直接在 6004 张里标：
  1. 标注页是"打开目录"式的，列表按文件名排序；100 张混在 6004 张里，
     标完根本找不回"哪些是种子"，也没法单独算进度。
  2. 种子集要和全量集用同一套文件名（默认保持原名），这样后面
     auto_label.py --skip-labeled-dir 才能按名字跳过已人工标注的图。

输出：
    <out>/                         扁平目录：图片 + 空格 txt + classes.txt
    <out>/classes.txt              fresh / rotten（行序即 class_id）
    <out>/seed_manifest.csv        挑中了哪些图、来自哪个组、原路径

用法：
    python tools/pick_seed.py                        # 默认 100 张，硬链接
    python tools/pick_seed.py --total 60             # 少标一点
    python tools/pick_seed.py --per-group apple_fresh=30,apple_rotten=30,okra_fresh=20,okra_rotten=20
    python tools/pick_seed.py --copy                 # 跨盘或文件系统不支持硬链接时
    python tools/pick_seed.py --force                # 重新挑（会先删掉上次挑的那批）
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

# 默认配比：okra_rotten 全库只有 338 张，按比例抽只会有 6 张，
# 稀有一类欠采样会让种子模型直接学不会，所以故意多给。
DEFAULT_MIX = {
    "apple_fresh": 28,
    "apple_rotten": 28,
    "okra_fresh": 24,
    "okra_rotten": 20,
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_mix(text: str) -> dict[str, int]:
    mix = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"--per-group 里这一段看不懂：{part}（要 group=n）")
        key, value = part.split("=", 1)
        mix[key.strip()] = int(value)
    return mix


def scale_mix(mix: dict[str, int], total: int) -> dict[str, int]:
    """按总量等比缩放，余数补给最大的那个组。"""
    base = sum(mix.values())
    if base <= 0:
        raise SystemExit("配比总和必须大于 0")
    scaled = {k: max(1, round(v * total / base)) for k, v in mix.items()}
    diff = total - sum(scaled.values())
    if diff:
        keys = sorted(scaled, key=lambda k: -mix[k])
        i = 0
        while diff != 0:
            k = keys[i % len(keys)]
            step = 1 if diff > 0 else -1
            if scaled[k] + step >= 1:
                scaled[k] += step
                diff -= step
            i += 1
    return scaled


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="分层挑种子图，供 Qt 标注页手工画框")
    parser.add_argument("--manifest", type=Path,
                        default=root / "dataset_for_labeling" / "manifest.csv")
    parser.add_argument("--out", type=Path, default=root / "work" / "seed",
                        help="种子目录，默认 work/seed")
    parser.add_argument("--total", type=int, default=None,
                        help="总共挑多少张（给了就按 --per-group 的配比等比缩放）")
    parser.add_argument("--per-group", default=None,
                        help="显式配比，如 apple_fresh=28,apple_rotten=28,okra_fresh=24,okra_rotten=20")
    parser.add_argument("--names", nargs="+", default=["fresh", "rotten"],
                        help="写进 classes.txt 的类名，行序即 class_id，默认 fresh rotten")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy", action="store_true", help="复制而不是硬链接")
    parser.add_argument("--force", action="store_true", help="覆盖上一次挑的那批")
    args = parser.parse_args()

    if not args.manifest.is_file():
        print(f"[x] 找不到 manifest：{args.manifest}")
        return 1

    mix = parse_mix(args.per_group) if args.per_group else dict(DEFAULT_MIX)
    if args.total:
        mix = scale_mix(mix, args.total)

    with args.manifest.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print("[x] manifest 是空的")
        return 1

    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        group = f"{row.get('fruit', '')}_{row.get('state', '')}".strip("_")
        by_group[group].append(row)

    missing = [g for g in mix if g not in by_group]
    if missing:
        print(f"[x] manifest 里没有这些组：{', '.join(missing)}")
        print(f"    可选组：{', '.join(sorted(by_group))}")
        return 1

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    old_manifest = out / "seed_manifest.csv"

    # 重挑：只删上次自己挑的那批，绝不碰目录里别的文件
    if old_manifest.is_file():
        if not args.force:
            print(f"[!] {old_manifest} 已存在，说明之前挑过。想重挑加 --force。")
            return 1
        with old_manifest.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                stale = out / row["file_name"]
                if stale.is_file():
                    stale.unlink()

    rng = random.Random(args.seed)
    picked: list[dict] = []
    for group in sorted(mix):
        n = min(mix[group], len(by_group[group]))
        sample = rng.sample(by_group[group], n)
        picked.extend(sample)
        print(f"  {group:<14} 挑 {n:>3} / 库内 {len(by_group[group]):>4}")

    picked.sort(key=lambda r: r["new_name"])
    src_dir = args.manifest.parent

    linked = copied = skipped = 0
    written: list[dict] = []
    for row in picked:
        name = row["new_name"]
        dst = out / name
        if dst.exists():
            skipped += 1
            written.append(row)
            continue
        src = src_dir / name
        if not src.is_file():
            print(f"  [!] 源文件不存在，跳过：{src}")
            continue
        if args.copy:
            shutil.copy2(src, dst)
            copied += 1
        else:
            try:
                dst.hardlink_to(src)
                linked += 1
            except OSError:
                shutil.copy2(src, dst)
                copied += 1
        written.append(row)

    (out / "classes.txt").write_text("\n".join(args.names) + "\n", encoding="utf-8")
    with old_manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(written[0].keys()))
        writer.writeheader()
        writer.writerows(written)

    counts = Counter(f"{r['fruit']}_{r['state']}" for r in written)
    total = sum(counts.values())
    size_mb = sum((out / r["new_name"]).stat().st_size
                  for r in written if (out / r["new_name"]).is_file()) / 1e6

    print()
    print(f"种子目录：{out}")
    print(f"  共 {total} 张（硬链接 {linked} / 复制 {copied} / 原本就在 {skipped}），约 {size_mb:.1f} MB")
    for group in sorted(counts):
        print(f"    {group:<14} {counts[group]:>3}")
    print(f"  classes.txt：{', '.join(args.names)}")
    print()
    print("下一步：打开 Qt 程序 → 文件 → 打开图片目录 → 选上面这个目录。")
    print("      左侧『未标注』列表就是待画框的图；画完 Ctrl+S 保存，再点下一张。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
