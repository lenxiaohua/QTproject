#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
split_dataset.py —— 把一份"扁平"的已标注数据，划分成 YOLO 训练目录树并生成 data.yaml。

它在流水线里用两次：
    1) 手工标完 50 张种子图后  -> 划出 train/val，训练种子模型
    2) 人工微调完全部图之后    -> 重新划分，训练最终模型

支持的输入布局（自动识别）：
    A)  source/
            images/  a.png  b.png ...
            labels/  a.txt  b.txt ...
    B)  source/                     图片和 txt 混在同一个目录
            a.png  a.txt  b.png ...

输出：
    <out>/
        images/train/  images/val/  [images/test/]
        labels/train/  labels/val/  [labels/test/]
        data.yaml               训练脚本直接吃这个
        split_report.txt        划分报告（图片数/框数/分类别统计）

用法：
    # 种子数据：40 训练 / 10 验证
    python tools/split_dataset.py --source work/seed --out work/seed_yolo \
           --val 0.2 --names fresh rotten

    # 全量数据：为了省硬盘可以改成 --mode link
    python tools/split_dataset.py --source work/reviewed --out work/final_yolo \
           --val 0.15 --test 0.15 --names fresh rotten --mode link
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

# 保证无论从哪里调用，都能 import 到同目录的 yolo_utils
sys.path.insert(0, str(Path(__file__).resolve().parent))

from yolo_utils import (  # noqa: E402
    link_or_copy,
    list_images,
    read_yolo_labels,
    write_yolo_labels,
)

Record = tuple  # (img_path, txt_path|None, boxes, bad_lines, out_of_range)


# ---------------------------------------------------------------------------
# 输入解析与体检
# ---------------------------------------------------------------------------

def resolve_layout(source: Path) -> tuple[Path, Path, str]:
    """判断输入是 images/+labels/ 布局还是混放布局。"""
    source = Path(source)
    if not source.is_dir():
        sys.exit(f"[错误] 找不到输入目录：{source}")

    if (source / "images" / "train").is_dir():
        sys.exit(
            f"[错误] {source} 看起来已经是一个划分好的 YOLO 数据集"
            f"（存在 images/train）。\n"
            f"        本脚本的输入应该是**未划分**的扁平数据。"
        )

    if (source / "images").is_dir():
        images_dir = source / "images"
        labels_dir = source / "labels" if (source / "labels").is_dir() else images_dir
        return images_dir, labels_dir, "images/ + labels/ 子目录"
    return source, source, "图片与 txt 混放"


def collect_pairs(images_dir: Path, labels_dir: Path):
    """把图片和它对应的 txt 配成对，同时找出缺标签和孤儿标签。"""
    images = list_images(images_dir)
    if not images:
        sys.exit(f"[错误] {images_dir} 里没有找到任何图片。")

    # 同名的不同扩展名会撞在一起（a.png 和 a.jpg 都对应 a.txt），先报出来
    stems = defaultdict(list)
    for img in images:
        stems[img.stem].append(img.name)
    dup_stems = {k: v for k, v in stems.items() if len(v) > 1}

    pairs, missing = [], []
    for img in images:
        txt = labels_dir / f"{img.stem}.txt"
        if not txt.is_file() and labels_dir != images_dir:
            alt = images_dir / f"{img.stem}.txt"
            if alt.is_file():
                txt = alt
        if txt.is_file():
            pairs.append((img, txt))
        else:
            missing.append(img)
            pairs.append((img, None))

    orphans = sorted(
        p for p in labels_dir.glob("*.txt") if p.stem not in stems
    )
    return pairs, missing, orphans, dup_stems


def load_records(pairs, nc: int):
    """读取每张图的框，并统计格式错误行、越界类别、以及坐标越界的框。"""
    records: list[Record] = []
    total_bad = total_oob_cls = total_oob_coord = 0

    for img, txt in pairs:
        if txt is None:
            records.append((img, None, [], 0, 0))
            continue
        boxes, bad = read_yolo_labels(txt)

        oob_cls = sum(1 for c, *_ in boxes if not (0 <= c < nc))
        # 坐标应该都在 0~1。超过 1.5 基本可以断定是误写了像素坐标
        oob_coord = sum(
            1 for _c, x, y, w, h in boxes
            if not all(0.0 <= v <= 1.0 for v in (x, y, w, h))
        )
        total_bad += bad
        total_oob_cls += oob_cls
        total_oob_coord += oob_coord
        records.append((img, txt, boxes, bad, oob_cls))

    return records, total_bad, total_oob_cls, total_oob_coord


def report_health(missing, orphans, dup_stems, total_bad, total_oob_cls,
                  total_oob_coord) -> None:
    """把体检发现的问题打到屏幕上。缺标签是可接受的，其他都值得警惕。"""
    print("\n[体检] 数据检查结果")
    if missing:
        print(f"        {len(missing)} 张图没有标签文件，将按「负样本」处理（写入空 txt）")
    if orphans:
        print(f"        [!] {len(orphans)} 个 txt 找不到对应图片，已忽略：")
        for p in orphans[:5]:
            print(f"            {p.name}")
        if len(orphans) > 5:
            print(f"            ...（共 {len(orphans)} 个）")
    if dup_stems:
        print(f"        [!] {len(dup_stems)} 组图片文件名相同、扩展名不同，"
              f"它们会共用同一个 txt：")
        for stem, names in list(dup_stems.items())[:5]:
            print(f"            {stem}: {', '.join(names)}")
    if total_bad:
        print(f"        [!] 有 {total_bad} 行标签格式错误，已被跳过 —— 请检查标注文件")
    if total_oob_cls:
        print(f"        [!] 有 {total_oob_cls} 个框的类别号超出 0~{nc_hint - 1} 范围，"
              f"这些框会被 YOLO 拒绝")
    if total_oob_coord:
        print(f"        [!] 有 {total_oob_coord} 个框的坐标不在 0~1 之间。")
        print(f"            如果数值是几十几百，说明写成了像素坐标 —— "
              f"YOLO 要的是**归一化**坐标，请修好再训练。")
    if not (missing or orphans or dup_stems or total_bad or total_oob_cls
            or total_oob_coord):
        print("        全部正常")


nc_hint = 0  # report_health 里只想打印提示，用这个全局变量传 nc


# ---------------------------------------------------------------------------
# 划分
# ---------------------------------------------------------------------------

def stratum_of(boxes) -> tuple:
    """
    分层依据：这张图里出现了哪些类别。

    这样能保证"含 rotten 的图"在 train 和 val 里都有，
    对 rotten 这种稀有类别特别重要。空标签单独算一层。
    """
    classes = tuple(sorted({int(c) for c, *_ in boxes}))
    return classes if classes else (-1,)


def split_records(records, val_ratio: float, test_ratio: float, seed: int,
                  stratify: bool = True):
    """按比例划分。返回 (train, val, test)。"""
    rng = random.Random(seed)

    if stratify:
        groups: dict[tuple, list] = defaultdict(list)
        for rec in records:
            groups[stratum_of(rec[2])].append(rec)
        buckets = [groups[k] for k in sorted(groups, key=str)]
    else:
        buckets = [list(records)]

    train, val, test = [], [], []
    for bucket in buckets:
        items = bucket[:]
        rng.shuffle(items)
        n = len(items)

        n_test = int(round(n * test_ratio)) if test_ratio > 0 else 0
        n_val = int(round(n * val_ratio)) if val_ratio > 0 else 0
        # 只要这一层有 2 张以上，就保证 val 至少 1 张（稀有类别不被漏掉）
        if n >= 2 and val_ratio > 0:
            n_val = max(1, n_val)
        if n >= 3 and test_ratio > 0:
            n_test = max(1, n_test)
        # 但训练集必须至少留 1 张
        while n_test + n_val > 0 and n_test + n_val >= n:
            if n_test > 0:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1

        test += items[:n_test]
        val += items[n_test:n_test + n_val]
        train += items[n_test + n_val:]

    # 兜底：验证集不能为空，否则训练时无法评估
    if not val and len(train) > 1:
        val.append(train.pop())
    if not train:
        sys.exit("[错误] 划分后训练集为空，请调小 --val / --test 比例。")

    for name, items in (("train", train), ("val", val), ("test", test)):
        items.sort(key=lambda r: str(r[0]).lower())
    return train, val, test


# ---------------------------------------------------------------------------
# 落盘
# ---------------------------------------------------------------------------

def materialize(split_name: str, records, out_root: Path, mode: str) -> dict:
    """把一个划分写入 images/<split> 和 labels/<split>。"""
    img_dir = out_root / "images" / split_name
    lbl_dir = out_root / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    stats = {"images": 0, "boxes": 0, "per_class": defaultdict(int), "linked": 0}
    for img, _txt, boxes, _bad, _oob in records:
        link_or_copy(img, img_dir / img.name, mode)
        # 即使 boxes 为空也写文件：YOLO 靠空 txt 识别"这张图没有目标"
        write_yolo_labels(lbl_dir / f"{img.stem}.txt", boxes)
        stats["images"] += 1
        stats["boxes"] += len(boxes)
        for cls, *_ in boxes:
            stats["per_class"][int(cls)] += 1
    return stats


def yaml_str(value) -> str:
    """把任意值安全地写成 YAML 双引号字符串（始终加引号，省去猜转义规则）。"""
    text = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def write_data_yaml(path: Path, out_root: Path, names: list[str],
                    has_test: bool) -> None:
    lines = [
        "# ============================================================",
        "# 本文件由 tools/split_dataset.py 自动生成。",
        "# names 的顺序就是标签文件里的 class id，不要手工调整顺序！",
        "# ============================================================",
        "",
        f"path: {yaml_str(out_root.as_posix())}",
        "train: images/train",
        "val: images/val",
    ]
    if has_test:
        lines.append("test: images/test")
    lines += ["", f"nc: {len(names)}", "", "names:"]
    for i, name in enumerate(names):
        lines.append(f"  {i}: {yaml_str(name)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(path: Path, source: Path, out_root: Path, names: list[str],
                 layout: str, per_split: dict, val_ratio: float,
                 test_ratio: float, seed: int, stratify: bool,
                 health: dict) -> None:
    lines = [
        "split_dataset.py 划分报告",
        "=" * 50,
        f"输入目录 : {source}",
        f"输入布局 : {layout}",
        f"输出目录 : {out_root}",
        f"划分比例 : val={val_ratio}  test={test_ratio}  seed={seed}  "
        f"分层抽样={'开' if stratify else '关'}",
        "",
    ]
    if health:
        lines.append("数据体检：")
        for key, value in health.items():
            lines.append(f"  {key}: {value}")
        lines.append("")

    total_img = sum(s["images"] for s in per_split.values())
    total_box = sum(s["boxes"] for s in per_split.values())

    lines.append(f"{'划分':<8}{'图片':>8}{'框数':>8}   分类别框数")
    lines.append("-" * 50)
    for split_name in ("train", "val", "test"):
        if split_name not in per_split:
            continue
        s = per_split[split_name]
        detail = "  ".join(
            f"{names[c] if c < len(names) else c}={s['per_class'].get(c, 0)}"
            for c in range(len(names))
        )
        lines.append(f"{split_name:<8}{s['images']:>8}{s['boxes']:>8}   {detail}")
    lines.append("-" * 50)
    lines.append(f"{'合计':<8}{total_img:>8}{total_box:>8}")
    lines += ["", "data.yaml 已生成，可直接用于训练。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="把扁平的已标注数据划分成 YOLO 目录树并生成 data.yaml。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source", type=Path, required=True,
                        help="输入目录（含 images/ 与 labels/，或图片与 txt 混放）")
    parser.add_argument("--out", type=Path, required=True,
                        help="输出目录（会生成 images/ labels/ data.yaml）")
    parser.add_argument("--val", type=float, default=0.2,
                        help="验证集比例，默认 0.2")
    parser.add_argument("--test", type=float, default=0.0,
                        help="测试集比例，默认 0（不单独划测试集）")
    parser.add_argument("--names", nargs="+", default=["fresh", "rotten"],
                        help="类别名，顺序即 class id，默认: fresh rotten")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子，默认 42（固定种子保证划分可复现）")
    parser.add_argument("--mode", choices=["copy", "link"], default="copy",
                        help="copy=复制图片（默认，最稳）；link=硬链接（省硬盘）")
    parser.add_argument("--no-stratify", action="store_true",
                        help="关闭分层抽样，改为纯随机划分")
    parser.add_argument("--force", action="store_true",
                        help="输出目录已存在且非空时，先清空再重建")
    parser.add_argument("--dry-run", action="store_true",
                        help="只统计和预演，不写任何文件")
    return parser.parse_args()


def prepare_out_dir(out_root: Path, source: Path, force: bool) -> None:
    """建立输出目录；已存在且非空时默认报错，只有 --force 才清空。"""
    out_root = out_root.resolve()
    source = source.resolve()

    if out_root.exists():
        if not out_root.is_dir():
            sys.exit(f"[错误] {out_root} 已存在且不是目录。")
        contents = list(out_root.iterdir())
        if contents:
            if not force:
                sys.exit(
                    f"[错误] 输出目录已存在且非空：{out_root}\n"
                    f"        里面已有 {len(contents)} 项。加 --force 可清空重建。"
                )
            # 安全闸门：绝不能把输入数据一起删掉
            if out_root.parent == out_root:
                sys.exit(f"[错误] 拒绝清空驱动器根目录：{out_root}")
            if out_root == source or out_root in source.parents:
                sys.exit(
                    f"[错误] 拒绝清空 {out_root}：它是输入目录 {source} 的祖先，"
                    f"清空会连带删掉你的标注数据。"
                )
            print(f"[清理] --force 生效，清空 {out_root}")
            import shutil
            for child in contents:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    out_root.mkdir(parents=True, exist_ok=True)


def main() -> int:
    global nc_hint
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    args = parse_args()
    source = args.source.resolve()
    out_root = args.out.resolve()
    names = [str(n) for n in args.names]
    nc = len(names)
    nc_hint = nc

    if not 0.0 <= args.val < 1.0 or not 0.0 <= args.test < 1.0:
        sys.exit("[错误] --val / --test 必须在 [0, 1) 之间。")
    if args.val + args.test >= 1.0:
        sys.exit("[错误] --val + --test 不能 >= 1，那样训练集就空了。")

    images_dir, labels_dir, layout = resolve_layout(source)
    print(f"[输入] {source}")
    print(f"[输入] 布局识别为：{layout}")
    print(f"[输入] 图片目录：{images_dir}")
    print(f"[输入] 标签目录：{labels_dir}")

    pairs, missing, orphans, dup_stems = collect_pairs(images_dir, labels_dir)
    records, total_bad, total_oob_cls, total_oob_coord = load_records(pairs, nc)
    report_health(missing, orphans, dup_stems, total_bad, total_oob_cls,
                  total_oob_coord)

    total_boxes = sum(len(r[2]) for r in records)
    print(f"\n[统计] 共 {len(records)} 张图片，{total_boxes} 个框，{nc} 个类别")

    train, val, test = split_records(records, args.val, args.test, args.seed,
                                     stratify=not args.no_stratify)
    per_split = {
        "train": {"images": len(train), "boxes": sum(len(r[2]) for r in train),
                  "per_class": _per_class(train)},
        "val": {"images": len(val), "boxes": sum(len(r[2]) for r in val),
                "per_class": _per_class(val)},
    }
    if test:
        per_split["test"] = {"images": len(test),
                             "boxes": sum(len(r[2]) for r in test),
                             "per_class": _per_class(test)}

    if args.dry_run:
        print("\n[试运行] 未写入任何文件。预计划分：")
        for split_name in ("train", "val", "test"):
            if split_name in per_split:
                s = per_split[split_name]
                detail = "  ".join(f"{names[c]}={s['per_class'].get(c, 0)}"
                                   for c in range(nc))
                print(f"        {split_name:<6} {s['images']:>5} 张  "
                      f"{s['boxes']:>5} 框   {detail}")
        return 0

    prepare_out_dir(out_root, source, args.force)

    print(f"\n[写入] 输出到 {out_root}")
    for split_name, items in (("train", train), ("val", val), ("test", test)):
        if not items:
            continue
        stats = materialize(split_name, items, out_root, args.mode)
        # 用真实落盘统计覆盖预估，保证报告和磁盘一致
        per_split[split_name] = {
            "images": stats["images"], "boxes": stats["boxes"],
            "per_class": dict(stats["per_class"]),
        }
        print(f"        {split_name:<6} {stats['images']:>5} 张  {stats['boxes']:>5} 框")

    yaml_path = out_root / "data.yaml"
    write_data_yaml(yaml_path, out_root, names, has_test=bool(test))

    health = {
        "缺标签的图片(按负样本写入空 txt)": len(missing),
        "孤儿 txt(已忽略)": len(orphans),
        "格式错误的标签行": total_bad,
        "类别号越界的框": total_oob_cls,
        "坐标越界的框": total_oob_coord,
    }
    write_report(out_root / "split_report.txt", source, out_root, names, layout,
                 per_split, args.val, args.test, args.seed,
                 not args.no_stratify, health)

    print(f"\n[完成] data.yaml -> {yaml_path}")
    print(f"       报告      -> {out_root / 'split_report.txt'}")
    print(f"\n下一步：python tools/train_yolo.py --data \"{yaml_path}\" --name seed50")
    return 0


def _per_class(records) -> dict:
    counts: dict[int, int] = defaultdict(int)
    for _img, _txt, boxes, _bad, _oob in records:
        for cls, *_ in boxes:
            counts[int(cls)] += 1
    return dict(counts)


if __name__ == "__main__":
    raise SystemExit(main())
