#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_labeling_workspace.py

任务：从 "Fresh and Rotten Fruits and Vegetables" 数据集中挑出 4 个类别
      (freshokra / rottenokra / freshapples / rottenapples)，去重后统一复制到
      标注工作区，并按 okra_fresh_0001.png 的形式重命名。

为什么必须去重：
      实测该数据集的 Train 与 Test 目录里存在“文件名相同、内容也完全相同”的图片：
        Train/freshokra/o_f001.png 与 Test/freshokra/o_f001.png
        SHA-256 都是 faa895d59c4e72295b81b6d235b18e93cbda6139ef9412b765f80f524198a90a
      若直接合并，会出现两个后果：
        1. 同一张图被标注两次，白白浪费标注时间；
        2. 最终训练集和验证集里出现同一张图 —— 数据泄漏，指标虚高。
      因此本脚本按“文件内容 (SHA-256)”去重，而不是按文件名去重。

用法示例：
    python tools/prepare_labeling_workspace.py --dry-run     # 只统计，不写任何文件
    python tools/prepare_labeling_workspace.py               # 正式执行
    python tools/prepare_labeling_workspace.py --link        # 用硬链接代替复制（省硬盘）
    python tools/prepare_labeling_workspace.py --fix-extension  # 顺便修正名不副实的扩展名
    python tools/prepare_labeling_workspace.py --force       # 输出目录已存在时先清空

输出：
    dataset_for_labeling/
        <重命名后的图片>
        image_list.txt     纯文件名列表，供标注工具/训练脚本按行读取
        manifest.csv       新文件名 -> 原始路径 的完整对照表（含 split、sha256）
        duplicates.csv     被判定为重复而丢弃的图片及其“首次出现”位置
        summary.txt        本次运行的统计摘要
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# 配置区：一般情况下只改这里
# ---------------------------------------------------------------------------

# 原始数据集根目录（它下面应该有 Train/、Test/ 这样的划分目录）
SOURCE_ROOT = Path(r"D:\projects\QTproject\archive\dataset")

# 标注工作区（脚本会在这里生成图片和清单文件）
OUTPUT_DIR = Path(r"D:\projects\QTproject\dataset_for_labeling")

# 选中的类别文件夹名 -> (水果名, 状态)
#   键   = 数据集里真实存在的文件夹名，必须一字不差
#   值   = (fruit, state)，用于生成新文件名，例如 ("okra","fresh") -> okra_fresh_0001.png
SELECTED_CLASSES: dict[str, tuple[str, str]] = {
    "freshokra":    ("okra",  "fresh"),
    "rottenokra":   ("okra",  "rotten"),
    "freshapples":  ("apple", "fresh"),
    "rottenapples": ("apple", "rotten"),
}

# 只处理这些扩展名（小写比较）
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# 发现 Train/Test/Valid 等划分目录时的扫描优先级：
# 靠前的先扫描、先保留；后面出现的同内容图片会被当成重复丢弃。
# 这里把 Train 放最前，意味着“同一张图两份拷贝”时保留 Train 里的那份。
SPLIT_PRIORITY = ["train", "valid", "val", "test"]


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class Record:
    """一张确定要复制出去的图片。"""

    src: Path            # 原始绝对路径
    split: str           # 来自哪个划分目录（Train / Test / ...）
    raw_class: str       # 原始类别文件夹名（freshokra / ...）
    fruit: str           # okra / apple
    state: str           # fresh / rotten
    digest: str          # 文件内容的 SHA-256
    size: int            # 字节数
    out_ext: str         # 输出用的扩展名（可能被 --fix-extension 修正）
    seq: int = 0         # 同一 fruit+state 内的序号，第二阶段才填

    @property
    def group(self) -> str:
        return f"{self.fruit}_{self.state}"

    @property
    def new_name(self) -> str:
        return f"{self.group}_{self.seq:04d}{self.out_ext}"


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    """分块计算 SHA-256，避免把大图一次性读进内存。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def sniff_ext(path: Path) -> str | None:
    """
    按文件头（magic bytes）判断真实图片格式，返回规范扩展名。

    需要它的原因：本数据集里 okra 的 .png 文件内部其实是 JPEG 数据。
    训练框架（OpenCV / PIL / ultralytics）按内容解码，不受影响；
    但自己写的 Qt 工具若按扩展名选解码器就可能加载失败。
    """
    with path.open("rb") as fh:
        head = fh.read(16)
    if head.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if head.startswith(b"BM"):
        return ".bmp"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tif"
    return None


def split_rank(name: str) -> tuple[int, str]:
    """划分目录的扫描顺序：Train 最先，未列出的按字母序排最后。"""
    lowered = name.lower()
    if lowered in SPLIT_PRIORITY:
        return (SPLIT_PRIORITY.index(lowered), lowered)
    return (len(SPLIT_PRIORITY), lowered)


def human(n: int) -> str:
    """把字节数变成人看得懂的写法。"""
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"


# ---------------------------------------------------------------------------
# 第一步：扫描 + 去重
# ---------------------------------------------------------------------------

def scan_and_dedup(
    source_root: Path,
    fix_ext: bool,
    progress_every: int = 500,
) -> tuple[list[Record], list[tuple[Path, Path, str, str]], dict[str, int]]:
    """
    遍历 source_root/<split>/<class>/ 下的图片，按 SHA-256 去重。

    返回 (保留的记录, 被丢弃的重复项, 各原始类别扫描到的文件数)
    """
    if not source_root.is_dir():
        sys.exit(f"[错误] 找不到数据集根目录：{source_root}")

    split_dirs = sorted(
        (d for d in source_root.iterdir() if d.is_dir()),
        key=lambda d: split_rank(d.name),
    )
    if not split_dirs:
        sys.exit(f"[错误] {source_root} 下面没有任何子目录。")

    kept: list[Record] = []
    dropped: list[tuple[Path, Path, str, str]] = []
    seen: dict[str, Path] = {}          # sha256 -> 首次出现的路径
    scanned: dict[str, int] = {c: 0 for c in SELECTED_CLASSES}
    examined = 0

    print(f"[扫描] 数据集根目录：{source_root}")
    print(f"[扫描] 发现划分目录：{', '.join(d.name for d in split_dirs)}")

    for split_dir in split_dirs:
        for raw_class, (fruit, state) in SELECTED_CLASSES.items():
            class_dir = split_dir / raw_class
            if not class_dir.is_dir():
                continue

            files = sorted(
                (p for p in class_dir.iterdir() if p.is_file()),
                key=lambda p: p.name.lower(),
            )
            for path in files:
                if path.suffix.lower() not in IMAGE_EXTS:
                    continue

                examined += 1
                if examined % progress_every == 0:
                    print(f"        ...已处理 {examined} 个文件，保留 {len(kept)} 张")

                digest = sha256_of(path)
                scanned[raw_class] += 1

                first = seen.get(digest)
                if first is not None:
                    # 内容已经出现过 —— 丢弃，不重复标注
                    dropped.append((path, first, digest, split_dir.name))
                    continue
                seen[digest] = path

                out_ext = path.suffix.lower()
                if fix_ext:
                    real = sniff_ext(path)
                    if real and real != out_ext:
                        out_ext = real

                kept.append(
                    Record(
                        src=path,
                        split=split_dir.name,
                        raw_class=raw_class,
                        fruit=fruit,
                        state=state,
                        digest=digest,
                        size=path.stat().st_size,
                        out_ext=out_ext,
                    )
                )

    print(f"[扫描] 检查 {examined} 个文件，唯一图片 {len(kept)} 张，重复 {len(dropped)} 张")
    return kept, dropped, scanned


# ---------------------------------------------------------------------------
# 第二步：编号
# ---------------------------------------------------------------------------

def assign_sequences(records: list[Record]) -> None:
    """
    给每张图编号，得到 okra_fresh_0001.png 这样的名字。

    排序键里带上 split 和原文件名，保证同一个数据集每次运行结果完全一致，
    这样清单文件和标注结果才对得上。
    """
    records.sort(key=lambda r: (r.group, split_rank(r.split), r.src.name.lower()))
    counters: dict[str, int] = {}
    for rec in records:
        counters[rec.group] = counters.get(rec.group, 0) + 1
        rec.seq = counters[rec.group]


# ---------------------------------------------------------------------------
# 第三步：输出目录准备
# ---------------------------------------------------------------------------

def prepare_output_dir(out_dir: Path, source_root: Path, force: bool) -> None:
    """建立输出目录；若已存在且有内容，默认报错退出，只有 --force 才清空。"""
    out_dir = out_dir.resolve()
    source_root = source_root.resolve()

    if out_dir.exists():
        if not out_dir.is_dir():
            sys.exit(f"[错误] {out_dir} 已存在且不是目录。")
        contents = list(out_dir.iterdir())
        if contents:
            if not force:
                sys.exit(
                    f"[错误] 输出目录已存在且非空：{out_dir}\n"
                    f"        里面已有 {len(contents)} 项。\n"
                    f"        想清空重建请加 --force；想保留请换一个 --output 目录。"
                )
            # 清空前的安全闸门：只允许删“自己指定的、且不包含数据源”的输出目录
            if out_dir.parent == out_dir:
                sys.exit(f"[错误] 拒绝清空驱动器根目录：{out_dir}")
            if out_dir == source_root or out_dir in source_root.parents:
                sys.exit(
                    f"[错误] 拒绝清空 {out_dir}：它是数据集根目录 {source_root} "
                    f"的祖先目录，清空会连带删掉原始数据。"
                )
            print(f"[清理] --force 生效，清空 {out_dir}（{len(contents)} 项）")
            for child in contents:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()

    out_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 第四步：复制并写清单
# ---------------------------------------------------------------------------

def materialize(
    records: list[Record],
    dropped: list[tuple[Path, Path, str, str]],
    scanned: dict[str, int],
    source_root: Path,
    out_dir: Path,
    use_link: bool,
    dry_run: bool,
) -> None:
    """把图片放进工作区，并写出 manifest / duplicates / image_list / summary。"""
    total_bytes = sum(r.size for r in records)

    if dry_run:
        print("\n[试运行] 未写入任何文件。按类别预计输出：")
        per_group: dict[str, int] = {}
        for rec in records:
            per_group[rec.group] = per_group.get(rec.group, 0) + 1
        for group in sorted(per_group):
            print(f"         {group:<16} {per_group[group]:>5} 张")
        print(f"         合计 {len(records)} 张，约 {human(total_bytes)}")
        return

    action = "建立硬链接" if use_link else "复制"
    print(f"\n[写入] {action} {len(records)} 张图片到 {out_dir}")

    linked = 0
    copied = 0
    link_error = None

    for i, rec in enumerate(records, 1):
        dst = out_dir / rec.new_name

        if use_link and link_error is None:
            try:
                os.link(rec.src, dst)
                linked += 1
                if i % 500 == 0:
                    print(f"        ...{i}/{len(records)}")
                continue
            except OSError as exc:
                # 只提示一次：硬链接失败通常是整批一起失败（源目录不可写，
                # 或源与目标不在同一分区）。逐张打印会把日志刷爆几千行。
                link_error = exc
                print(f"        [提示] 硬链接失败：{exc}")
                print("        [提示] 后续图片改为逐个复制 —— 功能完全一样，"
                      "只是会多占一份硬盘空间。")

        shutil.copy2(rec.src, dst)
        copied += 1
        if i % 500 == 0:
            print(f"        ...{i}/{len(records)}")

    if use_link:
        print(f"        实际结果：硬链接 {linked} 张，复制 {copied} 张")
        if copied and not linked:
            print(f"        本次因退回复制而额外占用磁盘约 {human(total_bytes)}")

    # --- image_list.txt：后续标注工具直接按行读这个 ---
    list_path = out_dir / "image_list.txt"
    with list_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(rec.new_name + "\n")

    # --- manifest.csv：新名 -> 原始位置 的对照表 ---
    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["new_name", "group", "fruit", "state", "source_split",
             "source_class", "size_bytes", "sha256", "source_path"]
        )
        for rec in records:
            writer.writerow([
                rec.new_name, rec.group, rec.fruit, rec.state, rec.split,
                rec.raw_class, rec.size, rec.digest, str(rec.src),
            ])

    # --- duplicates.csv：被丢掉的那些 ---
    dup_path = out_dir / "duplicates.csv"
    with dup_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dropped_path", "same_as_path", "source_split", "sha256"])
        for path, first, digest, split in dropped:
            writer.writerow([str(path), str(first), split, digest])

    # --- summary.txt ---
    per_group: dict[str, int] = {}
    per_split: dict[str, int] = {}
    for rec in records:
        per_group[rec.group] = per_group.get(rec.group, 0) + 1
        per_split[rec.split] = per_split.get(rec.split, 0) + 1
    dup_per_split: dict[str, int] = {}
    for _path, _first, _digest, split in dropped:
        dup_per_split[split] = dup_per_split.get(split, 0) + 1

    lines = [
        "prepare_labeling_workspace.py 运行摘要",
        "=" * 46,
        f"数据集根目录 : {source_root}",
        f"输出目录     : {out_dir}",
        "",
        "各原始类别扫描到的文件数：",
    ]
    for raw_class in SELECTED_CLASSES:
        lines.append(f"  {raw_class:<16} {scanned.get(raw_class, 0):>6}")
    lines += ["", "去重后写入工作区的图片数："]
    for group in sorted(per_group):
        lines.append(f"  {group:<16} {per_group[group]:>6}")
    lines.append(f"  {'合计':<16} {len(records):>6}")
    lines += ["", "按来源划分统计（去重后）："]
    for split in sorted(per_split, key=split_rank):
        lines.append(f"  {split:<16} {per_split[split]:>6}")
    lines += ["", "各来源被判定为重复而丢弃的数量（去重前 - 去重后）："]
    for split in sorted(dup_per_split, key=split_rank):
        lines.append(f"  {split:<16} {dup_per_split[split]:>6}")
    lines += [
        f"  {'重复总计':<16} {len(dropped):>6}",
        "",
        f"图片总体积约 : {human(total_bytes)}",
        "",
        "提醒：原始 Train/Test 划分**不可再用**（两者内容重叠）。",
        "      请在标注完成后，按新的随机划分生成 images/labels 的 train/val 目录。",
        "",
    ]
    (out_dir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"[写入] 完成：{len(records)} 张图片")
    print(f"       清单  {list_path}")
    print(f"       对照表 {manifest_path}")
    print(f"       重复表 {dup_path}")
    print(f"       摘要  {out_dir / 'summary.txt'}")


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="把选中的几个类别合并、去重、改名后放进 YOLO 标注工作区。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source", type=Path, default=SOURCE_ROOT,
                        help=f"数据集根目录（默认 {SOURCE_ROOT}）")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR,
                        help=f"标注工作区目录（默认 {OUTPUT_DIR}）")
    parser.add_argument("--link", action="store_true",
                        help="用硬链接代替复制，几乎不占额外硬盘（需同一分区）")
    parser.add_argument("--fix-extension", action="store_true",
                        help="按文件头修正扩展名（本数据集中部分 .png 其实是 JPEG）")
    parser.add_argument("--dry-run", action="store_true",
                        help="只统计和预演，不写任何文件")
    parser.add_argument("--force", action="store_true",
                        help="输出目录已存在且非空时，先清空再重建")
    return parser.parse_args()


def main() -> int:
    try:                                   # 让中文在 Windows 控制台也能正常显示
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    args = parse_args()
    source_root = args.source.resolve()
    out_dir = args.output.resolve()

    records, dropped, scanned = scan_and_dedup(source_root, args.fix_extension)
    if not records:
        sys.exit("[错误] 没有找到任何图片，请检查 --source 和 SELECTED_CLASSES。")

    assign_sequences(records)

    # 试运行必须真的什么都不动 —— 既不建目录，更不允许 --force 清空
    if args.dry_run:
        materialize(records, dropped, scanned, source_root, out_dir,
                    args.link, dry_run=True)
        return 0

    prepare_output_dir(out_dir, source_root, args.force)
    materialize(records, dropped, scanned, source_root, out_dir,
                args.link, dry_run=False)

    per_group: dict[str, int] = {}
    for rec in records:
        per_group[rec.group] = per_group.get(rec.group, 0) + 1
    print("\n[完成] 各类数量：")
    for group in sorted(per_group):
        print(f"        {group:<16} {per_group[group]:>5} 张")
    print(f"        合计             {len(records):>5} 张")
    print(f"        去重丢弃         {len(dropped):>5} 张")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
