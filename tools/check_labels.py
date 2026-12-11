#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_labels.py —— 标注质量体检：数框、看面积分布、抓可疑框，并拼一张带框预览图。

标注最容易出的三类错，靠眼睛翻列表是发现不了的：
  1. 框只框住了果实的一小块（面积比 < 2%），或者把整张图连背景一起框了（> 95%）；
  2. 类别选错 —— 标完一张换下一张时忘了切 fresh/rotten，颜色全一个样；
  3. txt 没写成功 —— 图上看着有框，磁盘上没有，训练时那张图等于没标。

用法：
    python tools/check_labels.py --dir work/seed
    python tools/check_labels.py --dir dataset_for_labeling --limit 40
    python tools/check_labels.py --dir work/seed --preview work/seed_preview.png
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    print("[x] 需要 Pillow：pip install pillow")
    raise SystemExit(1)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# 红涨绿跌不适用于这里，纯用高对比色区分类别
PALETTE = ["#E5484D", "#2F80ED", "#27AE60", "#9B51E0", "#F2994A", "#00A3A3"]


def load_classes(directory: Path) -> list[str]:
    for name in ("classes.txt", "../classes.txt"):
        path = directory / name
        if path.is_file():
            lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
            return [ln for ln in lines if ln]
    return ["fresh", "rotten"]


def parse_label(path: Path) -> list[tuple[int, float, float, float, float]] | str:
    boxes = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return f"读不了：{exc}"
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            return f"第 {lineno} 行只有 {len(parts)} 列"
        try:
            cls = int(float(parts[0]))
            xc, yc, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            return f"第 {lineno} 行有非数字"
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
            return f"第 {lineno} 行中心点越界（{xc:.2f},{yc:.2f}）"
        if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            return f"第 {lineno} 行宽高非法（{w:.2f},{h:.2f}）"
        boxes.append((cls, xc, yc, w, h))
    return boxes


def make_font(size: int):
    for candidate in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_preview(items, names, classes, out_path: Path, cols: int = 4, cell: int = 320):
    rows = (len(items) + cols - 1) // cols
    pad, caption = 6, 20
    sheet = Image.new("RGB", (cols * cell + pad * (cols + 1),
                              rows * (cell + caption) + pad * (rows + 1) + 24), "#1E1E1E")
    draw = ImageDraw.Draw(sheet)
    font = make_font(14)
    title_font = make_font(16)
    draw.text((pad, 4), "红=fresh  蓝=rotten（其他类别依次换色）", fill="#DDDDDD", font=title_font)

    for index, (image_path, boxes) in enumerate(items):
        row, col = divmod(index, cols)
        x0 = pad + col * (cell + pad)
        y0 = 24 + pad + row * (cell + caption + pad)
        try:
            img = Image.open(image_path).convert("RGB")
        except OSError:
            continue
        img.thumbnail((cell, cell))
        sheet.paste(img, (x0, y0))
        offset_x = x0 + (cell - img.width) // 2
        offset_y = y0 + (cell - img.height) // 2
        for cls, xc, yc, w, h in boxes:
            color = PALETTE[cls % len(PALETTE)]
            left = offset_x + (xc - w / 2) * img.width
            top = offset_y + (yc - h / 2) * img.height
            right = offset_x + (xc + w / 2) * img.width
            bottom = offset_y + (yc + h / 2) * img.height
            draw.rectangle([left, top, right, bottom], outline=color, width=3)
            name = names[cls] if 0 <= cls < len(names) else f"class{cls}"
            draw.text((left + 3, max(y0, top - 18)), name, fill=color, font=font)
        draw.text((x0, y0 + cell - 2), image_path.stem, fill="#AAAAAA", font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "PNG")
    return sheet


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="标注质量体检 + 带框预览图")
    parser.add_argument("--dir", type=Path, default=root / "work" / "seed")
    parser.add_argument("--preview", type=Path, default=None,
                        help="预览图输出路径，默认 <dir>/../<目录名>_preview.png，写 ./nopreview 可关闭")
    parser.add_argument("--limit", type=int, default=16, help="预览图最多拼几张，默认 16")
    parser.add_argument("--names", nargs="+", default=None, help="手动指定类名，默认读 classes.txt")
    args = parser.parse_args()

    directory: Path = args.dir
    if not directory.is_dir():
        print(f"[x] 目录不存在：{directory}")
        return 1

    names = args.names or load_classes(directory)
    images = sorted(p for p in directory.iterdir()
                    if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        print(f"[x] {directory} 里没有图片")
        return 1

    labeled, unlabeled, broken = [], [], []
    per_class = Counter()
    areas = defaultdict(list)
    boxes_per_image = Counter()

    for image_path in images:
        label_path = directory / f"{image_path.stem}.txt"
        if not label_path.is_file():
            unlabeled.append(image_path)
            continue
        parsed = parse_label(label_path)
        if isinstance(parsed, str):
            broken.append((label_path.name, parsed))
            continue
        if not parsed:
            broken.append((label_path.name, "文件是空的（有框却没数字）"))
            continue
        for cls, _xc, _yc, w, h in parsed:
            per_class[cls] += 1
            areas[cls].append(w * h)
        boxes_per_image[len(parsed)] += 1
        labeled.append((image_path, parsed))

    total_boxes = sum(per_class.values())
    print(f"目录：{directory}")
    print(f"  图片 {len(images)} 张：已标 {len(labeled)}、未标 {len(unlabeled)}、标签有问题 {len(broken)}")
    if labeled:
        print(f"  共 {total_boxes} 个框，平均 {total_boxes / len(labeled):.2f} 框/张；"
              f"框数分布 {dict(sorted(boxes_per_image.items()))}")
        print("  按类别：")
        for cls in sorted(per_class):
            values = areas[cls]
            name = names[cls] if 0 <= cls < len(names) else f"class{cls}"
            flag = ""
            if len(values) < 3:
                flag = "  ← 样本太少，这一类学不出来"
            print(f"    [{cls}] {name:<8} {per_class[cls]:>3} 框   "
                  f"面积比 均值 {sum(values)/len(values):.3f}  "
                  f"最小 {min(values):.3f}  最大 {max(values):.3f}{flag}")

        suspicious = [(p, b) for p, b in labeled
                      for (cls, _xc, _yc, w, h) in b if w * h < 0.02 or w * h > 0.95]
        if suspicious:
            print("  可疑框（面积比 <2% 可能只框了一角，>95% 可能把背景一起框了）：")
            for path, boxes in suspicious[:10]:
                detail = ", ".join(f"{names[c] if c < len(names) else c}:{w*h:.3f}"
                                   for c, _xc, _yc, w, h in boxes
                                   if w * h < 0.02 or w * h > 0.95)
                print(f"    {path.name}  {detail}")
        else:
            print("  没有明显异常的框面积")

    if broken:
        print("  标签文件的问题：")
        for name, reason in broken[:10]:
            print(f"    {name}  {reason}")

    if unlabeled and len(unlabeled) <= 12:
        print(f"  还没标的：{', '.join(p.name for p in unlabeled)}")

    preview = args.preview
    if preview is None:
        preview = directory.parent / f"{directory.name}_preview.png"
    if labeled and str(preview) != "nopreview":
        items = [(p, b) for p, b in labeled[:args.limit]]
        render_preview(items, names, names, preview)
        print(f"  预览图：{preview}（前 {len(items)} 张，带框）")

    return 0


if __name__ == "__main__":
    sys.exit(main())
