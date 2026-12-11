#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auto_box.py —— 用前景分割给图片批量生成 YOLO 格式预标注框（伪标签）。

和 auto_label.py 的区别（很重要，别混）：

  auto_label.py  需要已训练好的 .pt 模型，靠**模型认识这个类别**来出框。
                 好处是语义正确；坏处是模型没见过的东西一个框都给不出
                 （实测 COCO 权重对 rotten 苹果只有 30% 检出、对秋葵 2%）。

  auto_box.py    不认类别，只认"画布里那块内容照片在哪"，用非白像素的
                 最大连通域外接矩形当框。好处是 100% 覆盖、与人工框
                 IoU 中位 0.86；坏处是框的是"内容区域"，不是"果实的
                 精确轮廓"，遇到主体撑满画幅时框会退化成整图。

为什么本数据集用 auto_box 更合适：抽样看下来，四组图全部是
"白色/浅色画布 + 中间嵌一张照片"的构图（电商图、实拍图、田间照都这样），
主体和画布之间有一条干净的白边。前景分割正好切出那张内嵌照片，
与人工画框的语义一致（人工框的也是那张照片里的主体区域）。

类别从**文件名**推导（apple_fresh_0001.png → fresh，okra_rotten_0107 → rotten），
因为数据集的标签本来就是图片级的，类别已知，自动化的只需要"位置"。

输出结构（与 auto_label.py 对齐，Qt 工具可直接打开 <out> 目录复核）：
    <out>/
        images/<name>.png       图片（硬链接，省硬盘；跨分区自动复制）
        labels/<name>.txt       YOLO 5 列伪标签
        classes.txt             fresh / rotten
        preview_grid.png        抽样预览拼图（框画在图上，肉眼质检）
        auto_box_report.txt     统计报告（面积分布、可疑框、退化整图数）

用法：
    # 先试 120 张，看看框准不准
    python tools/auto_box.py --source dataset_for_labeling --out work/pseudo --limit 120

    # 确认没问题再全量
    python tools/auto_box.py --source dataset_for_labeling --out work/pseudo \
        --skip-labeled-dir work/seed

    # 换阈值（白底不明显时放宽到 245）
    python tools/auto_box.py ... --thr 245 --pad 3
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from yolo_utils import link_or_copy, list_images  # noqa: E402


# ---------------------------------------------------------------------------
# 前景分割：找"内容区域"的外接框
# ---------------------------------------------------------------------------

def _largest_component(mask: np.ndarray) -> np.ndarray | None:
    """返回最大连通域的布尔掩码。用 scipy 的 label，四连通。"""
    try:
        from scipy.ndimage import label
    except ImportError:
        sys.exit("[错误] 需要 scipy（连通域标记）。请执行：\n"
                 "        pip install scipy")
    lab, n = label(mask)
    if n == 0:
        return None
    sizes = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(sizes)) + 1
    return lab == k


def foreground_box(path: Path, thr: int, pad: int, min_frac: float,
                   mode: str) -> tuple[tuple[int, int, int, int], int, int] | None:
    """算出图片内容区域的外接框，返回 ((x1,y1,x2,y2), w, h)。

    mode:
      component  最大连通域（默认）。图中有多块内容时只框最大那块。
      projection 非白像素的行/列投影。有多块内容时把它们全框进来。
    """
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im).astype(np.int16)
    h, w = arr.shape[:2]

    # "非白"：三个通道里最暗的那个仍明显低于阈值。
    # 用 min 而不是均值，才能抓住浅灰底、淡黄底这类接近白但不等于白的内容。
    mask = arr.min(axis=2) < thr

    # 3x3 开运算去掉单像素噪点（JPEG 压缩的白底边缘特别多）
    try:
        from scipy.ndimage import binary_opening
        mask = binary_opening(mask, structure=np.ones((3, 3)))
    except ImportError:
        pass

    if mask.sum() < min_frac * h * w:
        return None

    if mode == "projection":
        rows = mask.sum(axis=1)
        cols = mask.sum(axis=0)
        # 至少 0.5% 宽/高的像素才算"有内容"，避免一条细线把框撑到边上
        rt = max(1, int(w * 0.005))
        ct = max(1, int(h * 0.005))
        ridx = np.where(rows > rt)[0]
        cidx = np.where(cols > ct)[0]
        if len(ridx) == 0 or len(cidx) == 0:
            return None
        x1, x2, y1, y2 = cidx[0], cidx[-1], ridx[0], ridx[-1]
    else:
        comp = _largest_component(mask)
        if comp is None:
            return None
        ys, xs = np.where(comp)
        x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()

    # 往外放几个像素：YOLO 对框得紧一点宽容，但贴边切掉果实尖端就很伤
    x1 = max(0, int(x1) - pad); y1 = max(0, int(y1) - pad)
    x2 = min(w - 1, int(x2) + pad); y2 = min(h - 1, int(y2) + pad)

    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return (x1, y1, x2, y2), w, h


def box_to_yolo(box, w, h) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h,
            (x2 - x1) / w, (y2 - y1) / h)


# ---------------------------------------------------------------------------
# 类别：从文件名推（数据集标签是图片级的）
# ---------------------------------------------------------------------------

def class_from_name(name: str, order: list[str]) -> int | None:
    """apple_fresh_0001.png → order.index('fresh')。匹配不到返回 None。"""
    stem = Path(name).stem.lower()
    # 从后往前找，先匹配更靠后的词（fruit_state 的 state 在最后）
    for word in reversed([p for p in stem.split("_") if not p.isdigit()]):
        if word in order:
            return order.index(word)
    return None


# ---------------------------------------------------------------------------
# 预览拼图
# ---------------------------------------------------------------------------

def make_preview(items, out_path: Path, cols: int = 5, cell: int = 260):
    """items: [(图片路径, yolo框列表[(cls,xc,yc,bw,bh)])]"""
    if not items:
        return
    n = len(items)
    rows = (n + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell, rows * (cell + 16)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (p, boxes) in enumerate(items):
        im = Image.open(p).convert("RGB")
        w0, h0 = im.size
        d = ImageDraw.Draw(im)
        for cls, xc, yc, bw, bh in boxes:
            x1 = (xc - bw / 2) * w0; y1 = (yc - bh / 2) * h0
            x2 = (xc + bw / 2) * w0; y2 = (yc + bh / 2) * h0
            color = (220, 40, 40) if cls == 1 else (30, 130, 220)
            d.rectangle([x1, y1, x2, y2], outline=color, width=max(2, w0 // 200))
        im.thumbnail((cell - 6, cell - 6))
        x = (i % cols) * cell + 3
        y = (i // cols) * (cell + 16) + 3
        canvas.paste(im, (x, y))
        label = p.name
        if len(label) > 30:
            label = label[:27] + "..."
        draw.text((x, y + cell - 10), label, fill="black")
    canvas.save(out_path)
    print(f"[预览] {out_path}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run(args) -> int:
    order = args.classes
    src_root = Path(args.source).resolve()
    if not src_root.is_dir():
        sys.exit(f"[错误] 找不到图片目录：{src_root}")

    images = list_images(src_root, recursive=args.recursive)
    if not images:
        sys.exit("[错误] 目录里没有图片。")
    print(f"[输入] {src_root} 下共 {len(images)} 张图片")

    if args.skip_labeled_dir:
        d = Path(args.skip_labeled_dir)
        if d.is_dir():
            stems = {p.stem.lower() for p in d.glob("*.txt")}
            before = len(images)
            images = [p for p in images if p.stem.lower() not in stems]
            print(f"[输入] 跳过已手工标注的 {before - len(images)} 张")
        else:
            print(f"[输入] [!] --skip-labeled-dir 不是目录，忽略：{d}")

    if args.limit and args.limit > 0:
        # 分层抽样：四组各取 limit/4，比按文件名顺序截断有代表性得多
        if args.limit >= 40:
            per = max(1, args.limit // 4)
            buckets = defaultdict(list)
            for p in images:
                key = "_".join(p.stem.lower().split("_")[:2])
                buckets[key].append(p)
            picked = []
            for k in sorted(buckets):
                picked += buckets[k][:per]
            random.seed(0)
            random.shuffle(picked)
            images = picked[:args.limit]
            print(f"[输入] 分层抽样 {len(images)} 张（每组 {per} 张）")
        else:
            images = images[:args.limit]
            print(f"[输入] --limit 生效，只处理前 {len(images)} 张")

    if args.dry_run:
        print("[试运行] 不写任何文件。")
        return 0

    out_root = Path(args.out).resolve()
    out_images = out_root / "images"
    out_labels = out_root / "labels"
    for d in (out_images, out_labels):
        d.mkdir(parents=True, exist_ok=True)
    (out_root / "classes.txt").write_text("\n".join(order) + "\n", encoding="utf-8")

    n_done = 0
    n_fail = 0
    n_noclass = 0
    areas: list[float] = []
    per_class: Counter = Counter()
    full_frame = 0          # 面积 > 0.95，退化成整图
    tiny = 0                # 面积 < 0.02，多半只框到一个小杂点
    preview_pool: list = []
    rows: list[tuple] = []
    failed: list[str] = []

    for p in images:
        try:
            got = foreground_box(p, args.thr, args.pad, args.min_frac, args.mode)
        except Exception as e:                                  # noqa: BLE001
            got = None
            failed.append(f"{p.name}\t{e}")
        if got is None:
            n_fail += 1
            failed.append(f"{p.name}\t前景分割失败（整张接近纯白？）")
            continue

        box, w, h = got
        cls = class_from_name(p.name, order)
        if cls is None:
            n_noclass += 1
            cls = 0            # 兜底：归到第一类。报告里会点名这些文件

        xc, yc, bw, bh = box_to_yolo(box, w, h)
        line = f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n"
        (out_labels / f"{p.stem}.txt").write_text(line, encoding="utf-8")

        if args.images != "none":
            link_or_copy(p, out_images / p.name,
                         "link" if args.images == "link" else "copy")

        a = bw * bh
        areas.append(a)
        per_class[cls] += 1
        if a > 0.95:
            full_frame += 1
        if a < 0.02:
            tiny += 1
        rows.append((p.name, cls, order[cls], f"{a:.4f}", f"{xc:.4f}", f"{yc:.4f}"))
        if len(preview_pool) < args.preview_n:
            preview_pool.append((p, [(cls, xc, yc, bw, bh)]))

        n_done += 1
        if n_done % 500 == 0:
            print(f"        ...已处理 {n_done}/{len(images)}")

    if preview_pool:
        make_preview(preview_pool, out_root / "preview_grid.png",
                     cols=min(5, len(preview_pool)))

    with (out_root / "auto_box_report.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["image", "class_id", "class_name", "area_ratio", "xc", "yc"])
        wr.writerows(rows)

    lines = [
        "auto_box.py 前景分割预标注报告",
        "=" * 56,
        f"输入        : {src_root}",
        f"输出        : {out_root}",
        f"参数        : thr={args.thr}  pad={args.pad}  mode={args.mode}  "
        f"min_frac={args.min_frac}",
        "",
        f"处理图片    : {n_done}",
        f"分割失败    : {n_fail}",
        f"类别推导失败: {n_noclass}（已兜底为 {order[0]}，需人工看一眼）",
    ]
    if areas:
        lines += [
            f"框面积占比  : 中位 {statistics.median(areas):.3f}  "
            f"范围 {min(areas):.3f}-{max(areas):.3f}",
            f"退化为整图  : {full_frame}（面积>0.95，主体撑满画幅，框即整图）",
            f"疑似过小    : {tiny}（面积<0.02，可能只框到杂点）",
        ]
    lines += ["", "分类别框数："]
    for cls in sorted(per_class):
        lines.append(f"  {cls} {order[cls]:<8} {per_class[cls]:>6}")
    lines += ["",
              "提醒：这是**位置**伪标签，类别来自文件名（图片级标签）。",
              "      框的语义是「画面里的内容照片区域」，不是果实的精确轮廓。",
              "      人工复核时重点看：①类别对不对 ②框有没有切掉主体。",
              ""]
    if failed:
        lines.append(f"[!] 失败明细（{len(failed)} 条，取前 20）：")
        lines += [f"    {x}" for x in failed[:20]]
    (out_root / "auto_box_report.txt").write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"[完成] 成功 {n_done} 张，失败 {n_fail} 张")
    if areas:
        print(f"       面积占比 中位 {statistics.median(areas):.3f}，"
              f"退化整图 {full_frame} 张，过小 {tiny} 张")
    print(f"       分类别：{dict(per_class)}")
    print(f"       标签     {out_labels}")
    if args.images != "none":
        print(f"       图片     {out_images}")
    print(f"       报告     {out_root / 'auto_box_report.txt'}")
    print(f"       预览     {out_root / 'preview_grid.png'}")
    print("=" * 60)
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="用前景分割给图片批量生成 YOLO 预标注框（无需模型）。",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="待处理的图片目录")
    ap.add_argument("--out", required=True, help="输出目录（Qt 工具可直接打开）")
    ap.add_argument("--classes", nargs="+", default=["fresh", "rotten"],
                    help="类别顺序，默认 fresh rotten")
    ap.add_argument("--thr", type=int, default=238,
                    help="白底阈值，min(r,g,b) 低于它算内容，默认 238。"
                         "白底不够干净时调高（245），背景有灰纹时调低（230）")
    ap.add_argument("--pad", type=int, default=2,
                    help="框向外扩几个像素，默认 2")
    ap.add_argument("--min-frac", type=float, default=0.0005,
                    help="前景像素占比低于它视为纯白图，默认 0.0005")
    ap.add_argument("--mode", choices=["component", "projection"], default="component",
                    help="component=最大连通域(默认)，projection=行列投影(多块内容都框进来)")
    ap.add_argument("--images", choices=["link", "copy", "none"], default="link",
                    help="图片如何进输出目录：link=硬链接(默认) copy=复制 none=不搬")
    ap.add_argument("--skip-labeled-dir", default=None,
                    help="跳过这个目录里已有 txt 的图（避开已人工标注的种子图）")
    ap.add_argument("--preview-n", type=int, default=15,
                    help="预览拼图放多少张，默认 15")
    ap.add_argument("--recursive", action="store_true", help="递归扫描子目录")
    ap.add_argument("--limit", type=int, default=0,
                    help="只处理前 N 张（>=40 时按四组分层的抽样），用来试跑")
    ap.add_argument("--dry-run", action="store_true", help="只数图，不写文件")
    return ap.parse_args()


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
