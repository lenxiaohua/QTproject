#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auto_label.py —— 用训练好的模型给剩余图片批量生成 YOLO 格式的伪标签。

这是"自动打标 + 人工微调"流水线的第 3 步：种子模型把框大致框对位置，
人工在 Qt 工具里只需要"修"而不需要"从零画"。

输出目录结构：
    <out>/
        images/                 图片（默认硬链接，省硬盘；跨分区自动退回复制）
        labels/<name>.txt       伪标签，纯 YOLO 5 列，Qt 工具直接读写
        conf/<name>.txt         每行一个置信度，与 labels 里的框**一一对应**
                                （给 Qt 工具做分级显示：低置信度的框标红）
        no_detection.txt        一个框都没检出的图片列表
        needs_review.txt        所有框置信度都偏低的图片列表（优先复核这批）
        pseudo_report.csv       每张图的检出统计
        auto_label_report.txt   整体统计报告

用法：
    python tools/auto_label.py \
        --weights work/runs/seed50/weights/best.pt \
        --source  dataset_for_labeling \
        --out     work/pseudo \
        --skip-labeled-dir work/seed/labels \
        --expect-names fresh rotten

    # 先拿 20 张试跑，确认输出没问题再全量跑
    python tools/auto_label.py --weights ... --source ... --out ... --limit 20
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from yolo_utils import (  # noqa: E402
    link_or_copy,
    list_images,
    normalize_box,
    write_yolo_labels,
)


# ---------------------------------------------------------------------------
# 挑出待处理的图片
# ---------------------------------------------------------------------------

def resolve_pending(args) -> list[Path]:
    """根据 --source / --list-file 等参数，算出这一轮要处理哪些图片。"""
    base = Path(args.source).resolve() if args.source else None

    if args.list_file:
        list_path = Path(args.list_file)
        if not list_path.is_file():
            sys.exit(f"[错误] 找不到列表文件：{list_path}")
        if base is None:
            base = list_path.parent
        images: list[Path] = []
        for line in list_path.read_text(encoding="utf-8",
                                        errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = Path(line)
            images.append(p if p.is_absolute() else base / p)
        print(f"[输入] 从列表文件读取 {len(images)} 条记录：{list_path}")
    else:
        if base is None or not base.is_dir():
            sys.exit(f"[错误] 找不到图片目录：{args.source}")
        images = list_images(base, recursive=args.recursive)
        print(f"[输入] 扫描目录：{base}（递归={args.recursive}）")

    if not images:
        sys.exit("[错误] 没有找到任何待处理的图片。")

    # 检查存在性 / 是否图片
    missing = [p for p in images if not p.is_file()]
    if missing:
        print(f"[输入] [!] {len(missing)} 个路径不存在，已跳过，例如：{missing[0]}")
        images = [p for p in images if p.is_file()]

    # 输出标签是按 stem 命名的，同名不同扩展名会互相覆盖，必须先排掉
    seen_stems: dict[str, Path] = {}
    dup_stems: dict[str, list[str]] = defaultdict(list)
    kept: list[Path] = []
    for p in images:
        key = p.stem.lower()
        if key in seen_stems:
            dup_stems[key].append(p.name)
            continue
        seen_stems[key] = p
        kept.append(p)
    if dup_stems:
        print(f"[输入] [!] {len(dup_stems)} 组图片 stem 重复，"
              f"每组只保留第一张（否则标签会互相覆盖）：")
        for stem, names in list(dup_stems.items())[:5]:
            print(f"          {stem}: {', '.join(names)}")
    images = kept

    # 排除已经手工标注过的（种子图）
    if args.skip_labeled_dir:
        d = Path(args.skip_labeled_dir)
        if not d.is_dir():
            print(f"[输入] [!] --skip-labeled-dir 不是目录，忽略：{d}")
        else:
            stems = {p.stem.lower() for p in d.glob("*.txt")}
            before = len(images)
            images = [p for p in images if p.stem.lower() not in stems]
            print(f"[输入] 跳过已手工标注的图片 {before - len(images)} 张")

    # 断点续跑：已经有输出标签的直接跳过
    if args.skip_existing:
        out_labels = Path(args.out) / "labels"
        before = len(images)
        images = [p for p in images
                  if not (out_labels / f"{p.stem}.txt").is_file()]
        print(f"[输入] 跳过已生成标签的图片 {before - len(images)} 张")

    if args.limit and args.limit > 0:
        images = images[:args.limit]
        print(f"[输入] --limit 生效，只处理前 {len(images)} 张")

    return images


# ---------------------------------------------------------------------------
# 模型与类别校验
# ---------------------------------------------------------------------------

def load_model(weights: Path, expect_names: list[str] | None):
    """加载模型，并（可选但强烈建议）校验类别顺序和训练时一致。"""
    # 先查权重文件：权重路径写错是最常见的错误，别让它被
    # 「没装 ultralytics」这种消息盖过去
    if not weights.is_file():
        sys.exit(f"[错误] 找不到权重文件：{weights}")

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit(
            "[错误] 没有安装 ultralytics。请先执行：\n"
            "        pip install ultralytics"
        )

    print(f"[模型] 加载权重：{weights}")
    model = YOLO(str(weights))

    raw = model.names
    if isinstance(raw, dict):
        names = {int(k): str(v) for k, v in raw.items()}
    else:
        names = {i: str(v) for i, v in enumerate(raw)}
    cls_pairs = ", ".join(f"{i}={names[i]}" for i in sorted(names))
    print(f"[模型] 类别：{cls_pairs}")

    if expect_names:
        actual = [names[i] for i in sorted(names)]
        if actual != list(expect_names):
            sys.exit(
                f"[错误] 类别不匹配，拒绝生成标签！\n"
                f"        模型里的类别顺序 : {actual}\n"
                f"        你期望的顺序     : {list(expect_names)}\n"
                f"        如果顺序不一致，生成的 txt 里 class id 会全部错位，\n"
                f"        等于给人工微调埋了一颗雷。请检查是不是用错了权重。\n"
                f"        确认无误可去掉 --expect-names 跳过这个检查。"
            )
        print(f"[模型] 类别校验通过（与 --expect-names 一致）")

    return model, names


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run(args) -> int:
    pending = resolve_pending(args)
    print(f"\n[计划] 本轮共处理 {len(pending)} 张图片")

    if args.dry_run:
        print("[试运行] 未加载模型、未写任何文件。")
        return 0

    model, names = load_model(Path(args.weights).resolve(), args.expect_names)

    out_root = Path(args.out).resolve()
    out_images = out_root / "images"
    out_labels = out_root / "labels"
    out_conf = out_root / "conf"
    for d in (out_images, out_labels, out_conf):
        d.mkdir(parents=True, exist_ok=True)

    # 用文件名索引，方便把预测结果对回原图
    by_name = {p.name.lower(): p for p in pending}

    predict_kwargs = {
        "source": [str(p) for p in pending],
        "stream": True,
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "max_det": args.max_det,
        "verbose": False,
        "save": False,
        "save_txt": False,
        "save_conf": False,
    }
    if args.device:
        predict_kwargs["device"] = args.device
    if args.half:
        predict_kwargs["half"] = True

    print(f"[推理] conf={args.conf}  iou={args.iou}  imgsz={args.imgsz}  "
          f"batch={args.batch}  device={args.device or 'auto'}")

    # 统计量
    n_done = 0
    n_with = 0
    n_without = 0
    total_boxes = 0
    per_class: dict[int, int] = defaultdict(int)
    conf_buckets = {"<0.25": 0, "0.25-0.50": 0, "0.50-0.75": 0, ">=0.75": 0}
    no_detection: list[str] = []
    needs_review: list[tuple[str, float]] = []      # (文件名, 最大置信度)
    report_rows: list[tuple] = []
    unmatched = 0

    for result in model.predict(**predict_kwargs):
        name = Path(str(result.path)).name
        src = by_name.get(name.lower())
        if src is None:
            unmatched += 1
            continue

        rows: list[tuple[int, float, float, float, float]] = []
        confs: list[float] = []

        boxes = getattr(result, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            xywhn = boxes.xywhn.cpu().numpy()       # 归一化 中心+宽高
            xywh = boxes.xywh.cpu().numpy()         # 像素   中心+宽高
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            conf_arr = boxes.conf.cpu().numpy()

            for i in range(len(cls_arr)):
                # 太小的框基本是噪声，直接丢掉，别让它们拖累人工复核
                if xywh[i][2] < args.min_box_px or xywh[i][3] < args.min_box_px:
                    continue
                norm = normalize_box(float(xywhn[i][0]), float(xywhn[i][1]),
                                     float(xywhn[i][2]), float(xywhn[i][3]))
                if norm is None:
                    continue
                rows.append((int(cls_arr[i]), *norm))
                confs.append(float(conf_arr[i]))

        # 写伪标签 + 置信度旁文件（两者行序严格一一对应）
        write_yolo_labels(out_labels / f"{src.stem}.txt", rows, digits=args.digits)
        (out_conf / f"{src.stem}.txt").write_text(
            "".join(f"{c:.{args.digits}f}\n" for c in confs), encoding="utf-8"
        )

        # 图片搬过来，Qt 工具就能直接在一个目录里看图 + 改标签
        if args.images != "none":
            link_or_copy(src, out_images / src.name,
                         "link" if args.images == "link" else "copy")

        n_done += 1
        total_boxes += len(rows)
        if rows:
            n_with += 1
            for cls, *_ in rows:
                per_class[cls] += 1
            for c in confs:
                if c < 0.25:
                    conf_buckets["<0.25"] += 1
                elif c < 0.50:
                    conf_buckets["0.25-0.50"] += 1
                elif c < 0.75:
                    conf_buckets["0.50-0.75"] += 1
                else:
                    conf_buckets[">=0.75"] += 1
            max_conf = max(confs)
            if max_conf < args.review_conf:
                needs_review.append((src.name, max_conf))
            report_rows.append((src.name, len(rows), max_conf, min(confs),
                                sum(confs) / len(confs)))
        else:
            n_without += 1
            no_detection.append(src.name)
            report_rows.append((src.name, 0, 0.0, 0.0, 0.0))

        if n_done % 200 == 0:
            print(f"        ...已处理 {n_done}/{len(pending)}，"
                  f"检出 {n_with}，无检出 {n_without}")

    # ---- 汇总文件 ----
    (out_root / "no_detection.txt").write_text(
        "".join(f"{n}\n" for n in no_detection), encoding="utf-8")
    needs_review.sort(key=lambda t: t[1])
    (out_root / "needs_review.txt").write_text(
        "".join(f"{n}\t{max_conf:.4f}\n" for n, max_conf in needs_review),
        encoding="utf-8")

    with (out_root / "pseudo_report.csv").open(
            "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "n_boxes", "max_conf", "min_conf", "mean_conf"])
        for row in report_rows:
            writer.writerow([row[0], row[1], f"{row[2]:.4f}",
                             f"{row[3]:.4f}", f"{row[4]:.4f}"])

    mean_boxes = total_boxes / n_done if n_done else 0.0
    lines = [
        "auto_label.py 批量打标报告",
        "=" * 50,
        f"权重          : {Path(args.weights).resolve()}",
        f"输入          : {args.source or args.list_file}",
        f"输出          : {out_root}",
        f"阈值          : conf={args.conf}  iou={args.iou}  "
        f"min_box_px={args.min_box_px}",
        "",
        f"处理图片      : {n_done}",
        f"检出目标的    : {n_with}",
        f"零检出的      : {n_without}",
        f"生成框总数    : {total_boxes}",
        f"平均每张框数  : {mean_boxes:.2f}",
        "",
        "分类别框数：",
    ]
    for cls in sorted(per_class):
        lines.append(f"  {cls} {names.get(cls, '?'):<12} {per_class[cls]:>8}")
    lines += ["", "置信度分布（框数）："]
    for key in ("<0.25", "0.25-0.50", "0.50-0.75", ">=0.75"):
        lines.append(f"  {key:<12} {conf_buckets[key]:>8}")
    lines += [
        "",
        f"优先复核（所有框 conf < {args.review_conf}）：{len(needs_review)} 张",
        f"零检出（模型没找到东西）：{len(no_detection)} 张",
        "",
        "重要提醒：这批是**伪标签**，不是真值。种子模型只见过 50 张图，",
        "          漏检和误检都会有不少。人工微调这一步不能省，",
        "          否则错误标签会被最终模型当成真理学进去。",
        "          建议先复核 needs_review.txt 和 no_detection.txt 里的图。",
        "",
    ]
    if unmatched:
        lines.append(f"[!] 有 {unmatched} 个预测结果无法对回原图，已跳过。")
    (out_root / "auto_label_report.txt").write_text("\n".join(lines),
                                                    encoding="utf-8")

    # ---- 屏幕输出 ----
    print("\n" + "=" * 60)
    print(f"[完成] 处理 {n_done} 张：检出 {n_with}，零检出 {n_without}，"
          f"共 {total_boxes} 个框（平均 {mean_boxes:.2f}/张）")
    print("       分类别框数：")
    for cls in sorted(per_class):
        print(f"         {cls} {names.get(cls, '?'):<12} {per_class[cls]:>8}")
    print("       置信度分布：")
    for key in ("<0.25", "0.25-0.50", "0.50-0.75", ">=0.75"):
        print(f"         {key:<12} {conf_buckets[key]:>8}")
    print(f"\n       伪标签      {out_labels}")
    print(f"       置信度旁文件 {out_conf}")
    if args.images != "none":
        print(f"       图片        {out_images}")
    print(f"       零检出清单  {out_root / 'no_detection.txt'}（{len(no_detection)} 张）")
    print(f"       优先复核    {out_root / 'needs_review.txt'}（{len(needs_review)} 张）")
    print(f"       统计报告    {out_root / 'auto_label_report.txt'}")
    print("=" * 60)
    return 0


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="用训练好的 YOLO 模型批量生成 YOLO 格式伪标签。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--weights", required=True,
                        help="模型权重，如 work/runs/seed50/weights/best.pt")
    parser.add_argument("--source", default=None,
                        help="待打标的图片目录，如 dataset_for_labeling")
    parser.add_argument("--list-file", default=None,
                        help="改为从文本文件按行读取图片名（相对 --source 解析），"
                             "例如 dataset_for_labeling/image_list.txt")
    parser.add_argument("--out", required=True,
                        help="输出目录，会生成 images/ labels/ conf/ 等")
    parser.add_argument("--conf", type=float, default=0.15,
                        help="置信度阈值，默认 0.15。**故意调低**：伪标签宁滥勿缺，"
                             "漏掉的框人工很难补，多余的框人工一删就行")
    parser.add_argument("--iou", type=float, default=0.5,
                        help="NMS 的 IoU 阈值，默认 0.5。想减少堆叠的果蔬被合并，"
                             "可以调到 0.6~0.7")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="推理尺寸，默认 640（要和训练时一致）")
    parser.add_argument("--batch", type=int, default=16, help="批大小，默认 16")
    parser.add_argument("--max-det", type=int, default=300,
                        help="单张图最多保留多少个框，默认 300")
    parser.add_argument("--device", default="", help="推理设备，如 0 或 cpu，默认自动")
    parser.add_argument("--half", action="store_true",
                        help="半精度推理，GPU 上更快")
    parser.add_argument("--min-box-px", type=float, default=4.0,
                        help="小于这个像素尺寸的框直接丢弃，默认 4")
    parser.add_argument("--digits", type=int, default=6,
                        help="坐标保留几位小数，默认 6")
    parser.add_argument("--review-conf", type=float, default=0.35,
                        help="最大置信度低于此值的图进入 needs_review.txt，默认 0.35")
    parser.add_argument("--images", choices=["link", "copy", "none"],
                        default="link",
                        help="图片如何放进输出目录：link=硬链接(默认,省硬盘) "
                             "copy=复制 none=不搬图片")
    parser.add_argument("--skip-labeled-dir", default=None,
                        help="跳过这个目录里已经有 txt 的图片（用来避开已手工标注的种子图）")
    parser.add_argument("--skip-existing", action="store_true",
                        help="输出目录里已有同名 txt 的图片直接跳过（支持断点续跑）")
    parser.add_argument("--expect-names", nargs="+", default=None,
                        help="期望的类别顺序，如 --expect-names fresh rotten。"
                             "不一致会直接报错退出，防止 class id 错位")
    parser.add_argument("--recursive", action="store_true",
                        help="递归扫描 --source 的子目录")
    parser.add_argument("--limit", type=int, default=0,
                        help="只处理前 N 张，用来试跑")
    parser.add_argument("--dry-run", action="store_true",
                        help="只统计待处理图片，不加载模型、不写文件")
    return parser.parse_args()


def main() -> int:
    # line_buffering 很关键：Qt 用 QProcess 读 stdout 时走的是管道，
    # Python 默认会块缓冲，界面会长时间一片空白、什么都看不到。
    # 行缓冲保证每打印一行就立刻能被 readyReadStandardOutput 收到。
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

    args = parse_args()
    if not args.source and not args.list_file:
        sys.exit("[错误] 至少要给一个 --source 或 --list-file。")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
