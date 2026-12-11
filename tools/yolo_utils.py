#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolo_utils.py —— 自动化打标流水线里三个脚本共用的小工具。

这里只放"读写 YOLO 标签 / 扫描图片 / 校验类别号 / 统计一份数据集"这类
无副作用的函数，不做命令行解析，也不 import ultralytics。

被 split_dataset.py、train_yolo.py、auto_label.py 共同引用。
"""

from __future__ import annotations

from pathlib import Path

# 训练框架能读的图片扩展名（注意：本数据集里有 .png 实际是 JPEG，
# 训练框架按内容解码，不受影响）
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# 图片与标签的基本读写
# ---------------------------------------------------------------------------

def list_images(directory, recursive: bool = False) -> list[Path]:
    """列出目录下的图片，按路径排序（保证每次运行顺序一致）。"""
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"不是目录：{directory}")
    walker = directory.rglob("*") if recursive else directory.iterdir()
    return sorted(
        (p for p in walker if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: str(p).lower(),
    )


def read_yolo_labels(path) -> tuple[list[tuple[int, float, float, float, float]], int]:
    """
    读取一个 YOLO 标签文件。

    返回 (boxes, bad_lines)：
        boxes     = [(cls, x_center, y_center, width, height), ...]
        bad_lines = 格式不对、被跳过的行数

    文件不存在时返回 ([], 0) —— 调用方自己决定"缺失"算不算错误。
    """
    path = Path(path)
    boxes: list[tuple[int, float, float, float, float]] = []
    bad = 0
    if not path.is_file():
        return boxes, bad

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 5:
            bad += 1
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            bad += 1
            continue
        boxes.append((cls, x, y, w, h))
    return boxes, bad


def write_yolo_labels(path, boxes, digits: int = 6) -> None:
    """写一个 YOLO 标签文件。boxes = [(cls, x, y, w, h), ...]。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{int(cls)} {x:.{digits}f} {y:.{digits}f} {w:.{digits}f} {h:.{digits}f}"
        for cls, x, y, w, h in boxes
    ]
    # 没有目标就写空文件 —— YOLO 用空 txt 表示"这张图是负样本"
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def normalize_box(x: float, y: float, w: float, h: float,
                  min_size: float = 0.0):
    """
    把归一化框裁剪到 [0,1] 内，并丢弃退化框。

    做法是先把中心宽高转成两个角点再裁剪，这样裁剪后仍是合法框。
    返回 (x, y, w, h)；框退化（宽或高为 0 / 小于 min_size）时返回 None。
    """
    if w <= 0 or h <= 0:
        return None
    x1, y1 = x - w / 2.0, y - h / 2.0
    x2, y2 = x + w / 2.0, y + h / 2.0
    x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
    x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
    nw, nh = x2 - x1, y2 - y1
    if nw < min_size or nh < min_size:
        return None
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, nw, nh)


# ---------------------------------------------------------------------------
# data.yaml 的读取与解析
# ---------------------------------------------------------------------------

def read_data_yaml(path) -> dict:
    """读取 data.yaml，返回 dict。pyyaml 是 ultralytics 的依赖，正常都已安装。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 data.yaml：{path}")
    try:
        import yaml                      # 延迟导入：没装 pyyaml 也不影响其他函数
    except ImportError as exc:
        raise RuntimeError(
            "读取 data.yaml 需要 pyyaml，请先 `pip install pyyaml`。"
        ) from exc

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} 的内容不是一个 YAML 映射。")
    return data


def data_yaml_class_names(data: dict) -> dict[int, str]:
    """从 data.yaml 里取出 {class_id: name}。names 写成列表或字典都支持。"""
    names = data.get("names")
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(names)}
    return {}


def resolve_split_dir(data: dict, key: str, yaml_path) -> Path | None:
    """
    把 data.yaml 里的 train / val / test 值解析成绝对目录。

    YOLO 的规则是：相对路径相对于 data.yaml 里的 path；path 本身若是相对路径，
    则相对于"运行命令时的当前目录"。这里统一按 data.yaml 所在目录兜底，
    并且在 train_yolo.py 里会打印解析结果，避免路径踩坑。
    """
    value = data.get(key)
    if value is None:
        return None

    yaml_path = Path(yaml_path).resolve()
    root = Path(str(data.get("path", yaml_path.parent)))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()

    p = Path(str(value))
    return p if p.is_absolute() else (root / p)


# ---------------------------------------------------------------------------
# 数据集统计
# ---------------------------------------------------------------------------

def summarize_split(images_dir, labels_dir) -> dict:
    """
    统计一个划分的图片/标签情况，用于训练前的体检。

    返回 dict：
        images    图片张数
        labeled   有非空标签的张数
        empty     有标签文件但里面是空的张数（负样本）
        missing   完全没有标签文件的张数
        boxes     框总数
        per_class {class_id: 框数}
        bad_lines 格式错误的标签行数
    """
    images = list_images(images_dir)
    labels_dir = Path(labels_dir)

    stats = {
        "images": len(images), "labeled": 0, "empty": 0, "missing": 0,
        "boxes": 0, "per_class": {}, "bad_lines": 0,
    }
    for img in images:
        txt = labels_dir / f"{img.stem}.txt"
        if not txt.is_file():
            stats["missing"] += 1
            continue
        boxes, bad = read_yolo_labels(txt)
        stats["bad_lines"] += bad
        if boxes:
            stats["labeled"] += 1
        else:
            stats["empty"] += 1
        stats["boxes"] += len(boxes)
        for cls, *_ in boxes:
            stats["per_class"][cls] = stats["per_class"].get(cls, 0) + 1
    return stats


def format_stats(stats: dict, names: dict[int, str] | None = None,
                 indent: str = "        ") -> str:
    """把 summarize_split 的结果排版成多行字符串，方便打印和写报告。"""
    names = names or {}
    lines = [
        f"{indent}图片            {stats['images']} 张",
        f"{indent}有目标标签      {stats['labeled']} 张",
        f"{indent}空标签(负样本)  {stats['empty']} 张",
        f"{indent}缺标签文件      {stats['missing']} 张",
        f"{indent}框总数          {stats['boxes']}",
    ]
    if stats["bad_lines"]:
        lines.append(f"{indent}格式错误行      {stats['bad_lines']}  <- 请检查！")
    if stats["per_class"]:
        lines.append(f"{indent}分类别框数：")
        for cls in sorted(stats["per_class"]):
            label = names.get(cls, f"<未定义类别 {cls}>")
            lines.append(f"{indent}  {cls} {label:<12} {stats['per_class'][cls]:>6}")
    return "\n".join(lines)


def link_or_copy(src: Path, dst: Path, mode: str = "link") -> str:
    """
    把 src 放到 dst。

    mode="link"  优先建硬链接（不占额外硬盘），跨分区失败时自动退回复制
    mode="copy"  直接复制

    返回实际采用的方式："link" 或 "copy"。
    """
    import os
    import shutil

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "link":
        try:
            os.link(src, dst)
            return "link"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"
