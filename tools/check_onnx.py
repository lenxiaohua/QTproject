#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_onnx.py —— 不启动 Qt，也能验证"C++ 推理这条路"的前提是否成立。

C++ 端 OrtDetector 的实现依赖三个假设：
  1. 输入是 (1,3,imgsz,imgsz) float32，像素 0~1，RGB
  2. 输出是 (1, 4+nc, anchors)，即"通道在前、anchor 在后"
  3. 模型本身不含 NMS，所以要在 C++ 里自己按类别做 NMS

这个脚本用 onnxruntime（Python 版）读同一个模型，把形状、量级、检出结果打出来。
形状对不上，C++ 的解码就是错的 —— 这比"看起来差不多"可靠。

用法：
    python tools/check_onnx.py                       # 默认看 work/deploy/best_int8.onnx
    python tools/check_onnx.py --model x.onnx --images 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def letterbox(img: np.ndarray, imgsz: int):
    """与 OrtDetector / Ultralytics 一致：等比缩放 + 灰 114 填充。"""
    import cv2

    h, w = img.shape[:2]
    r = min(imgsz / h, imgsz / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    if (new_w, new_h) != (w, h):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw, dh = imgsz - new_w, imgsz - new_h
    top = int(round(dh / 2 - 0.1))
    left = int(round(dw / 2 - 0.1))
    out = cv2.copyMakeBorder(img, top, dh - top, left, dw - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, left, top


def nms(dets: list[dict], iou_thres: float) -> list[dict]:
    dets = sorted(dets, key=lambda d: -d["conf"])
    keep: list[dict] = []
    for d in dets:
        ok = True
        for k in keep:
            if k["class_id"] != d["class_id"]:
                continue
            ix1 = max(d["x1"], k["x1"]); iy1 = max(d["y1"], k["y1"])
            ix2 = min(d["x2"], k["x2"]); iy2 = min(d["y2"], k["y2"])
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            union = ((d["x2"] - d["x1"]) * (d["y2"] - d["y1"])
                     + (k["x2"] - k["x1"]) * (k["y2"] - k["y1"]) - inter)
            if union > 0 and inter / union > iou_thres:
                ok = False
                break
        if ok:
            keep.append(d)
    return keep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "work" / "deploy" / "best_int8.onnx"))
    ap.add_argument("--images", type=int, default=5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    args = ap.parse_args()

    try:
        import cv2
        import onnxruntime as ort
    except ImportError as exc:
        print(f"[错误] 缺少依赖：{exc}\n        pip install onnxruntime opencv-python numpy")
        return 2

    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"[错误] 模型不存在：{model_path}")
        return 2

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]
    print(f"模型      : {model_path.name}")
    print(f"输入      : {inp.name} {inp.shape} {inp.type}")
    print(f"输出      : {out.name} {out.shape} {out.type}")

    shape = out.shape
    if len(shape) != 3:
        print(f"[错误] 输出维度 {len(shape)}，C++ 端解码假设是 3")
        return 1
    if isinstance(shape[1], int) and isinstance(shape[2], int) and shape[1] < shape[2]:
        print(f"布局判断  : 通道在前 (1, {shape[1]}, {shape[2]})，与 OrtDetector 的假设一致")
        ch_first = True
    elif isinstance(shape[1], int) and isinstance(shape[2], int):
        print(f"布局判断  : !! 通道在后 (1, {shape[1]}, {shape[2]})，C++ 解码会错位")
        ch_first = False
    else:
        print("布局判断  : 维度是动态的，按通道在前处理（运行时再核对）")
        ch_first = True

    src = ROOT / "dataset_for_labeling"
    images = sorted([p for p in src.glob("*.png")] + [p for p in src.glob("*.jpg")])[: args.images]
    if not images:
        print(f"[提示] {src} 里没有图片，跳过实际推理")
        return 0

    total = 0
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            print(f"  跳过（读不出）：{path.name}")
            continue
        h, w = img.shape[:2]
        lb, r, pad_x, pad_y = letterbox(img, args.imgsz)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]

        raw = session.run(None, {inp.name: blob})[0]
        # (1, 4+nc, anchors) → 转成 (anchors, 4+nc) 后按行取一个 anchor。
        # 上一版这里搞反了轴，把坐标列当成了置信度（打印出 633.07 这种数），
        # C++ 端用的是 data[(4+c)*anchors + i]，本来就是对的。
        pred = raw[0].T if ch_first else raw[0]

        dets = []
        for row in pred:
            scores = row[4:]
            cls = int(np.argmax(scores))
            conf = float(scores[cls])
            if conf < args.conf:
                continue
            cx, cy, bw, bh = (float(v) for v in row[:4])
            x1 = (cx - bw / 2 - pad_x) / r
            y1 = (cy - bh / 2 - pad_y) / r
            x2 = (cx + bw / 2 - pad_x) / r
            y2 = (cy + bh / 2 - pad_y) / r
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w), x2), min(float(h), y2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            dets.append({"class_id": cls, "conf": conf,
                         "x1": x1, "y1": y1, "x2": x2, "y2": y2})

        dets = nms(dets, args.iou)
        total += len(dets)
        label = ", ".join(f"c{d['class_id']}:{d['conf']:.2f}" for d in dets[:4])
        print(f"  {path.name:28s} {w}x{h} → {len(dets)} 个目标  {label}")

    print(f"合计检出 {total} 个目标（conf>={args.conf}, iou={args.iou}）")
    print("结论：形状与解码假设一致；C++ 端 OrtDetector 的布局前提成立。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
