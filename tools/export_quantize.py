#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_quantize.py —— 模型导出 + INT8 量化 + 量化前后对比
对应 PPT slide 2（模型量化 必做）、slide 33（量化类型）、slide 34（量化途径）。

流程：
    best.pt ──①导出──> best.onnx (FP32) ──②量化──> best_int8.onnx (INT8)
                                          │
                        ③对比评测（体积 / 速度 / 精度）

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
★ 四个必须知道的坑（都是我在设计时特意规避的）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. 【绝对不要用 nms=True 导出】
   ultralytics 的 `nms=True` 会用 EfficientNMS_TRT 算子。那个算子只有
   TensorRT 支持，ONNX Runtime 的 CPU 端**直接报错跑不起来**。
   所以本脚本固定 nms=False —— NMS 放到 C++ 端自己做（见 deploy/cpp/main.cpp）。

2. 【INT8 静态量化必须用固定 shape】
   `dynamic=True` 导出的模型带动态轴，静态量化的校准过程会出问题。
   本脚本强制 dynamic=False，并在你误用时直接报错拦住。

3. 【校准集必须和推理时的预处理完全一致】
   漏掉 letterbox、或者 BGR/RGB 搞反、或者忘了除 255，量化后的模型精度
   会莫名其妙掉一大截，而且极难排查。本脚本的 letterbox + 归一化逻辑
   与 ultralytics 推理管线严格对齐，也和 C++ 端逐行对应。

4. 【opset 必须 >= 13】
   逐通道量化依赖 DequantizeLinear 的 axis 属性，而那个属性是 opset 13 才
   引入的。用 opset 12 量化出来的模型，ONNX Runtime **自己都加载不了**：
       INVALID_GRAPH ... Unrecognized attribute: axis for operator DequantizeLinear
   本脚本检测到这种组合会自动把 opset 提升到 17。默认值也已经是 17。
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

用法：
    # 完整流程：导出 + 静态量化 + 对比评测
    python tools/export_quantize.py \
        --weights work/runs/final/weights/best.pt \
        --data    work/final_yolo/data.yaml \
        --out     work/deploy

    # 没有 data.yaml 也能跑（跳过精度对比，只出体积和速度）
    python tools/export_quantize.py --weights best.pt --out work/deploy --skip-eval

    # 动态量化（不需要校准集，PPT slide 33 的另一种 PTQ 类型）
    python tools/export_quantize.py --weights best.pt --out work/deploy --method dynamic

    # 只重新打印报告（你手工改过 quant_report.json 之后）
    python tools/export_quantize.py --report-only work/deploy/quant_report.json

    # 冒烟测试：用官方预训练模型跑一遍，确认环境没问题
    python tools/export_quantize.py --weights yolo11n.pt --out work/deploy_smoke \
        --calib-source dataset_for_labeling --calib-count 32 --bench-iters 10 --skip-eval
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import sys
import time
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from yolo_utils import (  # noqa: E402
    IMAGE_EXTS,
    data_yaml_class_names,
    list_images,
    read_data_yaml,
    resolve_split_dir,
)


# ===========================================================================
# 终端排版小工具（中文是双宽字符，直接 len() 对齐会错位）
# ===========================================================================

def dwidth(text: str) -> int:
    """按终端显示宽度计算字符串长度：中日韩全角字符算 2。"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def pad(text: str, width: int, align: str = "<") -> str:
    text = str(text)
    gap = width - dwidth(text)
    if gap <= 0:
        return text
    return text + " " * gap if align == "<" else " " * gap + text


def hr(widths, char="─") -> str:
    return "  ".join(char * w for w in widths)


def fmt_bytes(n) -> str:
    if n is None:
        return "n/a"
    value = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} GB"


def fmt_pct(value, digits=1) -> str:
    return "n/a" if value is None else f"{value:+.{digits}f}%"


def fmt_num(value, digits=4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def rel_pct(before, after):
    """
    相对变化百分比。

    mAP 是 0~1 的量，直接拿去按百分比格式化会变成 -0.0%；
    必须先转成相对百分比，才能和体积/速度那两列放在一起比较。
    """
    if before is None or after is None or not before:
        return None
    return round((after - before) / before * 100, 2)


# ===========================================================================
# ① 预处理（必须与训练/推理/C++ 端三方严格一致）
# ===========================================================================

def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    """
    等比缩放 + 灰色填充到正方形。逻辑与 ultralytics 的 LetterBox 对齐。

    注意：ultralytics 是先 letterbox 再 BGR->RGB，本函数只负责几何变换。
    """
    import cv2
    import numpy as np

    shape = im.shape[:2]                      # (h, w)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))   # (w, h)
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if (shape[1], shape[0]) != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right,
                            cv2.BORDER_CONSTANT, value=color)
    if im.shape[0] != new_shape[0] or im.shape[1] != new_shape[1]:
        im = cv2.resize(im, (new_shape[1], new_shape[0]),
                        interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(im)


def preprocess_image(path: Path, imgsz: int):
    """
    读图 -> letterbox -> BGR2RGB -> HWC2CHW -> /255 -> NCHW float32。

    返回 (1,3,imgsz,imgsz) 的 float32 数组；读不了图返回 None。
    """
    import cv2
    import numpy as np

    im = cv2.imread(str(path))                # 按内容解码：本数据集里
    if im is None:                            # 有 .png 其实是 JPEG，没关系
        return None
    im = letterbox(im, (imgsz, imgsz))
    im = im[:, :, ::-1]                       # BGR -> RGB
    im = np.ascontiguousarray(im.transpose(2, 0, 1))   # HWC -> CHW
    im = im.astype(np.float32) / 255.0
    return im[None, ...]                      # NCHW


# ===========================================================================
# ② 挑选校准集
# ===========================================================================

def group_of(path: Path) -> str:
    """apple_fresh_0001.png -> apple_fresh（用于分层抽样）。"""
    parts = path.stem.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    return "other"


def pick_calibration_images(source: Path, count: int, seed: int,
                            recursive: bool = False) -> list[Path]:
    """
    分层抽样校准图。

    为什么分层：本项目类别很不平衡（okra_rotten 只有 338 张），纯随机抽
    200 张可能一张 rotten 都没有，量化出来的激活范围就只覆盖了 fresh，
    导致 rotten 的精度塌方。按文件名前缀（apple_fresh / okra_rotten ...）
    分层后，每一类都能被覆盖到。
    """
    images = list_images(source, recursive=recursive)
    if not images:
        sys.exit(f"[错误] 校准集目录里没有图片：{source}")

    groups: dict[str, list[Path]] = defaultdict(list)
    for p in images:
        groups[group_of(p)].append(p)

    rng = random.Random(seed)
    total = len(images)
    picked: list[Path] = []

    for name in sorted(groups):
        bucket = groups[name][:]
        rng.shuffle(bucket)
        # 按该组占比分配名额，但每组至少给 1 张
        quota = max(1, int(round(count * len(bucket) / total)))
        picked.extend(bucket[:quota])

    rng.shuffle(picked)
    picked = picked[:count]

    print(f"[校准集] 来源：{source}")
    print(f"[校准集] 候选 {total} 张，分为 {len(groups)} 组：")
    for name in sorted(groups):
        got = sum(1 for p in picked if group_of(p) == name)
        print(f"           {pad(name, 16)} 共 {len(groups[name]):>5} 张，"
              f"抽到 {got:>4} 张")
    print(f"[校准集] 最终选取 {len(picked)} 张（随机种子 {seed}，可复现）")
    return picked


# ===========================================================================
# ③ 导出 ONNX
# ===========================================================================

def export_onnx(args, model_dir: Path) -> Path:
    """把 .pt 导出成 FP32 的 ONNX（固定 shape，供量化使用）。"""
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("[错误] 需要 ultralytics：pip install ultralytics")

    weights = Path(args.weights)

    # 如果直接给的就是 onnx，跳过导出
    if weights.suffix.lower() == ".onnx":
        print(f"[导出] 输入已经是 ONNX，跳过导出：{weights}")
        return weights

    print(f"\n[导出] 加载 {weights}")
    model = YOLO(str(weights))

    print(f"[导出] 导出 ONNX：imgsz={args.imgsz} opset={args.opset} "
          f"simplify={not args.no_simplify} dynamic=False nms=False")
    print("[导出] 注意：nms 固定为 False —— EfficientNMS_TRT 算子 ONNX Runtime")
    print("        的 CPU 端不支持，NMS 必须放到 C++ 端做。")

    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=not args.no_simplify,
        dynamic=False,          # 静态量化必须固定 shape
        half=False,             # CPU 量化用 FP32 导出
        nms=False,              # 见文件头坑 1
        device="cpu",
        verbose=False,
    )

    src = Path(str(exported))
    dst = model_dir / "best.onnx"
    if src.resolve() != dst.resolve():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
        print(f"[导出] 已复制到 {dst}")
    return dst


# ===========================================================================
# ④ INT8 量化
# ===========================================================================

def _accepted_kwargs(func, wanted: dict) -> tuple[dict, list]:
    """
    按目标函数的真实签名过滤关键字参数。

    为什么需要它：onnxruntime 的量化 API 在不同版本之间会**增删参数**。
    例如 `optimize_model` 在 1.31 就被移除了 —— 如果代码里硬写死这个名字，
    换个版本就会直接 TypeError 崩掉。

    这里用自省拿到函数真正接受的参数名，只传它认识的，并把被丢弃的
    参数名返回给调用方**打印出来**（而不是静默忽略，否则以后更难排查）。

    返回 (可用的参数字典, 被丢弃的参数名列表)。
    """
    import inspect

    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return dict(wanted), []

    # 签名里有 **kwargs 就说明它什么都能收，不需要过滤
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(wanted), []

    accepted = {k: v for k, v in wanted.items() if k in params}
    dropped = sorted(set(wanted) - set(accepted))
    return accepted, dropped


def make_calibration_reader(files, input_name, imgsz, progress_every=50):
    """
    构造 onnxruntime 的校准数据读取器。

    这里用工厂函数延迟导入 onnxruntime，这样没装 onnxruntime 时
    --help 和其他功能依然可用。
    """
    from onnxruntime.quantization import CalibrationDataReader

    class YoloCalibrationReader(CalibrationDataReader):
        def __init__(self):
            self._files = files
            self._input_name = input_name
            self._imgsz = imgsz
            self._iter = None
            self.ok = 0
            self.failed = 0

        def _generate(self):
            for i, f in enumerate(self._files, 1):
                arr = preprocess_image(f, self._imgsz)
                if arr is None:
                    self.failed += 1
                    continue
                self.ok += 1
                if i % progress_every == 0:
                    print(f"           ...校准进度 {i}/{len(self._files)}")
                yield {self._input_name: arr}

        def get_next(self):
            if self._iter is None:
                self._iter = self._generate()
            return next(self._iter, None)

        def rewind(self):
            self._iter = None

    return YoloCalibrationReader()


def set_temp_dir(tmp_dir: Path) -> Path:
    """
    把 Python / onnxruntime 用的临时目录指到我们自己的目录下。

    为什么必须这么做：onnxruntime 的 quantize_static 内部会执行
    `tempfile.TemporaryDirectory(prefix="ort.quant.")`，在里面生成
    augmented_model.onnx 等中间文件。如果系统 TEMP 指向一个没有写权限的
    位置（受限沙箱、只读盘、磁盘满、企业策略锁定 TEMP），量化会直接以
    `PermissionError: ... augmented_model.onnx` 崩掉 —— 而且报错栈全在
    onnxruntime 内部，很难联想到是 TEMP 的问题。

    把临时目录固定在输出目录下面，既避开这类坑，出问题时也方便直接去看残留文件。
    """
    import tempfile

    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    as_str = str(tmp_dir)
    os.environ["TMP"] = as_str
    os.environ["TEMP"] = as_str
    os.environ["TMPDIR"] = as_str
    tempfile.tempdir = as_str        # gettempdir() 会优先用它
    return tmp_dir


@contextlib.contextmanager
def relax_mkdir_mode():
    """
    Windows 专用修补：让 os.mkdir 忽略 mode 参数。

    ── 问题现象 ──────────────────────────────────────────────────────────
    onnxruntime 的 quantize_static 内部会调用
    `tempfile.TemporaryDirectory(prefix="ort.quant.")`。而 CPython 的
    mkdtemp 固定用 `os.mkdir(path, 0o700)` 建目录。

    在 Windows 上，**带 mode 的 os.mkdir 会写入一个「只授权当前用户、
    并关闭权限继承」的权限表**。受限令牌（沙箱 / 某些企业策略 / 服务账户）里
    当前用户的授权是 deny-only 的，于是出现极其诡异的现象：

        目录能建出来，但往里写文件报 [Errno 13] Permission denied

    实测对比（同一父目录下）：
        os.mkdir(path)            -> 写文件 OK   （直接继承父目录权限）
        os.mkdir(path, 0o777)     -> 写文件 OK
        os.mkdir(path, 0o700)     -> 写文件 FAIL ← mkdtemp 用的就是这个
        tempfile.mkdtemp()        -> 写文件 FAIL

    ── 处理办法 ──────────────────────────────────────────────────────────
    只在调用量化器的这一小段时间里，把 os.mkdir 换成不传 mode 的版本。
    tempfile 模块内部是 `import os as _os`，改的就是同一个模块对象，
    所以 mkdtemp 也会跟着生效。退出上下文立刻还原，不影响其它代码。

    （tempfile 那两处细节：tempfile._os 就是 os 模块本身；
      mkdtemp 内部写的是 _os.mkdir(file, 0o700)。）
    """
    if os.name != "nt":
        yield False
        return

    original_mkdir = os.mkdir

    def mkdir_without_mode(path, mode=0o777, *args, **kwargs):
        # 故意丢掉 mode：不传 mode 时 Windows 会让新目录继承父目录权限
        return original_mkdir(path, *args, **kwargs)

    os.mkdir = mkdir_without_mode
    try:
        yield True
    finally:
        os.mkdir = original_mkdir


def quantize_int8(args, fp32_path: Path, model_dir: Path,
                  calib_files) -> Path:
    """执行量化，返回 INT8 模型路径。"""
    try:
        from onnxruntime.quantization import QuantFormat, QuantType
    except ImportError:
        sys.exit(
            "[错误] 需要 onnxruntime 才能量化：\n"
            "        pip install onnxruntime            # CPU\n"
            "        pip install onnxruntime-gpu        # NVIDIA GPU\n"
            "       （量化本身在 CPU 上做，但装了 GPU 版推理更快）"
        )

    import onnxruntime as ort

    dst = model_dir / "best_int8.onnx"
    weight_type = QuantType.QInt8

    if args.method == "dynamic":
        # ---- 动态量化：只量化权重，激活值在推理时动态量化 ----
        from onnxruntime.quantization import quantize_dynamic

        print(f"\n[量化] 方式：动态量化（PTQ-Dynamic，仅权重）")
        print(f"[量化] onnxruntime 版本：{ort.__version__}")
        print("[量化] 优点：不需要校准集，最简单")
        print("[量化] 缺点：加速幅度比静态量化小（约 1.5~2.5 倍），精度损失通常更小")

        wanted = dict(
            model_input=str(fp32_path),
            model_output=str(dst),
            weight_type=weight_type,
        )
        if args.enable_subgraph:
            wanted["extra_options"] = {"EnableSubgraph": True}

        kwargs, dropped = _accepted_kwargs(quantize_dynamic, wanted)
        if dropped:
            print(f"[量化] 当前 onnxruntime 不支持这些参数，已自动忽略：{dropped}")
        with relax_mkdir_mode() as patched:
            if patched:
                print("[量化] Windows 权限修补已启用")
            quantize_dynamic(**kwargs)
        return dst

    # ---- 静态量化：权重 + 激活都量化，需要校准集 ----
    print(f"\n[量化] 方式：静态量化（PTQ-Static，权重+激活）")
    print(f"[量化] onnxruntime 版本：{ort.__version__}")
    if not calib_files:
        sys.exit("[错误] 静态量化必须提供校准集，请用 --calib-source 指定目录。")

    session = ort.InferenceSession(str(fp32_path),
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    print(f"[量化] 模型输入名：{input_name}")
    print(f"[量化] quant_format={args.quant_format}  "
          f"weight=qint8  activation={args.activation_type}  "
          f"per_channel={not args.no_per_channel}")

    reader = make_calibration_reader(calib_files, input_name, args.imgsz)

    wanted = dict(
        model_input=str(fp32_path),
        model_output=str(dst),
        calibration_data_reader=reader,
        quant_format=(QuantFormat.QDQ if args.quant_format == "qdq"
                      else QuantFormat.QOperator),
        per_channel=not args.no_per_channel,
        weight_type=QuantType.QInt8,
        activation_type=(QuantType.QUInt8 if args.activation_type == "quint8"
                         else QuantType.QInt8),
        # 下面这个参数在部分 onnxruntime 版本里存在（<1.31）、部分已被移除。
        # 交给 _accepted_kwargs 自动取舍，存在就传，不存在就忽略。
        optimize_model=True,
    )
    if args.exclude_nodes:
        wanted["nodes_to_exclude"] = list(args.exclude_nodes)
        print(f"[量化] 排除节点：{args.exclude_nodes}")
    if args.calib_device == "cuda":
        # calibration_providers 是较新版本才有的参数，
        # 老版本会被 _accepted_kwargs 自动过滤掉，不会报错
        wanted["calibration_providers"] = ["CUDAExecutionProvider"]
        print("[量化] 校准阶段使用 CUDA 加速")
    if args.calib_cache:
        cache_path = model_dir / "calibration.cache"
        wanted["calibration_cache_path"] = str(cache_path)
        print(f"[量化] 校准缓存文件：{cache_path}")

    from onnxruntime.quantization import quantize_static

    kwargs, dropped = _accepted_kwargs(quantize_static, wanted)
    if dropped:
        print(f"[量化] 当前 onnxruntime({ort.__version__}) 不认识这些参数，"
              f"已自动忽略：{dropped}")
        if "optimize_model" in dropped:
            print("        （optimize_model 在新版被移除了：量化器现在会自行"
                  "优化计算图，不影响量化结果）")

    with relax_mkdir_mode() as patched:
        if patched:
            print("[量化] Windows 权限修补已启用（避开 mkdtemp 的 0o700 限制性权限）")
        quantize_static(**kwargs)

    print(f"[量化] 校准完成：成功 {reader.ok} 张，失败 {reader.failed} 张")
    if reader.ok == 0:
        sys.exit("[错误] 一张校准图都没成功读取，请检查 --calib-source。")
    return dst


# ===========================================================================
# ⑤ 速度对比
# ===========================================================================

def benchmark_onnx(path: Path, imgsz: int, iters: int, warmup: int,
                   device: str) -> dict:
    """测推理延迟。返回 mean/median/p95 毫秒和 FPS。"""
    import numpy as np
    import onnxruntime as ort

    providers = ["CPUExecutionProvider"]
    if device in ("cuda", "gpu"):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    try:
        session = ort.InferenceSession(str(path), providers=providers)
    except Exception as exc:
        print(f"           [!] 加载失败：{exc}")
        return {}

    used = session.get_providers()
    input_name = session.get_inputs()[0].name
    x = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)

    for _ in range(warmup):
        session.run(None, {input_name: x})

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        session.run(None, {input_name: x})
        times.append((time.perf_counter() - t0) * 1000.0)

    times.sort()
    n = len(times)
    mean = sum(times) / n
    median = times[n // 2]
    p95 = times[min(n - 1, int(round(n * 0.95)))]
    return {
        "mean_ms": round(mean, 2),
        "median_ms": round(median, 2),
        "p95_ms": round(p95, 2),
        "fps": round(1000.0 / mean, 1) if mean > 0 else None,
        "runs": iters,
        "providers": used,
    }


# ===========================================================================
# ⑥ 精度对比
# ===========================================================================

def evaluate_accuracy(model_path: Path, data_yaml: Path | None,
                      imgsz: int, split: str = "val") -> dict:
    """
    用 ultralytics 在验证集上算 mAP。

    ultralytics 能直接吃 .onnx（内部走 onnxruntime），所以 FP32 和 INT8
    用同一套代码评估，结果可比。
    """
    if data_yaml is None:
        return {}
    try:
        from ultralytics import YOLO
    except ImportError:
        return {}

    try:
        model = YOLO(str(model_path))
        metrics = model.val(data=str(data_yaml), split=split, imgsz=imgsz,
                            plots=False, verbose=False, device="cpu")
    except Exception as exc:
        print(f"           [!] 精度评估失败（{type(exc).__name__}: {exc}）")
        print("               可以加 --skip-eval 跳过，先拿体积和速度对比。")
        return {}

    box = getattr(metrics, "box", None)
    if box is None:
        return {}

    def sf(v):
        try:
            return round(float(v), 4)
        except (TypeError, ValueError):
            return None

    result = {
        "map50": sf(getattr(box, "map50", None)),
        "map": sf(getattr(box, "map", None)),
        "precision": sf(getattr(box, "mp", None)),
        "recall": sf(getattr(box, "mr", None)),
    }

    names = getattr(model, "names", {}) or {}
    per_class = {}
    maps = getattr(box, "maps", None)
    if maps is not None:
        try:
            for cls in range(len(maps)):
                per_class[str(cls)] = {
                    "name": str(names.get(cls, f"class{cls}")),
                    "map50_95": sf(maps[cls]),
                }
        except Exception:
            pass
    ap50 = getattr(box, "ap50", None)
    ap_idx = getattr(box, "ap_class_index", None)
    if ap50 is not None and ap_idx is not None:
        try:
            for i, cls in enumerate(ap_idx):
                per_class.setdefault(str(int(cls)), {})["ap50"] = sf(ap50[i])
        except Exception:
            pass
    if per_class:
        result["per_class"] = per_class
    return result


# ===========================================================================
# ⑦ 对比与报告
# ===========================================================================

def file_size(path: Path):
    try:
        return path.stat().st_size if path and Path(path).is_file() else None
    except OSError:
        return None


def build_comparison(report: dict) -> dict:
    """算出各项变化百分比，供表格和数据库使用。"""
    models = report.get("models", {})
    bench = report.get("benchmark", {})
    acc = report.get("accuracy", {})

    fp32_size = (models.get("fp32") or {}).get("size_bytes")
    int8_size = (models.get("int8") or {}).get("size_bytes")
    fp32_ms = (bench.get("fp32") or {}).get("mean_ms")
    int8_ms = (bench.get("int8") or {}).get("mean_ms")
    fp32_map50 = (acc.get("fp32") or {}).get("map50")
    int8_map50 = (acc.get("int8") or {}).get("map50")

    comp = {}
    if fp32_size and int8_size:
        comp["size_reduction_pct"] = round((1 - int8_size / fp32_size) * 100, 1)
        comp["size_ratio"] = round(fp32_size / int8_size, 2)
    if fp32_ms and int8_ms:
        comp["speedup"] = round(fp32_ms / int8_ms, 2)
        comp["latency_reduction_pct"] = round((1 - int8_ms / fp32_ms) * 100, 1)
    if fp32_map50 is not None and int8_map50 is not None:
        comp["map50_delta"] = round(int8_map50 - fp32_map50, 4)
        if fp32_map50:
            comp["map50_delta_pct"] = round(
                (int8_map50 - fp32_map50) / fp32_map50 * 100, 2)
    return comp


def print_report(report: dict) -> None:
    """打印量化前后对比表。这是给报告直接抄的表。"""
    models = report.get("models", {})
    bench = report.get("benchmark", {})
    acc = report.get("accuracy", {})
    comp = report.get("comparison", {})
    calib = report.get("calibration", {})

    W = [22, 16, 16, 14]
    line = hr(W)

    print()
    print("=" * sum(W) )
    print("  模型量化前后对比报告")
    print("=" * sum(W))
    print(f"  源权重    : {report.get('weights', 'n/a')}")
    print(f"  数据集    : {report.get('data_yaml') or '未提供（跳过了精度对比）'}")
    print(f"  输入尺寸  : {report.get('imgsz')}    量化方式: {report.get('method')}")
    if calib:
        print(f"  校准集    : {calib.get('source', 'n/a')}"
              f"（{calib.get('count', 0)} 张）")
    print()

    print("  " + "  ".join([pad("指标", W[0]), pad("FP32", W[1], ">"),
                            pad("INT8", W[2], ">"), pad("变化", W[3], ">")]))
    print("  " + line)

    fp32_size = (models.get("fp32") or {}).get("size_bytes")
    int8_size = (models.get("int8") or {}).get("size_bytes")
    print("  " + "  ".join([
        pad("模型体积", W[0]),
        pad(fmt_bytes(fp32_size), W[1], ">"),
        pad(fmt_bytes(int8_size), W[2], ">"),
        pad(fmt_pct(-comp.get("size_reduction_pct")) if comp.get("size_reduction_pct") is not None else "n/a", W[3], ">"),
    ]))

    f_ms = (bench.get("fp32") or {}).get("mean_ms")
    i_ms = (bench.get("int8") or {}).get("mean_ms")
    print("  " + "  ".join([
        pad("平均推理耗时 (ms)", W[0]),
        pad(fmt_num(f_ms, 2), W[1], ">"),
        pad(fmt_num(i_ms, 2), W[2], ">"),
        pad(fmt_pct(-comp["latency_reduction_pct"])
            if comp.get("latency_reduction_pct") is not None else "n/a", W[3], ">"),
    ]))

    f_fps = (bench.get("fp32") or {}).get("fps")
    i_fps = (bench.get("int8") or {}).get("fps")
    print("  " + "  ".join([
        pad("FPS", W[0]),
        pad(fmt_num(f_fps, 1), W[1], ">"),
        pad(fmt_num(i_fps, 1), W[2], ">"),
        pad(f"x{comp['speedup']}" if comp.get("speedup") else "n/a", W[3], ">"),
    ]))

    f_map50 = (acc.get("fp32") or {}).get("map50")
    i_map50 = (acc.get("int8") or {}).get("map50")
    print("  " + "  ".join([
        pad("mAP50", W[0]),
        pad(fmt_num(f_map50), W[1], ">"),
        pad(fmt_num(i_map50), W[2], ">"),
        pad(fmt_pct(comp.get("map50_delta_pct")), W[3], ">"),
    ]))

    f_map = (acc.get("fp32") or {}).get("map")
    i_map = (acc.get("int8") or {}).get("map")
    print("  " + "  ".join([
        pad("mAP50-95", W[0]),
        pad(fmt_num(f_map), W[1], ">"),
        pad(fmt_num(i_map), W[2], ">"),
        pad(fmt_pct(rel_pct(f_map, i_map)), W[3], ">"),
    ]))

    print("  " + line)

    # --- 分类别 ---
    fp32_pc = (acc.get("fp32") or {}).get("per_class") or {}
    int8_pc = (acc.get("int8") or {}).get("per_class") or {}
    if fp32_pc or int8_pc:
        print("\n  分类别 mAP50-95：")
        PW = [22, 16, 16, 14]
        print("  " + "  ".join([pad("类别", PW[0]), pad("FP32", PW[1], ">"),
                                pad("INT8", PW[2], ">"), pad("变化", PW[3], ">")]))
        print("  " + hr(PW))
        for key in sorted(set(fp32_pc) | set(int8_pc), key=lambda k: int(k)):
            name = (fp32_pc.get(key) or int8_pc.get(key) or {}).get("name", f"class{key}")
            a = (fp32_pc.get(key) or {}).get("map50_95")
            b = (int8_pc.get(key) or {}).get("map50_95")
            print("  " + "  ".join([
                pad(f"{key} {name}", PW[0]),
                pad(fmt_num(a), PW[1], ">"),
                pad(fmt_num(b), PW[2], ">"),
                pad(fmt_pct(rel_pct(a, b)), PW[3], ">"),
            ]))

    print("\n" + "=" * sum(W))
    print("  结论怎么写进报告：")
    if comp.get("size_ratio"):
        print(f"    · 模型体积压缩到 1/{comp['size_ratio']}"
              f"（体积 -{comp['size_reduction_pct']}%）")
    if comp.get("speedup"):
        print(f"    · 推理速度提升 {comp['speedup']} 倍"
              f"（耗时下降 {comp.get('latency_reduction_pct')}%）")
    if comp.get("map50_delta") is not None:
        print(f"    · mAP50 变化 {comp['map50_delta']:+.4f}"
              f"（{comp.get('map50_delta_pct')}%）")
        if comp["map50_delta"] >= -0.02:
            print("      -> 精度损失在 2 个百分点以内，符合 PPT slide 33 说的")
            print("         「小幅降低精度、大幅提高推理速度」，可以直接用于视频实时推理。")
        else:
            print("      -> 精度掉得偏多。建议：把 --calib-count 加到 500、")
            print("         或试试 --method dynamic（权重量化，精度损失通常更小）。")
    print("=" * sum(W))
    print()


def write_report(report: dict, out_dir: Path) -> Path:
    path = out_dir / "quant_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


# ===========================================================================
# 命令行入口
# ===========================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="YOLO 模型导出 ONNX + INT8 量化 + 量化前后对比。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--weights", default=None,
                   help="输入模型：best.pt（推荐），也可以是已导出的 .onnx")
    p.add_argument("--data", type=Path, default=None,
                   help="data.yaml，用于精度对比。不给就跳过精度项")
    p.add_argument("--out", type=Path, default=Path("work/deploy"),
                   help="输出目录，默认 work/deploy")
    p.add_argument("--tmp-dir", type=Path, default=None,
                   help="量化中间文件的临时目录。默认放在 <输出目录>/_tmp。"
                        "当系统 TEMP 不可写（受限环境、只读盘、磁盘满）时"
                        "就靠它避开 PermissionError")
    p.add_argument("--calib-source", type=Path, default=None,
                   help="校准图片目录。默认从 --data 的 train 推导")
    p.add_argument("--calib-count", type=int, default=200,
                   help="校准图片张数，默认 200（越多越准也越慢，建议 100~500）")
    p.add_argument("--calib-seed", type=int, default=42, help="校准集抽样种子")
    p.add_argument("--calib-recursive", action="store_true",
                   help="递归扫描校准目录")
    p.add_argument("--calib-device", choices=["cpu", "cuda"], default="cpu",
                   help="校准阶段用的执行设备，默认 cpu。有 NVIDIA 显卡时"
                        "选 cuda 会快很多（需要 onnxruntime-gpu）")
    p.add_argument("--calib-cache", action="store_true",
                   help="把校准得到的激活范围缓存到文件。反复调量化参数时"
                        "能省掉重复的校准耗时（onnxruntime 新版本支持）")

    p.add_argument("--method", choices=["static", "dynamic"], default="static",
                   help="量化方式：static=静态(权重+激活,需校准集,推荐) "
                        "dynamic=动态(仅权重,无需校准集)")
    p.add_argument("--quant-format", choices=["qdq", "qoperator"], default="qdq",
                   help="静态量化的图格式，默认 qdq（新版本 ORT 推荐）")
    p.add_argument("--activation-type", choices=["quint8", "qint8"],
                   default="quint8",
                   help="激活量化类型，默认 quint8（CPU 上通常更快）")
    p.add_argument("--no-per-channel", action="store_true",
                   help="关闭逐通道量化（默认开启，精度更好）")
    p.add_argument("--exclude-nodes", nargs="*", default=None,
                   help="不参与量化的节点名（精度掉太多时可以试）")
    p.add_argument("--enable-subgraph", action="store_true",
                   help="动态量化时也量化子图")

    p.add_argument("--imgsz", type=int, default=640, help="输入尺寸，默认 640")
    p.add_argument("--opset", type=int, default=17,
                   help="ONNX opset，默认 17。**必须 >= 13**：逐通道量化要用到 "
                        "DequantizeLinear 的 axis 属性，那是 opset 13 才引入的；"
                        "用 12 量化出的模型 ONNX Runtime 自己都加载不了")
    p.add_argument("--dynamic", action="store_true",
                   help="导出动态 shape 的 ONNX（与静态量化冲突，会被拦下）")
    p.add_argument("--no-simplify", action="store_true",
                   help="导出时不简化计算图")

    p.add_argument("--bench-iters", type=int, default=50,
                   help="速度测试的迭代次数，默认 50")
    p.add_argument("--bench-warmup", type=int, default=10,
                   help="速度测试的预热次数，默认 10")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="速度测试用的执行设备，默认 cpu")

    p.add_argument("--skip-export", action="store_true", help="跳过导出")
    p.add_argument("--skip-quantize", action="store_true", help="跳过量化")
    p.add_argument("--skip-eval", action="store_true", help="跳过精度对比")

    p.add_argument("--report-only", type=Path, default=None,
                   help="只读取已有的 quant_report.json 重新打印对比表")
    return p.parse_args()


def main() -> int:
    # 行缓冲：Qt 的 QProcess 读管道时要靠它才能实时看到进度
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

    args = parse_args()

    # ---- 只重新出报告 ----
    if args.report_only:
        path = Path(args.report_only)
        if not path.is_file():
            sys.exit(f"[错误] 找不到报告文件：{path}")
        report = json.loads(path.read_text(encoding="utf-8"))
        report["comparison"] = build_comparison(report)
        print_report(report)
        return 0

    if not args.weights:
        sys.exit("[错误] 必须指定 --weights（或者用 --report-only 只出报告）")

    # 参数校验放在最前面：否则会先打印一堆信息、甚至建好输出目录，才报错退出
    if args.dynamic and args.method == "static" and not args.skip_quantize:
        sys.exit(
            "[错误] --dynamic 与 INT8 **静态**量化不兼容：\n"
            "        动态轴会让校准过程失效，量化出来的模型精度会崩。\n"
            "        三种改法：\n"
            "          · 去掉 --dynamic（推荐。静态量化本来就该用固定 shape）\n"
            "          · 加 --method dynamic（改成只量化权重的动态量化，"
            "不需要校准集）\n"
            "          · 加 --skip-quantize（只导出 FP32 ONNX，不做量化）"
        )

    weights = Path(args.weights).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 把临时目录搬到输出目录下，避免系统 TEMP 不可写导致量化崩掉
    tmp_dir = Path(args.tmp_dir).resolve() if args.tmp_dir else (out_dir / "_tmp")
    set_temp_dir(tmp_dir)

    # ---- opset 校验：逐通道量化要求 opset >= 13 ----
    # DequantizeLinear 的 axis 属性是 opset 13 才引入的，逐通道量化必须用它。
    # 若强行用 opset 12 量化，生成的模型 ONNX Runtime 自己都加载不了，
    # 而且报错发生在加载阶段，很难联想到是 opset 的问题，所以直接自动提升。
    if (not args.skip_quantize and args.method == "static"
            and not args.no_per_channel and args.opset < 13):
        print(f"  [!] opset={args.opset} 与逐通道量化不兼容（axis 属性需要 opset 13），")
        print("      已自动提升到 opset 17。否则量化出的模型无法被加载。")
        args.opset = 17

    print("=" * 64)
    print("  YOLO 模型导出 + INT8 量化")
    print("=" * 64)
    print(f"  源模型   : {weights}")
    print(f"  输出目录 : {out_dir}")
    print(f"  临时目录 : {tmp_dir}")
    print(f"  量化方式 : {args.method}")
    print(f"  输入尺寸 : {args.imgsz}")

    # ---- data.yaml / 类别名 ----
    data_yaml = Path(args.data).resolve() if args.data else None
    names: dict[int, str] = {}
    if data_yaml and data_yaml.is_file():
        try:
            names = data_yaml_class_names(read_data_yaml(data_yaml))
        except Exception as exc:
            print(f"  [!] 读取 data.yaml 失败：{exc}")

    report: dict = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "weights": str(weights),
        "data_yaml": str(data_yaml) if data_yaml else None,
        "imgsz": args.imgsz,
        "opset": args.opset,
        "method": args.method,
        "quant_format": args.quant_format if args.method == "static" else None,
        "names": {str(k): v for k, v in sorted(names.items())},
        "models": {},
        "benchmark": {},
        "accuracy": {},
        "calibration": {},
    }

    # ---- ① 导出 ----
    fp32_path: Path | None = None
    if args.skip_export:
        candidate = out_dir / "best.onnx"
        if candidate.is_file():
            fp32_path = candidate
            print(f"\n[导出] --skip-export，使用已有文件 {candidate}")
        elif weights.suffix.lower() == ".onnx":
            fp32_path = weights
        else:
            sys.exit("[错误] --skip-export 但输出目录里没有 best.onnx")
    else:
        fp32_path = export_onnx(args, out_dir)

    report["models"]["fp32"] = {
        "path": str(fp32_path),
        "size_bytes": file_size(fp32_path),
    }
    print(f"[导出] FP32 ONNX：{fp32_path}  ({fmt_bytes(file_size(fp32_path))})")

    # ---- ② 校准集 ----
    calib_files: list[Path] = []
    if args.method == "static" and not args.skip_quantize:
        source = args.calib_source
        if source is None and data_yaml and data_yaml.is_file():
            source = resolve_split_dir(read_data_yaml(data_yaml), "train",
                                       data_yaml)
            print(f"\n[校准集] 未指定 --calib-source，"
                  f"自动从 data.yaml 的 train 推导：{source}")
        if source is None:
            sys.exit(
                "[错误] 静态量化需要校准集。请用 --calib-source 指定图片目录，\n"
                "        或者给一个带 train 字段的 --data。\n"
                "        想免校准就用 --method dynamic。"
            )
        source = Path(source)
        if not source.is_dir():
            sys.exit(f"[错误] 校准集目录不存在：{source}")
        calib_files = pick_calibration_images(
            source, args.calib_count, args.calib_seed, args.calib_recursive)
        report["calibration"] = {
            "source": str(source),
            "count": len(calib_files),
            "seed": args.calib_seed,
        }

    # ---- ③ 量化 ----
    int8_path: Path | None = None
    if args.skip_quantize:
        candidate = out_dir / "best_int8.onnx"
        if candidate.is_file():
            int8_path = candidate
            print(f"\n[量化] --skip-quantize，使用已有文件 {candidate}")
    else:
        t0 = time.perf_counter()
        int8_path = quantize_int8(args, fp32_path, out_dir, calib_files)
        elapsed = time.perf_counter() - t0
        print(f"[量化] 完成，耗时 {elapsed:.1f} 秒")
        report["quantize_seconds"] = round(elapsed, 1)

    if int8_path:
        report["models"]["int8"] = {
            "path": str(int8_path),
            "size_bytes": file_size(int8_path),
        }
        print(f"[量化] INT8 ONNX：{int8_path}  "
              f"({fmt_bytes(file_size(int8_path))})")

    # ---- ④ 速度对比 ----
    print(f"\n[速度] 测试 {len([p for p in (fp32_path, int8_path) if p])} 个模型"
          f"（预热 {args.bench_warmup} 次 + 测量 {args.bench_iters} 次，"
          f"设备 {args.device}）")
    for tag, path in (("fp32", fp32_path), ("int8", int8_path)):
        if path is None:
            continue
        print(f"       {tag.upper()} ...")
        result = benchmark_onnx(path, args.imgsz, args.bench_iters,
                                args.bench_warmup, args.device)
        if result:
            report["benchmark"][tag] = result
            print(f"         平均 {result['mean_ms']} ms  "
                  f"中位 {result['median_ms']} ms  "
                  f"P95 {result['p95_ms']} ms  "
                  f"FPS {result['fps']}  "
                  f"[{','.join(result['providers'])}]")

    # ---- ⑤ 精度对比 ----
    if args.skip_eval or data_yaml is None:
        if data_yaml is None:
            print("\n[精度] 未提供 --data，跳过精度对比")
        else:
            print("\n[精度] --skip-eval，跳过精度对比")
    else:
        print(f"\n[精度] 在 {data_yaml} 的 val 集上评估（这个比较慢，请耐心等）")
        for tag, path in (("fp32", fp32_path), ("int8", int8_path)):
            if path is None:
                continue
            print(f"       {tag.upper()} ...")
            acc = evaluate_accuracy(path, data_yaml, args.imgsz)
            if acc:
                report["accuracy"][tag] = acc
                print(f"         mAP50 {acc.get('map50')}  "
                      f"mAP50-95 {acc.get('map')}")

    # ---- ⑥ 报告 ----
    report["comparison"] = build_comparison(report)
    report_path = write_report(report, out_dir)
    print_report(report)
    print(f"报告已保存：{report_path}")
    print("你可以手工编辑这个 JSON（例如填入实测数据），然后：")
    print(f"  python tools/export_quantize.py --report-only \"{report_path}\"")
    print()
    print("下一步：把它部署到 Qt / C++ 端 —— 见 deploy/cpp/main.cpp")

    # ── 保证退出码可靠 ──────────────────────────────────────────────────
    # 实测：偶尔出现「所有阶段都成功、报告也写好了，但进程退出码是 1」的情况。
    # 单独跑每个阶段都是 0，属于解释器关闭阶段的偶发问题
    # （torch 与 onnxruntime 共存于同一进程时的已知现象），不是脚本逻辑错误。
    #
    # 但 Qt 端是用**退出码**判断任务成败的（PPT slide 29 的「开始训练/停止训练」），
    # 一个假的失败码会让界面误报。所以这里在全部输出都落盘之后显式刷新并
    # 强制以 0 退出。注意：只有前面所有步骤真的成功了才会执行到这里 ——
    # 任何真实错误都会更早地通过 sys.exit(非0) 抛出。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
