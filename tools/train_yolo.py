#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_yolo.py —— 训练 YOLO 检测模型（种子模型和最终模型都用它）。

在流水线里用两次：
    1) 用 50 张手标种子图训练一个「凑合能用」的模型，专门用来给剩下 8900 多张
       自动打标（这个模型不需要很准，它的唯一任务是「把框大致框对位置」）
    2) 人工微调完成后，用全量数据训练最终用于交作业的模型

★ 为 Qt 的 QProcess 集成做了三件事（对应 PPT slide 29 / 30 / 31 / 40）：
    1. 行缓冲：stdout 走管道时 Python 默认块缓冲，Qt 界面会一直空白、什么都看不到。
       这里强制 line_buffering，保证每打印一行就立刻能被 readyReadStandardOutput
       信号收到，实现「实时显示训练过程的信息」。
    2. --qt-mode：关掉 tqdm 进度条。tqdm 往 stdout 刷大量带回车符(\\r)的刷新帧，
       在 QTextEdit 里会显示成一坨乱码。关掉后输出是干净的逐行文本。
    3. result.json + TRAIN_RESULT_JSON= 一行：训练完写出机器可读的结果
       （超参、指标、权重路径）。PPT slide 29 要求「模型文件及其相关信息保存到
       数据库」，Qt 端解析这个就能直接入库。

用法：
    # 种子模型（50 张，故意把 epochs 拉高、增强拉满，让小数据也能收敛）
    python tools/train_yolo.py --data work/seed_yolo/data.yaml --name seed50 --qt-mode

    # 全量最终模型
    python tools/train_yolo.py --data work/final_yolo/data.yaml --name final \
           --epochs 150 --batch 16

    # 断点续训（训练中途断了）
    python tools/train_yolo.py --data work/seed_yolo/data.yaml --name seed50 --resume

    # 只做训练前体检，不真的开始训练
    python tools/train_yolo.py --data work/seed_yolo/data.yaml --check-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from yolo_utils import (  # noqa: E402
    data_yaml_class_names,
    format_stats,
    read_data_yaml,
    resolve_split_dir,
    summarize_split,
)


# ---------------------------------------------------------------------------
# Qt 协议输出
# ---------------------------------------------------------------------------
#  Qt 训练页读的是逐行 JSON：{"type": ..., "payload": {...}}
#  这样界面不用去正则匹配 ultralytics 会变来变去的文本表格。
_QT_JSON = False


def qt_emit(kind: str, payload: dict) -> None:
    """--qt-json 模式下，往 stdout 打一行机器可读的 JSON。"""
    if not _QT_JSON:
        return
    print(json.dumps({"type": kind, "payload": payload}, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------------------
# 训练前体检
# ---------------------------------------------------------------------------

def labels_dir_for(images_dir: Path) -> Path:
    """
    由图片目录推出标签目录：把路径里的 images 换成 labels。
    这就是 YOLO 自己的查找规则，这里照抄一遍好让我们能提前体检。
    """
    parts = list(images_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return images_dir


def preflight(data_yaml: Path) -> tuple[dict, dict, dict]:
    """
    训练前把 data.yaml 和实际数据都检查一遍。

    返回 (data, names, split_stats)。split_stats = {"train": {...}, "val": {...}}
    """
    data = read_data_yaml(data_yaml)
    names = data_yaml_class_names(data)
    nc = int(data.get("nc", len(names)))

    print(f"[体检] data.yaml   : {data_yaml}")
    print(f"[体检] path        : {data.get('path')}")
    print(f"[体检] nc          : {nc}")
    name_pairs = ", ".join(f"{i}={names.get(i, '?')}" for i in range(nc))
    print(f"[体检] names       : {name_pairs}")

    if len(names) != nc:
        print(f"       [!] nc={nc} 但 names 里定义了 {len(names)} 个名字，请核对。")
    if data.get("path") and not Path(str(data["path"])).is_absolute():
        print("       [!] path 不是绝对路径。YOLO 会相对于「你运行命令时的目录」来解析，"
              "换目录跑就会找不到数据，建议改成绝对路径。")

    split_stats: dict[str, dict] = {}
    for key in ("train", "val"):
        images_dir = resolve_split_dir(data, key, data_yaml)
        if images_dir is None:
            if key == "val":
                print("       [!] data.yaml 里没有 val，训练时无法评估。")
                continue
            sys.exit(f"[错误] data.yaml 里没有 {key} 字段。")

        labels_dir = labels_dir_for(images_dir)
        print(f"\n[体检] {key} 图片目录 : {images_dir}")
        print(f"[体检] {key} 标签目录 : {labels_dir}")

        if not images_dir.is_dir():
            sys.exit(f"[错误] {key} 图片目录不存在：{images_dir}")

        stats = summarize_split(images_dir, labels_dir)
        split_stats[key] = stats
        print(format_stats(stats, names))

        if stats["images"] == 0:
            sys.exit(f"[错误] {key} 里一张图都没有。")
        if stats["bad_lines"]:
            sys.exit(f"[错误] {key} 有 {stats['bad_lines']} 行标签格式错误，请先修好再训练。")
        if stats["missing"]:
            print(f"       [!] {stats['missing']} 张图缺标签文件。YOLO 会把它们当负样本；"
                  f"如果你还没标完，请先标完或把它们移出去。")

    train_stats = split_stats.get("train", {})
    val_stats = split_stats.get("val", {})

    n_train = train_stats.get("images", 0)
    n_val = val_stats.get("images", 0)
    n_boxes = train_stats.get("boxes", 0)

    print("\n[体检] 结论")
    if n_train < 100:
        print(f"       [!] 训练集只有 {n_train} 张，这是「种子模型」级别的数据量。")
        print("           预期指标会很低（mAP50 大概 0.2~0.5），这很正常 ——")
        print("           它的任务不是拿高分，而是给剩下 8900 张图把框大致框对位置。")
        print("           最终成绩要用人工微调后的全量数据重训的模型来报告。")
    if n_boxes and n_train and n_boxes / max(n_train, 1) < 0.5:
        print(f"       [!] 平均每张图只有 {n_boxes / n_train:.2f} 个框，"
              f"确认一下是不是很多图漏标了。")
    if n_val < 10:
        print(f"       [!] 验证集只有 {n_val} 张，指标波动会非常大。建议至少留 10~20 张。")
    if not val_stats.get("boxes"):
        print("       [!] 验证集里一个框都没有，评估结果没有意义。")

    per_class = train_stats.get("per_class", {})
    for cls in range(nc):
        if per_class.get(cls, 0) == 0:
            print(f"       [!] 类别 {cls}({names.get(cls, '?')}) 在训练集里一个框都没有！")

    return data, names, split_stats


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------

def build_train_kwargs(args) -> dict:
    """把小数据集友好的超参集中在这里，方便你对照调整。"""
    kwargs = {
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "patience": args.patience,
        "seed": args.seed,
        "deterministic": True,
        "pretrained": True,
        "optimizer": "AdamW",
        "lr0": args.lr0,
        "lrf": 0.01,
        "cos_lr": True,
        "warmup_epochs": 3.0,
        "project": str(args.project),
        "name": args.name,
        "exist_ok": args.exist_ok,
        "resume": args.resume,
        "plots": True,
        "val": True,
        "save": True,
        "cache": args.cache,
        "freeze": args.freeze,
        # ---- 数据增强：小数据集必须开满，否则几个 epoch 就过拟合 ----
        "degrees": 10.0,        # 旋转 ±10°，果蔬摆放角度本来就有变化
        "translate": 0.1,       # 平移
        "scale": 0.5,           # 缩放
        "shear": 2.0,
        "perspective": 0.0,
        "fliplr": 0.5,          # 左右翻转
        "flipud": 0.0,          # 上下翻转关掉：果蔬不会倒着长，翻转反而制造假样本
        "hsv_h": 0.015,         # 色调抖动
        "hsv_s": 0.7,           # 饱和度抖动
        "hsv_v": 0.4,           # 明度抖动
        "mosaic": 1.0,          # 马赛克拼图，小数据集的关键增强
        "mixup": 0.1,
        "copy_paste": 0.0,
        "close_mosaic": 10,     # 最后 10 个 epoch 关掉 mosaic，让框回归收敛得更准
    }
    if args.device:
        kwargs["device"] = args.device
    if args.single_cls:
        kwargs["single_cls"] = True
    return kwargs


def attach_qt_callbacks(model) -> None:
    """
    把逐轮指标转成 Qt 训练页能直接吃的 JSON 行。

    Ultralytics 的文本表格每版都在变，正则匹配很快就会失效；
    回调里拿到的 trainer.metrics / loss_items 才是稳定接口。
    整个函数都包在 try 里：埋点失败绝不能影响训练本身。
    """
    def on_start(trainer):
        try:
            trainset = getattr(trainer, "trainset", None)
            valset = getattr(trainer, "valset", None)
            qt_emit("result", {
                "stage": "loaded",
                "train": len(trainset) if trainset is not None else 0,
                "val": len(valset) if valset is not None else 0,
                "device": str(getattr(trainer, "device", "")),
                "save_dir": str(getattr(trainer, "save_dir", "")),
            })
        except Exception:
            pass

    def on_epoch_end(trainer):
        try:
            metrics = getattr(trainer, "metrics", None) or {}
            loss_items = getattr(trainer, "loss_items", None)

            def take(index: int) -> float:
                try:
                    return float(loss_items[index])
                except Exception:
                    return 0.0

            lr = 0.0
            lr_map = getattr(trainer, "lr", None)
            if isinstance(lr_map, dict):
                lr = float(lr_map.get("lr/pg0", 0.0) or 0.0)

            qt_emit("progress", {
                "epoch": int(getattr(trainer, "epoch", 0)) + 1,
                "total": int(getattr(trainer, "epochs", 0)),
                "loss": float(getattr(trainer, "tloss", 0.0) or 0.0),
                "mAP50": float(metrics.get("metrics/mAP50(B)", 0.0) or 0.0),
                "mAP50-95": float(metrics.get("metrics/mAP50-95(B)", 0.0) or 0.0),
                "box_loss": take(0),
                "cls_loss": take(1),
                "dfl_loss": take(2),
                "lr": lr,
            })
        except Exception:
            pass

    for event, fn in (("on_train_start", on_start), ("on_train_epoch_end", on_epoch_end)):
        try:
            model.add_callback(event, fn)
        except Exception:
            pass


def train(args) -> None:
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit(
            "[错误] 没有安装 ultralytics。请先执行：\n"
            "        pip install ultralytics\n"
            "       （它会一并装上 torch / opencv / pyyaml 等依赖）"
        )

    if args.resume:
        # 续训时 ultralytics 从上次的 last.pt 恢复，data 等参数会被忽略
        last = Path(args.project) / args.name / "weights" / "last.pt"
        if not last.is_file():
            sys.exit(f"[错误] 找不到续训用的权重：{last}")
        print(f"[训练] 从 {last} 续训")
        YOLO(str(last)).train(resume=True)
        return

    print(f"\n[训练] 加载预训练权重：{args.model}")
    model = YOLO(args.model)
    if _QT_JSON:
        attach_qt_callbacks(model)

    kwargs = build_train_kwargs(args)
    print("[训练] 关键超参：")
    for key in ("epochs", "imgsz", "batch", "lr0", "patience", "freeze",
                "mosaic", "close_mosaic", "device"):
        if key in kwargs:
            print(f"        {key:<14} {kwargs[key]}")
    print(f"        输出目录       {Path(args.project) / args.name}")

    model.train(**kwargs)


# ---------------------------------------------------------------------------
# 训练后评估
# ---------------------------------------------------------------------------

def evaluate(args, names: dict) -> dict:
    """
    训练完在验证集上再跑一次，指标整理成 dict 返回。

    同时把**分类别**指标单独打出来 —— 交作业必须分类别报告，
    否则 rottenokra 这种小类会被大类完全掩盖。
    """
    result: dict = {}
    try:
        from ultralytics import YOLO
    except ImportError:
        return result

    best = Path(args.project) / args.name / "weights" / "best.pt"
    if not best.is_file():
        print(f"\n[评估] 没找到 best.pt（{best}），跳过评估。")
        return result

    print(f"\n[评估] 用 {best} 在验证集上评估")
    model = YOLO(str(best))
    try:
        metrics = model.val(data=str(args.data), split="val", plots=True,
                            project=str(args.project), name=f"{args.name}_val",
                            exist_ok=True)
    except Exception as exc:                      # 评估失败不该让整个流程崩掉
        print(f"       [!] 评估失败：{exc}")
        return result

    box = getattr(metrics, "box", None)
    if box is None:
        print("       [!] 没拿到检测指标。")
        return result

    def safe_float(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def fmt(value) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    for key, attr in (("map", "map"), ("map50", "map50"), ("map75", "map75"),
                      ("precision", "mp"), ("recall", "mr")):
        value = safe_float(getattr(box, attr, None))
        if value is not None:
            result[key] = value

    print(f"       总体 mAP50-95 : {fmt(result.get('map'))}")
    print(f"       总体 mAP50    : {fmt(result.get('map50'))}")
    print(f"       总体 mAP75    : {fmt(result.get('map75'))}")
    print(f"       平均精确率 P  : {fmt(result.get('precision'))}")
    print(f"       平均召回率 R  : {fmt(result.get('recall'))}")

    # --- 分类别指标 ---
    per_class: dict = {}
    maps = getattr(box, "maps", None)
    ap50 = getattr(box, "ap50", None)
    ap_class_index = getattr(box, "ap_class_index", None)

    if maps is not None:
        try:
            print("\n       分类别 mAP50-95：")
            for cls in range(len(maps)):
                label = names.get(cls, f"class{cls}")
                value = safe_float(maps[cls])
                per_class.setdefault(str(cls), {"name": label})["map50_95"] = value
                print(f"         {cls} {label:<14} {fmt(value)}")
        except Exception:
            pass

    if ap50 is not None and ap_class_index is not None:
        try:
            print("\n       分类别 AP50：")
            for i, cls in enumerate(ap_class_index):
                cls_id = int(cls)
                label = names.get(cls_id, f"class{cls_id}")
                value = safe_float(ap50[i])
                per_class.setdefault(str(cls_id), {"name": label})["ap50"] = value
                print(f"         {cls_id} {label:<14} {fmt(value)}")
        except Exception:
            pass

    if per_class:
        result["per_class"] = per_class

    # --- 图表位置：写报告时要用 ---
    save_dir = Path(str(getattr(getattr(model, "trainer", None), "save_dir", "")))
    if save_dir.is_dir():
        print(f"\n       评估图表目录：{save_dir}")
        for pattern in ("confusion_matrix*.png", "PR_curve.png", "P_curve.png",
                        "R_curve.png", "F1_curve.png", "results.png"):
            for f in sorted(save_dir.glob(pattern)):
                print(f"         {f.name}")
    return result


# ---------------------------------------------------------------------------
# 结果落盘（给 Qt / 数据库用）
# ---------------------------------------------------------------------------

def write_result_json(args, data: dict, names: dict, metrics: dict) -> Path | None:
    """
    把本次训练的完整信息写成 result.json，并额外在 stdout 打一行
    TRAIN_RESULT_JSON={...}。

    Qt 端两种用法都行：
      - 直接读 <run_dir>/result.json
      - 从 QProcess 输出里 grep 以 TRAIN_RESULT_JSON= 开头的那一行
    解析出来的字段正好能塞进数据库的训练记录表。
    """
    run_dir = Path(args.project) / args.name
    if not run_dir.is_dir():
        return None

    best = run_dir / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"

    payload = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "name": args.name,
        "model": args.model,
        "data_yaml": str(args.data),
        "dataset_root": str(data.get("path", "")),
        "run_dir": str(run_dir),
        "best_weights": str(best) if best.is_file() else "",
        "last_weights": str(last) if last.is_file() else "",
        "nc": len(names),
        "names": {str(k): v for k, v in sorted(names.items())},
        "hyperparams": {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "lr0": args.lr0,
            "patience": args.patience,
            "freeze": args.freeze,
            "seed": args.seed,
            "device": args.device or "auto",
        },
        "metrics": metrics,
    }

    path = run_dir / "result.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8")

    # 单行版本，方便 Qt 从 QProcess 输出里直接抓取
    print("TRAIN_RESULT_JSON=" + json.dumps(payload, ensure_ascii=False))
    return path


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="训练 YOLO 检测模型（小数据集种子模型 / 全量最终模型通用）。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data", type=Path, required=True,
                        help="data.yaml 路径（用 split_dataset.py 生成）")
    parser.add_argument("--model", default="yolo11n.pt",
                        help="预训练权重或模型定义，默认 yolo11n.pt。"
                             "PPT slide 35 指定的推理模型是 YOLOv11，所以这里默认用 11。"
                             "若 ultralytics 版本较老（<8.3）不认 YOLO11，改成 yolov8n.pt。"
                             "也可以写自己上次的权重路径（如 "
                             "work/runs/seed50/weights/best.pt）做增量训练")
    parser.add_argument("--epochs", type=int, default=200,
                        help="训练轮数，默认 200（小数据集靠多轮+强增强）")
    parser.add_argument("--imgsz", type=int, default=640, help="输入尺寸，默认 640")
    parser.add_argument("--batch", type=int, default=8,
                        help="批大小，默认 8。显存不够就调小，或写 -1 让框架自动选")
    parser.add_argument("--workers", type=int, default=0,
                        help="数据加载进程数，默认 0（Windows 上最稳；"
                             "数据量大时可调到 4~8 加速）")
    parser.add_argument("--device", default="",
                        help="设备，如 0（第一块 GPU）或 cpu。默认留空=自动选择")
    parser.add_argument("--project", type=Path, default=Path("work/runs"),
                        help="训练输出根目录，默认 work/runs")
    parser.add_argument("--name", default="seed50",
                        help="本次实验名，输出到 <project>/<name>，默认 seed50")
    parser.add_argument("--patience", type=int, default=50,
                        help="多少轮没提升就早停，默认 50。--epochs 必须大于它才有意义")
    parser.add_argument("--lr0", type=float, default=0.001,
                        help="初始学习率，默认 0.001（微调预训练模型用这个量级）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    parser.add_argument("--freeze", type=int, default=0,
                        help="冻结前 N 层（数据极少时可试 10，冻结骨干网络）")
    parser.add_argument("--cache", action="store_true", default=True,
                        help="把图片缓存进内存加速（默认开；图太多内存不够就关）")
    parser.add_argument("--no-cache", dest="cache", action="store_false",
                        help="关闭内存缓存")
    parser.add_argument("--single-cls", action="store_true",
                        help="把所有类别当成一类训练（注意：会丢掉 fresh/rotten 区分，"
                             "本作业不要开）")
    parser.add_argument("--resume", action="store_true", help="从 last.pt 断点续训")
    parser.add_argument("--exist-ok", action="store_true",
                        help="输出目录已存在时覆盖它")
    parser.add_argument("--qt-mode", action="store_true",
                        help="给 Qt 的 QProcess 用：关掉 tqdm 进度条，"
                             "输出变成干净的逐行文本，便于实时显示到 QTextEdit")
    parser.add_argument("--qt-json", action="store_true",
                        help="在 --qt-mode 基础上，按行输出 {\"type\":...,\"payload\":...}"
                             " 协议（progress/done/error），Qt 训练页直接解析，"
                             "不用正则匹配 ultralytics 的文本表格")
    parser.add_argument("--check-only", action="store_true",
                        help="只做训练前体检，不开始训练")
    return parser.parse_args()


def main() -> int:
    # 行缓冲：Qt 的 QProcess 读的是管道，不设这个界面会长时间收不到任何输出
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

    args = parse_args()

    global _QT_JSON
    _QT_JSON = bool(getattr(args, "qt_json", False))

    # TQDM_DISABLE 必须在 import tqdm 之前设置，所以放在这里
    # （train/evaluate 里才 import ultralytics）。否则进度条往 stdout 刷大量
    # 回车符刷新帧，在 Qt 的 QTextEdit 里会变成一坨乱码。
    if args.qt_mode or _QT_JSON:
        os.environ["TQDM_DISABLE"] = "1"
        if not _QT_JSON:
            print("[qt-mode] 已关闭 tqdm 进度条，输出为逐行纯文本，便于 QProcess 实时读取")

    args.data = args.data.resolve()

    data, names, _stats = preflight(args.data)

    if args.check_only:
        print("\n[体检] --check-only 已指定，不开始训练。")
        return 0

    if args.epochs <= args.patience:
        print(f"\n[提示] epochs({args.epochs}) <= patience({args.patience})，"
              f"早停基本不会触发，等于跑满。想用早停请把 epochs 调到 "
              f"{args.patience * 3} 以上。")

    train(args)

    metrics: dict = {}
    if not args.resume:
        metrics = evaluate(args, names)

    result_path = write_result_json(args, data, names, metrics)

    run_dir = Path(args.project) / args.name
    best = run_dir / "weights" / "best.pt"

    # Qt 协议收尾：界面据此把进度条拉满、标"训练完成"、触发入库
    qt_emit("done", {
        "best": str(best) if best.is_file() else "",
        "final_mAP50": float(metrics.get("map50", 0.0) or 0.0),
        "final_mAP50-95": float(metrics.get("map", 0.0) or 0.0),
        "save_dir": str(run_dir),
    })
    print("\n" + "=" * 60)
    print(f"[完成] 训练输出目录 : {run_dir}")
    if best.is_file():
        print(f"       best 权重     : {best}")
    if result_path:
        print(f"       结果 JSON     : {result_path}")
        print("       （Qt 端可读这个文件，或从输出里抓 TRAIN_RESULT_JSON= 那一行，"
              "直接入库）")
    if best.is_file():
        print("\n下一步：拿这个权重去批量自动打标：")
        print(f'  python tools/auto_label.py --weights "{best}" '
              f'--source dataset_for_labeling --out work/pseudo '
              f'--skip-labeled-dir work/seed/labels '
              f'--expect-names fresh rotten')
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
