#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_app.py —— 没有 Qt 环境时能做的最强静态检查。

本机没装 Qt / ONNX Runtime，C++ 无法编译，所以这个脚本不假装能验证编译，
它只覆盖那些"编译一次就能发现、但没环境时容易漏掉"的问题：

  1. #include "x.h" 是否真的存在（相对 ui/ db/ infer/ 三个搜索路径）
  2. 花括号 / 圆括号是否配平（字符串里的括号不算）
  3. Q_OBJECT 的类，头文件里声明的方法是否都有 .cpp 定义
  4. 代码区是否混入全角标点（中文注释不算，字符串里算警告）
  5. SQL 常量里的列名是否都在 schema.sql 里存在（沿用 check_schema 的思路）
  6. Python 脚本能否 ast.parse，且 C++ 期待的 JSON 协议键名与脚本一致

用法：
    python tools/check_app.py            # 只报告问题
    python tools/check_app.py -v         # 打印每个文件的检查结果

退出码：0 全过；1 有问题。
"""

from __future__ import annotations

import argparse
import ast
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
SEARCH_DIRS = [APP / "ui", APP / "db", APP / "infer"]

FULLWIDTH = "，；：（）【】｛｝＝＋　“”‘’"

problems: list[str] = []


def strip_comments_and_strings(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r'"(?:[^"\\]|\\.)*"', '""', text)
    text = re.sub(r"'(?:[^'\\]|\\.)*'", "''", text)
    return text


def check_includes(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for m in re.finditer(r'#include\s+"([^"]+)"', text):
        name = m.group(1)
        if not any((d / name).is_file() for d in SEARCH_DIRS):
            problems.append(f"{path.relative_to(ROOT)}: 找不到本地头文件 {name}")


def check_balance(path: Path) -> None:
    code = strip_comments_and_strings(path.read_text(encoding="utf-8"))
    for open_ch, close_ch, label in (("{", "}", "花括号"), ("(", ")", "圆括号")):
        if code.count(open_ch) != code.count(close_ch):
            problems.append(
                f"{path.relative_to(ROOT)}: {label}不平衡 "
                f"{code.count(open_ch)} vs {code.count(close_ch)}")


def check_fullwidth(path: Path) -> None:
    raw = path.read_text(encoding="utf-8")
    in_block_comment = False
    for ln, line in enumerate(raw.splitlines(), 1):
        stripped = line.strip()
        if in_block_comment:
            if "*/" in stripped:
                in_block_comment = False
            continue
        if stripped.startswith("/*"):
            if "*/" not in stripped:
                in_block_comment = True
            continue
        if stripped.startswith("//"):
            continue
        # 去掉字符串与注释后检查代码部分
        code = re.sub(r'"(?:[^"\\]|\\.)*"', '""', stripped)
        code = re.sub(r"//.*$", "", code)
        hits = [c for c in code if c in FULLWIDTH]
        if hits:
            problems.append(
                f"{path.relative_to(ROOT)}:{ln}: 代码里有全角字符 {hits} -> {stripped[:70]}")


def check_decl_vs_impl(header: Path) -> None:
    cpp = header.with_suffix(".cpp")
    if not cpp.is_file():
        return
    htext = header.read_text(encoding="utf-8")
    ctext = cpp.read_text(encoding="utf-8")
    if "Q_OBJECT" not in htext:
        return

    cls = None
    m = re.search(r"class\s+(\w+)\s*:\s*public", htext)
    if m:
        cls = m.group(1)
    if not cls:
        return

    # 先去掉注释，避免注释里的示例代码（如 connect(&job, ...)）被当成声明
    htext = strip_comments_and_strings(htext)

    # signals 由 moc 生成，不要求 .cpp 里有实现
    htext_no_signals = re.sub(r"\bsignals\s*:(.*?)(?=\b(?:public|private|protected)\s*:)",
                              "", htext, flags=re.S)

    # 只检查形如 "void foo(...);" 的声明，跳过带 { 的内联函数和返回类型里的括号
    decls = re.findall(r"^\s*(?:static\s+)?(?:virtual\s+)?[\w:<>,*&\s]+?\b(\w+)\s*\([^;{]*\)\s*(?:const)?\s*;",
                       htext_no_signals, flags=re.M)
    skip = {"if", "for", "while", "switch", "return", "Q_OBJECT", "signals", "slots"}
    for name in sorted(set(decls)):
        if name in skip:
            continue
        if f"{cls}::{name}(" not in ctext:
            problems.append(f"{header.name}: 声明了 {cls}::{name}() 但没有实现")


def check_python() -> None:
    for py in sorted((ROOT / "tools").glob("*.py")):
        src = py.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            problems.append(f"tools/{py.name}: 语法错误 第{exc.lineno}行 {exc.msg}")
            continue
        if py.name == "train_yolo.py":
            names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
            if "qt_emit" not in names or "attach_qt_callbacks" not in names:
                problems.append("tools/train_yolo.py: 缺少 qt_emit / attach_qt_callbacks")
            if "--qt-json" not in src:
                problems.append("tools/train_yolo.py: 没有 --qt-json 参数")


def check_json_protocol() -> None:
    """C++ 训练页解析的键名，Python 必须真的发出来。"""
    py = (ROOT / "tools" / "train_yolo.py").read_text(encoding="utf-8")
    cpp = (APP / "ui" / "TrainPage.cpp").read_text(encoding="utf-8")

    needed_py = ['"epoch"', '"total"', '"loss"', '"mAP50"', '"mAP50-95"']
    needed_cpp = ['"epoch"', '"total"', '"loss"', '"mAP50"', '"mAP50-95"']
    for key in needed_py:
        if key not in py:
            problems.append(f"train_yolo.py: qt_emit progress 里缺少 {key}")
    for key in needed_cpp:
        if key not in cpp:
            problems.append(f"TrainPage.cpp: handleProgress 里缺少 {key}")


def check_sql_columns() -> None:
    schema = (APP / "db" / "schema.sql").read_text(encoding="utf-8")
    con = sqlite3.connect(":memory:")
    con.executescript(schema)

    # 常量名在不同 Repo 里会重名（kCols 在 UserRepo 指 user，在 InferRepo 指 infer_task），
    # 所以按文件映射，不能只按常量名。
    mapping = {
        "UserRepo.cpp": {"kCols": "user"},
        "ImageRepo.cpp": {"kImageCols": "image", "kBboxCols": "bbox"},
        "TrainRepo.cpp": {"kRunCols": "train_run", "kModelCols": "model",
                          "kQuantCols": "quantize_record"},
        "InferRepo.cpp": {"kTaskCols": "infer_task", "kResultCols": "detection_result"},
        "StatRepo.cpp": {"kProgressCols": "v_dataset_progress"},
    }
    for cpp in sorted((APP / "db").glob("*.cpp")):
        text = cpp.read_text(encoding="utf-8")
        for const, table in mapping.get(cpp.name, {}).items():
            for m in re.finditer(rf'{const}\s*=\s*((?:"(?:[^"\\]|\\.)*"\s*)+);', text):
                cols = [c.strip() for c in
                        "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))).split(",")
                        if c.strip()]
                real = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
                missing = [c for c in cols if c not in real]
                if missing:
                    problems.append(f"db/{cpp.name}: {const} 里的列在 {table} 不存在 -> {missing}")


def check_cmake_sources() -> None:
    """CMake 里列的源文件必须都真实存在，磁盘上的 .cpp 也不能漏列（否则链接时才报错）。"""
    cmake = (APP / "CMakeLists.txt").read_text(encoding="utf-8")
    m = re.search(r"set\(APP_SOURCES(.*?)\n\)", cmake, re.S)
    if not m:
        problems.append("app/CMakeLists.txt: 找不到 APP_SOURCES 列表")
        return
    block = m.group(1)
    listed = [tok for tok in block.split() if tok.endswith((".cpp", ".h", ".qrc"))]

    for rel in listed:
        if not (APP / rel).is_file():
            problems.append(f"app/CMakeLists.txt: 列了不存在的文件 {rel}")

    on_disk = set()
    for sub in ("ui", "db", "infer"):
        for f in (APP / sub).glob("*.cpp"):
            on_disk.add(f"{sub}/{f.name}")
    missing = sorted(f for f in on_disk if f not in listed)
    if missing:
        problems.append(f"app/CMakeLists.txt: 漏列源文件 {missing}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    sources = (sorted((APP / "ui").glob("*.cpp")) + sorted((APP / "ui").glob("*.h"))
               + sorted((APP / "infer").glob("*.cpp")) + sorted((APP / "infer").glob("*.h")))
    for path in sources:
        before = len(problems)
        check_includes(path)
        check_balance(path)
        check_fullwidth(path)
        if path.suffix == ".h":
            check_decl_vs_impl(path)
        if args.verbose:
            state = "OK" if len(problems) == before else "问题"
            print(f"  {path.relative_to(ROOT)}: {state}")

    check_python()
    check_json_protocol()
    check_sql_columns()
    check_cmake_sources()

    print(f"\n检查了 {len(sources)} 个 C++ 文件 + tools/*.py + schema.sql")
    if problems:
        print(f"发现 {len(problems)} 个问题：")
        for p in problems:
            print("  -", p)
        return 1
    print("未发现问题（注意：这不等于能编译，只是静态一致性检查）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
