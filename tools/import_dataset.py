#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
import_dataset.py —— 把一份已去重的图片工作区登记进 SQLite，让界面一打开就有数据。

为什么要单独写这个脚本，而不是只靠 Qt 端的「导入图片」按钮：
    1) 首启动的库是空的，首页五张数字卡片全是 0，演示时看不出东西；
    2) 6004 张图用 Qt 的 QProgressDialog 走一遍要几分钟，还要开着窗口；
    3) 课程验收前需要一份可复现的「库怎么来的」证据链 —— 本脚本就是那条链。

它读的是 dataset_for_labeling/manifest.csv（prepare_labeling_workspace.py 的产物）：
    new_name, group, fruit, state, source_split, source_class, size_bytes, sha256, source_path
没有 manifest.csv 时退化为扫目录，从文件名 <fruit>_<state>_<序号>.png 推类别。

写库范围（严格对齐 app/db/schema.sql）：
    user           复用 admin，可选再造一个上传者
    dataset        1 行，带 nc / image_count
    dataset_class  nc 行，class_id 从 0 连续 —— buildDataYaml() 会校验这一点
    import_batch   1 行，记录扫描数/导入数/去重数
    image          N 行，含 sha256、字节数、宽高、split、uploader_id

**不写 bbox**：这批图目前 0 条标注（summary.txt 也确认过）。空框是有意义的
初始状态，首页的「标注进度」就该显示 0%，不要为了好看塞假框。

用法：
    # 建库 + 导入（默认 2 类 fresh/rotten）
    python tools/import_dataset.py

    # 想按 4 类（apple_fresh / apple_rotten / okra_fresh / okra_rotten）建库
    python tools/import_dataset.py --class-by group --dataset-name 果蔬四分类

    # 已经有库，只补图片，不重建
    python tools/import_dataset.py --keep

    # 只看会写什么，不动库
    python tools/import_dataset.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import struct
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = PROJECT_ROOT / "app" / "db" / "schema.sql"
DEFAULT_ROOT = PROJECT_ROOT / "dataset_for_labeling"
DEFAULT_DB = PROJECT_ROOT / "work" / "qtproject.db"

# 类别配色沿用 schema 里的默认色系，保证 DatasetPage 和图表配色一致
CLASS_COLORS = ["#378ADD", "#E8574A", "#3FA45B", "#C08A2E"]

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


# =============================================================================
#  图片尺寸：直接读文件头，不依赖 PIL / cv2（6000 次 cv2.imread 要几十秒）
# =============================================================================
def read_image_size(path: Path) -> tuple[int, int]:
    """返回 (width, height)；认不出来就返回 (0, 0)，交给上层当未知处理。"""
    try:
        with open(path, "rb") as f:
            head = f.read(26)
            if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
                w, h = struct.unpack(">II", head[16:24])
                return int(w), int(h)
            if head[:2] == b"\xff\xd8":  # JPEG：扫 SOFn 段
                f.seek(2)
                while True:
                    marker = f.read(2)
                    if len(marker) < 2 or marker[0] != 0xFF:
                        return 0, 0
                    if marker[1] in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                                     0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                        f.read(3)
                        h, w = struct.unpack(">HH", f.read(4))
                        return int(w), int(h)
                    seg_len = struct.unpack(">H", f.read(2))[0]
                    f.seek(seg_len - 2, 1)
            if head[:2] == b"BM":  # BMP
                f.seek(18)
                w, h = struct.unpack("<ii", f.read(8))
                return abs(int(w)), abs(int(h))
    except OSError:
        pass
    return 0, 0


# =============================================================================
#  读取清单
# =============================================================================
def load_manifest(root: Path) -> tuple[list[dict], str]:
    """返回 (记录列表, 来源说明)。每条至少有 file_name / group / split / size / sha256。"""
    manifest = root / "manifest.csv"
    records: list[dict] = []
    if manifest.exists():
        with open(manifest, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                name = (row.get("new_name") or "").strip()
                if not name:
                    continue
                records.append({
                    "file_name": name,
                    "group": (row.get("group") or "").strip(),
                    "fruit": (row.get("fruit") or "").strip(),
                    "state": (row.get("state") or "").strip(),
                    "split": (row.get("source_split") or "").strip(),
                    "size_bytes": _to_int(row.get("size_bytes")),
                    "sha256": (row.get("sha256") or "").strip(),
                })
        return records, f"manifest.csv（{manifest.name}）"

    # 退化路径：扫目录 + 解析文件名
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        stem = p.stem
        parts = stem.rsplit("_", 1)
        base = parts[0] if len(parts) == 2 and parts[1].isdigit() else stem
        state = base.rsplit("_", 1)[-1] if "_" in base else ""
        fruit = base.rsplit("_", 1)[0] if "_" in base else base
        records.append({
            "file_name": p.name,
            "group": base,
            "fruit": fruit,
            "state": state,
            "split": "",
            "size_bytes": p.stat().st_size,
            "sha256": "",
        })
    return records, "目录扫描（无 manifest.csv，sha256 留空）"


def _to_int(value) -> int:
    try:
        return int(str(value).strip() or 0)
    except (TypeError, ValueError):
        return 0


def split_to_enum(raw: str) -> str:
    """manifest 的 source_split 是 Train/Test 这种人类写法，库里只收小写枚举。"""
    v = (raw or "").strip().lower()
    if v in ("train", "training"):
        return "train"
    if v in ("test", "testing"):
        return "test"
    if v in ("val", "valid", "validation"):
        return "val"
    return "none"


def class_key(record: dict, mode: str) -> str:
    if mode == "group":
        return record["group"] or record["file_name"].rsplit("_", 1)[0]
    # mode == "state"：fresh / rotten 两类
    state = record["state"].strip().lower()
    if state in ("fresh", "rotten"):
        return state
    # manifest 缺 state 字段时退化为从 group 尾巴猜
    tail = record["group"].rsplit("_", 1)[-1].lower()
    return tail if tail else "unknown"


# =============================================================================
#  库操作
# =============================================================================
def open_db(db_path: Path, recreate: bool) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if recreate and db_path.exists():
        db_path.unlink()
        print(f"  已删除旧库 {db_path}")

    if not db_path.exists():
        if not SCHEMA_PATH.exists():
            sys.exit(f"[错误] 找不到 {SCHEMA_PATH}")
        conn = sqlite3.connect(db_path)
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.commit()
        print(f"  已按 schema.sql 建库 {db_path}")
    else:
        conn = sqlite3.connect(db_path)
        print(f"  复用已有库 {db_path}")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def ensure_user(conn: sqlite3.Connection, username: str, display: str, role: str, dept: str) -> int:
    conn.execute(
        "INSERT OR IGNORE INTO user (username, display_name, role, department) VALUES (?,?,?,?)",
        (username, display, role, dept),
    )
    row = conn.execute("SELECT id FROM user WHERE username = ?", (username,)).fetchone()
    return int(row[0])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="把图片工作区登记进 SQLite（纯 stdlib，不需要 torch/ultralytics）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="图片工作区目录")
    ap.add_argument("--db", default=str(DEFAULT_DB), help="目标数据库文件")
    ap.add_argument("--dataset-name", default="果蔬新鲜度检测", help="数据集名（库内唯一）")
    ap.add_argument("--class-by", choices=["state", "group"], default="state",
                    help="state=fresh/rotten 两类（默认，与 nc:2 一致）；group=按原目录四类")
    ap.add_argument("--uploader", default="uploader", help="图片归属的上传者用户名")
    ap.add_argument("--keep", action="store_true", help="库已存在时保留，只补缺失的图片")
    ap.add_argument("--limit", type=int, default=0, help="只导入前 N 张（调试用，0=全部）")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写库")
    args = ap.parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        sys.exit(f"[错误] 图片目录不存在：{root}")
    db_path = Path(args.db).expanduser().resolve()

    t0 = time.time()
    records, source = load_manifest(root)
    if args.limit > 0:
        records = records[: args.limit]
    if not records:
        sys.exit(f"[错误] {root} 里没有可用图片记录")
    print(f"清单来源：{source}，共 {len(records)} 条")

    # ---- 类别表：先定 class_id，务必从 0 连续，否则 buildDataYaml() 会拒绝 ----
    keys: list[str] = []
    for r in records:
        k = class_key(r, args.class_by)
        if k not in keys:
            keys.append(k)
    keys.sort()
    print(f"类别（{len(keys)}）：" + ", ".join(f"{i}={k}" for i, k in enumerate(keys)))

    # ---- 组批次统计 ----
    by_group: dict[str, int] = {}
    split_count: dict[str, int] = {}
    for r in records:
        by_group[r["group"]] = by_group.get(r["group"], 0) + 1
        s = split_to_enum(r["split"])
        split_count[s] = split_count.get(s, 0) + 1

    print("分组：" + ", ".join(f"{k}={v}" for k, v in sorted(by_group.items())))
    print("来源划分：" + ", ".join(f"{k}={v}" for k, v in sorted(split_count.items())))

    if args.dry_run:
        print("\n--dry-run：以上为将要写入的内容，未改动数据库")
        return 0

    conn = open_db(db_path, recreate=not args.keep)
    admin_id = ensure_user(conn, "admin", "管理员", "admin", "算法组")
    uploader_id = ensure_user(conn, args.uploader, "数据集上传者", "uploader", "数据组")

    with conn:
        # dataset：已存在就复用 id，避免 UNIQUE(name) 冲突
        row = conn.execute("SELECT id FROM dataset WHERE name = ?", (args.dataset_name,)).fetchone()
        if row:
            dataset_id = int(row[0])
            conn.execute(
                "UPDATE dataset SET root_path=?, nc=?, updated_at=datetime('now','localtime') WHERE id=?",
                (root.as_posix(), len(keys), dataset_id),
            )
            print(f"复用数据集 id={dataset_id}")
        else:
            cur = conn.execute(
                "INSERT INTO dataset (name, description, root_path, nc, split_config, status, owner_id)"
                " VALUES (?,?,?,?,?,'labeling',?)",
                (args.dataset_name, "由 import_dataset.py 从 dataset_for_labeling 登记",
                 root.as_posix(), len(keys),
                 '{"source":"manifest.csv","class_by":"%s"}' % args.class_by, admin_id),
            )
            dataset_id = int(cur.lastrowid)
            print(f"新建数据集 id={dataset_id}")

        for class_id, name in enumerate(keys):
            conn.execute(
                "INSERT OR IGNORE INTO dataset_class (dataset_id, class_id, name, color) VALUES (?,?,?,?)",
                (dataset_id, class_id, name, CLASS_COLORS[class_id % len(CLASS_COLORS)]),
            )
        class_map = {
            r[0]: int(r[1])
            for r in conn.execute(
                "SELECT name, class_id FROM dataset_class WHERE dataset_id = ?", (dataset_id,))
        }

        # import_batch：扫描数=清单条数，去重数从 summary.txt 的原始数推不出来，
        # 但 manifest 只保留了去重后的行，所以 dup 记 0 并在 note 里写明口径
        cur = conn.execute(
            "INSERT INTO import_batch (dataset_id, uploader_id, source_dir, scanned_count,"
            " imported_count, dup_count, mode, status, finished_at, note)"
            " VALUES (?,?,?,?,?,0,'link','done',datetime('now','localtime'),?)",
            (dataset_id, uploader_id, root.as_posix(), len(records), 0,
             "来源 %s；manifest 已去重，故 dup_count 记 0" % source),
        )
        batch_id = int(cur.lastrowid)

        # image：逐条写，同时读出宽高与真实字节数（manifest 的 size_bytes 可信，
        # 但仍以磁盘为准，避免 manifest 与文件不同步时数字对不上）
        inserted = skipped = missing = 0
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        for i, r in enumerate(records, 1):
            path = root / r["file_name"]
            if not path.exists():
                missing += 1
                continue
            exists = conn.execute(
                "SELECT 1 FROM image WHERE dataset_id = ? AND file_name = ?",
                (dataset_id, r["file_name"]),
            ).fetchone()
            if exists:
                skipped += 1
                continue

            w, h = read_image_size(path)
            size = path.stat().st_size
            cls = class_key(r, args.class_by)
            if cls not in class_map:
                # 类别名里混进了没进 keys 的脏值，跳过而不是硬塞成 0
                skipped += 1
                continue
            conn.execute(
                "INSERT INTO image (dataset_id, import_batch_id, uploader_id, file_path, file_name,"
                " width, height, file_size, sha256, split, label_source, label_status, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,'none','pending',?,?)",
                (dataset_id, batch_id, uploader_id, path.as_posix(), r["file_name"],
                 w, h, size, r["sha256"], split_to_enum(r["split"]), now, now),
            )
            inserted += 1
            if i % 500 == 0:
                print(f"  ... 已处理 {i}/{len(records)}")

        conn.execute(
            "UPDATE import_batch SET imported_count = ? WHERE id = ?", (inserted, batch_id))
        if inserted == 0:
            # 幂等重跑：一张都没新增，这批就不该留下一条 imported_count=0 的空记录，
            # 否则「这批图谁传的」统计里会多出一堆假的批次
            conn.execute("DELETE FROM import_batch WHERE id = ?", (batch_id,))
            batch_id = 0

        # dataset 计数：与 image 表实际行数对齐，不信任入参
        total = conn.execute(
            "SELECT COUNT(*) FROM image WHERE dataset_id = ?", (dataset_id,)).fetchone()[0]
        labeled = conn.execute(
            "SELECT COUNT(*) FROM image WHERE dataset_id = ? AND label_status IN ('pseudo','reviewed')",
            (dataset_id,)).fetchone()[0]
        conn.execute(
            "UPDATE dataset SET image_count=?, labeled_count=?, updated_at=datetime('now','localtime')"
            " WHERE id=?", (total, labeled, dataset_id))
        # current_dataset_id 是 Qt 端 AppContext::setCurrentDataset() 写的键，
        # default_dataset_id 是 schema 里的键。两个都写，界面无论先读哪个都能开箱有数据。
        conn.execute(
            "INSERT OR REPLACE INTO app_setting (key, value, updated_at)"
            " VALUES ('current_dataset_id', ?, datetime('now','localtime'))", (str(dataset_id),))
        conn.execute(
            "INSERT OR REPLACE INTO app_setting (key, value, updated_at)"
            " VALUES ('default_dataset_id', ?, datetime('now','localtime'))", (str(dataset_id),))

    # ---- 收尾核对：直接查视图，证明数字是库自己算出来的 ----
    print(f"\n写入完成：新增 {inserted}，已存在跳过 {skipped}，文件缺失 {missing}")
    print(f"耗时 {time.time() - t0:.1f}s")
    for name in ("v_dataset_progress", "v_class_distribution"):
        try:
            rows = conn.execute(f"SELECT * FROM {name}").fetchall()
            cols = [d[0] for d in conn.execute(f"SELECT * FROM {name} LIMIT 0").description]
            print(f"\n{name}（{len(rows)} 行）")
            print("  " + " | ".join(cols))
            for r in rows[:6]:
                print("  " + " | ".join(str(v) for v in r))
        except sqlite3.Error as exc:
            print(f"[警告] 查询 {name} 失败：{exc}")

    conn.close()
    print(f"\n数据库：{db_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
