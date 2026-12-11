#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_schema.py —— 数据库结构自检（不依赖 Qt，只用标准库 sqlite3）

用途：改完 app/db/schema.sql 之后跑一遍，确认：
  1. 所有表和视图都能建起来（语法、外键指向、依赖顺序）
  2. 六个统计视图在有数据时能返回正确结果
  3. 三条关键约束真的生效：
       - bbox 的 (dataset_id, class_id) 复合外键挡住「跨数据集串类别」
       - model 的部分唯一索引挡住「同时部署两个模型」
       - 删除 dataset 时级联清空 image / bbox
用法：
    python tools/check_schema.py
    python tools/check_schema.py --sql app/db/schema.sql -v
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SQL = ROOT / "app" / "db" / "schema.sql"

EXPECTED_TABLES = {
    "user", "app_setting", "dataset", "dataset_class", "import_batch", "image",
    "bbox", "train_run", "train_epoch", "model", "quantize_record",
    "infer_task", "detection_result", "daily_stat", "operation_log",
}
EXPECTED_VIEWS = {
    "v_dataset_progress", "v_class_distribution", "v_labeler_workload",
    "v_train_compare", "v_detect_summary", "v_detect_class_summary",
}

failures: list[str] = []
verbose = False


def check(cond: bool, msg: str) -> None:
    if cond:
        if verbose:
            print(f"  [ok]   {msg}")
    else:
        failures.append(msg)
        print(f"  [FAIL] {msg}")


def table_names(con: sqlite3.Connection, kind: str) -> set[str]:
    rows = con.execute(
        "SELECT name FROM sqlite_master WHERE type = ? AND name NOT LIKE 'sqlite_%'",
        (kind,),
    ).fetchall()
    return {r[0] for r in rows}


def seed(con: sqlite3.Connection) -> None:
    """灌一套最小但完整的数据：2 个数据集、2 类、3 图、5 框、1 次训练、2 个模型。"""
    cur = con.cursor()
    cur.execute(
        "INSERT INTO user (username, display_name, role, department) VALUES (?,?,?,?)",
        ("zhang", "张三", "annotator", "算法组"),
    )
    anno_id = cur.lastrowid
    cur.execute(
        "INSERT INTO user (username, display_name, role, department) VALUES (?,?,?,?)",
        ("li", "李四", "uploader", "数据组"),
    )
    up_id = cur.lastrowid

    cur.execute(
        "INSERT INTO dataset (name, root_path, nc, status, owner_id) VALUES (?,?,?,?,?)",
        ("fruit_2cls", "D:/projects/QTproject/dataset_for_labeling", 2, "labeling", up_id),
    )
    ds_id = cur.lastrowid
    for cid, cname in [(0, "fresh"), (1, "rotten")]:
        cur.execute(
            "INSERT INTO dataset_class (dataset_id, class_id, name) VALUES (?,?,?)",
            (ds_id, cid, cname),
        )

    cur.execute(
        "INSERT INTO import_batch (dataset_id, uploader_id, source_dir, scanned_count,"
        " imported_count, dup_count, mode, status) VALUES (?,?,?,?,?,?,?,?)",
        (ds_id, up_id, "archive/dataset/Train", 9018, 6004, 3014, "copy", "done"),
    )
    batch_id = cur.lastrowid

    imgs = [
        ("okra_fresh_0001.png", 640, 480, "pending", "none", 0),
        ("okra_rotten_0002.png", 800, 600, "reviewed", "manual", 2),
        ("apple_fresh_0003.png", 640, 640, "pseudo", "auto", 1),
    ]
    img_ids = []
    for name, w, h, status, src, nbox in imgs:
        cur.execute(
            "INSERT INTO image (dataset_id, import_batch_id, uploader_id, file_path,"
            " file_name, width, height, sha256, split, label_source, label_status,"
            " box_count, labeler_id, label_seconds) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ds_id, batch_id, up_id, "images/" + name, name, w, h, "hash_" + name,
             "train", src, status, nbox, anno_id if status == "reviewed" else None,
             95 if status == "reviewed" else 0),
        )
        img_ids.append(cur.lastrowid)

    boxes = [
        (img_ids[1], ds_id, 1, 0.50, 0.50, 0.30, 0.40, None, "manual", 1),
        (img_ids[1], ds_id, 1, 0.20, 0.25, 0.10, 0.12, None, "manual", 1),
        (img_ids[2], ds_id, 0, 0.45, 0.40, 0.35, 0.30, 0.83, "auto", 0),
    ]
    for b in boxes:
        cur.execute(
            "INSERT INTO bbox (image_id, dataset_id, class_id, x_center, y_center,"
            " w, h, conf, source, is_verified, created_by) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            b + (anno_id,),
        )

    cur.execute(
        "INSERT INTO train_run (name, dataset_id, epochs, status, mAP50, mAP50_95,"
        " precision, recall, duration_s, created_by) VALUES (?,?,?,?,?,?,?,?,?,?)",
        ("final", ds_id, 150, "done", 0.812, 0.517, 0.79, 0.74, 1830.5, anno_id),
    )
    run_id = cur.lastrowid
    for ep in range(1, 4):
        cur.execute(
            "INSERT INTO train_epoch (run_id, epoch, box_loss, cls_loss, dfl_loss,"
            " precision, recall, mAP50, mAP50_95, lr) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (run_id, ep, 1.2 - ep * 0.1, 0.9 - ep * 0.1, 1.1 - ep * 0.05,
             0.7 + ep * 0.03, 0.65 + ep * 0.03, 0.7 + ep * 0.04, 0.4 + ep * 0.04, 0.001),
        )

    cur.execute(
        "INSERT INTO model (train_run_id, name, format, file_path, size_bytes, nc,"
        " class_names_json, is_deployed) VALUES (?,?,?,?,?,?,?,?)",
        (run_id, "final", "onnx", "work/deploy/best.onnx", 10741396, 2,
         '{"0":"fresh","1":"rotten"}', 0),
    )
    fp32_id = cur.lastrowid
    cur.execute(
        "INSERT INTO model (train_run_id, name, format, file_path, size_bytes, nc,"
        " class_names_json, is_deployed) VALUES (?,?,?,?,?,?,?,?)",
        (run_id, "final", "onnx_int8", "work/deploy/best_int8.onnx", 3238006, 2,
         '{"0":"fresh","1":"rotten"}', 1),
    )
    int8_id = cur.lastrowid

    cur.execute(
        "INSERT INTO quantize_record (source_model_id, target_model_id, method, opset,"
        " calib_count, calib_source, quant_seconds, fp32_size, int8_size,"
        " size_reduction_pct, fp32_ms, int8_ms, fps_fp32, fps_int8, speedup)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (fp32_id, int8_id, "static", 17, 200, "work/final_yolo", 80.0,
         10741396, 3238006, 69.9, 217.75, 150.44, 4.6, 6.6, 1.45),
    )

    cur.execute(
        "INSERT INTO infer_task (task_type, model_id, source_path, status, duration_ms,"
        " image_count, total_objects, avg_conf, created_by) VALUES (?,?,?,?,?,?,?,?,?)",
        ("batch", int8_id, "dataset_for_labeling", "done", 900000, 6004, 12008, 0.78, up_id),
    )
    task_id = cur.lastrowid
    dets = [
        (task_id, img_ids[0], "images/okra_fresh_0001.png", 0, "fresh", 0.91, 100, 80, 300, 320),
        (task_id, img_ids[0], "images/okra_fresh_0001.png", 1, "rotten", 0.66, 320, 90, 420, 260),
        (task_id, img_ids[2], "images/apple_fresh_0003.png", 0, "fresh", 0.88, 200, 150, 480, 500),
    ]
    for d in dets:
        cur.execute(
            "INSERT INTO detection_result (task_id, image_id, image_path, class_id,"
            " class_name, conf, x1, y1, x2, y2) VALUES (?,?,?,?,?,?,?,?,?,?)", d,
        )

    cur.execute(
        "INSERT INTO daily_stat (stat_date, images_uploaded, images_labeled, boxes_created,"
        " infer_images, objects_detected, fresh_count, rotten_count, train_run_count)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        ("2026-12-04", 6004, 1, 3, 6004, 12008, 9000, 3008, 1),
    )
    con.commit()


def main() -> int:
    global verbose
    ap = argparse.ArgumentParser(description="校验 schema.sql 是否可建、视图与约束是否生效")
    ap.add_argument("--sql", type=Path, default=DEFAULT_SQL)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    verbose = args.verbose

    if not args.sql.is_file():
        print(f"找不到 {args.sql}")
        return 2

    print(f"schema: {args.sql}")
    con = sqlite3.connect(":memory:")
    con.execute("PRAGMA foreign_keys = ON")

    print("\n[1] 建表与建视图")
    try:
        con.executescript(args.sql.read_text(encoding="utf-8"))
    except sqlite3.Error as e:
        print(f"  [FAIL] 执行 schema 出错：{e}")
        return 1

    tables = table_names(con, "table")
    views = table_names(con, "view")
    missing_t = EXPECTED_TABLES - tables
    missing_v = EXPECTED_VIEWS - views
    check(not missing_t, f"15 张表齐全（缺：{sorted(missing_t)}）" if missing_t else "15 张表齐全")
    check(not missing_v, f"6 个视图齐全（缺：{sorted(missing_v)}）" if missing_v else "6 个视图齐全")
    check(con.execute("PRAGMA user_version").fetchone()[0] == 1, "user_version = 1")
    check(con.execute("SELECT COUNT(*) FROM user WHERE role='admin'").fetchone()[0] >= 1,
          "默认 admin 用户已插入")

    print("\n[2] 灌入样例数据")
    try:
        seed(con)
        check(True, "样例数据写入成功")
    except sqlite3.Error as e:
        check(False, f"样例数据写入失败：{e}")
        return 1

    print("\n[3] 统计视图返回值")
    con.row_factory = sqlite3.Row
    r = con.execute("SELECT * FROM v_dataset_progress").fetchone()
    check(r["total_images"] == 3, f"v_dataset_progress 总图数 = 3（实际 {r['total_images']}）")
    check(r["labeled_images"] == 2, f"v_dataset_progress 已标注 = 2（实际 {r['labeled_images']}）")
    check(r["progress_pct"] == 66.7, f"v_dataset_progress 进度 = 66.7%（实际 {r['progress_pct']}）")

    rows = con.execute(
        "SELECT class_name, box_count FROM v_class_distribution ORDER BY class_id"
    ).fetchall()
    check(len(rows) == 2, "v_class_distribution 返回 2 个类别（含 0 框的类）")
    check(rows[0]["box_count"] == 1 and rows[1]["box_count"] == 2,
          f"v_class_distribution 框数 fresh=1/rotten=2（实际 {rows[0]['box_count']}/{rows[1]['box_count']}）")

    w = con.execute(
        "SELECT * FROM v_labeler_workload WHERE display_name='张三'"
    ).fetchone()
    check(w is not None and w["labeled_images"] == 1,
          f"v_labeler_workload 张三标注 1 图（实际 {w['labeled_images'] if w else 'NULL'}）")
    check(w is not None and w["boxes_created"] == 3,
          f"v_labeler_workload 张三画 3 框（实际 {w['boxes_created'] if w else 'NULL'}）")
    check(w is not None and w["avg_seconds_per_image"] == 95.0,
          f"v_labeler_workload 平均 95 秒/图（实际 {w['avg_seconds_per_image'] if w else 'NULL'}）")

    t = con.execute("SELECT * FROM v_train_compare").fetchone()
    check(t["recorded_epochs"] == 3, f"v_train_compare 记录 3 个 epoch（实际 {t['recorded_epochs']}）")

    d = con.execute("SELECT * FROM v_detect_summary").fetchone()
    check(d["objects"] == 3, f"v_detect_summary 目标数 = 3（实际 {d['objects']}）")
    check(d["fresh_count"] == 2 and d["rotten_count"] == 1,
          f"v_detect_summary fresh=2/rotten=1（实际 {d['fresh_count']}/{d['rotten_count']}）")

    print("\n[4] 关键约束")

    # 4.1 跨数据集串类别必须被拦住
    con.execute(
        "INSERT INTO dataset (name, root_path, nc, status) VALUES ('other', 'D:/x', 4, 'raw')"
    )
    other_id = con.execute("SELECT id FROM dataset WHERE name='other'").fetchone()["id"]
    con.commit()
    blocked = False
    try:
        con.execute(
            "INSERT INTO bbox (image_id, dataset_id, class_id, x_center, y_center, w, h)"
            " VALUES (?,?,?,?,?,?,?)",
            (1, other_id, 0, 0.5, 0.5, 0.2, 0.2),
        )
        con.commit()
    except sqlite3.IntegrityError:
        blocked = True
        con.rollback()
    check(blocked, "bbox 复合外键拦住了不属于该数据集的 class_id")

    # 4.2 部署模型唯一
    blocked = False
    try:
        con.execute(
            "INSERT INTO model (name, format, file_path, is_deployed) VALUES ('dup','pt','a.pt',1)"
        )
        con.commit()
    except sqlite3.IntegrityError:
        blocked = True
        con.rollback()
    check(blocked, "部分唯一索引拦住了第二个 is_deployed=1 的模型")

    # 4.3 级联删除
    con.execute("DELETE FROM dataset WHERE id = 1")
    con.commit()
    check(con.execute("SELECT COUNT(*) FROM image").fetchone()[0] == 0,
          "删除 dataset 级联清空 image")
    check(con.execute("SELECT COUNT(*) FROM bbox").fetchone()[0] == 0,
          "删除 dataset 级联清空 bbox")
    check(con.execute("SELECT COUNT(*) FROM train_run WHERE dataset_id IS NULL").fetchone()[0] == 1,
          "删除 dataset 后 train_run 保留、外键置空（实验结果不丢）")

    print("\n[5] 结论")
    if failures:
        print(f"  失败 {len(failures)} 项：")
        for f in failures:
            print(f"    - {f}")
        return 1
    print("  全部通过。数据库结构可用。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
