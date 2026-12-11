#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
api_server.py —— C/S 部署里的服务端（只用标准库，不需要 pip 装任何东西）。

为什么是它：作业 day6 要求「单机部署 + C/S 部署」。单机版是把 exe 和 DLL 打包，
C/S 版则要有一个能被多台客户端访问的服务端。SQLite 当单机库没问题，
但两个客户端同时写同一个 .db 文件会踩锁；所以这里把访问收口到一个 HTTP 服务，
数据库仍可以是 SQLite（换 MySQL 只需改 connect()）。

接口（都返回 JSON）：

    GET  /api/health
    GET  /api/datasets
    GET  /api/datasets/<id>/progress
    GET  /api/datasets/<id>/images?status=pending&limit=50&offset=0
    GET  /api/images/<id>/boxes
    POST /api/images/<id>/boxes      {"user_id":1,"boxes":[{"class_id":0,"x":0.5,...}]}
    GET  /api/tasks?limit=20
    GET  /api/datasets/<id>/classes

启动：
    python tools/api_server.py --db work/qtproject.db --port 8765
    # 带 token 时，请求头需要 X-Auth-Token: <token>

自测：
    python tools/api_server.py --selftest      # 起临时库，跑一遍接口后退出
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "app" / "db" / "schema.sql"

DB_LOCK = threading.Lock()
DB_PATH = ROOT / "work" / "qtproject.db"
SERVER_TOKEN = ""


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def rows_to_dicts(rows) -> list[dict]:
    return [dict(r) for r in rows]


class Handler(BaseHTTPRequestHandler):
    server_version = "QTprojectAPI/1.0"

    # ------------------------------------------------------------------ 工具
    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _auth_ok(self) -> bool:
        if not SERVER_TOKEN:
            return True
        return self.headers.get("X-Auth-Token", "") == SERVER_TOKEN

    def log_message(self, fmt, *args):   # 静音默认的 stderr 日志
        return

    # ------------------------------------------------------------------ GET
    def do_GET(self):  # noqa: N802
        if not self._auth_ok():
            self._send({"ok": False, "error": "unauthorized"}, 401)
            return

        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        query = {k: v[0] for k, v in parse_qs(parsed.query).items()}

        try:
            if parts == ["api", "health"]:
                self._send({"ok": True, "db": str(DB_PATH)})
                return

            if parts == ["api", "datasets"]:
                with DB_LOCK, connect() as con:
                    rows = con.execute(
                        "SELECT id, name, status, root_path, nc, image_count, labeled_count "
                        "FROM dataset ORDER BY id").fetchall()
                self._send({"ok": True, "datasets": rows_to_dicts(rows)})
                return

            if len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "progress":
                dataset_id = int(parts[2])
                with DB_LOCK, connect() as con:
                    row = con.execute(
                        "SELECT * FROM v_dataset_progress WHERE dataset_id = ?",
                        (dataset_id,)).fetchone()
                self._send({"ok": True, "progress": dict(row) if row else None})
                return

            if len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "classes":
                dataset_id = int(parts[2])
                with DB_LOCK, connect() as con:
                    rows = con.execute(
                        "SELECT class_id, name, color FROM dataset_class "
                        "WHERE dataset_id = ? ORDER BY class_id", (dataset_id,)).fetchall()
                self._send({"ok": True, "classes": rows_to_dicts(rows)})
                return

            if len(parts) == 4 and parts[:2] == ["api", "datasets"] and parts[3] == "images":
                dataset_id = int(parts[2])
                status = query.get("status", "")
                limit = min(int(query.get("limit", 50)), 500)
                offset = int(query.get("offset", 0))
                sql = ("SELECT id, file_name, file_path, width, height, label_status, box_count "
                       "FROM image WHERE dataset_id = ?")
                args: list = [dataset_id]
                if status:
                    sql += " AND label_status = ?"
                    args.append(status)
                sql += " ORDER BY id LIMIT ? OFFSET ?"
                args += [limit, offset]
                with DB_LOCK, connect() as con:
                    rows = con.execute(sql, args).fetchall()
                self._send({"ok": True, "images": rows_to_dicts(rows)})
                return

            if len(parts) == 4 and parts[:2] == ["api", "images"] and parts[3] == "boxes":
                image_id = int(parts[2])
                with DB_LOCK, connect() as con:
                    rows = con.execute(
                        "SELECT class_id, x_center, y_center, w, h, conf, source "
                        "FROM bbox WHERE image_id = ? ORDER BY id", (image_id,)).fetchall()
                self._send({"ok": True, "boxes": rows_to_dicts(rows)})
                return

            if parts == ["api", "tasks"]:
                limit = min(int(query.get("limit", 20)), 200)
                with DB_LOCK, connect() as con:
                    rows = con.execute(
                        "SELECT id, task_type, status, image_count, total_objects, "
                        "avg_conf, started_at FROM infer_task ORDER BY id DESC LIMIT ?",
                        (limit,)).fetchall()
                self._send({"ok": True, "tasks": rows_to_dicts(rows)})
                return

            self._send({"ok": False, "error": "not found"}, 404)
        except Exception as exc:                       # 服务端不崩，返回错误
            self._send({"ok": False, "error": str(exc)}, 500)

    # ------------------------------------------------------------------ POST
    def do_POST(self):  # noqa: N802
        if not self._auth_ok():
            self._send({"ok": False, "error": "unauthorized"}, 401)
            return

        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        if not (len(parts) == 4 and parts[:2] == ["api", "images"] and parts[3] == "boxes"):
            self._send({"ok": False, "error": "not found"}, 404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            image_id = int(parts[2])
            user_id = int(payload.get("user_id", -1))
            boxes = payload.get("boxes", [])

            # 标注框来源与复核状态由客户端指定，服务端不替它决定：
            #   自动打标客户端传 source=auto / label_status=pseudo
            #   人工复核后传 source=manual / label_status=reviewed（缺省值）
            # 之前这两个值被写死成 manual/reviewed，等于把伪标注当人工结果，
            # 标记者工作量统计和「待复核」队列会全部失真。
            box_source = str(payload.get("source", "manual")).lower()
            if box_source not in ("manual", "auto"):
                box_source = "manual"
            label_status = str(payload.get("label_status", "reviewed")).lower()
            if label_status not in ("pending", "pseudo", "reviewed", "skipped"):
                label_status = "reviewed"
            is_verified = 1 if label_status == "reviewed" else 0
            # 只有复核通过才记 labeler（写谁标的）；伪标注记的是自动流程，不占人工工时
            labeler = user_id if (user_id > 0 and box_source == "manual") else None

            with DB_LOCK, connect() as con:
                row = con.execute("SELECT dataset_id FROM image WHERE id = ?",
                                  (image_id,)).fetchone()
                if row is None:
                    self._send({"ok": False, "error": "image not found"}, 404)
                    return
                dataset_id = row["dataset_id"]

                # 先做类别校验：复合外键也会拦，但报错是 "FOREIGN KEY constraint failed"，
                # 客户端看不出是哪一类不合法
                known = {r["class_id"] for r in con.execute(
                    "SELECT class_id FROM dataset_class WHERE dataset_id = ?", (dataset_id,))}
                for b in boxes:
                    if int(b["class_id"]) not in known:
                        self._send({"ok": False,
                                    "error": f"class_id {b['class_id']} 不属于数据集 {dataset_id}"}, 400)
                        return

                con.execute("DELETE FROM bbox WHERE image_id = ?", (image_id,))
                for b in boxes:
                    con.execute(
                        "INSERT INTO bbox (image_id, dataset_id, class_id, x_center, y_center, "
                        "w, h, conf, source, is_verified, created_by) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (image_id, dataset_id, int(b["class_id"]),
                         # 同时接受 x/y 与 schema 里的 x_center/y_center 两种写法
                         float(b.get("x_center", b.get("x"))),
                         float(b.get("y_center", b.get("y"))),
                         float(b["w"]), float(b["h"]),
                         None if b.get("conf") is None else float(b["conf"]),
                         box_source, is_verified, labeler))
                con.execute(
                    "UPDATE image SET box_count = ?, label_status = ?, label_source = ?, "
                    "labeler_id = COALESCE(?, labeler_id), "
                    "labeled_at = strftime('%Y-%m-%dT%H:%M:%S','now','localtime') WHERE id = ?",
                    (len(boxes), label_status, box_source, labeler, image_id))
                con.commit()

            self._send({"ok": True, "image_id": image_id, "boxes": len(boxes)})
        except Exception as exc:
            self._send({"ok": False, "error": str(exc)}, 500)


def make_server(port: int, db_path: Path) -> ThreadingHTTPServer:
    global DB_PATH
    DB_PATH = db_path
    return ThreadingHTTPServer(("0.0.0.0", port), Handler)


def selftest() -> int:
    """起一个临时库，跑一遍 GET/POST，验证服务端真的能用。"""
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="qtproject_api_")) / "selftest.db"
    con = sqlite3.connect(tmp)
    con.executescript(SCHEMA.read_text(encoding="utf-8"))
    con.execute("INSERT INTO dataset (name, root_path, nc, image_count) "
                "VALUES ('demo', 'G:/projects/QTproject/dataset_for_labeling', 2, 1)")
    con.execute("INSERT INTO dataset_class (dataset_id, class_id, name) VALUES (1, 0, 'fresh')")
    con.execute("INSERT INTO dataset_class (dataset_id, class_id, name) VALUES (1, 1, 'rotten')")
    con.execute("INSERT INTO image (dataset_id, file_path, file_name, width, height) "
                "VALUES (1, 'a.png', 'a.png', 640, 640)")
    con.commit()
    con.close()

    server = make_server(0, tmp)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    failures = 0
    try:
        def get(path: str) -> dict:
            with urllib.request.urlopen(base + path, timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))

        def post(path: str, payload: dict) -> dict:
            data = json.dumps(payload).encode()
            req = urllib.request.Request(base + path, data=data,
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                # 4xx 是预期内的（比如类别不合法），照样把响应体当结果返回，
                # 否则自测只能测成功路径
                return json.loads(exc.read().decode("utf-8"))

        health = get("/api/health")
        datasets = get("/api/datasets")
        images = get("/api/datasets/1/images?status=pending")
        posted = post("/api/images/1/boxes",
                      {"user_id": 1, "boxes": [{"class_id": 1, "x": 0.5, "y": 0.5,
                                                "w": 0.2, "h": 0.2}]})
        boxes = get("/api/images/1/boxes")
        progress = get("/api/datasets/1/progress")
        # 伪标注：计入「可训练」的 labeled_images，但绝不能计入人工复核口径 reviewed_images
        pseudo = post("/api/images/1/boxes",
                      {"user_id": 1, "source": "auto", "label_status": "pseudo",
                       "boxes": [{"class_id": 1, "x_center": 0.4, "y_center": 0.4,
                                  "w": 0.3, "h": 0.3, "conf": 0.87}]})
        after_pseudo = get("/api/datasets/1/progress").get("progress", {})
        bad_class = post("/api/images/1/boxes",
                         {"boxes": [{"class_id": 9, "x": 0.5, "y": 0.5, "w": 0.1, "h": 0.1}]})

        checks = [
            ("health", health.get("ok") is True),
            ("datasets", len(datasets.get("datasets", [])) == 1),
            ("images", len(images.get("images", [])) == 1),
            ("post", posted.get("ok") is True and posted.get("boxes") == 1),
            ("boxes", len(boxes.get("boxes", [])) == 1),
            ("progress", progress.get("progress", {}).get("labeled_images") == 1),
            ("pseudo-ok", pseudo.get("ok") is True),
            ("pseudo-in-labeled", after_pseudo.get("labeled_images") == 1),
            ("pseudo-not-reviewed", after_pseudo.get("reviewed_images") == 0),
            ("bad-class-rejected", bad_class.get("ok") is False),
        ]
        for name, ok in checks:
            print(f"  {name}: {'OK' if ok else 'FAIL'}")
            if not ok:
                failures += 1
    finally:
        server.shutdown()
        server.server_close()

    print("服务端自测" + ("通过" if failures == 0 else f"失败 {failures} 项"))
    return 0 if failures == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DB_PATH))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default="", help="可选：请求头 X-Auth-Token")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    global SERVER_TOKEN
    SERVER_TOKEN = args.token

    db_path = Path(args.db)
    if not db_path.is_absolute():
        db_path = ROOT / db_path
    if not db_path.is_file():
        print(f"[错误] 数据库不存在：{db_path}\n"
              f"       先运行一次 Qt 应用，或 python tools/check_schema.py --create {db_path}")
        return 2

    server = make_server(args.port, db_path)
    print(f"C/S 服务端已启动：http://127.0.0.1:{args.port}  (db={db_path})")
    print("  GET /api/datasets | /api/datasets/1/progress | /api/images/1/boxes")
    print("  Ctrl+C 停止")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
