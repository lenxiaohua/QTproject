-- =============================================================================
--  schema.sql —— Qt YOLO 桌面应用数据库结构（SQLite 3）
--
--  设计依据：docs/database_design.md
--  表：15 张（含 3 张可选）+ 5 个统计视图
--
--  使用方式：
--    * Qt 端由 Db::initSchema() 读取本文件（经 db.qrc 打包为 :/db/schema.sql）
--    * 手工建库：sqlite3 app.db < app/db/schema.sql
--    * 自检：python tools/check_schema.py app/db/schema.sql
--
--  约定（改表前务必先读）：
--    1. 时间统一存 ISO8601 文本 'YYYY-MM-DDTHH:MM:SS'，本地时区。
--    2. 图片、模型权重等二进制**一律不入库**，只存路径 + 大小 + 哈希。
--    3. 标注框坐标存 0~1 归一化值，与 YOLO txt 完全一致；像素坐标实时换算。
--    4. dataset_class.class_id 一旦写入不得修改 —— bbox 用复合外键锁死这条规则。
--    5. 统计一律走视图，不落冗余表（唯一例外是 daily_stat 的趋势快照）。
-- =============================================================================

PRAGMA foreign_keys = ON;

-- =============================================================================
--  1. 基础与权限
-- =============================================================================

-- 用户：对应 PPT slide 40 点名要求的 user 表（id / name / role / department）
-- role 的 uploader / annotator / reviewer 三个值支撑「上传者、标记者」的归属统计
CREATE TABLE IF NOT EXISTS user (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL UNIQUE,
    display_name  TEXT    NOT NULL,
    password_hash TEXT    NOT NULL DEFAULT '',
    role          TEXT    NOT NULL DEFAULT 'viewer'
                  CHECK (role IN ('admin','uploader','annotator','reviewer','trainer','viewer')),
    department    TEXT    NOT NULL DEFAULT '',
    is_active     INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0,1)),
    created_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime')),
    last_login_at TEXT
);

-- 应用配置：Python 解释器路径、ORT 路径、默认数据集、当前用户等
CREATE TABLE IF NOT EXISTS app_setting (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime'))
);

-- =============================================================================
--  2. 数据集、上传与标注
-- =============================================================================

-- 数据集：PPT 要求「支持多个数据集，分别放在不同文件夹」
CREATE TABLE IF NOT EXISTS dataset (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    name           TEXT    NOT NULL UNIQUE,
    description    TEXT    NOT NULL DEFAULT '',
    root_path      TEXT    NOT NULL,
    data_yaml_path TEXT    NOT NULL DEFAULT '',
    nc             INTEGER NOT NULL DEFAULT 0,
    split_config   TEXT    NOT NULL DEFAULT '{}',
    image_count    INTEGER NOT NULL DEFAULT 0,
    labeled_count  INTEGER NOT NULL DEFAULT 0,
    status         TEXT    NOT NULL DEFAULT 'raw'
                   CHECK (status IN ('raw','labeling','ready','archived')),
    owner_id       INTEGER REFERENCES user(id) ON DELETE SET NULL,
    created_at     TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime')),
    updated_at     TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime'))
);

-- 类别：class_id 与 labels/<name>.txt 每行开头的整数严格对应
-- data.yaml 由本表生成，不要再手写 yaml 去和它对齐
CREATE TABLE IF NOT EXISTS dataset_class (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id  INTEGER NOT NULL REFERENCES dataset(id) ON DELETE CASCADE,
    class_id    INTEGER NOT NULL CHECK (class_id >= 0),
    name        TEXT    NOT NULL,
    color       TEXT    NOT NULL DEFAULT '#378ADD',
    description TEXT    NOT NULL DEFAULT '',
    UNIQUE (dataset_id, class_id),
    UNIQUE (dataset_id, name)
);

-- 上传批次：一次导入一行，回答「这批图谁传的、从哪来、去掉多少重复」
CREATE TABLE IF NOT EXISTS import_batch (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id    INTEGER NOT NULL REFERENCES dataset(id) ON DELETE CASCADE,
    uploader_id   INTEGER REFERENCES user(id) ON DELETE SET NULL,
    source_dir    TEXT    NOT NULL DEFAULT '',
    scanned_count INTEGER NOT NULL DEFAULT 0,
    imported_count INTEGER NOT NULL DEFAULT 0,
    dup_count     INTEGER NOT NULL DEFAULT 0,
    mode          TEXT    NOT NULL DEFAULT 'copy' CHECK (mode IN ('copy','link','move')),
    status        TEXT    NOT NULL DEFAULT 'running' CHECK (status IN ('running','done','failed')),
    started_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime')),
    finished_at   TEXT,
    note          TEXT    NOT NULL DEFAULT ''
);

-- 图片：标注工具主表。二进制不入库，只存相对路径与指纹
CREATE TABLE IF NOT EXISTS image (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id      INTEGER NOT NULL REFERENCES dataset(id) ON DELETE CASCADE,
    import_batch_id INTEGER REFERENCES import_batch(id) ON DELETE SET NULL,
    uploader_id     INTEGER REFERENCES user(id) ON DELETE SET NULL,
    file_path       TEXT    NOT NULL,
    file_name       TEXT    NOT NULL,
    width           INTEGER NOT NULL DEFAULT 0,
    height          INTEGER NOT NULL DEFAULT 0,
    file_size       INTEGER NOT NULL DEFAULT 0,
    sha256          TEXT    NOT NULL DEFAULT '',
    split           TEXT    NOT NULL DEFAULT 'none'
                    CHECK (split IN ('train','val','test','none')),
    label_source    TEXT    NOT NULL DEFAULT 'none'
                    CHECK (label_source IN ('none','manual','auto')),
    label_status    TEXT    NOT NULL DEFAULT 'pending'
                    CHECK (label_status IN ('pending','pseudo','reviewed','skipped')),
    box_count       INTEGER NOT NULL DEFAULT 0,
    min_conf        REAL,
    mean_conf       REAL,
    labeler_id      INTEGER REFERENCES user(id) ON DELETE SET NULL,
    reviewer_id     INTEGER REFERENCES user(id) ON DELETE SET NULL,
    label_seconds   INTEGER NOT NULL DEFAULT 0,
    labeled_at      TEXT,
    reviewed_at     TEXT,
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime')),
    updated_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime')),
    UNIQUE (dataset_id, file_name)
);

-- 标注框：坐标 0~1 归一化，是训练数据的唯一真值
-- (dataset_id, class_id) 复合外键确保「框的类别必须属于本数据集的类别表」
CREATE TABLE IF NOT EXISTS bbox (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id    INTEGER NOT NULL REFERENCES image(id) ON DELETE CASCADE,
    dataset_id  INTEGER NOT NULL,
    class_id    INTEGER NOT NULL,
    x_center    REAL    NOT NULL,
    y_center    REAL    NOT NULL,
    w           REAL    NOT NULL CHECK (w > 0),
    h           REAL    NOT NULL CHECK (h > 0),
    conf        REAL,
    source      TEXT    NOT NULL DEFAULT 'manual' CHECK (source IN ('manual','auto')),
    is_verified INTEGER NOT NULL DEFAULT 0 CHECK (is_verified IN (0,1)),
    created_by  INTEGER REFERENCES user(id) ON DELETE SET NULL,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime')),
    updated_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime')),
    FOREIGN KEY (dataset_id, class_id) REFERENCES dataset_class(dataset_id, class_id)
);

-- =============================================================================
--  3. 训练
-- =============================================================================

-- 一次训练一行：字段基本是 tools/train_yolo.py 落盘的 result.json 的映射
CREATE TABLE IF NOT EXISTS train_run (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT    NOT NULL,
    dataset_id    INTEGER REFERENCES dataset(id) ON DELETE SET NULL,
    base_model    TEXT    NOT NULL DEFAULT 'yolo11n.pt',
    epochs        INTEGER NOT NULL DEFAULT 100,
    batch         INTEGER NOT NULL DEFAULT 8,
    imgsz         INTEGER NOT NULL DEFAULT 640,
    lr0           REAL    NOT NULL DEFAULT 0.001,
    patience      INTEGER NOT NULL DEFAULT 50,
    freeze        INTEGER NOT NULL DEFAULT 0,
    seed          INTEGER NOT NULL DEFAULT 42,
    device        TEXT    NOT NULL DEFAULT 'auto',
    status        TEXT    NOT NULL DEFAULT 'queued'
                  CHECK (status IN ('queued','running','done','failed','cancelled')),
    progress      INTEGER NOT NULL DEFAULT 0,
    total_epochs  INTEGER NOT NULL DEFAULT 0,
    started_at    TEXT,
    finished_at   TEXT,
    duration_s    REAL,
    run_dir       TEXT    NOT NULL DEFAULT '',
    log_path      TEXT    NOT NULL DEFAULT '',
    result_json   TEXT    NOT NULL DEFAULT '',
    mAP50         REAL,
    mAP50_95      REAL,
    precision     REAL,
    recall        REAL,
    per_class_json TEXT   NOT NULL DEFAULT '[]',
    pid           INTEGER,
    exit_code     INTEGER,
    error_msg     TEXT    NOT NULL DEFAULT '',
    created_by    INTEGER REFERENCES user(id) ON DELETE SET NULL,
    created_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime'))
);

-- 每个 epoch 一行，画 loss / mAP 曲线不用回头解析 results.csv
CREATE TABLE IF NOT EXISTS train_epoch (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id    INTEGER NOT NULL REFERENCES train_run(id) ON DELETE CASCADE,
    epoch     INTEGER NOT NULL,
    box_loss  REAL,
    cls_loss  REAL,
    dfl_loss  REAL,
    precision REAL,
    recall    REAL,
    mAP50     REAL,
    mAP50_95  REAL,
    lr        REAL,
    UNIQUE (run_id, epoch)
);

-- =============================================================================
--  4. 模型资产
-- =============================================================================

-- 所有 .pt / .onnx / int8.onnx 统一登记，谁对应哪次训练一目了然
CREATE TABLE IF NOT EXISTS model (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    train_run_id     INTEGER REFERENCES train_run(id) ON DELETE SET NULL,
    name             TEXT    NOT NULL,
    version          TEXT    NOT NULL DEFAULT 'v1',
    format           TEXT    NOT NULL DEFAULT 'pt'
                     CHECK (format IN ('pt','onnx','onnx_fp16','onnx_int8')),
    file_path        TEXT    NOT NULL,
    size_bytes       INTEGER NOT NULL DEFAULT 0,
    nc               INTEGER NOT NULL DEFAULT 0,
    class_names_json TEXT    NOT NULL DEFAULT '{}',
    is_deployed      INTEGER NOT NULL DEFAULT 0 CHECK (is_deployed IN (0,1)),
    note             TEXT    NOT NULL DEFAULT '',
    created_at       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime'))
);

-- 同一时刻只允许一个部署模型：部分唯一索引，靠数据库而不是靠代码自觉
CREATE UNIQUE INDEX IF NOT EXISTS ux_model_one_deployed
    ON model (is_deployed) WHERE is_deployed = 1;

-- 量化记录：对应 work/deploy/quant_report.json，报告里的对比表由此生成
CREATE TABLE IF NOT EXISTS quantize_record (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    source_model_id    INTEGER NOT NULL REFERENCES model(id) ON DELETE CASCADE,
    target_model_id    INTEGER NOT NULL REFERENCES model(id) ON DELETE CASCADE,
    method             TEXT    NOT NULL DEFAULT 'static' CHECK (method IN ('static','dynamic')),
    quant_format       TEXT    NOT NULL DEFAULT 'qdq',
    opset              INTEGER NOT NULL DEFAULT 17,
    calib_count        INTEGER NOT NULL DEFAULT 0,
    calib_source       TEXT    NOT NULL DEFAULT '',
    quant_seconds      REAL,
    fp32_size          INTEGER,
    int8_size          INTEGER,
    size_reduction_pct REAL,
    fp32_ms            REAL,
    int8_ms            REAL,
    fps_fp32           REAL,
    fps_int8           REAL,
    speedup            REAL,
    accuracy_drop      REAL,
    created_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime'))
);

-- =============================================================================
--  5. 推理与结果
-- =============================================================================

CREATE TABLE IF NOT EXISTS infer_task (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    task_type    TEXT    NOT NULL DEFAULT 'image'
                 CHECK (task_type IN ('image','batch','video')),
    model_id     INTEGER REFERENCES model(id) ON DELETE SET NULL,
    source_path  TEXT    NOT NULL DEFAULT '',
    status       TEXT    NOT NULL DEFAULT 'queued'
                 CHECK (status IN ('queued','running','done','failed')),
    started_at   TEXT,
    finished_at  TEXT,
    duration_ms  INTEGER,
    image_count  INTEGER NOT NULL DEFAULT 0,
    frame_count  INTEGER NOT NULL DEFAULT 0,
    total_objects INTEGER NOT NULL DEFAULT 0,
    avg_conf     REAL,
    fps          REAL,
    preview_path TEXT    NOT NULL DEFAULT '',
    error_msg    TEXT    NOT NULL DEFAULT '',
    created_by   INTEGER REFERENCES user(id) ON DELETE SET NULL,
    created_at   TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime'))
);

-- 算法处理结果明细：PPT slide 40「算法处理结果放入数据库」
CREATE TABLE IF NOT EXISTS detection_result (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id     INTEGER NOT NULL REFERENCES infer_task(id) ON DELETE CASCADE,
    image_id    INTEGER REFERENCES image(id) ON DELETE SET NULL,
    image_path  TEXT    NOT NULL DEFAULT '',
    class_id    INTEGER NOT NULL,
    class_name  TEXT    NOT NULL,
    conf        REAL    NOT NULL,
    x1          REAL    NOT NULL,
    y1          REAL    NOT NULL,
    x2          REAL    NOT NULL,
    y2          REAL    NOT NULL,
    track_id    INTEGER,
    frame_index INTEGER,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime'))
);

-- =============================================================================
--  6. 统计快照与审计
-- =============================================================================

-- 唯一必须落表的统计：明细只记「最后修改时间」，昨天的量过一天就查不出来
CREATE TABLE IF NOT EXISTS daily_stat (
    stat_date        TEXT PRIMARY KEY,
    images_uploaded  INTEGER NOT NULL DEFAULT 0,
    images_labeled   INTEGER NOT NULL DEFAULT 0,
    boxes_created    INTEGER NOT NULL DEFAULT 0,
    infer_images     INTEGER NOT NULL DEFAULT 0,
    objects_detected INTEGER NOT NULL DEFAULT 0,
    fresh_count      INTEGER NOT NULL DEFAULT 0,
    rotten_count     INTEGER NOT NULL DEFAULT 0,
    train_run_count  INTEGER NOT NULL DEFAULT 0,
    updated_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime'))
);

CREATE TABLE IF NOT EXISTS operation_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER REFERENCES user(id) ON DELETE SET NULL,
    action       TEXT    NOT NULL,
    target_table TEXT    NOT NULL DEFAULT '',
    target_id    INTEGER,
    detail_json  TEXT    NOT NULL DEFAULT '{}',
    created_at   TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S','now','localtime'))
);

-- =============================================================================
--  7. 索引
-- =============================================================================

CREATE INDEX IF NOT EXISTS ix_image_dataset_status ON image (dataset_id, label_status);
CREATE INDEX IF NOT EXISTS ix_image_sha256         ON image (sha256);
CREATE INDEX IF NOT EXISTS ix_image_labeler        ON image (labeler_id);
CREATE INDEX IF NOT EXISTS ix_image_split          ON image (dataset_id, split);
CREATE INDEX IF NOT EXISTS ix_bbox_image           ON bbox (image_id);
CREATE INDEX IF NOT EXISTS ix_bbox_class           ON bbox (dataset_id, class_id);
CREATE INDEX IF NOT EXISTS ix_train_run_dataset    ON train_run (dataset_id);
CREATE INDEX IF NOT EXISTS ix_model_run            ON model (train_run_id);
CREATE INDEX IF NOT EXISTS ix_detect_task          ON detection_result (task_id);
CREATE INDEX IF NOT EXISTS ix_detect_created       ON detection_result (created_at);
CREATE INDEX IF NOT EXISTS ix_oplog_created        ON operation_log (created_at);

-- =============================================================================
--  8. 统计视图（不存数据，随查随算）
-- =============================================================================

-- 数据集标注进度
DROP VIEW IF EXISTS v_dataset_progress;
CREATE VIEW v_dataset_progress AS
SELECT d.id                                   AS dataset_id,
       d.name                                 AS dataset_name,
       d.status                               AS status,
       d.nc                                   AS nc,
       COUNT(i.id)                            AS total_images,
       COALESCE(SUM(CASE WHEN i.label_status IN ('pseudo','reviewed') THEN 1 ELSE 0 END), 0) AS labeled_images,
       COALESCE(SUM(CASE WHEN i.label_status = 'reviewed'   THEN 1 ELSE 0 END), 0) AS reviewed_images,
       COALESCE(SUM(CASE WHEN i.label_status = 'pending'    THEN 1 ELSE 0 END), 0) AS pending_images,
       COALESCE(SUM(i.box_count), 0)          AS total_boxes,
       ROUND(100.0 * COALESCE(SUM(CASE WHEN i.label_status IN ('pseudo','reviewed') THEN 1 ELSE 0 END), 0)
             / NULLIF(COUNT(i.id), 0), 1)     AS progress_pct
FROM dataset d
LEFT JOIN image i ON i.dataset_id = d.id
GROUP BY d.id;

-- 类别分布：fresh / rotten 的失衡一眼可见（本项目实际差 8.7 倍）
DROP VIEW IF EXISTS v_class_distribution;
CREATE VIEW v_class_distribution AS
SELECT dc.dataset_id                        AS dataset_id,
       dc.class_id                          AS class_id,
       dc.name                              AS class_name,
       dc.color                             AS color,
       COUNT(b.id)                          AS box_count,
       COUNT(DISTINCT b.image_id)           AS image_count,
       ROUND(AVG(b.w * b.h), 4)             AS avg_area_ratio,
       ROUND(AVG(b.conf), 4)                AS avg_conf
FROM dataset_class dc
LEFT JOIN bbox b ON b.dataset_id = dc.dataset_id AND b.class_id = dc.class_id
GROUP BY dc.id;

-- 标注者工作量：标了几图、几框、总耗时、平均每图耗时
DROP VIEW IF EXISTS v_labeler_workload;
CREATE VIEW v_labeler_workload AS
SELECT base.user_id,
       base.display_name,
       base.role,
       base.labeled_images,
       base.reviewed_images,
       base.boxes_created,
       base.total_seconds,
       ROUND(1.0 * base.total_seconds / NULLIF(base.labeled_images, 0), 1) AS avg_seconds_per_image
FROM (
    SELECT u.id                              AS user_id,
           u.display_name                    AS display_name,
           u.role                            AS role,
           COALESCE(SUM(CASE WHEN i.labeler_id  = u.id THEN 1 ELSE 0 END), 0) AS labeled_images,
           COALESCE(SUM(CASE WHEN i.reviewer_id = u.id THEN 1 ELSE 0 END), 0) AS reviewed_images,
           COALESCE(SUM(CASE WHEN i.labeler_id  = u.id THEN i.label_seconds ELSE 0 END), 0) AS total_seconds,
           (SELECT COUNT(*) FROM bbox b WHERE b.created_by = u.id) AS boxes_created
    FROM user u
    LEFT JOIN image i ON i.labeler_id = u.id OR i.reviewer_id = u.id
    GROUP BY u.id
) AS base;

-- 训练横向对比
DROP VIEW IF EXISTS v_train_compare;
CREATE VIEW v_train_compare AS
SELECT r.id                AS run_id,
       r.name              AS run_name,
       d.name              AS dataset_name,
       r.status            AS status,
       r.epochs            AS epochs,
       r.batch             AS batch,
       r.imgsz             AS imgsz,
       r.lr0               AS lr0,
       r.device            AS device,
       r.mAP50             AS mAP50,
       r.mAP50_95          AS mAP50_95,
       r.precision         AS precision,
       r.recall            AS recall,
       r.duration_s        AS duration_s,
       r.finished_at       AS finished_at,
       (SELECT COUNT(*) FROM train_epoch e WHERE e.run_id = r.id) AS recorded_epochs
FROM train_run r
LEFT JOIN dataset d ON d.id = r.dataset_id;

-- 单次推理汇总：类别按 fresh* / rotten* 前缀归类（2 类与 4 类命名都适用）
DROP VIEW IF EXISTS v_detect_summary;
CREATE VIEW v_detect_summary AS
SELECT t.id                                AS task_id,
       t.task_type                         AS task_type,
       t.status                            AS status,
       t.started_at                        AS started_at,
       t.duration_ms                       AS duration_ms,
       t.image_count                       AS image_count,
       COUNT(r.id)                         AS objects,
       COALESCE(SUM(CASE WHEN r.class_name LIKE 'fresh%'  THEN 1 ELSE 0 END), 0) AS fresh_count,
       COALESCE(SUM(CASE WHEN r.class_name LIKE 'rotten%' THEN 1 ELSE 0 END), 0) AS rotten_count,
       ROUND(AVG(r.conf), 4)               AS avg_conf,
       ROUND(AVG(r.x2 - r.x1) * AVG(r.y2 - r.y1), 1) AS avg_box_area
FROM infer_task t
LEFT JOIN detection_result r ON r.task_id = t.id
GROUP BY t.id;

-- 按类别拆分的检测统计（画饼图/柱状图用）
DROP VIEW IF EXISTS v_detect_class_summary;
CREATE VIEW v_detect_class_summary AS
SELECT r.task_id,
       r.class_id,
       r.class_name,
       COUNT(*)      AS objects,
       ROUND(AVG(r.conf), 4) AS avg_conf
FROM detection_result r
GROUP BY r.task_id, r.class_id, r.class_name;

-- =============================================================================
--  9. 种子数据
-- =============================================================================

-- 默认管理员：不做登录时，全部操作归到这个人；做登录时自行加用户
INSERT OR IGNORE INTO user (username, display_name, role, department)
VALUES ('admin', '管理员', 'admin', '算法组');

INSERT OR IGNORE INTO app_setting (key, value) VALUES
    ('current_user_id',  '1'),
    ('python_exe',       'python'),
    ('default_dataset_id', ''),
    ('default_model_id',   ''),
    ('ort_dir',            ''),
    ('projects_root',      '');

PRAGMA user_version = 1;
