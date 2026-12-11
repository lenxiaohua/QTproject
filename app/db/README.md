# app/db —— Qt 数据层（SQLite）

对应 PPT slide 40「数据库与结果可视化」与 slide 29「训练结果与模型信息保存到数据库」。
表结构设计说明见 `docs/database_design.md`，建表语句见 `schema.sql`。

---

## 1. 文件清单

| 文件 | 作用 |
|---|---|
| `schema.sql` | 15 张表 + 6 个视图 + 索引 + 种子数据，幂等 |
| `db.qrc` | 把 schema 打包成 `:/db/schema.sql`，部署不用带 sql 文件 |
| `db.pri` | 在工程 `.pro` 里 `include()` 一行接入 |
| `Db.h/.cpp` | 连接、`PRAGMA`、事务、`app_setting` 读写 |
| `Entities.h` | 纯数据结构（界面层可直接用，不依赖 QSqlQuery） |
| `UserRepo` | 用户、当前用户切换 |
| `CatalogRepo` | 数据集、类别、上传批次、生成 `data.yaml` |
| `ImageRepo` | 图片、标注框（保存标注在一个事务里） |
| `TrainRepo` | 训练任务、逐轮曲线、模型资产、量化记录 |
| `InferRepo` | 推理任务、检测结果明细 |
| `StatRepo` | 6 个视图查询 + 每日趋势快照 |

---

## 2. 三行接入

`.pro`：

```qmake
include(app/db/db.pri)
```

`main.cpp`：

```cpp
#include "Db.h"

Db& db = Db::instance();
if (!db.open(QCoreApplication::applicationDirPath() + "/app.db")) {
    qCritical() << db.lastError();
    return 1;
}
if (!db.initSchema()) {          // 幂等，每次启动都可以调
    qCritical() << db.lastError();
    return 1;
}
```

建库文件后可用任意 SQLite 工具（DB Browser for SQLite）打开检查。

---

## 3. 四个场景

### 3.1 上传者：导入一批图片

```cpp
const auto me = UserRepo::current();        // 界面右上角下拉框选的人

ImportBatch b;
b.datasetId  = dsId;
b.uploaderId = me->id;
b.sourceDir  = "D:/projects/QTproject/dataset_for_labeling";
b.scannedCount = 9018;
CatalogRepo::beginImport(b);

int imported = 0, dup = 0;
for (const QString& name : files) {
    Image img;
    img.datasetId     = dsId;
    img.importBatchId = b.id;
    img.uploaderId    = me->id;             // 每一张都留上传者
    img.filePath      = "images/" + name;
    img.fileName      = name;
    img.width         = reader.size().width();   // 用 QImageReader 实测，不要信扩展名
    img.height        = reader.size().height();
    img.sha256        = sha256Of(file);
    if (ImageRepo::insert(img) > 0) ++imported; else ++dup;
}
CatalogRepo::finishImport(b.id, imported, dup, "按 SHA-256 去重后导入");
CatalogRepo::refreshCounters(dsId);
```

统计视图 `v_dataset_progress` 会立刻反映新数字，不用手工维护。

### 3.2 标记者：保存标注

```cpp
QVector<Bbox> boxes;
for (const QRectF& r : canvas.rects())
    boxes << Bbox::fromPixel(img.id, img.datasetId, currentClassId, r, img.size());

// 一个事务里：删旧框 → 插新框 → 更新 image 计数/标记者/耗时 → 写日志
if (!ImageRepo::saveBoxes(img.id, boxes, me->id, elapsedSeconds, /*markReviewed=*/true))
    qWarning() << Db::instance().lastError();

// 自动标完下一张
if (auto next = ImageRepo::nextPending(dsId, img.id)) { /* 显示 next */ }
```

`labeler_id` 记"谁标了这张图"，`bbox.created_by` 记"谁画了这个框"，
`v_labeler_workload` 直接从这两列聚合出工作量。

### 3.3 类别：只改名字，不改 class_id

```cpp
DatasetClass c;
c.datasetId = dsId;
c.classId   = -1;                 // -1 = 自动取 MAX+1
c.name      = "rotten";
c.color     = "#993C1D";
CatalogRepo::addClass(c);

// data.yaml 由表生成，别再手写 yaml 去和代码对拍
CatalogRepo::writeDataYaml(dsId, ds.rootPath + "/data.yaml");
```

`bbox` 上有 `(dataset_id, class_id)` 复合外键，写错类别会直接被数据库拒绝 —— 这是本项目最容易踩的坑，交给约束而不是交给自觉。

### 3.4 统计：全部走视图

```cpp
for (const auto& p : StatRepo::datasetProgress())
    ui.labelTotal->setText(QString::number(p.totalImages));
    ui.progressBar->setValue(int(p.progressPct));

for (const auto& w : StatRepo::labelerWorkload())
    addRow(w.displayName, w.labeledImages, w.boxesCreated, w.avgSecondsPerImage);

for (const auto& c : StatRepo::classDistribution(dsId))
    pie->addSlice(c.className, c.boxCount, c.color);
```

趋势曲线要历史数据，每天调一次：

```cpp
StatRepo::snapshotToday();                       // 建议放在应用退出时
auto trend = StatRepo::dailyTrend(30);
```

---

## 4. 训练与推理结果入库

```cpp
TrainRun run;
run.name      = "final";
run.datasetId = dsId;
run.epochs    = 150;
run.batch     = 16;
run.createdBy = me->id;
TrainRepo::createRun(run);

proc.start("python", {"tools/train_yolo.py", "--data", yaml, "--name", "final"});
TrainRepo::markRunning(run.id, int(proc.processId()));

// readyReadStandardOutput 里抓 epoch / 进度
TrainRepo::updateProgress(run.id, epoch, 150);
TrainRepo::appendEpoch({-1, run.id, epoch, boxLoss, clsLoss, dflLoss, p, r, m50, m5095, lr});

// 训练完：先把 result.json 导进来，再收尾（指标用 COALESCE 保护，不会互相覆盖）
TrainRepo::ingestResultJson(run.id, runDir + "/result.json");
TrainRepo::finishRun(run, true);

// 量化报告同理
TrainRepo::ingestQuantReport("work/deploy/quant_report.json", fp32ModelId, int8ModelId);
```

推理：

```cpp
InferTask t;
t.taskType = "image";
t.modelId  = TrainRepo::deployedModel()->id;
t.createdBy = me->id;
InferRepo::createTask(t);

QVector<DetectionResult> dets;
for (const Detection& d : detections)
    dets << InferRepo::makeResult(img.id, img.filePath, d.cls, names[d.cls],
                                  d.conf, d.box.x, d.box.y,
                                  d.box.x + d.box.width, d.box.y + d.box.height);

InferRepo::addResults(t.id, dets);         // 一个事务批量写
InferRepo::recomputeTaskSummary(t.id);     // 汇总 total_objects / avg_conf
InferRepo::finishTask(t);
```

---

## 5. 自检

不需要 Qt：

```powershell
python tools\check_schema.py -v
```

会检查 15 表 / 6 视图是否齐全、五个统计视图的数值是否正确，以及三条关键约束
（跨数据集串类别、双部署模型、级联删除）是否真的生效。

---

## 6. 四个坑

1. **`PRAGMA foreign_keys` 默认是关的**。`Db::open()` 已经替每个连接打开；
   自己新开连接（比如多线程）必须重设，否则复合外键和级联删除全部静默失效。
2. **图片宽高必须实测**。本项目 okra 的 `.png` 内部其实是 JPEG，靠扩展名推断会拿到 0，
   之后所有归一化坐标都还原错。导入时用 `QImageReader::size()`。
3. **Qt6 起 `QTextStream::setCodec` 被移除**，`exportYoloLabels()` 里已用
   `QT_VERSION` 宏做了分支，不要照抄旧教程。
4. **`model.is_deployed` 靠部分唯一索引保证只有一个**，切换部署不要手写
   `UPDATE model SET is_deployed = 1`，用 `TrainRepo::setDeployed()`（内部事务先清零）。
