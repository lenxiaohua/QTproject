#include "StatRepo.h"

#include "Db.h"

#include <QDate>
#include <QSqlError>
#include <QSqlQuery>

namespace {

DatasetProgress mapProgress(const QSqlQuery& q)
{
    DatasetProgress p;
    p.datasetId     = q.value(0).toInt();
    p.datasetName   = q.value(1).toString();
    p.status        = q.value(2).toString();
    p.nc            = q.value(3).toInt();
    p.totalImages   = q.value(4).toInt();
    p.labeledImages = q.value(5).toInt();
    p.reviewedImages = q.value(6).toInt();
    p.pendingImages = q.value(7).toInt();
    p.totalBoxes    = q.value(8).toInt();
    p.progressPct   = q.value(9).toDouble();
    return p;
}

const char* kProgressCols =
    "dataset_id, dataset_name, status, nc, total_images, labeled_images, "
    "reviewed_images, pending_images, total_boxes, progress_pct";

} // namespace

QVector<DatasetProgress> StatRepo::datasetProgress()
{
    QVector<DatasetProgress> out;
    QSqlQuery q(Db::instance().handle());
    if (!q.exec(QStringLiteral("SELECT %1 FROM v_dataset_progress ORDER BY dataset_id")
                    .arg(QString::fromLatin1(kProgressCols)))) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next())
        out.append(mapProgress(q));
    return out;
}

std::optional<DatasetProgress> StatRepo::datasetProgressOf(int datasetId)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT %1 FROM v_dataset_progress WHERE dataset_id = ?")
                  .arg(QString::fromLatin1(kProgressCols)));
    q.addBindValue(datasetId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapProgress(q);
}

QVector<ClassDistribution> StatRepo::classDistribution(int datasetId)
{
    QVector<ClassDistribution> out;
    QString sql = QStringLiteral(
        "SELECT dataset_id, class_id, class_name, color, box_count, image_count, "
        "avg_area_ratio, avg_conf FROM v_class_distribution");
    if (datasetId >= 0)
        sql += QStringLiteral(" WHERE dataset_id = ?");
    sql += QStringLiteral(" ORDER BY dataset_id, class_id");

    QSqlQuery q(Db::instance().handle());
    q.prepare(sql);
    if (datasetId >= 0)
        q.addBindValue(datasetId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next()) {
        ClassDistribution c;
        c.datasetId    = q.value(0).toInt();
        c.classId      = q.value(1).toInt();
        c.className    = q.value(2).toString();
        c.color        = q.value(3).toString();
        c.boxCount     = q.value(4).toInt();
        c.imageCount   = q.value(5).toInt();
        c.avgAreaRatio = q.value(6).toDouble();
        c.avgConf      = q.value(7).toDouble();
        out.append(c);
    }
    return out;
}

QVector<LabelerWorkload> StatRepo::labelerWorkload()
{
    QVector<LabelerWorkload> out;
    QSqlQuery q(Db::instance().handle());
    if (!q.exec(QStringLiteral(
            "SELECT user_id, display_name, role, labeled_images, reviewed_images, "
            "boxes_created, total_seconds, avg_seconds_per_image "
            "FROM v_labeler_workload ORDER BY labeled_images DESC, user_id"))) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next()) {
        LabelerWorkload w;
        w.userId             = q.value(0).toInt();
        w.displayName        = q.value(1).toString();
        w.role               = q.value(2).toString();
        w.labeledImages      = q.value(3).toInt();
        w.reviewedImages     = q.value(4).toInt();
        w.boxesCreated       = q.value(5).toInt();
        w.totalSeconds       = q.value(6).toLongLong();
        w.avgSecondsPerImage = q.value(7).toDouble();
        out.append(w);
    }
    return out;
}

QVector<TrainCompareRow> StatRepo::trainCompare(int limit)
{
    QVector<TrainCompareRow> out;
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "SELECT run_id, run_name, dataset_name, status, epochs, batch, imgsz, lr0, device, "
        "mAP50, mAP50_95, precision, recall, duration_s, finished_at, recorded_epochs "
        "FROM v_train_compare ORDER BY run_id DESC LIMIT ?"));
    q.addBindValue(limit);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next()) {
        TrainCompareRow r;
        r.runId     = q.value(0).toInt();
        r.runName   = q.value(1).toString();
        r.datasetName = q.value(2).toString();
        r.status    = q.value(3).toString();
        r.epochs    = q.value(4).toInt();
        r.batch     = q.value(5).toInt();
        r.imgsz     = q.value(6).toInt();
        r.lr0       = q.value(7).toDouble();
        r.device    = q.value(8).toString();
        r.mAP50     = q.value(9).isNull() ? -1.0 : q.value(9).toDouble();
        r.mAP50_95  = q.value(10).isNull() ? -1.0 : q.value(10).toDouble();
        r.precision = q.value(11).isNull() ? -1.0 : q.value(11).toDouble();
        r.recall    = q.value(12).isNull() ? -1.0 : q.value(12).toDouble();
        r.durationS = q.value(13).toDouble();
        r.finishedAt = q.value(14).toString();
        r.recordedEpochs = q.value(15).toInt();
        out.append(r);
    }
    return out;
}

QVector<DetectSummary> StatRepo::detectSummary(int limit)
{
    QVector<DetectSummary> out;
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "SELECT task_id, task_type, status, started_at, duration_ms, image_count, objects, "
        "fresh_count, rotten_count, avg_conf "
        "FROM v_detect_summary ORDER BY task_id DESC LIMIT ?"));
    q.addBindValue(limit);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next()) {
        DetectSummary s;
        s.taskId     = q.value(0).toInt();
        s.taskType   = q.value(1).toString();
        s.status     = q.value(2).toString();
        s.startedAt  = q.value(3).toString();
        s.durationMs = q.value(4).toLongLong();
        s.imageCount = q.value(5).toInt();
        s.objects    = q.value(6).toInt();
        s.freshCount = q.value(7).toInt();
        s.rottenCount = q.value(8).toInt();
        s.avgConf    = q.value(9).isNull() ? 0.0 : q.value(9).toDouble();
        out.append(s);
    }
    return out;
}

QVector<DetectClassRow> StatRepo::detectClassSummary(int taskId)
{
    QVector<DetectClassRow> out;
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "SELECT task_id, class_id, class_name, objects, avg_conf "
        "FROM v_detect_class_summary WHERE task_id = ? ORDER BY class_id"));
    q.addBindValue(taskId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next()) {
        DetectClassRow r;
        r.taskId    = q.value(0).toInt();
        r.classId   = q.value(1).toInt();
        r.className = q.value(2).toString();
        r.objects   = q.value(3).toInt();
        r.avgConf   = q.value(4).toDouble();
        out.append(r);
    }
    return out;
}

int StatRepo::totalImages(int datasetId)
{
    QSqlQuery q(Db::instance().handle());
    if (datasetId >= 0) {
        q.prepare(QStringLiteral("SELECT COUNT(*) FROM image WHERE dataset_id = ?"));
        q.addBindValue(datasetId);
    } else {
        q.prepare(QStringLiteral("SELECT COUNT(*) FROM image"));
    }
    if (!q.exec() || !q.next())
        return 0;
    return q.value(0).toInt();
}

int StatRepo::totalBoxes(int datasetId)
{
    QSqlQuery q(Db::instance().handle());
    if (datasetId >= 0) {
        q.prepare(QStringLiteral("SELECT COUNT(*) FROM bbox WHERE dataset_id = ?"));
        q.addBindValue(datasetId);
    } else {
        q.prepare(QStringLiteral("SELECT COUNT(*) FROM bbox"));
    }
    if (!q.exec() || !q.next())
        return 0;
    return q.value(0).toInt();
}

int StatRepo::pendingImages(int datasetId)
{
    QSqlQuery q(Db::instance().handle());
    if (datasetId >= 0) {
        q.prepare(QStringLiteral(
            "SELECT COUNT(*) FROM image WHERE dataset_id = ? AND label_status = 'pending'"));
        q.addBindValue(datasetId);
    } else {
        q.prepare(QStringLiteral("SELECT COUNT(*) FROM image WHERE label_status = 'pending'"));
    }
    if (!q.exec() || !q.next())
        return 0;
    return q.value(0).toInt();
}

// ---------------------------------------------------------------------------
//  趋势快照
// ---------------------------------------------------------------------------

bool StatRepo::upsertDailyStat(const DailyStat& s)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "INSERT INTO daily_stat (stat_date, images_uploaded, images_labeled, boxes_created, "
        "infer_images, objects_detected, fresh_count, rotten_count, train_run_count, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(stat_date) DO UPDATE SET images_uploaded = excluded.images_uploaded, "
        "images_labeled = excluded.images_labeled, boxes_created = excluded.boxes_created, "
        "infer_images = excluded.infer_images, objects_detected = excluded.objects_detected, "
        "fresh_count = excluded.fresh_count, rotten_count = excluded.rotten_count, "
        "train_run_count = excluded.train_run_count, updated_at = excluded.updated_at"));
    q.addBindValue(s.statDate);
    q.addBindValue(s.imagesUploaded);
    q.addBindValue(s.imagesLabeled);
    q.addBindValue(s.boxesCreated);
    q.addBindValue(s.inferImages);
    q.addBindValue(s.objectsDetected);
    q.addBindValue(s.freshCount);
    q.addBindValue(s.rottenCount);
    q.addBindValue(s.trainRunCount);
    q.addBindValue(Db::nowIso());
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

bool StatRepo::rebuildDailyStat(const QString& date)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "INSERT INTO daily_stat (stat_date, images_uploaded, images_labeled, boxes_created, "
        "infer_images, objects_detected, fresh_count, rotten_count, train_run_count, updated_at) "
        "VALUES (?, "
        " (SELECT COUNT(*) FROM image WHERE substr(created_at,1,10) = ?), "
        " (SELECT COUNT(*) FROM image WHERE substr(labeled_at,1,10) = ?), "
        " (SELECT COUNT(*) FROM bbox  WHERE substr(created_at,1,10) = ?), "
        " (SELECT COALESCE(SUM(image_count),0) FROM infer_task "
        "    WHERE substr(finished_at,1,10) = ?), "
        " (SELECT COUNT(*) FROM detection_result r JOIN infer_task t ON t.id = r.task_id "
        "    WHERE substr(t.finished_at,1,10) = ?), "
        " (SELECT COUNT(*) FROM detection_result r JOIN infer_task t ON t.id = r.task_id "
        "    WHERE substr(t.finished_at,1,10) = ? AND r.class_name LIKE 'fresh%'), "
        " (SELECT COUNT(*) FROM detection_result r JOIN infer_task t ON t.id = r.task_id "
        "    WHERE substr(t.finished_at,1,10) = ? AND r.class_name LIKE 'rotten%'), "
        " (SELECT COUNT(*) FROM train_run WHERE substr(started_at,1,10) = ?), ?) "
        "ON CONFLICT(stat_date) DO UPDATE SET "
        " images_uploaded  = excluded.images_uploaded, "
        " images_labeled   = excluded.images_labeled, "
        " boxes_created    = excluded.boxes_created, "
        " infer_images     = excluded.infer_images, "
        " objects_detected = excluded.objects_detected, "
        " fresh_count      = excluded.fresh_count, "
        " rotten_count     = excluded.rotten_count, "
        " train_run_count  = excluded.train_run_count, "
        " updated_at       = excluded.updated_at"));
    q.addBindValue(date);       // stat_date
    for (int i = 0; i < 8; ++i) // 八个子查询都用同一天
        q.addBindValue(date);
    q.addBindValue(Db::nowIso());
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

bool StatRepo::snapshotToday()
{
    return rebuildDailyStat(Db::today());
}

QVector<DailyStat> StatRepo::dailyTrend(int days)
{
    QVector<DailyStat> out;
    if (days <= 0)
        days = 30;
    const QString from = QDate::currentDate().addDays(-(days - 1)).toString(QStringLiteral("yyyy-MM-dd"));

    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "SELECT stat_date, images_uploaded, images_labeled, boxes_created, infer_images, "
        "objects_detected, fresh_count, rotten_count, train_run_count, updated_at "
        "FROM daily_stat WHERE stat_date >= ? ORDER BY stat_date"));
    q.addBindValue(from);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next()) {
        DailyStat s;
        s.statDate        = q.value(0).toString();
        s.imagesUploaded  = q.value(1).toInt();
        s.imagesLabeled   = q.value(2).toInt();
        s.boxesCreated    = q.value(3).toInt();
        s.inferImages     = q.value(4).toInt();
        s.objectsDetected = q.value(5).toInt();
        s.freshCount      = q.value(6).toInt();
        s.rottenCount     = q.value(7).toInt();
        s.trainRunCount   = q.value(8).toInt();
        s.updatedAt       = q.value(9).toString();
        out.append(s);
    }
    return out;
}
