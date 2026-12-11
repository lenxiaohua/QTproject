#include "InferRepo.h"

#include "Db.h"

#include <QDateTime>
#include <QSqlError>
#include <QSqlQuery>

namespace {

const char* kTaskCols =
    "id, task_type, model_id, source_path, status, started_at, finished_at, duration_ms, "
    "image_count, frame_count, total_objects, avg_conf, fps, preview_path, error_msg, "
    "created_by, created_at";

const char* kResultCols =
    "id, task_id, image_id, image_path, class_id, class_name, conf, x1, y1, x2, y2, "
    "track_id, frame_index, created_at";

int optInt(const QVariant& v) { return v.isNull() ? -1 : v.toInt(); }

InferTask mapTask(const QSqlQuery& q)
{
    InferTask t;
    t.id           = q.value(0).toInt();
    t.taskType     = q.value(1).toString();
    t.modelId      = optInt(q.value(2));
    t.sourcePath   = q.value(3).toString();
    t.status       = q.value(4).toString();
    t.startedAt    = q.value(5).toString();
    t.finishedAt   = q.value(6).toString();
    t.durationMs   = q.value(7).toLongLong();
    t.imageCount   = q.value(8).toInt();
    t.frameCount   = q.value(9).toInt();
    t.totalObjects = q.value(10).toInt();
    t.avgConf      = q.value(11).isNull() ? -1.0 : q.value(11).toDouble();
    t.fps          = q.value(12).toDouble();
    t.previewPath  = q.value(13).toString();
    t.errorMsg     = q.value(14).toString();
    t.createdBy    = optInt(q.value(15));
    t.createdAt    = q.value(16).toString();
    return t;
}

DetectionResult mapResult(const QSqlQuery& q)
{
    DetectionResult r;
    r.id         = q.value(0).toInt();
    r.taskId     = q.value(1).toInt();
    r.imageId    = optInt(q.value(2));
    r.imagePath  = q.value(3).toString();
    r.classId    = q.value(4).toInt();
    r.className  = q.value(5).toString();
    r.conf       = q.value(6).toDouble();
    r.x1         = q.value(7).toDouble();
    r.y1         = q.value(8).toDouble();
    r.x2         = q.value(9).toDouble();
    r.y2         = q.value(10).toDouble();
    r.trackId    = optInt(q.value(11));
    r.frameIndex = optInt(q.value(12));
    r.createdAt  = q.value(13).toString();
    return r;
}

} // namespace

int InferRepo::createTask(InferTask& t)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "INSERT INTO infer_task (task_type, model_id, source_path, status, started_at, "
        "image_count, frame_count, created_by) VALUES (?, ?, ?, 'running', ?, ?, ?, ?)"));
    q.addBindValue(t.taskType);
    q.addBindValue(t.modelId < 0 ? QVariant() : QVariant(t.modelId));
    q.addBindValue(t.sourcePath);
    q.addBindValue(t.startedAt.isEmpty() ? Db::nowIso() : t.startedAt);
    q.addBindValue(t.imageCount);
    q.addBindValue(t.frameCount);
    q.addBindValue(t.createdBy < 0 ? QVariant() : QVariant(t.createdBy));
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return -1;
    }
    t.id = q.lastInsertId().toInt();
    t.status = QStringLiteral("running");
    return t.id;
}

bool InferRepo::finishTask(InferTask& t)
{
    // 耗时没显式给就从 started_at 算
    qint64 duration = t.durationMs;
    if (duration <= 0 && !t.startedAt.isEmpty()) {
        const QDateTime start = QDateTime::fromString(t.startedAt, Qt::ISODate);
        if (start.isValid())
            duration = start.msecsTo(QDateTime::currentDateTime());
    }

    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE infer_task SET status = 'done', finished_at = ?, duration_ms = ?, "
        "total_objects = ?, avg_conf = ?, fps = ?, image_count = ?, frame_count = ?, "
        "preview_path = ? WHERE id = ?"));
    q.addBindValue(Db::nowIso());
    q.addBindValue(duration);
    q.addBindValue(t.totalObjects);
    q.addBindValue(Db::nullIfNegative(t.avgConf));
    q.addBindValue(t.fps);
    q.addBindValue(t.imageCount);
    q.addBindValue(t.frameCount);
    q.addBindValue(t.previewPath);
    q.addBindValue(t.id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    t.status = QStringLiteral("done");
    t.durationMs = duration;
    return true;
}

bool InferRepo::markFailed(int taskId, const QString& errorMsg)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE infer_task SET status = 'failed', finished_at = ?, error_msg = ? WHERE id = ?"));
    q.addBindValue(Db::nowIso());
    q.addBindValue(errorMsg);
    q.addBindValue(taskId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

std::optional<InferTask> InferRepo::taskById(int id)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT %1 FROM infer_task WHERE id = ?").arg(QString::fromLatin1(kTaskCols)));
    q.addBindValue(id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapTask(q);
}

QVector<InferTask> InferRepo::tasks(int limit)
{
    QVector<InferTask> out;
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT %1 FROM infer_task ORDER BY id DESC LIMIT ?")
                  .arg(QString::fromLatin1(kTaskCols)));
    q.addBindValue(limit);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next())
        out.append(mapTask(q));
    return out;
}

bool InferRepo::addResults(int taskId, const QVector<DetectionResult>& list)
{
    return Db::instance().transaction([&]() -> bool {
        QSqlQuery q(Db::instance().handle());
        q.prepare(QStringLiteral(
            "INSERT INTO detection_result (task_id, image_id, image_path, class_id, class_name, "
            "conf, x1, y1, x2, y2, track_id, frame_index) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"));
        for (const DetectionResult& r : list) {
            q.bindValue(0, taskId);
            q.bindValue(1, r.imageId < 0 ? QVariant() : QVariant(r.imageId));
            q.bindValue(2, r.imagePath);
            q.bindValue(3, r.classId);
            q.bindValue(4, r.className);
            q.bindValue(5, r.conf);
            q.bindValue(6, r.x1);
            q.bindValue(7, r.y1);
            q.bindValue(8, r.x2);
            q.bindValue(9, r.y2);
            q.bindValue(10, r.trackId < 0 ? QVariant() : QVariant(r.trackId));
            q.bindValue(11, r.frameIndex < 0 ? QVariant() : QVariant(r.frameIndex));
            if (!q.exec()) {
                Db::instance().setError(q.lastError().text());
                return false;
            }
        }
        return true;
    });
}

bool InferRepo::clearResults(int taskId)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("DELETE FROM detection_result WHERE task_id = ?"));
    q.addBindValue(taskId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

QVector<DetectionResult> InferRepo::results(int taskId, int limit)
{
    QVector<DetectionResult> out;
    QString sql = QStringLiteral("SELECT %1 FROM detection_result WHERE task_id = ? ORDER BY id")
                      .arg(QString::fromLatin1(kResultCols));
    if (limit > 0)
        sql += QStringLiteral(" LIMIT ?");
    QSqlQuery q(Db::instance().handle());
    q.prepare(sql);
    q.addBindValue(taskId);
    if (limit > 0)
        q.addBindValue(limit);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next())
        out.append(mapResult(q));
    return out;
}

int InferRepo::resultCount(int taskId)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT COUNT(*) FROM detection_result WHERE task_id = ?"));
    q.addBindValue(taskId);
    if (!q.exec() || !q.next())
        return 0;
    return q.value(0).toInt();
}

bool InferRepo::recomputeTaskSummary(int taskId)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE infer_task SET "
        "  total_objects = (SELECT COUNT(*) FROM detection_result WHERE task_id = ?), "
        "  avg_conf      = (SELECT AVG(conf)  FROM detection_result WHERE task_id = ?) "
        "WHERE id = ?"));
    q.addBindValue(taskId);
    q.addBindValue(taskId);
    q.addBindValue(taskId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

DetectionResult InferRepo::makeResult(int imageId, const QString& imagePath,
                                      int classId, const QString& className,
                                      double conf, double x1, double y1, double x2, double y2,
                                      int trackId, int frameIndex)
{
    DetectionResult r;
    r.imageId    = imageId;
    r.imagePath  = imagePath;
    r.classId    = classId;
    r.className  = className;
    r.conf       = conf;
    r.x1 = x1;
    r.y1 = y1;
    r.x2 = x2;
    r.y2 = y2;
    r.trackId    = trackId;
    r.frameIndex = frameIndex;
    return r;
}
