#include "TrainRepo.h"

#include "Db.h"

#include <QDateTime>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonValue>
#include <QSqlError>
#include <QSqlQuery>

namespace {

const char* kRunCols =
    "id, name, dataset_id, base_model, epochs, batch, imgsz, lr0, patience, freeze, seed, "
    "device, status, progress, total_epochs, started_at, finished_at, duration_s, run_dir, "
    "log_path, result_json, mAP50, mAP50_95, precision, recall, per_class_json, pid, "
    "exit_code, error_msg, created_by, created_at";

const char* kModelCols =
    "id, train_run_id, name, version, format, file_path, size_bytes, nc, class_names_json, "
    "is_deployed, note, created_at";

const char* kQuantCols =
    "id, source_model_id, target_model_id, method, quant_format, opset, calib_count, "
    "calib_source, quant_seconds, fp32_size, int8_size, size_reduction_pct, fp32_ms, "
    "int8_ms, fps_fp32, fps_int8, speedup, accuracy_drop, created_at";

double optDouble(const QVariant& v) { return v.isNull() ? -1.0 : v.toDouble(); }
int    optInt(const QVariant& v)    { return v.isNull() ? -1 : v.toInt(); }

TrainRun mapRun(const QSqlQuery& q)
{
    TrainRun r;
    r.id           = q.value(0).toInt();
    r.name         = q.value(1).toString();
    r.datasetId    = optInt(q.value(2));
    r.baseModel    = q.value(3).toString();
    r.epochs       = q.value(4).toInt();
    r.batch        = q.value(5).toInt();
    r.imgsz        = q.value(6).toInt();
    r.lr0          = q.value(7).toDouble();
    r.patience     = q.value(8).toInt();
    r.freeze       = q.value(9).toInt();
    r.seed         = q.value(10).toInt();
    r.device       = q.value(11).toString();
    r.status       = q.value(12).toString();
    r.progress     = q.value(13).toInt();
    r.totalEpochs  = q.value(14).toInt();
    r.startedAt    = q.value(15).toString();
    r.finishedAt   = q.value(16).toString();
    r.durationS    = q.value(17).toDouble();
    r.runDir       = q.value(18).toString();
    r.logPath      = q.value(19).toString();
    r.resultJson   = q.value(20).toString();
    r.mAP50        = optDouble(q.value(21));
    r.mAP50_95     = optDouble(q.value(22));
    r.precision    = optDouble(q.value(23));
    r.recall       = optDouble(q.value(24));
    r.perClassJson = q.value(25).toString();
    r.pid          = optInt(q.value(26));
    r.exitCode     = optInt(q.value(27));
    r.errorMsg     = q.value(28).toString();
    r.createdBy    = optInt(q.value(29));
    r.createdAt    = q.value(30).toString();
    return r;
}

ModelInfo mapModel(const QSqlQuery& q)
{
    ModelInfo m;
    m.id             = q.value(0).toInt();
    m.trainRunId     = optInt(q.value(1));
    m.name           = q.value(2).toString();
    m.version        = q.value(3).toString();
    m.format         = q.value(4).toString();
    m.filePath       = q.value(5).toString();
    m.sizeBytes      = q.value(6).toLongLong();
    m.nc             = q.value(7).toInt();
    m.classNamesJson = q.value(8).toString();
    m.isDeployed     = q.value(9).toInt() != 0;
    m.note           = q.value(10).toString();
    m.createdAt      = q.value(11).toString();
    return m;
}

QuantizeRecord mapQuant(const QSqlQuery& q)
{
    QuantizeRecord r;
    r.id               = q.value(0).toInt();
    r.sourceModelId    = q.value(1).toInt();
    r.targetModelId    = q.value(2).toInt();
    r.method           = q.value(3).toString();
    r.quantFormat      = q.value(4).toString();
    r.opset            = q.value(5).toInt();
    r.calibCount       = q.value(6).toInt();
    r.calibSource      = q.value(7).toString();
    r.quantSeconds     = q.value(8).toDouble();
    r.fp32Size         = q.value(9).toLongLong();
    r.int8Size         = q.value(10).toLongLong();
    r.sizeReductionPct = q.value(11).toDouble();
    r.fp32Ms           = q.value(12).toDouble();
    r.int8Ms           = q.value(13).toDouble();
    r.fpsFp32          = q.value(14).toDouble();
    r.fpsInt8          = q.value(15).toDouble();
    r.speedup          = q.value(16).toDouble();
    r.accuracyDrop     = q.value(17).toDouble();
    r.createdAt        = q.value(18).toString();
    return r;
}

QJsonObject readJson(const QString& path, QString* err)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        if (err) *err = QStringLiteral("无法读取 %1").arg(path);
        return {};
    }
    QJsonParseError pe{};
    const QJsonDocument doc = QJsonDocument::fromJson(f.readAll(), &pe);
    f.close();
    if (pe.error != QJsonParseError::NoError || !doc.isObject()) {
        if (err) *err = QStringLiteral("JSON 解析失败：%1（偏移 %2）")
                            .arg(pe.errorString()).arg(pe.offset);
        return {};
    }
    return doc.object();
}

} // namespace

// ---------------------------------------------------------------------------
//  训练任务
// ---------------------------------------------------------------------------

int TrainRepo::createRun(TrainRun& r)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "INSERT INTO train_run (name, dataset_id, base_model, epochs, batch, imgsz, lr0, "
        "patience, freeze, seed, device, status, total_epochs, run_dir, log_path, created_by) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?)"));
    q.addBindValue(r.name);
    q.addBindValue(r.datasetId < 0 ? QVariant() : QVariant(r.datasetId));
    q.addBindValue(r.baseModel);
    q.addBindValue(r.epochs);
    q.addBindValue(r.batch);
    q.addBindValue(r.imgsz);
    q.addBindValue(r.lr0);
    q.addBindValue(r.patience);
    q.addBindValue(r.freeze);
    q.addBindValue(r.seed);
    q.addBindValue(r.device);
    q.addBindValue(r.epochs);
    q.addBindValue(r.runDir);
    q.addBindValue(r.logPath);
    q.addBindValue(r.createdBy < 0 ? QVariant() : QVariant(r.createdBy));
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return -1;
    }
    r.id = q.lastInsertId().toInt();
    return r.id;
}

bool TrainRepo::markRunning(int runId, int pid)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE train_run SET status = 'running', started_at = ?, pid = ?, "
        "exit_code = NULL, error_msg = '' WHERE id = ?"));
    q.addBindValue(Db::nowIso());
    q.addBindValue(pid < 0 ? QVariant() : QVariant(pid));
    q.addBindValue(runId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

bool TrainRepo::updateProgress(int runId, int epochsDone, int totalEpochs)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE train_run SET progress = ?, total_epochs = ? WHERE id = ?"));
    q.addBindValue(epochsDone);
    q.addBindValue(totalEpochs);
    q.addBindValue(runId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

bool TrainRepo::finishRun(const TrainRun& r, bool success)
{
    const QString now = Db::nowIso();
    double duration = r.durationS;
    if (duration <= 0.0 && !r.startedAt.isEmpty()) {
        const QDateTime start = QDateTime::fromString(r.startedAt, Qt::ISODate);
        if (start.isValid())
            duration = start.secsTo(QDateTime::currentDateTime());
    }

    QSqlQuery q(Db::instance().handle());
    // 指标用 COALESCE：先 ingestResultJson() 再 finishRun() 时，
    // 传进来的 -1 不会把刚导入的 mAP 覆盖成 NULL
    q.prepare(QStringLiteral(
        "UPDATE train_run SET status = ?, finished_at = ?, duration_s = ?, "
        "mAP50 = COALESCE(?, mAP50), mAP50_95 = COALESCE(?, mAP50_95), "
        "precision = COALESCE(?, precision), recall = COALESCE(?, recall), "
        "per_class_json = COALESCE(NULLIF(?, '[]'), per_class_json), "
        "result_json = CASE WHEN ? = '' THEN result_json ELSE ? END, "
        "run_dir = CASE WHEN ? = '' THEN run_dir ELSE ? END, "
        "error_msg = ?, exit_code = ? WHERE id = ?"));
    q.addBindValue(success ? QStringLiteral("done") : QStringLiteral("failed"));
    q.addBindValue(now);
    q.addBindValue(duration);
    q.addBindValue(Db::nullIfNegative(r.mAP50));
    q.addBindValue(Db::nullIfNegative(r.mAP50_95));
    q.addBindValue(Db::nullIfNegative(r.precision));
    q.addBindValue(Db::nullIfNegative(r.recall));
    q.addBindValue(r.perClassJson);
    q.addBindValue(r.resultJson);
    q.addBindValue(r.resultJson);
    q.addBindValue(r.runDir);
    q.addBindValue(r.runDir);
    q.addBindValue(r.errorMsg);
    q.addBindValue(r.exitCode == -999 ? QVariant() : QVariant(r.exitCode));
    q.addBindValue(r.id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

bool TrainRepo::markFailed(int runId, const QString& errorMsg, int exitCode)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE train_run SET status = 'failed', finished_at = ?, error_msg = ?, "
        "exit_code = ? WHERE id = ?"));
    q.addBindValue(Db::nowIso());
    q.addBindValue(errorMsg);
    q.addBindValue(exitCode < 0 ? QVariant() : QVariant(exitCode));
    q.addBindValue(runId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

std::optional<TrainRun> TrainRepo::runById(int id)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT %1 FROM train_run WHERE id = ?").arg(QString::fromLatin1(kRunCols)));
    q.addBindValue(id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapRun(q);
}

QVector<TrainRun> TrainRepo::runs(int datasetId, int limit)
{
    QVector<TrainRun> out;
    QString sql = QStringLiteral("SELECT %1 FROM train_run").arg(QString::fromLatin1(kRunCols));
    if (datasetId >= 0)
        sql += QStringLiteral(" WHERE dataset_id = ?");
    sql += QStringLiteral(" ORDER BY id DESC LIMIT ?");

    QSqlQuery q(Db::instance().handle());
    q.prepare(sql);
    if (datasetId >= 0)
        q.addBindValue(datasetId);
    q.addBindValue(limit);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next())
        out.append(mapRun(q));
    return out;
}

// ---------------------------------------------------------------------------
//  逐轮曲线
// ---------------------------------------------------------------------------

bool TrainRepo::appendEpoch(const TrainEpoch& e)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "INSERT INTO train_epoch (run_id, epoch, box_loss, cls_loss, dfl_loss, precision, "
        "recall, mAP50, mAP50_95, lr) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(run_id, epoch) DO UPDATE SET box_loss = excluded.box_loss, "
        "cls_loss = excluded.cls_loss, dfl_loss = excluded.dfl_loss, "
        "precision = excluded.precision, recall = excluded.recall, "
        "mAP50 = excluded.mAP50, mAP50_95 = excluded.mAP50_95, lr = excluded.lr"));
    q.addBindValue(e.runId);
    q.addBindValue(e.epoch);
    q.addBindValue(e.boxLoss);
    q.addBindValue(e.clsLoss);
    q.addBindValue(e.dflLoss);
    q.addBindValue(e.precision);
    q.addBindValue(e.recall);
    q.addBindValue(e.mAP50);
    q.addBindValue(e.mAP50_95);
    q.addBindValue(e.lr);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

bool TrainRepo::appendEpochs(const QVector<TrainEpoch>& list)
{
    return Db::instance().transaction([&]() -> bool {
        for (const TrainEpoch& e : list) {
            if (!appendEpoch(e))
                return false;
        }
        return true;
    });
}

QVector<TrainEpoch> TrainRepo::epochs(int runId)
{
    QVector<TrainEpoch> out;
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "SELECT id, run_id, epoch, box_loss, cls_loss, dfl_loss, precision, recall, "
        "mAP50, mAP50_95, lr FROM train_epoch WHERE run_id = ? ORDER BY epoch"));
    q.addBindValue(runId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next()) {
        TrainEpoch e;
        e.id       = q.value(0).toInt();
        e.runId    = q.value(1).toInt();
        e.epoch    = q.value(2).toInt();
        e.boxLoss  = q.value(3).toDouble();
        e.clsLoss  = q.value(4).toDouble();
        e.dflLoss  = q.value(5).toDouble();
        e.precision = q.value(6).toDouble();
        e.recall   = q.value(7).toDouble();
        e.mAP50    = q.value(8).toDouble();
        e.mAP50_95 = q.value(9).toDouble();
        e.lr       = q.value(10).toDouble();
        out.append(e);
    }
    return out;
}

bool TrainRepo::ingestResultJson(int runId, const QString& jsonPath)
{
    QString err;
    const QJsonObject o = readJson(jsonPath, &err);
    if (o.isEmpty()) {
        Db::instance().setError(err);
        return false;
    }
    const QJsonObject metrics = o.value(QStringLiteral("metrics")).toObject();
    const QJsonObject hp = o.value(QStringLiteral("hyperparams")).toObject();

    double mAP50 = -1.0, mAP50_95 = -1.0, prec = -1.0, rec = -1.0;
    auto pick = [&metrics](const char* key) -> double {
        const QJsonValue v = metrics.value(QString::fromLatin1(key));
        return v.isDouble() ? v.toDouble() : -1.0;
    };
    mAP50    = pick("map50");
    mAP50_95 = pick("map");
    prec     = pick("precision");
    rec      = pick("recall");

    QString perClass = QStringLiteral("[]");
    if (metrics.contains(QStringLiteral("per_class"))) {
        perClass = QString::fromUtf8(QJsonDocument(
            metrics.value(QStringLiteral("per_class")).toObject()).toJson(QJsonDocument::Compact));
    }

    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE train_run SET result_json = ?, mAP50 = ?, mAP50_95 = ?, precision = ?, "
        "recall = ?, per_class_json = ?, run_dir = ?, base_model = ?, "
        "epochs = COALESCE(?, epochs), batch = COALESCE(?, batch), "
        "imgsz = COALESCE(?, imgsz), lr0 = COALESCE(?, lr0), device = COALESCE(?, device) "
        "WHERE id = ?"));
    q.addBindValue(jsonPath);
    q.addBindValue(Db::nullIfNegative(mAP50));
    q.addBindValue(Db::nullIfNegative(mAP50_95));
    q.addBindValue(Db::nullIfNegative(prec));
    q.addBindValue(Db::nullIfNegative(rec));
    q.addBindValue(perClass);
    q.addBindValue(o.value(QStringLiteral("run_dir")).toString());
    q.addBindValue(o.value(QStringLiteral("model")).toString());
    q.addBindValue(hp.contains(QStringLiteral("epochs")) ? hp.value(QStringLiteral("epochs")).toInt() : QVariant());
    q.addBindValue(hp.contains(QStringLiteral("batch")) ? hp.value(QStringLiteral("batch")).toInt() : QVariant());
    q.addBindValue(hp.contains(QStringLiteral("imgsz")) ? hp.value(QStringLiteral("imgsz")).toInt() : QVariant());
    q.addBindValue(hp.contains(QStringLiteral("lr0")) ? hp.value(QStringLiteral("lr0")).toDouble() : QVariant());
    q.addBindValue(hp.contains(QStringLiteral("device")) ? hp.value(QStringLiteral("device")).toString() : QVariant());
    q.addBindValue(runId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
//  模型
// ---------------------------------------------------------------------------

int TrainRepo::insertModel(ModelInfo& m)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "INSERT INTO model (train_run_id, name, version, format, file_path, size_bytes, nc, "
        "class_names_json, is_deployed, note) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)"));
    q.addBindValue(m.trainRunId < 0 ? QVariant() : QVariant(m.trainRunId));
    q.addBindValue(m.name);
    q.addBindValue(m.version);
    q.addBindValue(m.format);
    q.addBindValue(m.filePath);
    q.addBindValue(m.sizeBytes);
    q.addBindValue(m.nc);
    q.addBindValue(m.classNamesJson);
    q.addBindValue(m.note);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return -1;
    }
    m.id = q.lastInsertId().toInt();
    m.isDeployed = false;
    return m.id;
}

bool TrainRepo::setDeployed(int modelId)
{
    // 先清零再置 1，必须在同一事务里，否则中间态会违反部分唯一索引
    return Db::instance().transaction([&]() -> bool {
        if (!clearDeployed())
            return false;
        QSqlQuery q(Db::instance().handle());
        q.prepare(QStringLiteral("UPDATE model SET is_deployed = 1 WHERE id = ?"));
        q.addBindValue(modelId);
        if (!q.exec()) {
            Db::instance().setError(q.lastError().text());
            return false;
        }
        if (q.numRowsAffected() == 0) {
            Db::instance().setError(QStringLiteral("模型 %1 不存在").arg(modelId));
            return false;
        }
        return true;
    });
}

bool TrainRepo::clearDeployed()
{
    QSqlQuery q(Db::instance().handle());
    if (!q.exec(QStringLiteral("UPDATE model SET is_deployed = 0 WHERE is_deployed = 1"))) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

QVector<ModelInfo> TrainRepo::models(bool onlyDeployed)
{
    QVector<ModelInfo> out;
    QSqlQuery q(Db::instance().handle());
    const QString sql = QStringLiteral("SELECT %1 FROM model %2 ORDER BY id DESC")
                            .arg(QString::fromLatin1(kModelCols),
                                 onlyDeployed ? QStringLiteral("WHERE is_deployed = 1")
                                              : QString());
    if (!q.exec(sql)) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next())
        out.append(mapModel(q));
    return out;
}

std::optional<ModelInfo> TrainRepo::modelById(int id)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT %1 FROM model WHERE id = ?").arg(QString::fromLatin1(kModelCols)));
    q.addBindValue(id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapModel(q);
}

std::optional<ModelInfo> TrainRepo::deployedModel()
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT %1 FROM model WHERE is_deployed = 1")
                  .arg(QString::fromLatin1(kModelCols)));
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapModel(q);
}

// ---------------------------------------------------------------------------
//  量化
// ---------------------------------------------------------------------------

int TrainRepo::insertQuantize(QuantizeRecord& r)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "INSERT INTO quantize_record (source_model_id, target_model_id, method, quant_format, "
        "opset, calib_count, calib_source, quant_seconds, fp32_size, int8_size, "
        "size_reduction_pct, fp32_ms, int8_ms, fps_fp32, fps_int8, speedup, accuracy_drop) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"));
    q.addBindValue(r.sourceModelId);
    q.addBindValue(r.targetModelId);
    q.addBindValue(r.method);
    q.addBindValue(r.quantFormat);
    q.addBindValue(r.opset);
    q.addBindValue(r.calibCount);
    q.addBindValue(r.calibSource);
    q.addBindValue(r.quantSeconds);
    q.addBindValue(r.fp32Size);
    q.addBindValue(r.int8Size);
    q.addBindValue(r.sizeReductionPct);
    q.addBindValue(r.fp32Ms);
    q.addBindValue(r.int8Ms);
    q.addBindValue(r.fpsFp32);
    q.addBindValue(r.fpsInt8);
    q.addBindValue(r.speedup);
    q.addBindValue(r.accuracyDrop);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return -1;
    }
    r.id = q.lastInsertId().toInt();
    return r.id;
}

std::optional<QuantizeRecord> TrainRepo::latestQuantize(int sourceModelId)
{
    QSqlQuery q(Db::instance().handle());
    QString sql = QStringLiteral("SELECT %1 FROM quantize_record").arg(QString::fromLatin1(kQuantCols));
    if (sourceModelId >= 0)
        sql += QStringLiteral(" WHERE source_model_id = ?");
    sql += QStringLiteral(" ORDER BY id DESC LIMIT 1");
    q.prepare(sql);
    if (sourceModelId >= 0)
        q.addBindValue(sourceModelId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapQuant(q);
}

bool TrainRepo::ingestQuantReport(const QString& jsonPath, int sourceModelId, int targetModelId)
{
    QString err;
    const QJsonObject o = readJson(jsonPath, &err);
    if (o.isEmpty()) {
        Db::instance().setError(err);
        return false;
    }

    const QJsonObject models    = o.value(QStringLiteral("models")).toObject();
    const QJsonObject fp32      = models.value(QStringLiteral("fp32")).toObject();
    const QJsonObject int8      = models.value(QStringLiteral("int8")).toObject();
    const QJsonObject bench     = o.value(QStringLiteral("benchmark")).toObject();
    const QJsonObject bFp32     = bench.value(QStringLiteral("fp32")).toObject();
    const QJsonObject bInt8     = bench.value(QStringLiteral("int8")).toObject();
    const QJsonObject calib     = o.value(QStringLiteral("calibration")).toObject();
    const QJsonObject comparison = o.value(QStringLiteral("comparison")).toObject();

    QuantizeRecord r;
    r.sourceModelId    = sourceModelId;
    r.targetModelId    = targetModelId;
    r.method           = o.value(QStringLiteral("method")).toString(QStringLiteral("static"));
    r.quantFormat      = o.value(QStringLiteral("quant_format")).toString(QStringLiteral("qdq"));
    r.opset            = o.value(QStringLiteral("opset")).toInt(17);
    r.calibCount       = calib.value(QStringLiteral("count")).toInt();
    r.calibSource      = calib.value(QStringLiteral("source")).toString();
    r.quantSeconds     = o.value(QStringLiteral("quantize_seconds")).toDouble();
    r.fp32Size         = static_cast<qint64>(fp32.value(QStringLiteral("size_bytes")).toDouble());
    r.int8Size         = static_cast<qint64>(int8.value(QStringLiteral("size_bytes")).toDouble());
    r.sizeReductionPct = comparison.value(QStringLiteral("size_reduction_pct")).toDouble();
    r.speedup          = comparison.value(QStringLiteral("speedup")).toDouble();
    r.fp32Ms           = bFp32.value(QStringLiteral("mean_ms")).toDouble();
    r.int8Ms           = bInt8.value(QStringLiteral("mean_ms")).toDouble();
    r.fpsFp32          = bFp32.value(QStringLiteral("fps")).toDouble();
    r.fpsInt8          = bInt8.value(QStringLiteral("fps")).toDouble();

    return insertQuantize(r) > 0;
}
