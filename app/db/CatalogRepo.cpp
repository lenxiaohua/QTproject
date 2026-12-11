#include "CatalogRepo.h"

#include "Db.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSqlError>
#include <QSqlQuery>
#include <QStringList>

namespace {

Dataset mapDataset(const QSqlQuery& q)
{
    Dataset d;
    d.id           = q.value(0).toInt();
    d.name         = q.value(1).toString();
    d.description  = q.value(2).toString();
    d.rootPath     = q.value(3).toString();
    d.dataYamlPath = q.value(4).toString();
    d.nc           = q.value(5).toInt();
    d.splitConfig  = q.value(6).toString();
    d.imageCount   = q.value(7).toInt();
    d.labeledCount = q.value(8).toInt();
    d.status       = q.value(9).toString();
    d.ownerId      = q.value(10).isNull() ? -1 : q.value(10).toInt();
    d.createdAt    = q.value(11).toString();
    d.updatedAt    = q.value(12).toString();
    return d;
}

DatasetClass mapClass(const QSqlQuery& q)
{
    DatasetClass c;
    c.id          = q.value(0).toInt();
    c.datasetId   = q.value(1).toInt();
    c.classId     = q.value(2).toInt();
    c.name        = q.value(3).toString();
    c.color       = q.value(4).toString();
    c.description = q.value(5).toString();
    return c;
}

ImportBatch mapBatch(const QSqlQuery& q)
{
    ImportBatch b;
    b.id            = q.value(0).toInt();
    b.datasetId     = q.value(1).toInt();
    b.uploaderId    = q.value(2).isNull() ? -1 : q.value(2).toInt();
    b.sourceDir     = q.value(3).toString();
    b.scannedCount  = q.value(4).toInt();
    b.importedCount = q.value(5).toInt();
    b.dupCount      = q.value(6).toInt();
    b.mode          = q.value(7).toString();
    b.status        = q.value(8).toString();
    b.startedAt     = q.value(9).toString();
    b.finishedAt    = q.value(10).toString();
    b.note          = q.value(11).toString();
    return b;
}

// YAML 标量：带空格或冒号（Windows 盘符）时用单引号包起来
QString yamlScalar(const QString& s)
{
    if (s.isEmpty())
        return QStringLiteral("''");
    if (s.contains(QLatin1Char(' ')) || s.contains(QLatin1Char(':'))
        || s.contains(QLatin1Char('#')))
        return QStringLiteral("'%1'").arg(QString(s).replace(QLatin1Char('\''),
                                                            QStringLiteral("''")));
    return s;
}

} // namespace

// ---------------------------------------------------------------------------
//  数据集
// ---------------------------------------------------------------------------

QVector<Dataset> CatalogRepo::datasets(bool includeArchived)
{
    QVector<Dataset> out;
    QSqlQuery q(Db::instance().handle());
    const QString sql = QStringLiteral(
        "SELECT id, name, description, root_path, data_yaml_path, nc, split_config, "
        "image_count, labeled_count, status, owner_id, created_at, updated_at "
        "FROM dataset %1 ORDER BY id")
        .arg(includeArchived ? QString() : QStringLiteral("WHERE status <> 'archived'"));
    if (!q.exec(sql)) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next())
        out.append(mapDataset(q));
    return out;
}

std::optional<Dataset> CatalogRepo::datasetById(int id)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "SELECT id, name, description, root_path, data_yaml_path, nc, split_config, "
        "image_count, labeled_count, status, owner_id, created_at, updated_at "
        "FROM dataset WHERE id = ?"));
    q.addBindValue(id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapDataset(q);
}

std::optional<Dataset> CatalogRepo::datasetByName(const QString& name)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "SELECT id, name, description, root_path, data_yaml_path, nc, split_config, "
        "image_count, labeled_count, status, owner_id, created_at, updated_at "
        "FROM dataset WHERE name = ?"));
    q.addBindValue(name);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapDataset(q);
}

int CatalogRepo::insertDataset(Dataset& d)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "INSERT INTO dataset (name, description, root_path, data_yaml_path, nc, "
        "split_config, status, owner_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"));
    q.addBindValue(Db::textOrEmpty(d.name));
    q.addBindValue(Db::textOrEmpty(d.description));
    q.addBindValue(Db::textOrEmpty(d.rootPath));
    q.addBindValue(Db::textOrEmpty(d.dataYamlPath));
    q.addBindValue(d.nc);
    q.addBindValue(Db::textOrEmpty(d.splitConfig));
    q.addBindValue(Db::textOrEmpty(d.status));
    q.addBindValue(d.ownerId < 0 ? QVariant() : QVariant(d.ownerId));
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return -1;
    }
    d.id = q.lastInsertId().toInt();
    return d.id;
}

bool CatalogRepo::updateDataset(const Dataset& d)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE dataset SET name = ?, description = ?, root_path = ?, nc = ?, "
        "split_config = ?, status = ?, owner_id = ?, updated_at = ? WHERE id = ?"));
    q.addBindValue(Db::textOrEmpty(d.name));
    q.addBindValue(Db::textOrEmpty(d.description));
    q.addBindValue(Db::textOrEmpty(d.rootPath));
    q.addBindValue(d.nc);
    q.addBindValue(Db::textOrEmpty(d.splitConfig));
    q.addBindValue(Db::textOrEmpty(d.status));
    q.addBindValue(d.ownerId < 0 ? QVariant() : QVariant(d.ownerId));
    q.addBindValue(Db::nowIso());
    q.addBindValue(d.id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

bool CatalogRepo::setDatasetStatus(int id, const QString& status)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("UPDATE dataset SET status = ?, updated_at = ? WHERE id = ?"));
    q.addBindValue(status);
    q.addBindValue(Db::nowIso());
    q.addBindValue(id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

bool CatalogRepo::refreshCounters(int datasetId)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE dataset SET "
        "  image_count   = (SELECT COUNT(*) FROM image WHERE dataset_id = ?), "
        "  labeled_count = (SELECT COUNT(*) FROM image WHERE dataset_id = ? "
        "                   AND label_status IN ('pseudo','reviewed')), "
        "  nc            = (SELECT COUNT(*) FROM dataset_class WHERE dataset_id = ?), "
        "  updated_at    = ? "
        "WHERE id = ?"));
    q.addBindValue(datasetId);
    q.addBindValue(datasetId);
    q.addBindValue(datasetId);
    q.addBindValue(Db::nowIso());
    q.addBindValue(datasetId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
//  类别
// ---------------------------------------------------------------------------

QVector<DatasetClass> CatalogRepo::classes(int datasetId)
{
    QVector<DatasetClass> out;
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "SELECT id, dataset_id, class_id, name, color, description "
        "FROM dataset_class WHERE dataset_id = ? ORDER BY class_id"));
    q.addBindValue(datasetId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next())
        out.append(mapClass(q));
    return out;
}

std::optional<DatasetClass> CatalogRepo::classByClassId(int datasetId, int classId)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "SELECT id, dataset_id, class_id, name, color, description "
        "FROM dataset_class WHERE dataset_id = ? AND class_id = ?"));
    q.addBindValue(datasetId);
    q.addBindValue(classId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapClass(q);
}

int CatalogRepo::addClass(DatasetClass& c)
{
    if (c.datasetId < 0) {
        Db::instance().setError(QStringLiteral("addClass: datasetId 无效"));
        return -1;
    }
    if (c.classId < 0) {
        QSqlQuery m(Db::instance().handle());
        m.prepare(QStringLiteral(
            "SELECT COALESCE(MAX(class_id), -1) + 1 FROM dataset_class WHERE dataset_id = ?"));
        m.addBindValue(c.datasetId);
        if (!m.exec() || !m.next()) {
            Db::instance().setError(QStringLiteral("无法分配 class_id：%1")
                                        .arg(m.lastError().text()));
            return -1;
        }
        c.classId = m.value(0).toInt();
    }

    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "INSERT INTO dataset_class (dataset_id, class_id, name, color, description) "
        "VALUES (?, ?, ?, ?, ?)"));
    q.addBindValue(c.datasetId);
    q.addBindValue(c.classId);
    q.addBindValue(Db::textOrEmpty(c.name));
    q.addBindValue(Db::textOrEmpty(c.color));
    q.addBindValue(Db::textOrEmpty(c.description));
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return -1;
    }
    c.id = q.lastInsertId().toInt();
    refreshCounters(c.datasetId);
    return c.id;
}

bool CatalogRepo::updateClass(int rowId, const QString& name, const QString& color,
                              const QString& description)
{
    // 注意：这里刻意不提供改 class_id 的入口。改了就所有标签错位。
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE dataset_class SET name = ?, color = ?, description = ? WHERE id = ?"));
    q.addBindValue(Db::textOrEmpty(name));
    q.addBindValue(Db::textOrEmpty(color));
    q.addBindValue(Db::textOrEmpty(description));
    q.addBindValue(rowId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

bool CatalogRepo::removeClass(int rowId)
{
    // 先取出这个类别属于哪个数据集的哪个 class_id，再去数框
    QSqlQuery owner(Db::instance().handle());
    owner.prepare(QStringLiteral(
        "SELECT dataset_id, class_id FROM dataset_class WHERE id = ?"));
    owner.addBindValue(rowId);
    if (!owner.exec() || !owner.next()) {
        Db::instance().setError(QStringLiteral("类别 %1 不存在").arg(rowId));
        return false;
    }
    const int dsId = owner.value(0).toInt();
    const int clsId = owner.value(1).toInt();

    QSqlQuery used(Db::instance().handle());
    used.prepare(QStringLiteral(
        "SELECT COUNT(*) FROM bbox WHERE dataset_id = ? AND class_id = ?"));
    used.addBindValue(dsId);
    used.addBindValue(clsId);
    if (!used.exec() || !used.next()) {
        Db::instance().setError(used.lastError().text());
        return false;
    }
    const int n = used.value(0).toInt();
    if (n > 0) {
        Db::instance().setError(
            QStringLiteral("该类仍有 %1 个标注框，先删除或改类再删类别").arg(n));
        return false;
    }

    QSqlQuery del(Db::instance().handle());
    del.prepare(QStringLiteral("DELETE FROM dataset_class WHERE id = ?"));
    del.addBindValue(rowId);
    if (!del.exec()) {
        Db::instance().setError(del.lastError().text());
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
//  data.yaml
// ---------------------------------------------------------------------------

QString CatalogRepo::buildDataYaml(int datasetId)
{
    const auto ds = datasetById(datasetId);
    if (!ds) {
        Db::instance().setError(QStringLiteral("buildDataYaml: 数据集 %1 不存在").arg(datasetId));
        return QString();
    }
    const QVector<DatasetClass> cls = classes(datasetId);
    if (cls.isEmpty()) {
        Db::instance().setError(QStringLiteral("buildDataYaml: 数据集还没有定义类别"));
        return QString();
    }
    // YOLO 要求 names 的索引是 0..nc-1 连续；中间有空洞说明删过类别，必须修掉
    for (int i = 0; i < int(cls.size()); ++i) {
        if (cls.at(i).classId != i) {
            Db::instance().setError(
                QStringLiteral("类别 id 不连续（第 %1 个是 %2），请先修正再生成 data.yaml")
                    .arg(i).arg(cls.at(i).classId));
            return QString();
        }
    }

    QString out;
    out += QStringLiteral("# 由 app/db/schema.sql 的 dataset_class 表生成，请勿手工修改\n");
    out += QStringLiteral("# 生成时间：%1\n").arg(Db::nowIso());
    out += QStringLiteral("path: %1\n").arg(yamlScalar(ds->rootPath));
    out += QStringLiteral("train: images/train\n");
    out += QStringLiteral("val: images/val\n");
    out += QStringLiteral("nc: %1\n").arg(int(cls.size()));
    out += QStringLiteral("names:\n");
    for (const DatasetClass& c : cls)
        out += QStringLiteral("  %1: %2\n").arg(c.classId).arg(yamlScalar(c.name));
    return out;
}

bool CatalogRepo::writeDataYaml(int datasetId, const QString& yamlPath)
{
    const QString text = buildDataYaml(datasetId);
    if (text.isEmpty())
        return false;

    const QFileInfo fi(yamlPath);
    if (!fi.absoluteDir().exists() && !QDir().mkpath(fi.absolutePath())) {
        Db::instance().setError(QStringLiteral("无法创建目录：%1").arg(fi.absolutePath()));
        return false;
    }
    QFile f(yamlPath);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
        Db::instance().setError(QStringLiteral("无法写入 %1：%2")
                                    .arg(yamlPath, f.errorString()));
        return false;
    }
    f.write(text.toUtf8());
    f.close();

    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("UPDATE dataset SET data_yaml_path = ?, updated_at = ? WHERE id = ?"));
    q.addBindValue(yamlPath);
    q.addBindValue(Db::nowIso());
    q.addBindValue(datasetId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
//  上传批次
// ---------------------------------------------------------------------------

int CatalogRepo::beginImport(ImportBatch& b)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "INSERT INTO import_batch (dataset_id, uploader_id, source_dir, mode, status, "
        "scanned_count) VALUES (?, ?, ?, ?, 'running', ?)"));
    q.addBindValue(b.datasetId);
    q.addBindValue(b.uploaderId < 0 ? QVariant() : QVariant(b.uploaderId));
    q.addBindValue(Db::textOrEmpty(b.sourceDir));
    q.addBindValue(Db::textOrEmpty(b.mode));
    q.addBindValue(b.scannedCount);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return -1;
    }
    b.id = q.lastInsertId().toInt();
    return b.id;
}

bool CatalogRepo::finishImport(int batchId, int importedCount, int dupCount,
                               const QString& note, bool success)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE import_batch SET imported_count = ?, dup_count = ?, status = ?, "
        "finished_at = ?, note = ? WHERE id = ?"));
    q.addBindValue(importedCount);
    q.addBindValue(dupCount);
    q.addBindValue(success ? QStringLiteral("done") : QStringLiteral("failed"));
    q.addBindValue(Db::nowIso());
    q.addBindValue(Db::textOrEmpty(note));
    q.addBindValue(batchId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

QVector<ImportBatch> CatalogRepo::batches(int datasetId)
{
    QVector<ImportBatch> out;
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "SELECT id, dataset_id, uploader_id, source_dir, scanned_count, imported_count, "
        "dup_count, mode, status, started_at, finished_at, note "
        "FROM import_batch WHERE dataset_id = ? ORDER BY id DESC"));
    q.addBindValue(datasetId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next())
        out.append(mapBatch(q));
    return out;
}
