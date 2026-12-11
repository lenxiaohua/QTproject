#include "ImageRepo.h"

#include "Db.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSqlError>
#include <QSqlQuery>
#include <QStringList>
#include <QTextStream>

namespace {

const char* kImageCols =
    "id, dataset_id, import_batch_id, uploader_id, file_path, file_name, width, height, "
    "file_size, sha256, split, label_source, label_status, box_count, min_conf, mean_conf, "
    "labeler_id, reviewer_id, label_seconds, labeled_at, reviewed_at, created_at, updated_at";

const char* kBboxCols =
    "id, image_id, dataset_id, class_id, x_center, y_center, w, h, conf, source, "
    "is_verified, created_by, created_at, updated_at";

int optInt(const QVariant& v) { return v.isNull() ? -1 : v.toInt(); }
double optDouble(const QVariant& v) { return v.isNull() ? -1.0 : v.toDouble(); }

Image mapImage(const QSqlQuery& q)
{
    Image i;
    i.id            = q.value(0).toInt();
    i.datasetId     = q.value(1).toInt();
    i.importBatchId = optInt(q.value(2));
    i.uploaderId    = optInt(q.value(3));
    i.filePath      = q.value(4).toString();
    i.fileName      = q.value(5).toString();
    i.width         = q.value(6).toInt();
    i.height        = q.value(7).toInt();
    i.fileSize      = q.value(8).toLongLong();
    i.sha256        = q.value(9).toString();
    i.split         = q.value(10).toString();
    i.labelSource   = q.value(11).toString();
    i.labelStatus   = q.value(12).toString();
    i.boxCount      = q.value(13).toInt();
    i.minConf       = optDouble(q.value(14));
    i.meanConf      = optDouble(q.value(15));
    i.labelerId     = optInt(q.value(16));
    i.reviewerId    = optInt(q.value(17));
    i.labelSeconds  = q.value(18).toInt();
    i.labeledAt     = q.value(19).toString();
    i.reviewedAt    = q.value(20).toString();
    i.createdAt     = q.value(21).toString();
    i.updatedAt     = q.value(22).toString();
    return i;
}

Bbox mapBbox(const QSqlQuery& q)
{
    Bbox b;
    b.id         = q.value(0).toInt();
    b.imageId    = q.value(1).toInt();
    b.datasetId  = q.value(2).toInt();
    b.classId    = q.value(3).toInt();
    b.xCenter    = q.value(4).toDouble();
    b.yCenter    = q.value(5).toDouble();
    b.w          = q.value(6).toDouble();
    b.h          = q.value(7).toDouble();
    b.conf       = optDouble(q.value(8));
    b.source     = q.value(9).toString();
    b.isVerified = q.value(10).toInt() != 0;
    b.createdBy  = optInt(q.value(11));
    b.createdAt  = q.value(12).toString();
    b.updatedAt  = q.value(13).toString();
    return b;
}

// 操作日志：标注被改坏时能追到人
bool logOp(int userId, const QString& action, const QString& table, int targetId,
           const QString& detailJson = QStringLiteral("{}"))
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "INSERT INTO operation_log (user_id, action, target_table, target_id, detail_json) "
        "VALUES (?, ?, ?, ?, ?)"));
    q.addBindValue(userId < 0 ? QVariant() : QVariant(userId));
    q.addBindValue(Db::textOrEmpty(action));
    q.addBindValue(Db::textOrEmpty(table));
    q.addBindValue(targetId);
    q.addBindValue(Db::textOrEmpty(detailJson));
    return q.exec();
}

} // namespace

// ---------------------------------------------------------------------------
//  图片
// ---------------------------------------------------------------------------

int ImageRepo::insert(Image& img)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "INSERT INTO image (dataset_id, import_batch_id, uploader_id, file_path, file_name, "
        "width, height, file_size, sha256, split, label_source, label_status, box_count) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"));
    q.addBindValue(img.datasetId);
    q.addBindValue(img.importBatchId < 0 ? QVariant() : QVariant(img.importBatchId));
    q.addBindValue(img.uploaderId < 0 ? QVariant() : QVariant(img.uploaderId));
    q.addBindValue(Db::textOrEmpty(img.filePath));
    q.addBindValue(Db::textOrEmpty(img.fileName));
    q.addBindValue(img.width);
    q.addBindValue(img.height);
    q.addBindValue(img.fileSize);
    q.addBindValue(Db::textOrEmpty(img.sha256));
    q.addBindValue(Db::textOrEmpty(img.split));
    q.addBindValue(Db::textOrEmpty(img.labelSource));
    q.addBindValue(Db::textOrEmpty(img.labelStatus));
    q.addBindValue(img.boxCount);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return -1;
    }
    img.id = q.lastInsertId().toInt();
    return img.id;
}

bool ImageRepo::updateMeta(const Image& img)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE image SET width = ?, height = ?, file_size = ?, sha256 = ?, split = ?, "
        "updated_at = ? WHERE id = ?"));
    q.addBindValue(img.width);
    q.addBindValue(img.height);
    q.addBindValue(img.fileSize);
    q.addBindValue(Db::textOrEmpty(img.sha256));
    q.addBindValue(Db::textOrEmpty(img.split));
    q.addBindValue(Db::nowIso());
    q.addBindValue(img.id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

bool ImageRepo::remove(int imageId)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("DELETE FROM image WHERE id = ?"));
    q.addBindValue(imageId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

std::optional<Image> ImageRepo::byId(int id)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT %1 FROM image WHERE id = ?").arg(QString::fromLatin1(kImageCols)));
    q.addBindValue(id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapImage(q);
}

std::optional<Image> ImageRepo::byFileName(int datasetId, const QString& fileName)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT %1 FROM image WHERE dataset_id = ? AND file_name = ?")
                  .arg(QString::fromLatin1(kImageCols)));
    q.addBindValue(datasetId);
    q.addBindValue(fileName);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapImage(q);
}

QVector<Image> ImageRepo::list(int datasetId, const QString& status, int limit, int offset)
{
    QVector<Image> out;
    QString sql = QStringLiteral("SELECT %1 FROM image WHERE dataset_id = ?")
                      .arg(QString::fromLatin1(kImageCols));
    if (!status.isEmpty())
        sql += QStringLiteral(" AND label_status = ?");
    sql += QStringLiteral(" ORDER BY id LIMIT ? OFFSET ?");

    QSqlQuery q(Db::instance().handle());
    q.prepare(sql);
    q.addBindValue(datasetId);
    if (!status.isEmpty())
        q.addBindValue(status);
    q.addBindValue(limit);
    q.addBindValue(offset);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next())
        out.append(mapImage(q));
    return out;
}

int ImageRepo::count(int datasetId, const QString& status)
{
    QSqlQuery q(Db::instance().handle());
    if (status.isEmpty()) {
        q.prepare(QStringLiteral("SELECT COUNT(*) FROM image WHERE dataset_id = ?"));
        q.addBindValue(datasetId);
    } else {
        q.prepare(QStringLiteral(
            "SELECT COUNT(*) FROM image WHERE dataset_id = ? AND label_status = ?"));
        q.addBindValue(datasetId);
        q.addBindValue(status);
    }
    if (!q.exec() || !q.next())
        return 0;
    return q.value(0).toInt();
}

std::optional<Image> ImageRepo::nextPending(int datasetId, int afterId)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "SELECT %1 FROM image WHERE dataset_id = ? AND label_status = 'pending' AND id > ? "
        "ORDER BY id LIMIT 1").arg(QString::fromLatin1(kImageCols)));
    q.addBindValue(datasetId);
    q.addBindValue(afterId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapImage(q);
}

std::optional<Image> ImageRepo::nextPseudo(int datasetId, int afterId)
{
    // 优先复核置信度最低的：needs_review 的语义就是"机器最没把握的"
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "SELECT %1 FROM image WHERE dataset_id = ? AND label_status = 'pseudo' AND id > ? "
        "ORDER BY COALESCE(min_conf, 0), id LIMIT 1").arg(QString::fromLatin1(kImageCols)));
    q.addBindValue(datasetId);
    q.addBindValue(afterId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapImage(q);
}

// ---------------------------------------------------------------------------
//  标注框
// ---------------------------------------------------------------------------

QVector<Bbox> ImageRepo::boxes(int imageId)
{
    QVector<Bbox> out;
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT %1 FROM bbox WHERE image_id = ? ORDER BY id")
                  .arg(QString::fromLatin1(kBboxCols)));
    q.addBindValue(imageId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next())
        out.append(mapBbox(q));
    return out;
}

int ImageRepo::boxCount(int imageId)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT COUNT(*) FROM bbox WHERE image_id = ?"));
    q.addBindValue(imageId);
    if (!q.exec() || !q.next())
        return 0;
    return q.value(0).toInt();
}

bool ImageRepo::saveBoxes(int imageId, const QVector<Bbox>& boxes, int userId,
                          int labelSeconds, bool markReviewed)
{
    return Db::instance().transaction([&]() -> bool {
        // 1) 取出所属数据集 —— bbox 的复合外键必须带 dataset_id
        int datasetId = -1;
        QString oldSource;
        {
            QSqlQuery q(Db::instance().handle());
            q.prepare(QStringLiteral(
                "SELECT dataset_id, label_source FROM image WHERE id = ?"));
            q.addBindValue(imageId);
            if (!q.exec() || !q.next()) {
                Db::instance().setError(QStringLiteral("图片 %1 不存在").arg(imageId));
                return false;
            }
            datasetId = q.value(0).toInt();
            oldSource = q.value(1).toString();
        }

        // 2) 删旧框
        {
            QSqlQuery del(Db::instance().handle());
            del.prepare(QStringLiteral("DELETE FROM bbox WHERE image_id = ?"));
            del.addBindValue(imageId);
            if (!del.exec()) {
                Db::instance().setError(del.lastError().text());
                return false;
            }
        }

        // 3) 插新框
        for (const Bbox& b : boxes) {
            QSqlQuery ins(Db::instance().handle());
            ins.prepare(QStringLiteral(
                "INSERT INTO bbox (image_id, dataset_id, class_id, x_center, y_center, w, h, "
                "conf, source, is_verified, created_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"));
            ins.addBindValue(imageId);
            ins.addBindValue(datasetId);
            ins.addBindValue(b.classId);
            ins.addBindValue(b.xCenter);
            ins.addBindValue(b.yCenter);
            ins.addBindValue(b.w > 0.0 ? b.w : 1e-6);   // CHECK(w > 0)
            ins.addBindValue(b.h > 0.0 ? b.h : 1e-6);
            ins.addBindValue(b.conf < 0.0 ? QVariant() : QVariant(b.conf));
            ins.addBindValue(b.source);
            ins.addBindValue(b.isVerified ? 1 : 0);
            ins.addBindValue(userId < 0 ? QVariant() : QVariant(userId));
            if (!ins.exec()) {
                // 这里最常见的就是复合外键失败：class_id 不属于本数据集
                Db::instance().setError(
                    QStringLiteral("写入标注框失败（类别 %1 可能不属于该数据集）：%2")
                        .arg(b.classId).arg(ins.lastError().text()));
                return false;
            }
        }

        // 4) 更新图片状态
        const QString newSource = (oldSource == QStringLiteral("auto"))
                                      ? QStringLiteral("auto")
                                      : QStringLiteral("manual");
        const QString newStatus = markReviewed ? QStringLiteral("reviewed")
                                               : QStringLiteral("pseudo");
        const QString now = Db::nowIso();
        double minConf = -1.0;
        double sumConf = 0.0;
        int nConf = 0;
        for (const Bbox& b : boxes) {
            if (b.conf >= 0.0) {
                minConf = (minConf < 0.0) ? b.conf : qMin(minConf, b.conf);
                sumConf += b.conf;
                ++nConf;
            }
        }
        const double meanConf = nConf > 0 ? sumConf / nConf : -1.0;

        QSqlQuery upd(Db::instance().handle());
        upd.prepare(QStringLiteral(
            "UPDATE image SET box_count = ?, label_source = ?, label_status = ?, "
            "labeler_id = ?, reviewer_id = ?, label_seconds = ?, labeled_at = ?, "
            "reviewed_at = ?, min_conf = ?, mean_conf = ?, updated_at = ? WHERE id = ?"));
        upd.addBindValue(static_cast<int>(boxes.size()));
        upd.addBindValue(newSource);
        upd.addBindValue(newStatus);
        upd.addBindValue(userId < 0 ? QVariant() : QVariant(userId));
        upd.addBindValue(markReviewed && userId >= 0 ? QVariant(userId) : QVariant());
        upd.addBindValue(qMax(0, labelSeconds));
        upd.addBindValue(now);
        upd.addBindValue(markReviewed ? QVariant(now) : QVariant());
        upd.addBindValue(Db::nullIfNegative(minConf));
        upd.addBindValue(Db::nullIfNegative(meanConf));
        upd.addBindValue(now);
        upd.addBindValue(imageId);
        if (!upd.exec()) {
            Db::instance().setError(upd.lastError().text());
            return false;
        }

        // 5) 留痕
        logOp(userId, QStringLiteral("save_boxes"), QStringLiteral("image"), imageId,
              QStringLiteral("{\"boxes\":%1,\"status\":\"%2\"}")
                  .arg(static_cast<int>(boxes.size())).arg(newStatus));
        return true;
    });
}

bool ImageRepo::markPseudo(int imageId, const QVector<Bbox>& boxes,
                           double minConf, double meanConf, int userId)
{
    return Db::instance().transaction([&]() -> bool {
        int datasetId = -1;
        {
            QSqlQuery q(Db::instance().handle());
            q.prepare(QStringLiteral("SELECT dataset_id FROM image WHERE id = ?"));
            q.addBindValue(imageId);
            if (!q.exec() || !q.next()) {
                Db::instance().setError(QStringLiteral("图片 %1 不存在").arg(imageId));
                return false;
            }
            datasetId = q.value(0).toInt();
        }

        {
            QSqlQuery del(Db::instance().handle());
            del.prepare(QStringLiteral("DELETE FROM bbox WHERE image_id = ?"));
            del.addBindValue(imageId);
            if (!del.exec()) {
                Db::instance().setError(del.lastError().text());
                return false;
            }
        }

        for (const Bbox& b : boxes) {
            QSqlQuery ins(Db::instance().handle());
            ins.prepare(QStringLiteral(
                "INSERT INTO bbox (image_id, dataset_id, class_id, x_center, y_center, w, h, "
                "conf, source, is_verified) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'auto', 0)"));
            ins.addBindValue(imageId);
            ins.addBindValue(datasetId);
            ins.addBindValue(b.classId);
            ins.addBindValue(b.xCenter);
            ins.addBindValue(b.yCenter);
            ins.addBindValue(b.w > 0.0 ? b.w : 1e-6);
            ins.addBindValue(b.h > 0.0 ? b.h : 1e-6);
            ins.addBindValue(b.conf < 0.0 ? QVariant() : QVariant(b.conf));
            if (!ins.exec()) {
                Db::instance().setError(ins.lastError().text());
                return false;
            }
        }

        QSqlQuery upd(Db::instance().handle());
        upd.prepare(QStringLiteral(
            "UPDATE image SET box_count = ?, label_source = 'auto', label_status = 'pseudo', "
            "min_conf = ?, mean_conf = ?, updated_at = ? WHERE id = ?"));
        upd.addBindValue(static_cast<int>(boxes.size()));
        upd.addBindValue(Db::nullIfNegative(minConf));
        upd.addBindValue(Db::nullIfNegative(meanConf));
        upd.addBindValue(Db::nowIso());
        upd.addBindValue(imageId);
        if (!upd.exec()) {
            Db::instance().setError(upd.lastError().text());
            return false;
        }
        logOp(userId, QStringLiteral("mark_pseudo"), QStringLiteral("image"), imageId,
              QStringLiteral("{\"boxes\":%1}").arg(static_cast<int>(boxes.size())));
        return true;
    });
}

bool ImageRepo::clearLabels(int imageId)
{
    return Db::instance().transaction([&]() -> bool {
        QSqlQuery del(Db::instance().handle());
        del.prepare(QStringLiteral("DELETE FROM bbox WHERE image_id = ?"));
        del.addBindValue(imageId);
        if (!del.exec()) {
            Db::instance().setError(del.lastError().text());
            return false;
        }
        QSqlQuery upd(Db::instance().handle());
        upd.prepare(QStringLiteral(
            "UPDATE image SET box_count = 0, label_source = 'none', label_status = 'pending', "
            "min_conf = NULL, mean_conf = NULL, labeler_id = NULL, reviewer_id = NULL, "
            "labeled_at = NULL, reviewed_at = NULL, updated_at = ? WHERE id = ?"));
        upd.addBindValue(Db::nowIso());
        upd.addBindValue(imageId);
        if (!upd.exec()) {
            Db::instance().setError(upd.lastError().text());
            return false;
        }
        return true;
    });
}

bool ImageRepo::setSkipped(int imageId, bool skipped)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE image SET label_status = ?, updated_at = ? WHERE id = ?"));
    q.addBindValue(skipped ? QStringLiteral("skipped") : QStringLiteral("pending"));
    q.addBindValue(Db::nowIso());
    q.addBindValue(imageId);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

bool ImageRepo::setSplit(const QVector<int>& imageIds, const QString& split)
{
    return Db::instance().transaction([&]() -> bool {
        QSqlQuery q(Db::instance().handle());
        q.prepare(QStringLiteral("UPDATE image SET split = ?, updated_at = ? WHERE id = ?"));
        for (int id : imageIds) {
            q.bindValue(0, split);
            q.bindValue(1, Db::nowIso());
            q.bindValue(2, id);
            if (!q.exec()) {
                Db::instance().setError(q.lastError().text());
                return false;
            }
        }
        return true;
    });
}

bool ImageRepo::exportYoloLabels(int datasetId, const QString& labelsRoot, QString* error)
{
    const QVector<Image> imgs = list(datasetId, QString(), 1000000, 0);
    if (imgs.isEmpty()) {
        if (error) *error = QStringLiteral("数据集没有图片");
        return false;
    }

    for (const Image& img : imgs) {
        // 只导出已标注的；负样本也要写空文件，YOLO 靠空 txt 识别负样本
        if (!img.isLabeled())
            continue;

        QString sub = img.split;
        if (sub == QStringLiteral("none"))
            sub.clear();
        const QString dirPath = sub.isEmpty() ? labelsRoot
                                              : QDir(labelsRoot).filePath(sub);
        if (!QDir().mkpath(dirPath)) {
            if (error) *error = QStringLiteral("无法创建目录 %1").arg(dirPath);
            return false;
        }

        const QString txtPath = QDir(dirPath).filePath(
            QFileInfo(img.fileName).completeBaseName() + QStringLiteral(".txt"));
        QFile f(txtPath);
        if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
            if (error) *error = QStringLiteral("无法写入 %1").arg(txtPath);
            return false;
        }
        QTextStream ts(&f);
#if QT_VERSION < QT_VERSION_CHECK(6, 0, 0)
        ts.setCodec("UTF-8");   // Qt6 起默认 UTF-8，不再需要这行
#endif
        for (const Bbox& b : boxes(img.id))
            ts << b.toYoloLine() << "\n";
        f.close();
    }
    return true;
}
