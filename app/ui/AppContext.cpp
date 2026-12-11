#include "AppContext.h"

#include "AppConfig.h"
#include "CatalogRepo.h"
#include "Db.h"
#include "ImageRepo.h"
#include "UserRepo.h"

#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QSqlQuery>

namespace {

int g_currentDatasetId = -1;

QString datasetNameForFolder(const QString &imagesDir)
{
    const QString name = QFileInfo(imagesDir).fileName();
    return name.isEmpty() ? QStringLiteral("dataset") : name;
}

bool samePath(const QString &a, const QString &b)
{
    return QDir::cleanPath(QFileInfo(a).absoluteFilePath()).compare(
               QDir::cleanPath(QFileInfo(b).absoluteFilePath()), Qt::CaseInsensitive)
           == 0;
}

} // namespace

bool AppContext::openDatabase(QString *error)
{
    Db &db = Db::instance();
    if (db.isOpen())
        return true;

    const QString path = AppConfig::databasePath();
    QDir().mkpath(QFileInfo(path).absolutePath());

    if (!db.open(path)) {
        if (error)
            *error = QStringLiteral("无法打开数据库：%1\n%2")
                         .arg(QDir::toNativeSeparators(path), db.lastError());
        return false;
    }
    if (!db.initSchema()) {
        if (error)
            *error = QStringLiteral("建表失败：%1\n%2")
                         .arg(QDir::toNativeSeparators(path), db.lastError());
        return false;
    }

    // 选一个「当前数据集」，否则界面打开就是空表 —— 库里有数据却看不到，
    // 最容易让人误判成功能坏了。优先级：上次用的 > 导入脚本写的默认值 > 库里第一个。
    const QStringList keys = {QStringLiteral("current_dataset_id"),
                              QStringLiteral("default_dataset_id")};
    int picked = -1;
    for (const QString &key : keys) {
        const QString v = db.setting(key);
        if (!v.isEmpty() && v.toInt() > 0) {
            picked = v.toInt();
            break;
        }
    }
    if (picked < 0) {
        QSqlQuery q(db.handle());
        if (q.exec(QStringLiteral("SELECT id FROM dataset WHERE status <> 'archived' "
                                  "ORDER BY id LIMIT 1")) &&
            q.next()) {
            picked = q.value(0).toInt();
        }
    }
    if (picked > 0)
        setCurrentDataset(picked);

    return true;
}

bool AppContext::isDbOpen()
{
    return Db::instance().isOpen();
}

std::optional<User> AppContext::currentUser()
{
    if (!isDbOpen())
        return std::nullopt;
    if (auto user = UserRepo::current())
        return user;
    const QVector<User> users = UserRepo::all();
    if (users.isEmpty())
        return std::nullopt;
    UserRepo::setCurrent(users.first().id);
    return users.first();
}

int AppContext::currentUserId()
{
    const auto user = currentUser();
    return user ? user->id : -1;
}

bool AppContext::setCurrentUser(int userId)
{
    return isDbOpen() && UserRepo::setCurrent(userId);
}

int AppContext::currentDatasetId()
{
    return g_currentDatasetId;
}

QString AppContext::currentDatasetName()
{
    if (!isDbOpen() || g_currentDatasetId < 0)
        return QString();
    const auto ds = CatalogRepo::datasetById(g_currentDatasetId);
    return ds ? ds->name : QString();
}

void AppContext::setCurrentDataset(int datasetId)
{
    g_currentDatasetId = datasetId;
    if (isDbOpen() && datasetId > 0)
        Db::instance().setSetting(QStringLiteral("current_dataset_id"), QString::number(datasetId));
}

int AppContext::classIdByName(int datasetId, const QString &name)
{
    if (!isDbOpen() || datasetId < 0)
        return -1;
    for (const DatasetClass &c : CatalogRepo::classes(datasetId)) {
        if (c.name == name)
            return c.classId;
    }
    return -1;
}

QVector<DatasetClass> AppContext::currentClasses()
{
    if (!isDbOpen() || g_currentDatasetId < 0)
        return {};
    return CatalogRepo::classes(g_currentDatasetId);
}

int AppContext::ensureDatasetForFolder(const QString &imagesDir, const QStringList &classes,
                                       QString *error)
{
    if (!isDbOpen()) {
        if (error)
            *error = QStringLiteral("数据库未打开");
        return -1;
    }

    const QString root = QDir::cleanPath(QFileInfo(imagesDir).absoluteFilePath());

    for (const Dataset &d : CatalogRepo::datasets(true)) {
        if (samePath(d.rootPath, root)) {
            setCurrentDataset(d.id);
            return d.id;
        }
    }

    Dataset d;
    d.name = datasetNameForFolder(root);
    d.description = QStringLiteral("由标注工具打开目录时自动登记");
    d.rootPath = root;
    d.ownerId = currentUserId();
    d.status = QStringLiteral("labeling");
    const int id = CatalogRepo::insertDataset(d);
    if (id < 0) {
        if (error)
            *error = QStringLiteral("新建数据集失败：%1").arg(Db::instance().lastError());
        return -1;
    }

    QStringList names = classes;
    if (names.isEmpty())
        names << QStringLiteral("fresh") << QStringLiteral("rotten");

    for (const QString &name : names) {
        DatasetClass c;
        c.datasetId = id;
        c.classId = -1;
        c.name = name.trimmed();
        if (c.name.isEmpty())
            continue;
        CatalogRepo::addClass(c);
    }
    CatalogRepo::refreshCounters(id);
    setCurrentDataset(id);
    return id;
}

bool AppContext::saveAnnotations(const QString &absPath, const QString &relPath,
                                 const QSize &imageSize,
                                 const QVector<AnnotationBox> &boxes,
                                 int labelSeconds, QString *error)
{
    if (!isDbOpen() || g_currentDatasetId < 0)
        return true;   // 没绑库就只走 txt，属于正常降级

    const QFileInfo info(absPath);
    if (!info.exists() || imageSize.width() <= 0 || imageSize.height() <= 0) {
        if (error)
            *error = QStringLiteral("图片信息无效：%1").arg(absPath);
        return false;
    }

    const int datasetId = g_currentDatasetId;
    const int userId = currentUserId();

    int imageId = -1;
    if (auto existing = ImageRepo::byFileName(datasetId, info.fileName())) {
        imageId = existing->id;
        if (existing->width != imageSize.width() || existing->height != imageSize.height()) {
            Image patch = *existing;
            patch.width = imageSize.width();
            patch.height = imageSize.height();
            patch.fileSize = info.size();
            ImageRepo::updateMeta(patch);
        }
    } else {
        Image img;
        img.datasetId = datasetId;
        img.uploaderId = userId;
        img.fileName = info.fileName();
        img.filePath = relPath.isEmpty() ? info.fileName() : relPath;
        img.width = imageSize.width();
        img.height = imageSize.height();
        img.fileSize = info.size();
        img.labelStatus = QStringLiteral("pending");
        imageId = ImageRepo::insert(img);
        if (imageId < 0) {
            if (error)
                *error = QStringLiteral("登记图片失败：%1").arg(Db::instance().lastError());
            return false;
        }
    }

    QVector<Bbox> list;
    list.reserve(boxes.size());
    for (const AnnotationBox &box : boxes) {
        const int classId = classIdByName(datasetId, box.className);
        if (classId < 0)
            continue;   // classes.txt 里有、dataset_class 里没有的类别，跳过而不是写坏数据
        Bbox b = Bbox::fromPixel(imageId, datasetId, classId, box.rect.normalized(), imageSize,
                                 QStringLiteral("manual"), -1.0);
        if (b.w <= 0.0 || b.h <= 0.0)
            continue;
        list.append(b);
    }

    if (!ImageRepo::saveBoxes(imageId, list, userId, labelSeconds, true)) {
        if (error)
            *error = QStringLiteral("保存标注失败：%1").arg(Db::instance().lastError());
        return false;
    }
    return true;
}

void AppContext::refreshCurrentDataset()
{
    if (isDbOpen() && g_currentDatasetId > 0)
        CatalogRepo::refreshCounters(g_currentDatasetId);
}
