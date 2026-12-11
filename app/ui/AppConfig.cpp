#include "AppConfig.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QHash>
#include <QSettings>
#include <QStringList>

#ifndef QTPROJECT_ROOT
#define QTPROJECT_ROOT ""
#endif

namespace {

QString slashes(const QString &path)
{
    QString p = path;
    p.replace(QLatin1Char('\\'), QLatin1Char('/'));
    return p;
}

bool looksLikeProjectRoot(const QString &dir)
{
    const QDir d(dir);
    return QFileInfo(d.filePath(QStringLiteral("app/db/schema.sql"))).isFile()
           || QFileInfo(d.filePath(QStringLiteral("tools/train_yolo.py"))).isFile();
}

QString fromEnvironment()
{
    const QString env = qEnvironmentVariable("QTPROJECT_ROOT");
    if (!env.isEmpty() && QFileInfo(env).isDir())
        return QDir::cleanPath(QFileInfo(env).absoluteFilePath());
    return QString();
}

QString fromExecutable()
{
    if (!QCoreApplication::instance())
        return QString();
    QDir dir(QCoreApplication::applicationDirPath());
    for (int depth = 0; depth < 6; ++depth) {
        if (looksLikeProjectRoot(dir.absolutePath()))
            return QDir::cleanPath(dir.absolutePath());
        if (!dir.cdUp())
            break;
    }
    return QString();
}

QString projectRootCached()
{
    static QString cached;
    if (!cached.isEmpty())
        return cached;

    QString root = fromEnvironment();
    if (root.isEmpty()) {
        const QString compiled = QString::fromUtf8(QTPROJECT_ROOT);
        if (!compiled.isEmpty() && QFileInfo(compiled).isDir())
            root = QDir::cleanPath(QFileInfo(compiled).absoluteFilePath());
    }
    if (root.isEmpty())
        root = fromExecutable();
    if (root.isEmpty() && QCoreApplication::instance())
        root = QCoreApplication::applicationDirPath();

    cached = root;
    return cached;
}

QString configPathCached()
{
    static QString cached;
    if (!cached.isEmpty())
        return cached;

    const QString env = qEnvironmentVariable("QTPROJECT_CONFIG");
    if (!env.isEmpty()) {
        cached = QDir::cleanPath(QFileInfo(env).absoluteFilePath());
        return cached;
    }

    QStringList candidates;
    if (QCoreApplication::instance())
        candidates << QCoreApplication::applicationDirPath() + QStringLiteral("/config.ini");
    candidates << projectRootCached() + QStringLiteral("/app/config.ini");

    for (const QString &c : candidates) {
        if (QFileInfo(c).isFile()) {
            cached = QDir::cleanPath(c);
            return cached;
        }
    }

    cached = QDir::cleanPath(candidates.first());
    return cached;
}

QSettings settings()
{
    return QSettings(configPathCached(), QSettings::IniFormat);
}

} // namespace

QString AppConfig::configFilePath() { return configPathCached(); }

QString AppConfig::projectRoot() { return projectRootCached(); }

QString AppConfig::toSlashes(const QString &path) { return slashes(path); }

QString AppConfig::resolvePath(const QString &path)
{
    if (path.trimmed().isEmpty())
        return QString();
    QString p = slashes(path.trimmed());
    const QFileInfo info(p);
    if (info.isAbsolute())
        return QDir::cleanPath(p);
    return QDir::cleanPath(projectRootCached() + QLatin1Char('/') + p);
}

// 运行时覆盖：命令行参数（--db）只影响本次进程，
// 绝不能写回 config.ini —— 早期版本直接 setValue() 写盘，跑一次
// `--smoke-test --db work/ui_test.db` 就把配置文件里的数据库路径永久改成了测试库，
// 下次正常启动打开的是一个空库，界面上全是「还没有数据集」。
static QHash<QString, QString> &runtimeOverrides()
{
    static QHash<QString, QString> overrides;
    return overrides;
}

void AppConfig::setOverride(const QString &key, const QString &value)
{
    runtimeOverrides().insert(key, value);
}

void AppConfig::clearOverride(const QString &key)
{
    runtimeOverrides().remove(key);
}

QString AppConfig::value(const QString &key, const QString &fallback)
{
    const auto &overrides = runtimeOverrides();
    const auto it = overrides.constFind(key);
    if (it != overrides.constEnd())
        return it.value();
    QSettings s = settings();
    return s.value(key, fallback).toString();
}

void AppConfig::setValue(const QString &key, const QString &value)
{
    QSettings s = settings();
    s.setValue(key, value);
    s.sync();
    if (s.status() != QSettings::NoError)
        qWarning("AppConfig: 写入 %s 失败（%s）", qPrintable(key), qPrintable(s.fileName()));
}

QString AppConfig::pythonInterpreter()
{
    return resolvePath(value(QStringLiteral("python/interpreter")));
}

void AppConfig::setPythonInterpreter(const QString &path)
{
    setValue(QStringLiteral("python/interpreter"), toSlashes(path));
}

QString AppConfig::scriptsDir()
{
    return resolvePath(value(QStringLiteral("paths/scripts"), QStringLiteral("tools")));
}

QString AppConfig::modelsDir()
{
    return resolvePath(value(QStringLiteral("paths/models"), QStringLiteral("work/models")));
}

QString AppConfig::runsDir()
{
    return resolvePath(value(QStringLiteral("paths/runs"), QStringLiteral("work/runs")));
}

QString AppConfig::deployDir()
{
    return resolvePath(value(QStringLiteral("paths/deploy"), QStringLiteral("work/deploy")));
}

QString AppConfig::databasePath()
{
    return resolvePath(value(QStringLiteral("paths/database"),
                             QStringLiteral("work/qtproject.db")));
}

QString AppConfig::datasetYaml()
{
    return resolvePath(value(QStringLiteral("paths/dataset"),
                             QStringLiteral("work/data/data.yaml")));
}

void AppConfig::setDatasetYaml(const QString &path)
{
    setValue(QStringLiteral("paths/dataset"), toSlashes(path));
}

QString AppConfig::labelsRoot()
{
    return resolvePath(value(QStringLiteral("paths/labels"), QStringLiteral("work/labels")));
}

QString AppConfig::dataDir()
{
    return resolvePath(value(QStringLiteral("paths/data"), QStringLiteral("work/data")));
}

int AppConfig::intValue(const QString &key, int fallback)
{
    bool ok = false;
    const int v = value(key).toInt(&ok);
    return ok ? v : fallback;
}

bool AppConfig::boolValue(const QString &key, bool fallback)
{
    const QString v = value(key).trimmed().toLower();
    if (v.isEmpty())
        return fallback;
    return v == QStringLiteral("true") || v == QStringLiteral("1") || v == QStringLiteral("yes");
}
