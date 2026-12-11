#include "Db.h"

#include <QDateTime>
#include <QFile>
#include <QSqlError>
#include <QSqlQuery>
#include <QStringList>

namespace {
const char* kConnectionName = "qtproject_main";
}

Db& Db::instance()
{
    static Db s_instance;
    return s_instance;
}

bool Db::open(const QString& filePath)
{
    if (m_db.isValid() && m_db.isOpen())
        return true;

    m_db = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"),
                                     QString::fromLatin1(kConnectionName));
    m_db.setDatabaseName(filePath);
    if (!m_db.open()) {
        m_lastError = QStringLiteral("打开数据库失败：%1").arg(m_db.lastError().text());
        return false;
    }

    // 外键约束默认关闭，必须每个连接单独打开，否则复合外键、级联删除全部失效
    if (!exec(QStringLiteral("PRAGMA foreign_keys = ON")))
        return false;
    // WAL 让"标注保存"和"统计查询"不互相阻塞
    exec(QStringLiteral("PRAGMA journal_mode = WAL"));
    exec(QStringLiteral("PRAGMA synchronous = NORMAL"));
    exec(QStringLiteral("PRAGMA busy_timeout = 5000"));
    return true;
}

void Db::close()
{
    if (!m_db.isValid())
        return;
    const QString name = m_db.connectionName();
    if (m_db.isOpen())
        m_db.close();
    m_db = QSqlDatabase();          // 必须先释放引用，否则 removeDatabase 会告警
    QSqlDatabase::removeDatabase(name);
}

bool Db::isOpen() const
{
    return m_db.isValid() && m_db.isOpen();
}

bool Db::exec(const QString& sql)
{
    if (!m_db.isValid()) {
        m_lastError = QStringLiteral("数据库未打开");
        return false;
    }
    QSqlQuery q(m_db);
    if (!q.exec(sql)) {
        m_lastError = QStringLiteral("%1 | SQL: %2")
                          .arg(q.lastError().text(), sql.simplified().left(200));
        return false;
    }
    return true;
}

bool Db::initSchema(const QString& sqlPath)
{
    QFile file(sqlPath);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        m_lastError = QStringLiteral("无法读取 schema（%1）：%2")
                          .arg(sqlPath, file.errorString());
        return false;
    }
    const QString text = QString::fromUtf8(file.readAll());
    file.close();

    // QSqlQuery 一次只执行一条语句，按行累积到分号再提交。
    // schema.sql 里没有带内部分号的触发器，这个拆分是安全的。
    int lineNo = 0;
    int executed = 0;
    QString buffer;
    const QStringList lines = text.split(QLatin1Char('\n'));
    for (const QString& raw : lines) {
        ++lineNo;
        const QString trimmed = raw.trimmed();
        if (trimmed.isEmpty() || trimmed.startsWith(QStringLiteral("--")))
            continue;
        buffer += raw;
        buffer += QLatin1Char('\n');
        if (!trimmed.endsWith(QLatin1Char(';')))
            continue;

        if (!exec(buffer)) {
            m_lastError = QStringLiteral("schema 第 %1 行出错：%2").arg(lineNo).arg(m_lastError);
            return false;
        }
        ++executed;
        buffer.clear();
    }
    if (!buffer.trimmed().isEmpty() && !exec(buffer)) {
        m_lastError = QStringLiteral("schema 末尾语句出错：%1").arg(m_lastError);
        return false;
    }
    if (executed == 0) {
        m_lastError = QStringLiteral("schema 里没有可执行语句：%1").arg(sqlPath);
        return false;
    }
    return true;
}

bool Db::transaction(const std::function<bool()>& work)
{
    if (!m_db.isValid()) {
        m_lastError = QStringLiteral("数据库未打开");
        return false;
    }
    if (!m_db.transaction()) {
        m_lastError = QStringLiteral("开启事务失败：%1").arg(m_db.lastError().text());
        return false;
    }
    bool ok = false;
    try {
        ok = work();
    } catch (...) {
        ok = false;
        m_lastError = QStringLiteral("事务中抛出异常，已回滚");
    }
    if (!ok) {
        m_db.rollback();
        return false;
    }
    if (!m_db.commit()) {
        m_lastError = QStringLiteral("提交事务失败：%1").arg(m_db.lastError().text());
        m_db.rollback();
        return false;
    }
    return true;
}

QString Db::setting(const QString& key, const QString& defaultValue) const
{
    QSqlQuery q(m_db);
    q.prepare(QStringLiteral("SELECT value FROM app_setting WHERE key = ?"));
    q.addBindValue(key);
    if (q.exec() && q.next())
        return q.value(0).toString();
    return defaultValue;
}

bool Db::setSetting(const QString& key, const QString& value)
{
    QSqlQuery q(m_db);
    q.prepare(QStringLiteral(
        "INSERT INTO app_setting (key, value, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
        "updated_at = excluded.updated_at"));
    q.addBindValue(key);
    q.addBindValue(value);
    q.addBindValue(nowIso());
    if (!q.exec()) {
        m_lastError = q.lastError().text();
        return false;
    }
    return true;
}

QString Db::nowIso()
{
    return QDateTime::currentDateTime().toString(QStringLiteral("yyyy-MM-ddTHH:mm:ss"));
}

QString Db::today()
{
    return QDateTime::currentDateTime().toString(QStringLiteral("yyyy-MM-dd"));
}

QVariant Db::nullIfNegative(int v)
{
    return v < 0 ? QVariant() : QVariant(v);
}

QVariant Db::nullIfNegative(double v)
{
    return v < 0.0 ? QVariant() : QVariant(v);
}

QVariant Db::textOrEmpty(const QString& s)
{
    return QVariant(s.isNull() ? QStringLiteral("") : s);
}
