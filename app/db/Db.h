// ============================================================================
//  Db.h —— SQLite 连接与事务的唯一入口
//
//  用法（main 里一次）：
//      Db& db = Db::instance();
//      if (!db.open("app.db")) { qCritical() << db.lastError(); return 1; }
//      if (!db.initSchema())   { qCritical() << db.lastError(); return 1; }
//
//  约定：
//    * 全应用共用一个连接，不要自己 addDatabase，否则事务会跨连接失效。
//    * PRAGMA foreign_keys 必须在每个连接上显式打开，SQLite 默认是关的。
//    * 写操作统一走 transaction()，失败自动回滚并保留错误信息。
// ============================================================================

#pragma once

#include <QSqlDatabase>
#include <QString>
#include <QVariant>

#include <functional>

class Db {
public:
    static Db& instance();

    bool open(const QString& filePath);
    void close();
    bool isOpen() const;
    QSqlDatabase& handle() { return m_db; }

    QString lastError() const { return m_lastError; }
    void    setError(const QString& e) { m_lastError = e; }

    // 建表 + 建视图（幂等，重复调用安全）
    bool initSchema(const QString& sqlPath = QStringLiteral(":/db/schema.sql"));

    bool exec(const QString& sql);

    // 事务：work 返回 false 或抛异常都会回滚
    bool transaction(const std::function<bool()>& work);

    // app_setting 读写（current_user_id、python_exe 等）
    QString setting(const QString& key, const QString& defaultValue = QString()) const;
    bool    setSetting(const QString& key, const QString& value);

    static QString nowIso();     // 2026-12-04T10:30:00
    static QString today();      // 2026-12-04

    // 把 -1 / 空串 转成 SQL NULL，配合 NULLIF 使用更省事
    static QVariant nullIfNegative(int v);
    static QVariant nullIfNegative(double v);

    // 反过来：把 null QString 转成空串。
    // SQLite 的 NOT NULL 列遇到**显式 NULL** 会直接报 constraint failed，
    // 列的 DEFAULT '' 只在 INSERT 里整列不出现时才生效。QString 默认构造是 null，
    // 直接 addBindValue 就变成了 SQL NULL —— 所有 NOT NULL 文本列都该包这一层。
    static QVariant textOrEmpty(const QString& s);

private:
    Db() = default;
    Q_DISABLE_COPY(Db)

    QSqlDatabase m_db;
    QString      m_lastError;
};
