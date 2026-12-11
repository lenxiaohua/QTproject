#include "UserRepo.h"

#include "Db.h"

#include <QCryptographicHash>
#include <QSqlError>
#include <QSqlQuery>
#include <QSqlRecord>

namespace {

const char* kCols = "id, username, display_name, password_hash, role, department, "
                    "is_active, created_at, last_login_at";

User mapRow(const QSqlQuery& q)
{
    User u;
    u.id           = q.value(0).toInt();
    u.username     = q.value(1).toString();
    u.displayName  = q.value(2).toString();
    u.passwordHash = q.value(3).toString();
    u.role         = q.value(4).toString();
    u.department   = q.value(5).toString();
    u.isActive     = q.value(6).toInt() != 0;
    u.createdAt    = q.value(7).toString();
    u.lastLoginAt  = q.value(8).toString();
    return u;
}

} // namespace

QVector<User> UserRepo::all(bool onlyActive)
{
    QVector<User> out;
    QSqlQuery q(Db::instance().handle());
    const QString sql = QStringLiteral("SELECT %1 FROM user %2 ORDER BY id")
                            .arg(QString::fromLatin1(kCols),
                                 onlyActive ? QStringLiteral("WHERE is_active = 1")
                                            : QString());
    if (!q.exec(sql)) {
        Db::instance().setError(q.lastError().text());
        return out;
    }
    while (q.next())
        out.append(mapRow(q));
    return out;
}

std::optional<User> UserRepo::byId(int id)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT %1 FROM user WHERE id = ?").arg(QString::fromLatin1(kCols)));
    q.addBindValue(id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapRow(q);
}

std::optional<User> UserRepo::byUsername(const QString& username)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT %1 FROM user WHERE username = ?").arg(QString::fromLatin1(kCols)));
    q.addBindValue(username);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return std::nullopt;
    }
    if (!q.next())
        return std::nullopt;
    return mapRow(q);
}

int UserRepo::insert(User& u)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "INSERT INTO user (username, display_name, password_hash, role, department, is_active) "
        "VALUES (?, ?, ?, ?, ?, ?)"));
    q.addBindValue(u.username);
    q.addBindValue(u.displayName);
    q.addBindValue(u.passwordHash.isEmpty() ? QString() : u.passwordHash);
    q.addBindValue(u.role);
    q.addBindValue(u.department);
    q.addBindValue(u.isActive ? 1 : 0);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return -1;
    }
    u.id = q.lastInsertId().toInt();
    return u.id;
}

bool UserRepo::update(const User& u)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral(
        "UPDATE user SET display_name = ?, role = ?, department = ? WHERE id = ?"));
    q.addBindValue(u.displayName);
    q.addBindValue(u.role);
    q.addBindValue(u.department);
    q.addBindValue(u.id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

bool UserRepo::setActive(int id, bool active)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("UPDATE user SET is_active = ? WHERE id = ?"));
    q.addBindValue(active ? 1 : 0);
    q.addBindValue(id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

bool UserRepo::touchLogin(int id)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("UPDATE user SET last_login_at = ? WHERE id = ?"));
    q.addBindValue(Db::nowIso());
    q.addBindValue(id);
    if (!q.exec()) {
        Db::instance().setError(q.lastError().text());
        return false;
    }
    return true;
}

std::optional<User> UserRepo::current()
{
    // 默认 1 = schema 里的 admin；查不到时回退到第一个活跃用户，避免界面拿到空用户
    const QString raw = Db::instance().setting(QStringLiteral("current_user_id"),
                                               QStringLiteral("1"));
    bool ok = false;
    const int id = raw.toInt(&ok);
    if (ok) {
        if (auto u = byId(id))
            return u;
    }
    const QVector<User> users = all(true);
    if (!users.isEmpty())
        return users.first();
    return std::nullopt;
}

bool UserRepo::setCurrent(int id)
{
    if (!byId(id))
        return false;
    return Db::instance().setSetting(QStringLiteral("current_user_id"), QString::number(id));
}

int UserRepo::countByRole(const QString& role)
{
    QSqlQuery q(Db::instance().handle());
    q.prepare(QStringLiteral("SELECT COUNT(*) FROM user WHERE role = ? AND is_active = 1"));
    q.addBindValue(role);
    if (!q.exec() || !q.next())
        return 0;
    return q.value(0).toInt();
}

QString UserRepo::hashPassword(const QString& plain)
{
    // 作业场景够用；生产环境请换成加盐的 PBKDF2 / bcrypt
    return QString::fromLatin1(
        QCryptographicHash::hash(plain.toUtf8(), QCryptographicHash::Sha256).toHex());
}
