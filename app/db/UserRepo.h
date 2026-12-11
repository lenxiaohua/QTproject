// ============================================================================
//  UserRepo.h —— 用户与"当前用户"切换
//
//  对应 PPT slide 40 的 user 表（id / name / role / department）。
//  「标记者工作量」统计依赖这里的 current()：所有保存标注的操作，
//  都把 current().id 写进 image.labeler_id / bbox.created_by。
//
//  不做密码登录时，界面右上角的下拉框就是切 current()，成本几行代码，
//  但统计视图 v_labeler_workload 立刻有意义。
// ============================================================================

#pragma once

#include "Entities.h"

#include <QString>
#include <QVector>

#include <optional>

class UserRepo {
public:
    static QVector<User>       all(bool onlyActive = true);
    static std::optional<User> byId(int id);
    static std::optional<User> byUsername(const QString& username);

    static int  insert(User& u);          // 成功回写 id，失败返回 -1
    static bool update(const User& u);    // 改显示名 / 角色 / 部门
    static bool setActive(int id, bool active);
    static bool touchLogin(int id);

    // 当前用户存在 app_setting.current_user_id，重启后保持
    static std::optional<User> current();
    static bool setCurrent(int id);

    static int countByRole(const QString& role);
    static QString hashPassword(const QString& plain);   // 简易 SHA-256，够作业用
};
