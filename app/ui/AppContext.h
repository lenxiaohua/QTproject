// ============================================================================
//  AppContext.h —— 界面层与数据库之间的唯一桥
//
//  界面层不直接拼 SQL，只通过这里做四件事：
//    1. 启动时打开库、建表、确定当前用户/当前数据集
//    2. 打开标注目录时，把该目录登记成 dataset（不存在就新建）
//    3. 保存标注时，把内存里的框写成 bbox（数据库是权威源，txt 只是交换格式）
//    4. 给统计页提供"当前数据集"的上下文
//
//  设计原则：数据库是**可选增强**。库打不开时界面照常能标注（走纯 txt），
//  只是统计页为空 —— 不能让一个 .db 文件把整个工具卡死。
// ============================================================================

#pragma once

#include "AnnotationBox.h"
#include "Entities.h"

#include <QSize>
#include <QString>
#include <QStringList>
#include <QVector>

#include <optional>

class AppContext
{
public:
    // ---- 生命周期 ----
    static bool openDatabase(QString *error = nullptr);
    static bool isDbOpen();

    // ---- 当前用户 ----
    static std::optional<User> currentUser();
    static int currentUserId();
    static bool setCurrentUser(int userId);

    // ---- 当前数据集 ----
    static int currentDatasetId();
    static QString currentDatasetName();
    static void setCurrentDataset(int datasetId);

    /// 把一个图片目录登记为数据集：按 root_path 命中则复用，否则新建。
    /// classes 为空时用 fresh/rotten 两个默认类别。
    static int ensureDatasetForFolder(const QString &imagesDir,
                                      const QStringList &classes,
                                      QString *error = nullptr);

    static QVector<DatasetClass> currentClasses();
    static int classIdByName(int datasetId, const QString &name);

    /// 保存一张图的标注到库：必要时先登记 image，再整体替换 bbox。
    /// 库未打开 / 未绑定数据集时返回 true（静默跳过），不阻塞标注。
    static bool saveAnnotations(const QString &absPath, const QString &relPath,
                                const QSize &imageSize,
                                const QVector<AnnotationBox> &boxes,
                                int labelSeconds, QString *error = nullptr);

    /// 训练/量化完成后刷新数据集计数（labeled_count / nc）
    static void refreshCurrentDataset();
};
