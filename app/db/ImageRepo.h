// ============================================================================
//  ImageRepo.h —— 图片与标注框
//
//  saveBoxes() 是标注工具的"保存"按钮，一个事务里做四件事：
//     删旧框 → 插新框 → 更新 image 的计数/状态/标记者 → 写操作日志
//  任何一步失败整体回滚，不会出现"框改了但 box_count 没变"这种脏数据。
//
//  坐标只存 0~1 归一化值；界面上的像素矩形用 Bbox::toPixel() 实时换算。
// ============================================================================

#pragma once

#include "Entities.h"

#include <QString>
#include <QVector>

#include <optional>

class ImageRepo {
public:
    // ---- 图片 ----
    static int  insert(Image& img);                 // UNIQUE(dataset_id,file_name) 冲突返回 -1
    static bool updateMeta(const Image& img);       // 宽高 / 大小 / sha256 / split
    static bool remove(int imageId);
    static std::optional<Image> byId(int id);
    static std::optional<Image> byFileName(int datasetId, const QString& fileName);

    // status 传空串表示全部；分页给标注浏览器用
    static QVector<Image> list(int datasetId, const QString& status = QString(),
                               int limit = 200, int offset = 0);
    static int  count(int datasetId, const QString& status = QString());

    // 标完一张自动跳下一张
    static std::optional<Image> nextPending(int datasetId, int afterId = 0);
    static std::optional<Image> nextPseudo(int datasetId, int afterId = 0);

    // ---- 标注框 ----
    static QVector<Bbox> boxes(int imageId);
    static int  boxCount(int imageId);

    // 人工保存：markReviewed=true 表示"复核通过"，否则保留 pseudo 状态
    static bool saveBoxes(int imageId, const QVector<Bbox>& boxes, int userId,
                          int labelSeconds = 0, bool markReviewed = true);

    // 自动打标结果落库：一次性写入，带 conf 与统计
    static bool markPseudo(int imageId, const QVector<Bbox>& boxes,
                           double minConf, double meanConf, int userId);

    static bool clearLabels(int imageId);
    static bool setSkipped(int imageId, bool skipped);
    static bool setSplit(const QVector<int>& imageIds, const QString& split);

    // 把 bbox 表导出成 YOLO txt（数据库是权威源，txt 只是交换格式）
    static bool exportYoloLabels(int datasetId, const QString& labelsRoot, QString* error = nullptr);
};
