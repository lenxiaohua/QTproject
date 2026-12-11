// ============================================================================
//  StatRepo.h —— 统计查询（全部走视图，只有 daily_stat 是实体表）
//
//  为什么统计不建表：当前状态类指标如果落成冗余列，删一个框就要同步改三处，
//  漏一处界面数字就错，而且错得无声无息。视图让 SQLite 现场算，4 万行是毫秒级。
//
//  唯一例外 daily_stat：明细只记"最后一次修改时间"，
//  「昨天标了多少」过一天就再也算不出来，所以趋势必须有快照。
// ============================================================================

#pragma once

#include "Entities.h"

#include <QString>
#include <QVector>

#include <optional>

class StatRepo {
public:
    // 五个统计视图
    static QVector<DatasetProgress>   datasetProgress();
    static std::optional<DatasetProgress> datasetProgressOf(int datasetId);
    static QVector<ClassDistribution> classDistribution(int datasetId = -1);
    static QVector<LabelerWorkload>   labelerWorkload();
    static QVector<TrainCompareRow>   trainCompare(int limit = 50);
    static QVector<DetectSummary>     detectSummary(int limit = 50);
    static QVector<DetectClassRow>    detectClassSummary(int taskId);

    // 首页几个大数字用的快捷统计
    static int totalImages(int datasetId = -1);
    static int totalBoxes(int datasetId = -1);
    static int pendingImages(int datasetId = -1);

    // 趋势快照
    static bool upsertDailyStat(const DailyStat& s);
    static bool rebuildDailyStat(const QString& date);      // 从明细重算某天
    static bool snapshotToday();                            // = rebuildDailyStat(今天)
    static QVector<DailyStat> dailyTrend(int days = 30);
};
