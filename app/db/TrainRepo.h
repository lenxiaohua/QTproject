// ============================================================================
//  TrainRepo.h —— 训练记录、逐轮指标、模型资产、量化记录
//
//  对应 PPT slide 29「保存训练结果，模型文件及其相关信息保存到数据库」，
//  以及 slide 40「算法处理结果放入数据库」里的量化对比数据。
//
//  两个现成的 JSON 可以一键入库，省掉在 Qt 里手工解析：
//      ingestResultJson()    ← work/runs/<name>/result.json
//      ingestQuantReport()   ← work/deploy/quant_report.json
// ============================================================================

#pragma once

#include "Entities.h"

#include <QString>
#include <QVector>

#include <optional>

class TrainRepo {
public:
    // ---- 训练任务 ----
    static int  createRun(TrainRun& r);
    static bool markRunning(int runId, int pid);
    static bool updateProgress(int runId, int epochsDone, int totalEpochs);
    static bool finishRun(const TrainRun& r, bool success);
    static bool markFailed(int runId, const QString& errorMsg, int exitCode = -1);
    static std::optional<TrainRun> runById(int id);
    static QVector<TrainRun> runs(int datasetId = -1, int limit = 100);

    // ---- 逐轮曲线 ----
    static bool appendEpoch(const TrainEpoch& e);
    static bool appendEpochs(const QVector<TrainEpoch>& list);
    static QVector<TrainEpoch> epochs(int runId);

    // 解析 tools/train_yolo.py 的 result.json，回填指标与超参
    static bool ingestResultJson(int runId, const QString& jsonPath);

    // ---- 模型 ----
    static int  insertModel(ModelInfo& m);
    static bool setDeployed(int modelId);        // 事务：先全部清零，再置 1
    static bool clearDeployed();
    static QVector<ModelInfo> models(bool onlyDeployed = false);
    static std::optional<ModelInfo> modelById(int id);
    static std::optional<ModelInfo> deployedModel();

    // ---- 量化 ----
    static int  insertQuantize(QuantizeRecord& q);
    static std::optional<QuantizeRecord> latestQuantize(int sourceModelId = -1);
    // 解析 work/deploy/quant_report.json
    static bool ingestQuantReport(const QString& jsonPath, int sourceModelId, int targetModelId);
};
