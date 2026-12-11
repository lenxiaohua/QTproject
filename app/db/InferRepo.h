// ============================================================================
//  InferRepo.h —— 推理任务与检测结果
//
//  这是原项目里缺口最大的一环：C++ 端 struct Detection 跑完就丢，
//  没有它，「算法处理结果放入数据库」和「结果可视化」都无从谈起。
//
//  用法（单图推理完）：
//      InferTask t; t.taskType = "image"; t.modelId = deployed.id;
//      InferRepo::createTask(t);
//      InferRepo::addResults(t.id, dets);     // dets 由 main.cpp 的 Detection 转换而来
//      InferRepo::recomputeTaskSummary(t.id); // 汇总 total_objects / avg_conf
//      InferRepo::finishTask(t);
// ============================================================================

#pragma once

#include "Entities.h"

#include <QString>
#include <QVector>

#include <optional>

class InferRepo {
public:
    static int  createTask(InferTask& t);
    static bool finishTask(InferTask& t);            // 写汇总 + status='done' + 耗时
    static bool markFailed(int taskId, const QString& errorMsg);
    static std::optional<InferTask> taskById(int id);
    static QVector<InferTask> tasks(int limit = 50);

    static bool addResults(int taskId, const QVector<DetectionResult>& list);
    static bool clearResults(int taskId);
    static QVector<DetectionResult> results(int taskId, int limit = 0);
    static int  resultCount(int taskId);

    // 从 detection_result 反算 total_objects / avg_conf，避免调用方自己累加出错
    static bool recomputeTaskSummary(int taskId);

    // 把 C++ 的检测结果转成实体（图片路径 + 模型输出 直接构造）
    static DetectionResult makeResult(int imageId, const QString& imagePath,
                                      int classId, const QString& className,
                                      double conf, double x1, double y1, double x2, double y2,
                                      int trackId = -1, int frameIndex = -1);
};
