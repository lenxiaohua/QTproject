// ============================================================================
//  OrtDetector.h —— C++ 端 ONNX Runtime 推理器（Qt 版）
//
//  对应 PPT slide 34「Python 端量化，C++ 端加载量化后的模型并进行推理」。
//  和 deploy/cpp/main.cpp 那份命令行 demo 是同一套算法，区别有三点：
//    1. 输入输出用 QImage / QRectF，不再是 cv::Mat，于是**不需要 OpenCV**
//       （少一个 200MB 的依赖，单机部署更省事）
//    2. 封装成类，能在界面线程外的 QThread 里反复调用
//    3. 模型、imgsz、线程数可运行时切换
//
//  三个必须守住的一致性（和 Python 端对齐，差一步精度就崩）：
//    · letterbox：等比缩放 + 灰(114)填充，左右上下各自均分
//    · 颜色顺序：RGB，HWC → CHW，像素 /255
//    · NMS 必须在这里做：导出的 ONNX 不含 NMS
// ============================================================================

#pragma once

#include <QImage>
#include <QRectF>
#include <QString>
#include <QVector>

#include <memory>

struct OrtDetection {
    int    classId = -1;
    float  conf = 0.0f;
    QRectF box;             // 原图像素坐标
};

class OrtDetector
{
public:
    OrtDetector();
    ~OrtDetector();
    OrtDetector(const OrtDetector &) = delete;
    OrtDetector &operator=(const OrtDetector &) = delete;

    /// 加载 onnx。imgsz 必须与导出时一致（本项目 640）。
    bool load(const QString &modelPath, int imgsz = 640, int threads = 4,
              QString *error = nullptr);
    void unload();

    bool isLoaded() const;
    int  inputSize() const;
    QString modelPath() const;

    /// 对一张图做推理。耗时记录在 lastInferenceMs()。
    QVector<OrtDetection> detect(const QImage &image, float confThres = 0.25f,
                                 float iouThres = 0.45f, QString *error = nullptr);

    qint64 lastInferenceMs() const;
    int    classCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
