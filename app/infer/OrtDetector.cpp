#include "OrtDetector.h"

#include <QColor>
#include <QElapsedTimer>
#include <QPainter>
#include <QtGlobal>

// MinGW 兼容垫片（_stdcall 与 SAL 注解），必须在 ORT 头之前 include，
// 原因写在 OrtMinGWCompat.h 里。MSVC 下这个头是空的。
#include "OrtMinGWCompat.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace {

// letterbox 的逆变换参数
struct LetterboxInfo {
    float scale = 1.0f;
    int   padX = 0;
    int   padY = 0;
};

float iou(const QRectF &a, const QRectF &b)
{
    const QRectF inter = a.intersected(b);
    if (inter.width() <= 0.0 || inter.height() <= 0.0)
        return 0.0f;
    const double i = inter.width() * inter.height();
    const double u = a.width() * a.height() + b.width() * b.height() - i;
    return u > 0.0 ? static_cast<float>(i / u) : 0.0f;
}

void nms(QVector<OrtDetection> &dets, float iouThres)
{
    std::sort(dets.begin(), dets.end(),
              [](const OrtDetection &a, const OrtDetection &b) { return a.conf > b.conf; });

    QVector<char> removed(dets.size(), 0);
    QVector<OrtDetection> keep;

    for (int i = 0; i < dets.size(); ++i) {
        if (removed[i])
            continue;
        keep.append(dets[i]);
        for (int j = i + 1; j < dets.size(); ++j) {
            if (removed[j] || dets[i].classId != dets[j].classId)
                continue;                        // 不同类别互不抑制
            if (iou(dets[i].box, dets[j].box) > iouThres)
                removed[j] = 1;
        }
    }
    dets.swap(keep);
}

// 等比缩放 + 灰 114 填充到 imgsz×imgsz，与 ultralytics 一致
QImage letterbox(const QImage &src, int imgsz, LetterboxInfo &info)
{
    const int w = src.width();
    const int h = src.height();
    const float r = std::min(static_cast<float>(imgsz) / h, static_cast<float>(imgsz) / w);
    const int newW = static_cast<int>(std::round(w * r));
    const int newH = static_cast<int>(std::round(h * r));

    const QImage resized = src.scaled(newW, newH, Qt::IgnoreAspectRatio,
                                      Qt::SmoothTransformation);

    const int dw = imgsz - newW;
    const int dh = imgsz - newH;
    const int top  = static_cast<int>(std::round(dh / 2.0 - 0.1));
    const int left = static_cast<int>(std::round(dw / 2.0 - 0.1));

    info.scale = r;
    info.padX = left;
    info.padY = top;

    QImage out(imgsz, imgsz, QImage::Format_RGB888);
    out.fill(QColor(114, 114, 114));
    QPainter painter(&out);
    painter.drawImage(left, top, resized);
    painter.end();
    return out;
}

// RGB888 → NCHW float32 [0,1]
std::vector<float> toBlob(const QImage &rgb, int imgsz)
{
    const size_t plane = static_cast<size_t>(imgsz) * static_cast<size_t>(imgsz);
    std::vector<float> blob(3 * plane);

    for (int y = 0; y < rgb.height(); ++y) {
        const uchar *line = rgb.constScanLine(y);
        for (int x = 0; x < rgb.width(); ++x) {
            const size_t idx = static_cast<size_t>(y) * imgsz + static_cast<size_t>(x);
            blob[idx]                = line[x * 3 + 0] / 255.0f;
            blob[plane + idx]        = line[x * 3 + 1] / 255.0f;
            blob[2 * plane + idx]    = line[x * 3 + 2] / 255.0f;
        }
    }
    return blob;
}

} // namespace

// ============================================================================
//  Impl
// ============================================================================

struct OrtDetector::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "qtproject_detector"};
    std::unique_ptr<Ort::Session> session;

    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
    std::vector<const char *> inputPtrs;
    std::vector<const char *> outputPtrs;

    QString path;
    int imgsz = 640;
    int numClasses = 0;
    qint64 lastMs = 0;

    bool valid() const { return session != nullptr; }
};

OrtDetector::OrtDetector() : m_impl(new Impl) {}

OrtDetector::~OrtDetector() = default;

bool OrtDetector::load(const QString &modelPath, int imgsz, int threads, QString *error)
{
    unload();
    m_impl->imgsz = imgsz > 0 ? imgsz : 640;

    try {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(threads > 0 ? threads : 4);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
        // Windows 下 ORT 的路径是 wchar_t
        const std::wstring wpath = modelPath.toStdWString();
        m_impl->session = std::make_unique<Ort::Session>(m_impl->env, wpath.c_str(), opts);
#else
        const std::string path = modelPath.toStdString();
        m_impl->session = std::make_unique<Ort::Session>(m_impl->env, path.c_str(), opts);
#endif

        Ort::AllocatorWithDefaultOptions allocator;
        m_impl->inputNames.clear();
        m_impl->outputNames.clear();

        for (size_t i = 0; i < m_impl->session->GetInputCount(); ++i) {
            auto name = m_impl->session->GetInputNameAllocated(i, allocator);
            m_impl->inputNames.emplace_back(name.get());   // AllocatedStringPtr 析构即释放，必须拷贝
        }
        for (size_t i = 0; i < m_impl->session->GetOutputCount(); ++i) {
            auto name = m_impl->session->GetOutputNameAllocated(i, allocator);
            m_impl->outputNames.emplace_back(name.get());
        }
        m_impl->inputPtrs.clear();
        m_impl->outputPtrs.clear();
        for (const auto &n : m_impl->inputNames)
            m_impl->inputPtrs.push_back(n.c_str());
        for (const auto &n : m_impl->outputNames)
            m_impl->outputPtrs.push_back(n.c_str());

        // 从输出形状推类别数： (1, 4+nc, anchors)
        m_impl->numClasses = 0;
        if (!m_impl->outputNames.empty()) {
            const Ort::TypeInfo typeInfo = m_impl->session->GetOutputTypeInfo(0);
            const auto tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();
            const auto shape = tensorInfo.GetShape();
            if (shape.size() == 3 && shape[1] > 4)
                m_impl->numClasses = static_cast<int>(shape[1] - 4);
        }

        m_impl->path = modelPath;
        return true;
    } catch (const Ort::Exception &e) {
        m_impl->session.reset();
        if (error)
            *error = QStringLiteral("ONNX Runtime 异常：%1").arg(QString::fromUtf8(e.what()));
        return false;
    } catch (const std::exception &e) {
        m_impl->session.reset();
        if (error)
            *error = QString::fromUtf8(e.what());
        return false;
    }
}

void OrtDetector::unload()
{
    m_impl->session.reset();
    m_impl->inputNames.clear();
    m_impl->outputNames.clear();
    m_impl->inputPtrs.clear();
    m_impl->outputPtrs.clear();
    m_impl->path.clear();
    m_impl->numClasses = 0;
}

bool OrtDetector::isLoaded() const { return m_impl->valid(); }

int OrtDetector::inputSize() const { return m_impl->imgsz; }

QString OrtDetector::modelPath() const { return m_impl->path; }

int OrtDetector::classCount() const { return m_impl->numClasses; }

qint64 OrtDetector::lastInferenceMs() const { return m_impl->lastMs; }

QVector<OrtDetection> OrtDetector::detect(const QImage &image, float confThres,
                                          float iouThres, QString *error)
{
    QVector<OrtDetection> result;
    if (!m_impl->valid()) {
        if (error)
            *error = QStringLiteral("模型尚未加载");
        return result;
    }
    if (image.isNull()) {
        if (error)
            *error = QStringLiteral("图片为空");
        return result;
    }

    QElapsedTimer timer;
    timer.start();

    try {
        const QImage rgb = image.convertToFormat(QImage::Format_RGB888);

        LetterboxInfo lb;
        const QImage boxed = letterbox(rgb, m_impl->imgsz, lb);
        std::vector<float> blob = toBlob(boxed, m_impl->imgsz);

        const std::array<int64_t, 4> shape{1, 3, m_impl->imgsz, m_impl->imgsz};
        Ort::MemoryInfo memInfo =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value tensor = Ort::Value::CreateTensor<float>(
            memInfo, blob.data(), blob.size(), shape.data(), shape.size());

        auto outputs = m_impl->session->Run(Ort::RunOptions{nullptr},
                                            m_impl->inputPtrs.data(), &tensor, 1,
                                            m_impl->outputPtrs.data(),
                                            m_impl->outputPtrs.size());
        if (outputs.empty()) {
            if (error)
                *error = QStringLiteral("模型没有输出");
            return result;
        }

        const Ort::Value &out = outputs.front();
        const auto info = out.GetTensorTypeAndShapeInfo();
        const auto outShape = info.GetShape();
        if (outShape.size() != 3) {
            if (error)
                *error = QStringLiteral("输出维度不是 3（实际 %1）").arg(outShape.size());
            return result;
        }

        const int64_t channels = outShape[1];
        const int64_t anchors = outShape[2];
        const int numCls = static_cast<int>(channels) - 4;
        if (numCls <= 0) {
            if (error)
                *error = QStringLiteral("类别数为 0，ONNX 可能导出有问题");
            return result;
        }

        const float *data = out.GetTensorData<float>();
        const int srcW = image.width();
        const int srcH = image.height();

        QVector<OrtDetection> raw;
        raw.reserve(64);

        for (int64_t i = 0; i < anchors; ++i) {
            float best = 0.0f;
            int bestCls = -1;
            for (int c = 0; c < numCls; ++c) {
                const float s = data[(4 + c) * anchors + i];
                if (s > best) {
                    best = s;
                    bestCls = c;
                }
            }
            if (bestCls < 0 || best < confThres)
                continue;

            const float cx = data[0 * anchors + i];
            const float cy = data[1 * anchors + i];
            const float bw = data[2 * anchors + i];
            const float bh = data[3 * anchors + i];

            const double x = (cx - lb.padX) / lb.scale - bw / lb.scale / 2.0;
            const double y = (cy - lb.padY) / lb.scale - bh / lb.scale / 2.0;
            QRectF box(x, y, bw / lb.scale, bh / lb.scale);
            box = box.intersected(QRectF(0, 0, srcW, srcH));
            if (box.width() < 1.0 || box.height() < 1.0)
                continue;

            OrtDetection d;
            d.classId = bestCls;
            d.conf = best;
            d.box = box;
            raw.append(d);
        }

        nms(raw, iouThres);
        result = raw;
    } catch (const Ort::Exception &e) {
        if (error)
            *error = QStringLiteral("推理异常：%1").arg(QString::fromUtf8(e.what()));
    } catch (const std::exception &e) {
        if (error)
            *error = QString::fromUtf8(e.what());
    }

    m_impl->lastMs = timer.elapsed();
    return result;
}
