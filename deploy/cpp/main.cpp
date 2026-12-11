// ============================================================================
//  main.cpp —— Qt 控制台程序：加载量化后的 YOLO ONNX 模型并推理
//  对应 PPT slide 34「Python 端量化，C++ 端加载量化后的模型并进行推理」
//
//  编译：见同目录 README.md（qmake 工程 yolo_ort_demo.pro）
//  运行：yolo_ort_demo <model.onnx> <image.jpg> [类别名1 类别名2 ...]
//        例：yolo_ort_demo best_int8.onnx test.png fresh rotten
//
//  ★ 三个关键点
//  1. INT8 量化模型的**输入依然是 float32**，输出也依然是 float32。
//     量化/反量化（QuantizeLinear / DequantizeLinear）算子已经嵌进模型里了，
//     所以 C++ 这边的代码和跑 FP32 模型**完全一样**，一行都不用改。
//  2. 导出的 ONNX **不含 NMS**（ultralytics 的 nms=True 会引入
//     EfficientNMS_TRT，ONNX Runtime CPU 端不支持）。所以 NMS 必须在这里做。
//  3. 预处理必须和 Python 端严格一致：letterbox(114 填充) → BGR2RGB →
//     HWC2CHW → /255。少一步精度就崩，而且极难排查。
// ============================================================================

#include <QCoreApplication>
#include <QDebug>
#include <QStringList>

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

// ============================================================================
//  数据结构
// ============================================================================

struct Detection {
    int      cls;    // 类别 id
    float    conf;   // 置信度
    cv::Rect box;    // 原图坐标系下的框
};

// letterbox 的逆变换参数：把网络输出坐标映射回原图
struct LetterboxInfo {
    float scale = 1.0f;   // 缩放比例
    int   padX  = 0;      // 左侧填充像素
    int   padY  = 0;      // 顶部填充像素
};

// ============================================================================
//  预处理：与 Python 端 export_quantize.py / ultralytics 严格对齐
// ============================================================================

// 等比缩放 + 灰色(114)填充到正方形
static cv::Mat letterbox(const cv::Mat& src, int imgsz, LetterboxInfo& info)
{
    const int w = src.cols;
    const int h = src.rows;

    const float r = std::min(static_cast<float>(imgsz) / h,
                             static_cast<float>(imgsz) / w);
    const int newW = static_cast<int>(std::round(w * r));
    const int newH = static_cast<int>(std::round(h * r));

    cv::Mat resized;
    if (newW != w || newH != h)
        cv::resize(src, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
    else
        resized = src;

    // 左右 / 上下各自均分，多出来的 1 像素给右边和下边（和 ultralytics 一致）
    const int dw = imgsz - newW;
    const int dh = imgsz - newH;
    const int top    = static_cast<int>(std::round(dh / 2.0 - 0.1));
    const int bottom = dh - top;
    const int left   = static_cast<int>(std::round(dw / 2.0 - 0.1));
    const int right  = dw - left;

    info.scale = r;
    info.padX  = left;
    info.padY  = top;

    cv::Mat out;
    cv::copyMakeBorder(resized, out, top, bottom, left, right,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    return out;
}

// letterbox 后的图 -> NCHW float32 [0,1] 的 blob（RGB 顺序）
static std::vector<float> toBlob(const cv::Mat& letterboxed, int imgsz)
{
    cv::Mat rgb;
    cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);   // BGR -> RGB
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);             // 归一化到 0~1

    std::vector<cv::Mat> channels;
    cv::split(rgb, channels);                            // 分成 3 个单通道

    const size_t plane = static_cast<size_t>(imgsz) * imgsz;
    std::vector<float> blob(3 * plane);
    for (int c = 0; c < 3; ++c) {
        std::memcpy(blob.data() + c * plane,
                    channels[c].ptr<float>(),
                    plane * sizeof(float));
    }
    return blob;                                         // 布局: CHW
}

// ============================================================================
//  NMS（按类别独立做）
// ============================================================================

static float iou(const cv::Rect& a, const cv::Rect& b)
{
    const int interW = std::min(a.x + a.width,  b.x + b.width)  - std::max(a.x, b.x);
    const int interH = std::min(a.y + a.height, b.y + b.height) - std::max(a.y, b.y);
    if (interW <= 0 || interH <= 0) return 0.0f;
    const float inter = static_cast<float>(interW) * interH;
    const float uni   = static_cast<float>(a.area()) + b.area() - inter;
    return uni > 0 ? inter / uni : 0.0f;
}

static void nms(std::vector<Detection>& dets, float iouThres)
{
    std::sort(dets.begin(), dets.end(),
              [](const Detection& a, const Detection& b) { return a.conf > b.conf; });

    std::vector<char> removed(dets.size(), 0);
    std::vector<Detection> keep;

    for (size_t i = 0; i < dets.size(); ++i) {
        if (removed[i]) continue;
        keep.push_back(dets[i]);
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (removed[j]) continue;
            if (dets[i].cls != dets[j].cls) continue;       // 不同类别互不抑制
            if (iou(dets[i].box, dets[j].box) > iouThres) removed[j] = 1;
        }
    }
    dets.swap(keep);
}

// ============================================================================
//  ONNX Runtime 封装
// ============================================================================

class YoloOrt {
public:
    YoloOrt(const std::string& modelPath, int imgsz, float confThres,
            float iouThres, int numThreads = 4, bool useCuda = false)
        : env_(ORT_LOGGING_LEVEL_WARNING, "yolo_ort_demo"),
          imgsz_(imgsz), conf_(confThres), iou_(iouThres)
    {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(numThreads);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef USE_CUDA_EP
        if (useCuda) {
            // 需要 onnxruntime-gpu + CUDA/cuDNN，且编译时定义 USE_CUDA_EP
            OrtCUDAProviderOptions cudaOpts{};
            cudaOpts.device_id = 0;
            opts.AppendExecutionProvider_CUDA(cudaOpts);
            qInfo() << "[ORT] 已启用 CUDA Execution Provider";
        }
#else
        Q_UNUSED(useCuda);
        qInfo() << "[ORT] 使用 CPU Execution Provider（如需 GPU 请见 README）";
#endif

        // Windows 上 ORT 的路径类型是 wchar_t，必须转宽字符串，否则编译报错
#ifdef _WIN32
        const std::wstring wpath(modelPath.begin(), modelPath.end());
        session_ = std::make_unique<Ort::Session>(env_, wpath.c_str(), opts);
#else
        session_ = std::make_unique<Ort::Session>(env_, modelPath.c_str(), opts);
#endif

        Ort::AllocatorWithDefaultOptions allocator;

        // 注意：AllocatedStringPtr 析构就释放，必须拷贝进 std::string 保命
        for (size_t i = 0; i < session_->GetInputCount(); ++i) {
            auto name = session_->GetInputNameAllocated(i, allocator);
            inputNames_.emplace_back(name.get());
        }
        for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
            auto name = session_->GetOutputNameAllocated(i, allocator);
            outputNames_.emplace_back(name.get());
        }
        for (const auto& n : inputNames_)  inputNamesPtr_.push_back(n.c_str());
        for (const auto& n : outputNames_) outputNamesPtr_.push_back(n.c_str());

        qInfo() << "[ORT] 模型加载成功:" << QString::fromStdString(modelPath);
        qInfo() << "[ORT] 输入:" << QString::fromStdString(inputNames_.front());
        qInfo() << "[ORT] 输出数:" << static_cast<int>(outputNames_.size());
    }

    // 对一张 BGR 图做推理，返回原图坐标系下的检出框
    std::vector<Detection> infer(const cv::Mat& bgr)
    {
        LetterboxInfo lb;
        const cv::Mat lbImg = letterbox(bgr, imgsz_, lb);
        std::vector<float> blob = toBlob(lbImg, imgsz_);

        const std::array<int64_t, 4> inputShape{1, 3, imgsz_, imgsz_};
        Ort::MemoryInfo memInfo =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
            memInfo, blob.data(), blob.size(),
            inputShape.data(), inputShape.size());

        auto outputs = session_->Run(Ort::RunOptions{nullptr},
                                     inputNamesPtr_.data(), &inputTensor, 1,
                                     outputNamesPtr_.data(), outputNamesPtr_.size());

        return decode(outputs.front(), bgr.cols, bgr.rows, lb);
    }

    int imgsz() const { return imgsz_; }

private:
    // YOLO 检测头输出布局: (1, 4 + numClasses, numAnchors)
    std::vector<Detection> decode(const Ort::Value& output,
                                  int srcW, int srcH, const LetterboxInfo& lb)
    {
        const auto shape = output.GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() != 3) {
            qWarning() << "[ORT] 输出维度不是 3，实际:" << static_cast<int>(shape.size());
            return {};
        }

        const int64_t channels = shape[1];
        const int64_t anchors  = shape[2];
        const int     numCls   = static_cast<int>(channels) - 4;
        if (numCls <= 0) {
            qWarning() << "[ORT] 类别数为 0，模型可能导出有问题";
            return {};
        }

        const float* data = output.GetTensorData<float>();

        std::vector<Detection> dets;
        dets.reserve(64);

        for (int64_t i = 0; i < anchors; ++i) {
            // 取该 anchor 上分数最高的类别
            float best = 0.0f;
            int   bestCls = -1;
            for (int c = 0; c < numCls; ++c) {
                const float s = data[(4 + c) * anchors + i];
                if (s > best) { best = s; bestCls = c; }
            }
            if (bestCls < 0 || best < conf_) continue;

            // 中心点 + 宽高（letterbox 坐标系）-> 原图坐标系
            const float cx = data[0 * anchors + i];
            const float cy = data[1 * anchors + i];
            const float bw = data[2 * anchors + i];
            const float bh = data[3 * anchors + i];

            const float x = (cx - lb.padX) / lb.scale;
            const float y = (cy - lb.padY) / lb.scale;
            const float w = bw / lb.scale;
            const float h = bh / lb.scale;

            cv::Rect box(static_cast<int>(std::round(x - w / 2.0f)),
                         static_cast<int>(std::round(y - h / 2.0f)),
                         static_cast<int>(std::round(w)),
                         static_cast<int>(std::round(h)));

            // 裁剪到图像范围内，并丢掉完全越界的
            box &= cv::Rect(0, 0, srcW, srcH);
            if (box.width <= 1 || box.height <= 1) continue;

            dets.push_back({bestCls, best, box});
        }

        nms(dets, iou_);
        return dets;
    }

    Ort::Env                          env_;
    std::unique_ptr<Ort::Session>     session_;
    std::vector<std::string>          inputNames_;
    std::vector<std::string>          outputNames_;
    std::vector<const char*>          inputNamesPtr_;
    std::vector<const char*>          outputNamesPtr_;
    int   imgsz_;
    float conf_;
    float iou_;
};

// ============================================================================
//  main
// ============================================================================

static void printUsage(const char* exe)
{
    std::cout <<
        "\n用法:\n"
        "  " << exe << " <model.onnx> <image> [类别名1 类别名2 ...]\n\n"
        "示例:\n"
        "  " << exe << " best_int8.onnx test.png fresh rotten\n"
        "  " << exe << " best.onnx images/okra_fresh_0001.png fresh rotten\n\n"
        "说明:\n"
        "  · 类别名的顺序必须和 data.yaml 里 names 的顺序一致\n"
        "  · 结果图会存成 <image>_result.jpg\n"
        "  · best.onnx 是 FP32，best_int8.onnx 是 INT8，两个都能直接跑\n\n";
}

int main(int argc, char* argv[])
{
    QCoreApplication app(argc, argv);
    const QStringList args = app.arguments();

    if (args.size() < 3) {
        printUsage(argv[0]);
        return 1;
    }

    const std::string modelPath = args.at(1).toStdString();
    const std::string imagePath = args.at(2).toStdString();

    // 类别名：命令行给了就用命令行的，否则用本项目的默认值
    std::vector<std::string> classNames;
    for (int i = 3; i < args.size(); ++i)
        classNames.push_back(args.at(i).toStdString());
    if (classNames.empty())
        classNames = {"fresh", "rotten"};

    cv::Mat image = cv::imread(imagePath);
    if (image.empty()) {
        qCritical() << "[错误] 读不到图片:" << QString::fromStdString(imagePath);
        qCritical() << "       注意 OpenCV 是按文件内容解码的，"
                       "本数据集里有些 .png 其实是 JPEG，这是正常的。";
        return 1;
    }
    qInfo() << "[输入] 图片尺寸:" << image.cols << "x" << image.rows;

    std::vector<Detection> dets;
    try {
        YoloOrt model(modelPath, /*imgsz=*/640, /*conf=*/0.25f, /*iou=*/0.45f);
        dets = model.infer(image);
    } catch (const Ort::Exception& e) {
        qCritical() << "[错误] ONNX Runtime 异常:" << e.what();
        return 1;
    } catch (const std::exception& e) {
        qCritical() << "[错误]" << e.what();
        return 1;
    }

    qInfo() << "[结果] 检出目标数:" << static_cast<int>(dets.size());

    // 画框并打印
    for (size_t i = 0; i < dets.size(); ++i) {
        const Detection& d = dets[i];
        const QString label = QString("%1 %2")
            .arg(QString::fromStdString(
                     d.cls < static_cast<int>(classNames.size())
                         ? classNames[d.cls] : ("class" + std::to_string(d.cls))))
            .arg(d.conf, 0, 'f', 2);

        qInfo().noquote() << QString("  #%1 %2  bbox=[%3,%4,%5,%6]")
            .arg(i + 1).arg(label)
            .arg(d.box.x).arg(d.box.y).arg(d.box.width).arg(d.box.height);

        // 两类用不同颜色，方便肉眼检查
        const cv::Scalar color = (d.cls == 0) ? cv::Scalar(0, 200, 0)
                                              : cv::Scalar(0, 0, 230);
        cv::rectangle(image, d.box, color, 2);
        cv::putText(image, label.toStdString(),
                    cv::Point(d.box.x, std::max(15, d.box.y - 5)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
    }

    const std::string outPath = imagePath + "_result.jpg";
    cv::imwrite(outPath, image);
    qInfo() << "[输出] 结果图已保存:" << QString::fromStdString(outPath);

    return 0;
}

// ============================================================================
//  在 Qt Widgets 界面里怎么接（提示，不在本示例的编译范围内）
// ----------------------------------------------------------------------------
//  QImage 和 cv::Mat 互转，注意 QImage 默认是 RGB、cv::Mat 默认是 BGR：
//
//    // QImage -> cv::Mat
//    QImage img = QImage(path).convertToFormat(QImage::Format_RGB888);
//    cv::Mat mat(img.height(), img.width(), CV_8UC3,
//                const_cast<uchar*>(img.bits()),
//                static_cast<size_t>(img.bytesPerLine()));
//    cv::Mat bgr;
//    cv::cvtColor(mat, bgr, cv::COLOR_RGB2BGR);
//    bgr = bgr.clone();          // 必须 clone，否则 img 析构后指针悬空
//
//  然后 model.infer(bgr) 拿到 dets，再用 QPainter 把框画到 QLabel 上。
//
//  长任务（训练/自动打标）不要卡在 UI 线程里，用 QProcess 或 QThread，
//  见 tools/train_yolo.py 的 --qt-mode 说明。
// ============================================================================
