// ============================================================================
//  Entities.h —— 数据层实体（与 schema.sql 一一对应的纯数据结构）
//
//  这一层刻意不依赖 QSqlQuery：界面层、ViewModel 层都可以直接使用这些结构体，
//  换数据库（SQLite → MySQL）时只改 Repo 的 .cpp，实体不用动。
//
//  约定：id = -1 表示"尚未入库"；时间为 ISO8601 文本 'YYYY-MM-DDTHH:MM:SS'。
// ============================================================================

#pragma once

#include <QPointF>
#include <QRectF>
#include <QSize>
#include <QString>
#include <QVector>
#include <QtGlobal>

// ---------------------------------------------------------------------------
//  基础与权限
// ---------------------------------------------------------------------------

struct User {
    int     id = -1;
    QString username;
    QString displayName;
    QString passwordHash;
    QString role = QStringLiteral("viewer");   // admin/uploader/annotator/reviewer/trainer/viewer
    QString department;
    bool    isActive = true;
    QString createdAt;
    QString lastLoginAt;

    bool canAnnotate() const { return role == "admin" || role == "annotator" || role == "reviewer"; }
    bool canUpload()   const { return role == "admin" || role == "uploader" || role == "annotator"; }
    bool canTrain()    const { return role == "admin" || role == "trainer"; }
};

// ---------------------------------------------------------------------------
//  数据集、类别、上传
// ---------------------------------------------------------------------------

struct Dataset {
    int     id = -1;
    QString name;
    QString description;
    QString rootPath;          // 图片根目录
    QString dataYamlPath;      // 由 dataset_class 生成
    int     nc = 0;
    QString splitConfig = QStringLiteral("{}");
    int     imageCount = 0;
    int     labeledCount = 0;
    QString status = QStringLiteral("raw");   // raw/labeling/ready/archived
    int     ownerId = -1;                       // 上传者/归属人
    QString createdAt;
    QString updatedAt;
};

struct DatasetClass {
    int     id = -1;
    int     datasetId = -1;
    int     classId = 0;                        // 对应 labels/*.txt 行首整数，写入后不可改
    QString name;                               // fresh / rotten
    QString color = QStringLiteral("#378ADD");
    QString description;
};

struct ImportBatch {
    int     id = -1;
    int     datasetId = -1;
    int     uploaderId = -1;
    QString sourceDir;
    int     scannedCount = 0;
    int     importedCount = 0;
    int     dupCount = 0;
    QString mode = QStringLiteral("copy");     // copy/link/move
    QString status = QStringLiteral("running");// running/done/failed
    QString startedAt;
    QString finishedAt;
    QString note;

    double dupRate() const {
        return scannedCount > 0 ? 100.0 * dupCount / scannedCount : 0.0;
    }
};

// ---------------------------------------------------------------------------
//  图片与标注框
// ---------------------------------------------------------------------------

struct Bbox {
    int     id = -1;
    int     imageId = -1;
    int     datasetId = -1;      // 复合外键 (dataset_id, class_id) → dataset_class
    int     classId = 0;
    double  xCenter = 0.0;       // 0~1 归一化，与 YOLO txt 完全一致
    double  yCenter = 0.0;
    double  w = 0.0;
    double  h = 0.0;
    double  conf = -1.0;         // 伪标签置信度；人工标注为 -1（入库写 NULL）
    QString source = QStringLiteral("manual");  // manual/auto
    bool    isVerified = false;
    int     createdBy = -1;
    QString createdAt;
    QString updatedAt;

    bool   isAuto() const { return source == "auto"; }
    double areaRatio() const { return w * h; }

    // 归一化 → 原图像素矩形（Qt 的绘制直接用这个）
    QRectF toPixel(const QSize& imageSize) const {
        const double pw = imageSize.width();
        const double ph = imageSize.height();
        return QRectF((xCenter - w / 2.0) * pw, (yCenter - h / 2.0) * ph,
                      w * pw, h * ph);
    }

    // 像素矩形 → 归一化（标注工具拖完框后调用），自动夹到 [0,1]
    static Bbox fromPixel(int imageId, int datasetId, int classId,
                          const QRectF& rect, const QSize& imageSize,
                          const QString& source = QStringLiteral("manual"),
                          double conf = -1.0) {
        Bbox b;
        b.imageId = imageId;
        b.datasetId = datasetId;
        b.classId = classId;
        b.source = source;
        b.conf = conf;
        if (imageSize.width() > 0 && imageSize.height() > 0) {
            const double pw = imageSize.width();
            const double ph = imageSize.height();
            b.xCenter = qBound(0.0, (rect.x() + rect.width() / 2.0) / pw, 1.0);
            b.yCenter = qBound(0.0, (rect.y() + rect.height() / 2.0) / ph, 1.0);
            b.w = qBound(0.0, rect.width() / pw, 1.0);
            b.h = qBound(0.0, rect.height() / ph, 1.0);
        }
        return b;
    }

    // 一行 YOLO 标签："<class_id> <x> <y> <w> <h>"
    QString toYoloLine() const {
        return QStringLiteral("%1 %2 %3 %4 %5")
            .arg(classId)
            .arg(xCenter, 0, 'f', 6)
            .arg(yCenter, 0, 'f', 6)
            .arg(w, 0, 'f', 6)
            .arg(h, 0, 'f', 6);
    }
};

struct Image {
    int     id = -1;
    int     datasetId = -1;
    int     importBatchId = -1;
    int     uploaderId = -1;
    QString filePath;            // 相对 dataset.rootPath
    QString fileName;
    int     width = 0;
    int     height = 0;
    qint64  fileSize = 0;
    QString sha256;
    QString split = QStringLiteral("none");        // train/val/test/none
    QString labelSource = QStringLiteral("none");  // none/manual/auto
    QString labelStatus = QStringLiteral("pending"); // pending/pseudo/reviewed/skipped
    int     boxCount = 0;
    double  minConf = -1.0;
    double  meanConf = -1.0;
    int     labelerId = -1;
    int     reviewerId = -1;
    int     labelSeconds = 0;
    QString labeledAt;
    QString reviewedAt;
    QString createdAt;
    QString updatedAt;

    QSize size() const { return QSize(width, height); }
    bool  isLabeled() const { return labelStatus == "pseudo" || labelStatus == "reviewed"; }
    bool  isNegative() const { return boxCount == 0 && isLabeled(); }
};

// ---------------------------------------------------------------------------
//  训练与模型
// ---------------------------------------------------------------------------

struct TrainRun {
    int     id = -1;
    QString name;
    int     datasetId = -1;
    QString baseModel = QStringLiteral("yolo11n.pt");
    int     epochs = 100;
    int     batch = 8;
    int     imgsz = 640;
    double  lr0 = 0.001;
    int     patience = 50;
    int     freeze = 0;
    int     seed = 42;
    QString device = QStringLiteral("auto");
    QString status = QStringLiteral("queued");  // queued/running/done/failed/cancelled
    int     progress = 0;
    int     totalEpochs = 0;
    QString startedAt;
    QString finishedAt;
    double  durationS = 0.0;
    QString runDir;
    QString logPath;
    QString resultJson;
    double  mAP50 = -1.0;
    double  mAP50_95 = -1.0;
    double  precision = -1.0;
    double  recall = -1.0;
    QString perClassJson = QStringLiteral("[]");
    int     pid = -1;
    int     exitCode = -999;
    QString errorMsg;
    int     createdBy = -1;
    QString createdAt;
};

struct TrainEpoch {
    int    id = -1;
    int    runId = -1;
    int    epoch = 0;
    double boxLoss = 0.0;
    double clsLoss = 0.0;
    double dflLoss = 0.0;
    double precision = 0.0;
    double recall = 0.0;
    double mAP50 = 0.0;
    double mAP50_95 = 0.0;
    double lr = 0.0;
};

struct ModelInfo {
    int     id = -1;
    int     trainRunId = -1;     // -1 表示外部导入的预训练权重
    QString name;
    QString version = QStringLiteral("v1");
    QString format = QStringLiteral("pt");   // pt/onnx/onnx_fp16/onnx_int8
    QString filePath;
    qint64  sizeBytes = 0;
    int     nc = 0;
    QString classNamesJson = QStringLiteral("{}");
    bool    isDeployed = false;
    QString note;
    QString createdAt;

    bool isQuantized() const { return format == "onnx_int8" || format == "onnx_fp16"; }
};

struct QuantizeRecord {
    int     id = -1;
    int     sourceModelId = -1;
    int     targetModelId = -1;
    QString method = QStringLiteral("static");
    QString quantFormat = QStringLiteral("qdq");
    int     opset = 17;
    int     calibCount = 0;
    QString calibSource;
    double  quantSeconds = 0.0;
    qint64  fp32Size = 0;
    qint64  int8Size = 0;
    double  sizeReductionPct = 0.0;
    double  fp32Ms = 0.0;
    double  int8Ms = 0.0;
    double  fpsFp32 = 0.0;
    double  fpsInt8 = 0.0;
    double  speedup = 0.0;
    double  accuracyDrop = 0.0;
    QString createdAt;
};

// ---------------------------------------------------------------------------
//  推理与结果
// ---------------------------------------------------------------------------

struct InferTask {
    int     id = -1;
    QString taskType = QStringLiteral("image");  // image/batch/video
    int     modelId = -1;
    QString sourcePath;
    QString status = QStringLiteral("queued");
    QString startedAt;
    QString finishedAt;
    qint64  durationMs = 0;
    int     imageCount = 0;
    int     frameCount = 0;
    int     totalObjects = 0;
    double  avgConf = -1.0;
    double  fps = 0.0;
    QString previewPath;
    QString errorMsg;
    int     createdBy = -1;
    QString createdAt;
};

struct DetectionResult {
    int     id = -1;
    int     taskId = -1;
    int     imageId = -1;
    QString imagePath;
    int     classId = 0;
    QString className;
    double  conf = 0.0;
    double  x1 = 0.0;            // 原图像素坐标，画框直接用
    double  y1 = 0.0;
    double  x2 = 0.0;
    double  y2 = 0.0;
    int     trackId = -1;        // 视频分析用；图像任务为 -1
    int     frameIndex = -1;
    QString createdAt;

    QRectF  rect() const { return QRectF(QPointF(x1, y1), QPointF(x2, y2)); }
    double  area() const { return (x2 - x1) * (y2 - y1); }
};

// ---------------------------------------------------------------------------
//  统计视图结果（只读，不落表）
// ---------------------------------------------------------------------------

struct DatasetProgress {
    int     datasetId = -1;
    QString datasetName;
    QString status;
    int     nc = 0;
    int     totalImages = 0;
    int     labeledImages = 0;
    int     reviewedImages = 0;
    int     pendingImages = 0;
    int     totalBoxes = 0;
    double  progressPct = 0.0;
};

struct ClassDistribution {
    int     datasetId = -1;
    int     classId = 0;
    QString className;
    QString color;
    int     boxCount = 0;
    int     imageCount = 0;
    double  avgAreaRatio = 0.0;
    double  avgConf = 0.0;
};

struct LabelerWorkload {
    int     userId = -1;
    QString displayName;
    QString role;
    int     labeledImages = 0;
    int     reviewedImages = 0;
    int     boxesCreated = 0;
    qint64  totalSeconds = 0;
    double  avgSecondsPerImage = 0.0;
};

struct TrainCompareRow {
    int     runId = -1;
    QString runName;
    QString datasetName;
    QString status;
    int     epochs = 0;
    int     batch = 0;
    int     imgsz = 0;
    double  lr0 = 0.0;
    QString device;
    double  mAP50 = -1.0;
    double  mAP50_95 = -1.0;
    double  precision = -1.0;
    double  recall = -1.0;
    double  durationS = 0.0;
    QString finishedAt;
    int     recordedEpochs = 0;
};

struct DetectSummary {
    int     taskId = -1;
    QString taskType;
    QString status;
    QString startedAt;
    qint64  durationMs = 0;
    int     imageCount = 0;
    int     objects = 0;
    int     freshCount = 0;
    int     rottenCount = 0;
    double  avgConf = 0.0;
};

struct DetectClassRow {
    int     taskId = -1;
    int     classId = 0;
    QString className;
    int     objects = 0;
    double  avgConf = 0.0;
};

struct DailyStat {
    QString statDate;            // yyyy-MM-dd
    int     imagesUploaded = 0;
    int     imagesLabeled = 0;
    int     boxesCreated = 0;
    int     inferImages = 0;
    int     objectsDetected = 0;
    int     freshCount = 0;
    int     rottenCount = 0;
    int     trainRunCount = 0;
    QString updatedAt;
};
