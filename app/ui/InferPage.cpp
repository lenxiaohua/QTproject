#include "InferPage.h"

#include "AppConfig.h"
#include "AppContext.h"
#include "Db.h"
#include "ImageRepo.h"
#include "InferRepo.h"
#include "TrainRepo.h"

#include <QComboBox>
#include <QCoreApplication>
#include <QDir>
#include <QDirIterator>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFileDialog>
#include <QFileInfo>
#include <QFont>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QImageReader>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPainter>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QSet>
#include <QSpinBox>
#include <QSplitter>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QTime>
#include <QVBoxLayout>

#include <algorithm>

namespace {

const QSet<QString> kImageSuffixes = {
    QStringLiteral("jpg"), QStringLiteral("jpeg"), QStringLiteral("png"),
    QStringLiteral("bmp"), QStringLiteral("webp"), QStringLiteral("tif"),
    QStringLiteral("tiff")
};

QString slashes(const QString &path)
{
    QString p = path;
    p.replace(QLatin1Char('\\'), QLatin1Char('/'));
    return p;
}

QColor colorForClass(int classId)
{
    // 只有 2 类时沿用语义色（0 新鲜绿 / 1 腐败红）；类别数不一致时按调色板轮转，
    // 避免 80 类的模型把每个类都画成同一种颜色。
    static const QColor palette[] = {
        QColor(0x1e, 0x84, 0x49), QColor(0xc0, 0x39, 0x2b), QColor(0x37, 0x8a, 0xdd),
        QColor(0x8e, 0x44, 0xad), QColor(0xd4, 0x8a, 0x1e), QColor(0x16, 0x8a, 0x8a),
    };
    const int count = static_cast<int>(sizeof(palette) / sizeof(palette[0]));
    return palette[classId % count];
}

} // namespace

InferPage::InferPage(QWidget *parent)
    : QWidget(parent)
{
    m_detector = new OrtDetector();
    buildUi();
}

InferPage::~InferPage()
{
    delete m_detector;
}

void InferPage::buildUi()
{
    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(8, 8, 8, 8);
    root->setSpacing(6);

    auto *formBox = new QGroupBox(tr("输入与参数"), this);
    auto *grid = new QGridLayout(formBox);
    grid->setHorizontalSpacing(6);

    m_modelEdit = new QLineEdit(formBox);
    m_modelEdit->setText(slashes(QDir(AppConfig::deployDir()).absoluteFilePath(
        QStringLiteral("best_int8.onnx"))));
    auto *modelButton = new QPushButton(tr("浏览…"), formBox);
    grid->addWidget(new QLabel(tr("模型 (.onnx)"), formBox), 0, 0);
    grid->addWidget(m_modelEdit, 0, 1, 1, 4);
    grid->addWidget(modelButton, 0, 5);
    connect(modelButton, &QPushButton::clicked, this, &InferPage::browseModel);

    m_sourceEdit = new QLineEdit(formBox);
    m_sourceEdit->setText(slashes(QDir(AppConfig::projectRoot()).absoluteFilePath(
        QStringLiteral("dataset_for_labeling"))));
    auto *sourceButton = new QPushButton(tr("目录…"), formBox);
    grid->addWidget(new QLabel(tr("图片/目录"), formBox), 1, 0);
    grid->addWidget(m_sourceEdit, 1, 1, 1, 4);
    grid->addWidget(sourceButton, 1, 5);
    connect(sourceButton, &QPushButton::clicked, this, &InferPage::browseSource);

    m_outputEdit = new QLineEdit(formBox);
    auto *outputButton = new QPushButton(tr("目录…"), formBox);
    grid->addWidget(new QLabel(tr("结果图目录"), formBox), 2, 0);
    grid->addWidget(m_outputEdit, 2, 1, 1, 4);
    grid->addWidget(outputButton, 2, 5);
    connect(outputButton, &QPushButton::clicked, this, &InferPage::browseOutput);

    m_confSpin = new QDoubleSpinBox(formBox);
    m_confSpin->setRange(0.01, 0.99);
    m_confSpin->setSingleStep(0.05);
    m_confSpin->setValue(0.25);
    m_iouSpin = new QDoubleSpinBox(formBox);
    m_iouSpin->setRange(0.01, 0.99);
    m_iouSpin->setSingleStep(0.05);
    m_iouSpin->setValue(0.45);
    m_limitSpin = new QSpinBox(formBox);
    m_limitSpin->setRange(0, 100000);
    m_limitSpin->setValue(20);
    m_limitSpin->setToolTip(tr("最多推理多少张，0 = 全部"));
    m_imgszCombo = new QComboBox(formBox);
    m_imgszCombo->addItems({QStringLiteral("640"), QStringLiteral("512"), QStringLiteral("320")});

    grid->addWidget(new QLabel(tr("conf"), formBox), 3, 0);
    grid->addWidget(m_confSpin, 3, 1);
    grid->addWidget(new QLabel(tr("iou"), formBox), 3, 2);
    grid->addWidget(m_iouSpin, 3, 3);
    grid->addWidget(new QLabel(tr("最多张数"), formBox), 3, 4);
    grid->addWidget(m_limitSpin, 3, 5);
    grid->addWidget(new QLabel(tr("imgsz"), formBox), 4, 0);
    grid->addWidget(m_imgszCombo, 4, 1);

    m_startButton = new QPushButton(tr("开始推理"), formBox);
    m_stopButton = new QPushButton(tr("停止"), formBox);
    m_stopButton->setEnabled(false);
    grid->addWidget(m_startButton, 4, 4);
    grid->addWidget(m_stopButton, 4, 5);
    connect(m_startButton, &QPushButton::clicked, this, &InferPage::startInfer);
    connect(m_stopButton, &QPushButton::clicked, this, &InferPage::stopInfer);

    m_progress = new QProgressBar(formBox);
    m_progress->setRange(0, 1);
    m_progress->setValue(0);
    grid->addWidget(m_progress, 5, 0, 1, 6);

    root->addWidget(formBox);

    auto *splitter = new QSplitter(Qt::Horizontal, this);

    auto *left = new QWidget(splitter);
    auto *leftLayout = new QVBoxLayout(left);
    leftLayout->setContentsMargins(0, 0, 0, 0);
    m_preview = new QLabel(left);
    m_preview->setMinimumSize(360, 300);
    m_preview->setAlignment(Qt::AlignCenter);
    m_preview->setStyleSheet(QStringLiteral("background:#f4f4f4;border:1px solid #ddd;"));
    m_preview->setText(tr("推理结果预览"));
    leftLayout->addWidget(m_preview, 1);
    m_summary = new QLabel(tr("尚未开始"), left);
    leftLayout->addWidget(m_summary);

    auto *right = new QWidget(splitter);
    auto *rightLayout = new QVBoxLayout(right);
    rightLayout->setContentsMargins(0, 0, 0, 0);
    m_table = new QTableWidget(right);
    m_table->setColumnCount(6);
    m_table->setHorizontalHeaderLabels({tr("图片"), tr("类别"), tr("置信度"),
                                        tr("x1"), tr("y1"), tr("框宽×高")});
    m_table->horizontalHeader()->setStretchLastSection(true);
    m_table->verticalHeader()->setVisible(false);
    m_table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    rightLayout->addWidget(m_table, 2);

    m_log = new QPlainTextEdit(right);
    m_log->setReadOnly(true);
    m_log->setMaximumBlockCount(4000);
    rightLayout->addWidget(m_log, 1);

    splitter->addWidget(left);
    splitter->addWidget(right);
    splitter->setStretchFactor(0, 1);
    splitter->setStretchFactor(1, 2);
    root->addWidget(splitter, 1);

    appendLog(tr("提示：模型默认用 work/deploy/best_int8.onnx；INT8 与 FP32 的 C++ 代码完全一样。"));
}

void InferPage::browseModel()
{
    const QString path = QFileDialog::getOpenFileName(
        this, tr("选择 ONNX 模型"), QFileInfo(m_modelEdit->text()).absolutePath(),
        tr("ONNX 模型 (*.onnx);;所有文件 (*.*)"));
    if (!path.isEmpty())
        m_modelEdit->setText(slashes(path));
}

void InferPage::browseSource()
{
    const QString path = QFileDialog::getExistingDirectory(
        this, tr("选择图片目录"), m_sourceEdit->text());
    if (!path.isEmpty())
        m_sourceEdit->setText(slashes(path));
}

void InferPage::browseOutput()
{
    const QString path = QFileDialog::getExistingDirectory(
        this, tr("选择结果图输出目录"), m_outputEdit->text());
    if (!path.isEmpty())
        m_outputEdit->setText(slashes(path));
}

void InferPage::setModel(const QString &path) { m_modelEdit->setText(slashes(path)); }
void InferPage::setSource(const QString &path) { m_sourceEdit->setText(slashes(path)); }
void InferPage::setOutputDir(const QString &dir) { m_outputEdit->setText(slashes(dir)); }

void InferPage::setParams(double conf, double iou, int imgsz, int limit)
{
    m_confSpin->setValue(conf);
    m_iouSpin->setValue(iou);
    if (imgsz > 0)
        m_imgszCombo->setCurrentText(QString::number(imgsz));
    m_limitSpin->setValue(limit);
}

void InferPage::setSuppressErrorDialogs(bool on) { m_suppressDialogs = on; }

QString InferPage::logText() const
{
    return m_log ? m_log->toPlainText() : QString();
}

void InferPage::appendLog(const QString &text, bool error)
{
    if (!m_log)
        return;
    const QString stamp = QTime::currentTime().toString(QStringLiteral("HH:mm:ss"));
    if (error)
        m_log->appendHtml(QStringLiteral("<span style='color:#c0392b'>[%1] %2</span>")
                              .arg(stamp, text.toHtmlEscaped()));
    else
        m_log->appendPlainText(QStringLiteral("[%1] %2").arg(stamp, text));
}

void InferPage::setRunning(bool running)
{
    m_running = running;
    m_startButton->setEnabled(!running);
    m_stopButton->setEnabled(running);
    m_modelEdit->setEnabled(!running);
    m_sourceEdit->setEnabled(!running);
}

void InferPage::clearTable()
{
    m_table->setRowCount(0);
}

QStringList InferPage::collectImages(QString *error) const
{
    const QString source = m_sourceEdit->text().trimmed();
    QStringList files;
    const QFileInfo info(source);

    if (info.isFile()) {
        files << QDir::cleanPath(info.absoluteFilePath());
        return files;
    }
    if (!info.isDir()) {
        if (error)
            *error = tr("路径不存在：%1").arg(QDir::toNativeSeparators(source));
        return files;
    }

    QDirIterator it(info.absoluteFilePath(), QDir::Files, QDirIterator::Subdirectories);
    while (it.hasNext()) {
        const QString path = it.next();
        if (kImageSuffixes.contains(QFileInfo(path).suffix().toLower()))
            files << QDir::cleanPath(path);
    }
    std::sort(files.begin(), files.end());

    const int limit = m_limitSpin->value();
    if (limit > 0 && files.size() > limit)
        files = files.mid(0, limit);
    return files;
}

void InferPage::loadClassNames()
{
    m_classNames.clear();
    if (AppContext::isDbOpen()) {
        for (const DatasetClass &c : AppContext::currentClasses())
            m_classNames << c.name;
    }
    if (m_classNames.isEmpty())
        m_classNames << QStringLiteral("fresh") << QStringLiteral("rotten");
}

QString InferPage::classNameFor(int classId) const
{
    // 类别数对不上时不要硬套名字：80 类的 COCO 模型会把 person 显示成 fresh
    if (m_detector && m_detector->classCount() > 0
        && m_detector->classCount() != m_classNames.size())
        return QStringLiteral("class %1").arg(classId);
    if (classId >= 0 && classId < m_classNames.size())
        return m_classNames.at(classId);
    return QStringLiteral("class %1").arg(classId);
}

void InferPage::loadModelIfNeeded()
{
    const QString path = m_modelEdit->text().trimmed();
    const int imgsz = m_imgszCombo->currentText().toInt();
    if (m_detector->isLoaded() && m_detector->modelPath() == path
        && m_detector->inputSize() == imgsz)
        return;

    QString error;
    if (!m_detector->load(path, imgsz, 4, &error)) {
        appendLog(tr("模型加载失败：%1").arg(error), true);
        if (!m_suppressDialogs)
            QMessageBox::critical(this, tr("模型加载失败"), error);
        return;
    }
    appendLog(tr("已加载 %1（imgsz=%2，类别数=%3）")
                  .arg(QDir::toNativeSeparators(path))
                  .arg(imgsz)
                  .arg(m_detector->classCount()));

    if (m_detector->classCount() > 0 && m_detector->classCount() != m_classNames.size()) {
        appendLog(tr("警告：模型有 %1 个类别，当前数据集只有 %2 个 —— "
                     "这不是用本项目数据训练出来的模型（COCO 预训练权重？）。"
                     "类别名会显示成 class N，请用训练产出的 best.pt 重新导出/量化。")
                      .arg(m_detector->classCount())
                      .arg(m_classNames.size()),
                  true);
    }
}

void InferPage::startInfer()
{
    if (m_running)
        return;

    const QString model = m_modelEdit->text().trimmed();
    if (!QFileInfo::exists(model)) {
        const QString msg = tr("模型文件不存在：\n%1").arg(QDir::toNativeSeparators(model));
        appendLog(msg, true);
        if (!m_suppressDialogs)
            QMessageBox::warning(this, tr("模型不存在"), msg);
        emit inferFinished(false, msg);
        return;
    }

    QString error;
    const QStringList images = collectImages(&error);
    if (images.isEmpty()) {
        appendLog(error.isEmpty() ? tr("目录里没有支持的图片") : error, true);
        if (!m_suppressDialogs)
            QMessageBox::warning(this, tr("没有图片"), error);
        emit inferFinished(false, error);
        return;
    }

    loadModelIfNeeded();
    if (!m_detector->isLoaded()) {
        emit inferFinished(false, tr("模型未加载"));
        return;
    }

    m_stopRequested = false;
    loadClassNames();
    setRunning(true);
    clearTable();
    m_progress->setRange(0, images.size());
    m_progress->setValue(0);

    const float conf = static_cast<float>(m_confSpin->value());
    const float iou = static_cast<float>(m_iouSpin->value());
    m_outputDir = m_outputEdit->text().trimmed();
    if (!m_outputDir.isEmpty())
        QDir().mkpath(m_outputDir);

    // ---- 建推理任务（数据库是"算法处理结果入库"的落点） ----
    int taskId = -1;
    if (AppContext::isDbOpen()) {
        InferTask task;
        task.taskType = QStringLiteral("batch");
        task.sourcePath = m_sourceEdit->text().trimmed();
        task.imageCount = images.size();
        task.createdBy = AppContext::currentUserId();
        if (const auto deployed = TrainRepo::deployedModel())
            task.modelId = deployed->id;
        taskId = InferRepo::createTask(task);
        if (taskId < 0)
            appendLog(tr("建推理任务失败：%1（结果不入库）").arg(Db::instance().lastError()), true);
    }

    appendLog(tr("==== 开始推理：%1 张，模型 %2 ====")
                  .arg(images.size())
                  .arg(QFileInfo(model).fileName()));

    QElapsedTimer total;
    total.start();

    int done = 0;
    int objects = 0;
    int fresh = 0;
    int rotten = 0;
    double confSum = 0.0;
    int dbRows = 0;
    QString firstError;

    for (const QString &path : images) {
        if (m_stopRequested)
            break;

        QImageReader reader(path);
        reader.setAutoTransform(true);
        const QImage image = reader.read();
        if (image.isNull()) {
            appendLog(tr("跳过无法读取的图：%1").arg(QDir::toNativeSeparators(path)), true);
            ++done;
            m_progress->setValue(done);
            continue;
        }

        QString detectError;
        const QVector<OrtDetection> dets = m_detector->detect(image, conf, iou, &detectError);
        if (!detectError.isEmpty() && firstError.isEmpty())
            firstError = detectError;

        objects += dets.size();
        const bool twoClass = (m_classNames.size() == 2);
        for (const OrtDetection &d : dets) {
            confSum += d.conf;
            if (twoClass) {
                if (d.classId == 0)
                    ++fresh;
                else if (d.classId == 1)
                    ++rotten;
            }
        }

        // 入库
        if (taskId > 0 && !dets.isEmpty()) {
            int imageId = -1;
            if (AppContext::currentDatasetId() > 0) {
                if (auto row = ImageRepo::byFileName(AppContext::currentDatasetId(),
                                                     QFileInfo(path).fileName()))
                    imageId = row->id;
            }
            QVector<DetectionResult> rows;
            rows.reserve(dets.size());
            for (const OrtDetection &d : dets) {
                rows.append(InferRepo::makeResult(
                    imageId, path, d.classId, classNameFor(d.classId),
                    d.conf, d.box.left(), d.box.top(), d.box.right(), d.box.bottom()));
            }
            if (InferRepo::addResults(taskId, rows))
                dbRows += rows.size();
        }

        // 表格（最多显示 500 行，避免几万行卡界面）
        if (m_table->rowCount() < 500) {
            for (const OrtDetection &d : dets) {
                const int row = m_table->rowCount();
                m_table->insertRow(row);
                m_table->setItem(row, 0, new QTableWidgetItem(QFileInfo(path).fileName()));
                m_table->setItem(row, 1, new QTableWidgetItem(classNameFor(d.classId)));
                m_table->setItem(row, 2, new QTableWidgetItem(QString::number(d.conf, 'f', 3)));
                m_table->setItem(row, 3, new QTableWidgetItem(QString::number(d.box.x(), 'f', 1)));
                m_table->setItem(row, 4, new QTableWidgetItem(QString::number(d.box.y(), 'f', 1)));
                m_table->setItem(row, 5, new QTableWidgetItem(
                    QStringLiteral("%1×%2").arg(d.box.width(), 0, 'f', 1)
                                           .arg(d.box.height(), 0, 'f', 1)));
            }
        }

        showPreview(path, dets);

        ++done;
        m_progress->setValue(done);
        appendLog(tr("[%1/%2] %3：%4 个目标，%5 ms")
                      .arg(done).arg(images.size())
                      .arg(QFileInfo(path).fileName())
                      .arg(dets.size())
                      .arg(m_detector->lastInferenceMs()));
        QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
    }

    const qint64 elapsedMs = total.elapsed();
    const double avgConf = objects > 0 ? confSum / objects : 0.0;

    if (taskId > 0) {
        InferRepo::recomputeTaskSummary(taskId);
        InferTask task;
        task.id = taskId;
        task.status = QStringLiteral("done");
        task.finishedAt = Db::nowIso();
        task.durationMs = elapsedMs;
        task.imageCount = done;
        task.totalObjects = objects;
        task.avgConf = avgConf;
        task.fps = elapsedMs > 0 ? 1000.0 * done / elapsedMs : 0.0;
        InferRepo::finishTask(task);
    }

    const bool twoClass = (m_classNames.size() == 2);
    const QString breakdown = twoClass
        ? tr("（fresh %1，rotten %2）").arg(fresh).arg(rotten)
        : QString();
    m_summary->setText(tr("本次：%1 张 / %2 目标%3 / 平均置信度 %4 / 耗时 %5 s / 入库 %6 条%7")
                           .arg(done).arg(objects).arg(breakdown)
                           .arg(avgConf, 0, 'f', 3)
                           .arg(elapsedMs / 1000.0, 0, 'f', 1)
                           .arg(dbRows)
                           .arg(m_stopRequested ? tr("（已中断）") : QString()));

    appendLog(tr("==== 推理结束：%1 ====")
                  .arg(m_stopRequested ? tr("已停止") : tr("完成")));

    if (!firstError.isEmpty())
        appendLog(tr("警告：%1").arg(firstError), true);

    setRunning(false);
    m_stopRequested = false;
    emit inferFinished(true, QString());
}

void InferPage::stopInfer()
{
    if (!m_running)
        return;
    m_stopRequested = true;
    appendLog(tr("收到停止请求，当前图处理完就停…"));
}

void InferPage::shutdown()
{
    m_stopRequested = true;
}

void InferPage::showPreview(const QString &imagePath, const QVector<OrtDetection> &dets)
{
    if (!m_preview)
        return;

    QImage image(imagePath);
    if (image.isNull())
        return;

    QImage annotated = image.convertToFormat(QImage::Format_ARGB32);
    QPainter painter(&annotated);
    painter.setRenderHint(QPainter::Antialiasing, true);
    QFont font = painter.font();
    font.setPointSize(9);
    painter.setFont(font);

    for (const OrtDetection &d : dets) {
        const QColor color = colorForClass(d.classId);
        painter.setPen(QPen(color, 2));
        painter.drawRect(d.box);

        const QString label = QStringLiteral("%1 %2")
                                  .arg(classNameFor(d.classId))
                                  .arg(d.conf, 0, 'f', 2);
        const QRectF textRect(d.box.left(), qMax(0.0, d.box.top() - 16.0), 90, 16);
        painter.fillRect(textRect, color);
        painter.setPen(Qt::white);
        painter.drawText(textRect, Qt::AlignLeft | Qt::AlignVCenter, label);
    }
    painter.end();

    // 保存带框图（可选）
    if (!m_outputDir.isEmpty()) {
        QDir().mkpath(m_outputDir);
        const QString out = QDir(m_outputDir).absoluteFilePath(
            QFileInfo(imagePath).completeBaseName() + QStringLiteral("_pred.jpg"));
        annotated.save(out, "JPG", 90);
    }

    m_preview->setPixmap(QPixmap::fromImage(annotated).scaled(
        m_preview->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
}
