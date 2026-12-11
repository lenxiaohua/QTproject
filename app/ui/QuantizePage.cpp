#include "QuantizePage.h"

#include "AppConfig.h"
#include "AppContext.h"
#include "Db.h"
#include "TrainRepo.h"

#include <QComboBox>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QProcess>
#include <QProcessEnvironment>
#include <QProgressBar>
#include <QPushButton>
#include <QSpinBox>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QTime>
#include <QTimer>
#include <QVBoxLayout>

namespace {

QString slashes(const QString &path)
{
    QString p = path;
    p.replace(QLatin1Char('\\'), QLatin1Char('/'));
    return p;
}

QString mb(qint64 bytes)
{
    return QStringLiteral("%1 MB").arg(bytes / 1024.0 / 1024.0, 0, 'f', 2);
}

} // namespace

QuantizePage::QuantizePage(QWidget *parent)
    : QWidget(parent)
{
    buildUi();
}

QuantizePage::~QuantizePage()
{
    shutdown();
}

void QuantizePage::buildUi()
{
    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(8, 8, 8, 8);
    root->setSpacing(6);

    auto *box = new QGroupBox(tr("导出 ONNX + INT8 量化"), this);
    auto *grid = new QGridLayout(box);

    m_weightsEdit = new QLineEdit(box);
    m_weightsEdit->setText(slashes(QDir(AppConfig::runsDir()).absoluteFilePath(
        QStringLiteral("seed50/weights/best.pt"))));
    auto *weightsButton = new QPushButton(tr("浏览…"), box);
    grid->addWidget(new QLabel(tr("权重 (.pt)"), box), 0, 0);
    grid->addWidget(m_weightsEdit, 0, 1, 1, 3);
    grid->addWidget(weightsButton, 0, 4);
    connect(weightsButton, &QPushButton::clicked, this, &QuantizePage::browseWeights);

    m_outEdit = new QLineEdit(box);
    m_outEdit->setText(slashes(AppConfig::deployDir()));
    grid->addWidget(new QLabel(tr("输出目录"), box), 1, 0);
    grid->addWidget(m_outEdit, 1, 1, 1, 3);

    m_calibEdit = new QLineEdit(box);
    m_calibEdit->setText(slashes(QDir(AppConfig::projectRoot()).absoluteFilePath(
        QStringLiteral("dataset_for_labeling"))));
    auto *calibButton = new QPushButton(tr("浏览…"), box);
    grid->addWidget(new QLabel(tr("校准图片"), box), 2, 0);
    grid->addWidget(m_calibEdit, 2, 1, 1, 3);
    grid->addWidget(calibButton, 2, 4);
    connect(calibButton, &QPushButton::clicked, this, &QuantizePage::browseCalib);

    m_calibCount = new QSpinBox(box);
    m_calibCount->setRange(1, 2000);
    m_calibCount->setValue(100);
    m_methodCombo = new QComboBox(box);
    m_methodCombo->addItems({QStringLiteral("static"), QStringLiteral("dynamic")});
    m_imgszCombo = new QComboBox(box);
    m_imgszCombo->addItems({QStringLiteral("640"), QStringLiteral("512"), QStringLiteral("320")});

    grid->addWidget(new QLabel(tr("校准张数"), box), 3, 0);
    grid->addWidget(m_calibCount, 3, 1);
    grid->addWidget(new QLabel(tr("方式"), box), 3, 2);
    grid->addWidget(m_methodCombo, 3, 3);
    grid->addWidget(new QLabel(tr("imgsz"), box), 3, 4);
    grid->addWidget(m_imgszCombo, 3, 5);

    m_startButton = new QPushButton(tr("开始导出并量化"), box);
    m_stopButton = new QPushButton(tr("停止"), box);
    m_stopButton->setEnabled(false);
    grid->addWidget(m_startButton, 4, 4);
    grid->addWidget(m_stopButton, 4, 5);
    connect(m_startButton, &QPushButton::clicked, this, &QuantizePage::start);
    connect(m_stopButton, &QPushButton::clicked, this, &QuantizePage::stop);

    m_progress = new QProgressBar(box);
    m_progress->setRange(0, 100);
    m_progress->setValue(0);
    grid->addWidget(m_progress, 5, 0, 1, 6);

    root->addWidget(box);

    m_statusLabel = new QLabel(tr("尚未量化。FP32 与 INT8 的推理代码完全一样，"
                                  "量化差异只体现在模型文件里。"),
                               this);
    root->addWidget(m_statusLabel);

    m_table = new QTableWidget(this);
    m_table->setColumnCount(3);
    m_table->setHorizontalHeaderLabels({tr("指标"), tr("FP32"), tr("INT8")});
    // 三列固定比例：指标列按内容宽，FP32/INT8 各占一半剩余宽度。
    // 只设 setStretchLastSection(true) 会让中间列吃掉全部剩余空间，
    // 表头变成「指标 | FP32 ......... | INT8」这种中间空一大片的怪样子。
    // 指标列给固定宽度：表格初始是空的，ResizeToContents 会算出一个几像素的列，
    // 表头「指标」直接被切成两半
    m_table->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Fixed);
    m_table->setColumnWidth(0, 150);
    m_table->horizontalHeader()->setSectionResizeMode(1, QHeaderView::Stretch);
    m_table->horizontalHeader()->setSectionResizeMode(2, QHeaderView::Stretch);
    m_table->verticalHeader()->setVisible(false);
    m_table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_table->setMaximumHeight(180);
    root->addWidget(m_table);

    m_log = new QPlainTextEdit(this);
    m_log->setReadOnly(true);
    m_log->setMaximumBlockCount(5000);
    root->addWidget(m_log, 1);
}

void QuantizePage::browseWeights()
{
    const QString path = QFileDialog::getOpenFileName(
        this, tr("选择 .pt 权重"), QFileInfo(m_weightsEdit->text()).absolutePath(),
        tr("PyTorch 权重 (*.pt);;所有文件 (*.*)"));
    if (!path.isEmpty())
        m_weightsEdit->setText(slashes(path));
}

void QuantizePage::browseCalib()
{
    const QString path = QFileDialog::getExistingDirectory(
        this, tr("选择校准图片目录"), m_calibEdit->text());
    if (!path.isEmpty())
        m_calibEdit->setText(slashes(path));
}

void QuantizePage::setWeights(const QString &path) { m_weightsEdit->setText(slashes(path)); }
void QuantizePage::setOutDir(const QString &path) { m_outEdit->setText(slashes(path)); }
void QuantizePage::setCalibSource(const QString &path) { m_calibEdit->setText(slashes(path)); }
void QuantizePage::setCalibCount(int count) { m_calibCount->setValue(count); }

bool QuantizePage::isRunning() const
{
    return m_process && m_process->state() != QProcess::NotRunning;
}

QString QuantizePage::logText() const
{
    return m_log ? m_log->toPlainText() : QString();
}

void QuantizePage::appendLog(const QString &text, bool error)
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

void QuantizePage::setRunning(bool running)
{
    m_startButton->setEnabled(!running);
    m_stopButton->setEnabled(running);
    m_weightsEdit->setEnabled(!running);
    m_calibEdit->setEnabled(!running);
    if (running) {
        m_progress->setRange(0, 0);     // 不确定进度：脚本不回报百分比
    } else {
        m_progress->setRange(0, 100);
        m_progress->setValue(0);
    }
}

void QuantizePage::start()
{
    if (isRunning())
        return;

    const QString python = AppConfig::pythonInterpreter();
    if (python.isEmpty() || !QFileInfo::exists(python)) {
        const QString msg = tr("请先在 config.ini 配置 [python] interpreter（python.exe 绝对路径）");
        appendLog(msg, true);
        QMessageBox::warning(this, tr("缺少 Python"), msg);
        emit finished(false, msg);
        return;
    }

    const QString script = slashes(QDir(AppConfig::scriptsDir()).absoluteFilePath(
        QStringLiteral("export_quantize.py")));
    if (!QFileInfo::exists(script)) {
        const QString msg = tr("找不到量化脚本：%1").arg(QDir::toNativeSeparators(script));
        appendLog(msg, true);
        QMessageBox::critical(this, tr("脚本缺失"), msg);
        emit finished(false, msg);
        return;
    }

    const QString weights = m_weightsEdit->text().trimmed();
    if (!QFileInfo::exists(weights)) {
        const QString msg = tr("权重不存在：\n%1").arg(QDir::toNativeSeparators(weights));
        appendLog(msg, true);
        QMessageBox::warning(this, tr("权重不存在"), msg);
        emit finished(false, msg);
        return;
    }

    if (m_process) {
        m_process->deleteLater();
        m_process = nullptr;
    }

    m_buffer.clear();
    m_stopping = false;
    m_process = new QProcess(this);
    m_process->setProcessChannelMode(QProcess::SeparateChannels);
    m_process->setWorkingDirectory(AppConfig::projectRoot());

    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert(QStringLiteral("PYTHONUNBUFFERED"), QStringLiteral("1"));
    env.insert(QStringLiteral("PYTHONIOENCODING"), QStringLiteral("utf-8"));
    env.insert(QStringLiteral("PYTHONUTF8"), QStringLiteral("1"));
    m_process->setProcessEnvironment(env);

    connect(m_process, &QProcess::readyReadStandardOutput, this, &QuantizePage::onStdout);
    connect(m_process, &QProcess::readyReadStandardError, this, &QuantizePage::onStderr);
    connect(m_process, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &QuantizePage::onProcessFinished);

    QStringList args;
    args << QStringLiteral("-u") << script;
    args << QStringLiteral("--weights") << slashes(weights);
    args << QStringLiteral("--out") << slashes(m_outEdit->text().trimmed());
    args << QStringLiteral("--calib-source") << slashes(m_calibEdit->text().trimmed());
    args << QStringLiteral("--calib-count") << QString::number(m_calibCount->value());
    args << QStringLiteral("--method") << m_methodCombo->currentText();
    args << QStringLiteral("--imgsz") << m_imgszCombo->currentText();

    appendLog(tr("==== 开始量化 ===="));
    appendLog(tr("命令：\"%1\" %2")
                  .arg(QDir::toNativeSeparators(python), args.join(QLatin1Char(' '))));

    setRunning(true);
    m_statusLabel->setText(tr("量化中…（校准 %1 张，可能需要几分钟）").arg(m_calibCount->value()));
    m_process->start(python, args);
}

void QuantizePage::stop()
{
    if (!isRunning())
        return;
    m_stopping = true;
    appendLog(tr("正在停止量化…"));

#ifdef Q_OS_WIN
    const qint64 pid = m_process->processId();
    if (pid > 0) {
        QProcess killer;
        killer.start(QStringLiteral("taskkill"),
                     {QStringLiteral("/PID"), QString::number(pid),
                      QStringLiteral("/T"), QStringLiteral("/F")});
        killer.waitForFinished(5000);
    }
#endif
    if (m_process->state() != QProcess::NotRunning) {
        m_process->kill();
        m_process->waitForFinished(3000);
    }
}

void QuantizePage::shutdown()
{
    if (m_process && m_process->state() != QProcess::NotRunning) {
        if (!m_stopping)
            stop();
        m_process->waitForFinished(2000);
    }
}

void QuantizePage::onStdout()
{
    m_buffer.append(m_process->readAllStandardOutput());
    int idx = 0;
    while ((idx = m_buffer.indexOf('\n')) >= 0) {
        QByteArray line = m_buffer.left(idx);
        m_buffer.remove(0, idx + 1);
        if (line.endsWith('\r'))
            line.chop(1);
        const QString text = QString::fromUtf8(line).trimmed();
        if (!text.isEmpty())
            appendLog(text);
    }
}

void QuantizePage::onStderr()
{
    const QByteArray data = m_process->readAllStandardError();
    const QStringList lines = QString::fromUtf8(data).split(QLatin1Char('\n'), Qt::SkipEmptyParts);
    for (const QString &line : lines) {
        const QString text = line.trimmed();
        if (!text.isEmpty())
            appendLog(text, true);
    }
}

void QuantizePage::onProcessFinished(int exitCode, int status)
{
    onStdout();
    if (!m_buffer.isEmpty()) {
        appendLog(QString::fromUtf8(m_buffer).trimmed());
        m_buffer.clear();
    }

    const bool ok = (status == QProcess::NormalExit) && exitCode == 0 && !m_stopping;
    setRunning(false);

    if (m_stopping) {
        m_statusLabel->setText(tr("已停止"));
        appendLog(tr("==== 已停止（退出码 %1）====").arg(exitCode), true);
        emit finished(false, tr("已停止"));
        m_stopping = false;
        return;
    }

    const QString report = slashes(QDir(m_outEdit->text().trimmed())
                                       .absoluteFilePath(QStringLiteral("quant_report.json")));

    if (ok && parseReport(report)) {
        m_statusLabel->setText(tr("量化完成，报告：%1").arg(QDir::toNativeSeparators(report)));
        writeDatabase(report);
        appendLog(tr("==== 量化完成 ===="));
        emit finished(true, QString());
    } else {
        m_statusLabel->setText(tr("量化失败（退出码 %1）").arg(exitCode));
        appendLog(tr("==== 量化失败，退出码 %1 ====").arg(exitCode), true);
        emit finished(false, tr("退出码 %1").arg(exitCode));
    }
}

bool QuantizePage::parseReport(const QString &jsonPath)
{
    QFile file(jsonPath);
    if (!file.open(QIODevice::ReadOnly)) {
        appendLog(tr("读不到 quant_report.json：%1").arg(QDir::toNativeSeparators(jsonPath)), true);
        return false;
    }
    QJsonParseError err{};
    const QJsonDocument doc = QJsonDocument::fromJson(file.readAll(), &err);
    if (err.error != QJsonParseError::NoError || !doc.isObject()) {
        appendLog(tr("quant_report.json 解析失败：%1").arg(err.errorString()), true);
        return false;
    }

    const QJsonObject o = doc.object();
    const QJsonObject models = o.value(QStringLiteral("models")).toObject();
    const QJsonObject fp32 = models.value(QStringLiteral("fp32")).toObject();
    const QJsonObject int8 = models.value(QStringLiteral("int8")).toObject();
    const QJsonObject bench = o.value(QStringLiteral("benchmark")).toObject();
    const QJsonObject bf = bench.value(QStringLiteral("fp32")).toObject();
    const QJsonObject bi = bench.value(QStringLiteral("int8")).toObject();
    const QJsonObject cmp = o.value(QStringLiteral("comparison")).toObject();

    const double fp32Size = fp32.value(QStringLiteral("size_bytes")).toDouble();
    const double int8Size = int8.value(QStringLiteral("size_bytes")).toDouble();
    const double fp32Ms = bf.value(QStringLiteral("mean_ms")).toDouble();
    const double int8Ms = bi.value(QStringLiteral("mean_ms")).toDouble();
    const double fpsF = bf.value(QStringLiteral("fps")).toDouble();
    const double fpsI = bi.value(QStringLiteral("fps")).toDouble();

    const QVector<QStringList> rows = {
        {tr("模型体积"), mb(static_cast<qint64>(fp32Size)), mb(static_cast<qint64>(int8Size))},
        {tr("平均耗时"), QStringLiteral("%1 ms").arg(fp32Ms, 0, 'f', 1),
         QStringLiteral("%1 ms").arg(int8Ms, 0, 'f', 1)},
        {tr("吞吐"), QStringLiteral("%1 fps").arg(fpsF, 0, 'f', 1),
         QStringLiteral("%1 fps").arg(fpsI, 0, 'f', 1)},
        {tr("压缩比"), QStringLiteral("-"),
         QStringLiteral("%1%").arg(cmp.value(QStringLiteral("size_reduction_pct")).toDouble(), 0, 'f', 1)},
        {tr("加速比"), QStringLiteral("-"),
         QStringLiteral("%1x").arg(cmp.value(QStringLiteral("speedup")).toDouble(), 0, 'f', 2)},
    };

    m_table->setRowCount(rows.size());
    for (int r = 0; r < rows.size(); ++r) {
        for (int c = 0; c < 3; ++c)
            m_table->setItem(r, c, new QTableWidgetItem(rows.at(r).at(c)));
    }
    return true;
}

void QuantizePage::writeDatabase(const QString &jsonPath)
{
    if (!AppContext::isDbOpen())
        return;

    QFile file(jsonPath);
    if (!file.open(QIODevice::ReadOnly))
        return;
    const QJsonObject o = QJsonDocument::fromJson(file.readAll()).object();
    const QJsonObject models = o.value(QStringLiteral("models")).toObject();

    auto ensureModel = [](const QJsonObject &node, const QString &format) {
        const QString path = node.value(QStringLiteral("path")).toString();
        if (path.isEmpty())
            return -1;
        for (const ModelInfo &m : TrainRepo::models()) {
            if (QDir::cleanPath(m.filePath) == QDir::cleanPath(path))
                return m.id;
        }
        ModelInfo info;
        info.name = QFileInfo(path).fileName();
        info.format = format;
        info.filePath = QDir::cleanPath(path);
        info.sizeBytes = static_cast<qint64>(node.value(QStringLiteral("size_bytes")).toDouble());
        info.note = QStringLiteral("量化页自动登记");
        return TrainRepo::insertModel(info);
    };

    const int fp32Id = ensureModel(models.value(QStringLiteral("fp32")).toObject(),
                                   QStringLiteral("onnx"));
    const int int8Id = ensureModel(models.value(QStringLiteral("int8")).toObject(),
                                   QStringLiteral("onnx_int8"));
    if (fp32Id > 0 && int8Id > 0) {
        if (TrainRepo::ingestQuantReport(jsonPath, fp32Id, int8Id))
            appendLog(tr("量化对比已写入数据库（model #%1 → #%2）").arg(fp32Id).arg(int8Id));
        else
            appendLog(tr("量化对比入库失败：%1").arg(Db::instance().lastError()), true);
    }
}
