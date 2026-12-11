#include "TrainPage.h"

#include "AppConfig.h"
#include "AppContext.h"
#include "Db.h"
#include "TrainRepo.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFont>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QProcessEnvironment>
#include <QProgressBar>
#include <QPushButton>
#include <QScrollBar>
#include <QSpinBox>
#include <QSplitter>
#include <QTime>
#include <QVBoxLayout>

#include <QtCharts/QChart>
#include <QtCharts/QChartView>
#include <QtCharts/QLegend>
#include <QtCharts/QLineSeries>
#include <QtCharts/QValueAxis>

#if QT_VERSION < QT_VERSION_CHECK(6, 0, 0)
QT_CHARTS_USE_NAMESPACE
#endif

#include <algorithm>

namespace {

QString timestamp()
{
    return QTime::currentTime().toString(QStringLiteral("HH:mm:ss.zzz"));
}

QString slashes(const QString &path)
{
    QString p = path;
    p.replace(QLatin1Char('\\'), QLatin1Char('/'));
    return p;
}

} // namespace

TrainPage::TrainPage(QWidget *parent)
    : QWidget(parent)
{
    buildUi();
    refreshPythonLabel();
}

TrainPage::~TrainPage()
{
    shutdown();
}

// --------------------------------------------------------------------------- //
// UI
// --------------------------------------------------------------------------- //
void TrainPage::buildUi()
{
    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(8, 8, 8, 8);
    root->setSpacing(6);

    // ---- 参数区 ----
    auto *params = new QGroupBox(tr("训练参数（YOLOv8n）"), this);
    auto *grid = new QGridLayout(params);
    grid->setHorizontalSpacing(8);
    grid->setVerticalSpacing(6);

    m_dataEdit = new QLineEdit(AppConfig::datasetYaml(), params);
    m_dataEdit->setPlaceholderText(tr("datasets/VegQual/VegMining/data.yaml"));
    auto *browseButton = new QPushButton(tr("选择 data.yaml…"), params);
    grid->addWidget(new QLabel(tr("数据集"), params), 0, 0);
    grid->addWidget(m_dataEdit, 0, 1, 1, 3);
    grid->addWidget(browseButton, 0, 4);

    m_epochsSpin = new QSpinBox(params);
    m_epochsSpin->setRange(1, 2000);
    m_epochsSpin->setValue(AppConfig::intValue(QStringLiteral("train/epochs"), 100));
    m_epochsSpin->setToolTip(tr("训练轮数；快速冒烟建议 5"));

    m_batchSpin = new QSpinBox(params);
    m_batchSpin->setRange(1, 256);
    m_batchSpin->setValue(AppConfig::intValue(QStringLiteral("train/batch"), 16));

    m_imgszCombo = new QComboBox(params);
    m_imgszCombo->setEditable(true);
    m_imgszCombo->addItems({QStringLiteral("640"), QStringLiteral("512"),
                            QStringLiteral("416"), QStringLiteral("1024")});
    m_imgszCombo->setCurrentText(QString::number(
        AppConfig::intValue(QStringLiteral("train/imgsz"), 640)));

    m_deviceCombo = new QComboBox(params);
    // 默认走 GPU（0）；cpu 用于对比/排障；auto 交给 ultralytics 自己选
    m_deviceCombo->addItems({QStringLiteral("0"), QStringLiteral("cpu"),
                             QStringLiteral("auto")});
    const QString savedDevice = AppConfig::value(QStringLiteral("train/device"),
                                                 QStringLiteral("0"));
    if (m_deviceCombo->findText(savedDevice) >= 0)
        m_deviceCombo->setCurrentText(savedDevice);
    m_deviceCombo->setToolTip(tr("0 = 第一张 NVIDIA GPU（默认）；cpu = 强制 CPU"));

    m_limitSpin = new QSpinBox(params);
    m_limitSpin->setRange(0, 200000);
    m_limitSpin->setValue(0);
    m_limitSpin->setSpecialValueText(tr("全部"));
    m_limitSpin->setToolTip(tr("tools/train_yolo.py 不支持限制训练图片数，此控件仅保留接口"));
    m_limitSpin->hide();          // 本项目脚本没有 --limit / --group-by-stem

    grid->addWidget(new QLabel(tr("epochs"), params), 1, 0);
    grid->addWidget(m_epochsSpin, 1, 1);
    grid->addWidget(new QLabel(tr("batch"), params), 1, 2);
    grid->addWidget(m_batchSpin, 1, 3);
    grid->addWidget(new QLabel(tr("imgsz"), params), 2, 0);
    grid->addWidget(m_imgszCombo, 2, 1);
    grid->addWidget(new QLabel(tr("device"), params), 2, 2);
    grid->addWidget(m_deviceCombo, 2, 3);

    m_groupCheck = new QCheckBox(tr("按原始 stem 分组重划分"), params);
    m_groupCheck->hide();         // 同上，train_yolo.py 的切分在 split_dataset.py 里做

    auto *hint = new QLabel(tr("训练数据来自「数据集」页生成的 data.yaml；"
                               "切分与类别写在 data.yaml 里，这里不重复设置。"), params);
    hint->setWordWrap(true);
    grid->addWidget(hint, 3, 0, 1, 5);

    m_pythonLabel = new QLabel(params);
    m_pythonLabel->setTextInteractionFlags(Qt::TextSelectableByMouse);
    m_pythonButton = new QPushButton(tr("选择 Python 解释器…"), params);
    grid->addWidget(new QLabel(tr("解释器"), params), 4, 0);
    grid->addWidget(m_pythonLabel, 4, 1, 1, 3);
    grid->addWidget(m_pythonButton, 4, 4);

    grid->setColumnStretch(1, 2);
    grid->setColumnStretch(3, 2);

    root->addWidget(params);

    // ---- 状态行 ----
    auto *statusRow = new QHBoxLayout();
    m_statusLabel = new QLabel(tr("就绪"), this);
    m_epochLabel = new QLabel(tr("epoch -/-"), this);
    m_lossLabel = new QLabel(tr("loss -"), this);
    m_mapLabel = new QLabel(tr("mAP50 - / mAP50-95 -"), this);
    m_startButton = new QPushButton(tr("开始训练"), this);
    m_startButton->setDefault(true);
    m_stopButton = new QPushButton(tr("停止训练"), this);
    m_stopButton->setEnabled(false);
    statusRow->addWidget(m_startButton);
    statusRow->addWidget(m_stopButton);
    statusRow->addSpacing(10);
    statusRow->addWidget(m_statusLabel);
    statusRow->addStretch(1);
    statusRow->addWidget(m_epochLabel);
    statusRow->addWidget(m_lossLabel);
    statusRow->addWidget(m_mapLabel);
    root->addLayout(statusRow);

    m_progressBar = new QProgressBar(this);
    m_progressBar->setRange(0, 100);
    m_progressBar->setValue(0);
    m_progressBar->setFormat(tr("%v / %m epoch"));
    root->addWidget(m_progressBar);

    // ---- 曲线 + 日志 ----
    auto *splitter = new QSplitter(Qt::Vertical, this);

    m_chart = new QChart();
    m_chart->setTitle(tr("训练曲线"));
    m_chart->legend()->setAlignment(Qt::AlignBottom);
    m_chart->setAnimationOptions(QChart::NoAnimation);

    m_map50Series = new QLineSeries();
    m_map50Series->setName(QStringLiteral("mAP50"));
    m_map5095Series = new QLineSeries();
    m_map5095Series->setName(QStringLiteral("mAP50-95"));
    m_lossSeries = new QLineSeries();
    m_lossSeries->setName(QStringLiteral("loss"));
    m_chart->addSeries(m_map50Series);
    m_chart->addSeries(m_map5095Series);
    m_chart->addSeries(m_lossSeries);

    m_epochAxis = new QValueAxis();
    m_epochAxis->setTitleText(tr("epoch"));
    m_epochAxis->setLabelFormat(QStringLiteral("%d"));
    m_epochAxis->setRange(0, 10);
    m_epochAxis->setTickCount(6);

    m_mapAxis = new QValueAxis();
    m_mapAxis->setTitleText(tr("mAP"));
    m_mapAxis->setRange(0.0, 1.0);
    m_mapAxis->setLabelFormat(QStringLiteral("%.2f"));

    m_lossAxis = new QValueAxis();
    m_lossAxis->setTitleText(tr("loss"));
    m_lossAxis->setRange(0.0, 1.0);
    m_lossAxis->setLabelFormat(QStringLiteral("%.2f"));

    m_chart->addAxis(m_epochAxis, Qt::AlignBottom);
    m_chart->addAxis(m_mapAxis, Qt::AlignLeft);
    m_chart->addAxis(m_lossAxis, Qt::AlignRight);
    for (QLineSeries *s : {m_map50Series, m_map5095Series, m_lossSeries}) {
        s->attachAxis(m_epochAxis);
    }
    m_map50Series->attachAxis(m_mapAxis);
    m_map5095Series->attachAxis(m_mapAxis);
    m_lossSeries->attachAxis(m_lossAxis);

    m_chartView = new QChartView(m_chart, this);
    m_chartView->setRenderHint(QPainter::Antialiasing);
    m_chartView->setMinimumHeight(160);

    m_logEdit = new QPlainTextEdit(this);
    m_logEdit->setReadOnly(true);
    m_logEdit->setMaximumBlockCount(6000);
    m_logEdit->setLineWrapMode(QPlainTextEdit::NoWrap);
    QFont mono(QStringLiteral("Consolas"));
    mono.setStyleHint(QFont::Monospace);
    mono.setPointSize(9);
    m_logEdit->setFont(mono);

    splitter->addWidget(m_chartView);
    splitter->addWidget(m_logEdit);
    splitter->setStretchFactor(0, 3);
    splitter->setStretchFactor(1, 4);
    splitter->setSizes({260, 320});
    root->addWidget(splitter, 1);

    connect(browseButton, &QPushButton::clicked, this, &TrainPage::browseData);
    connect(m_pythonButton, &QPushButton::clicked, this, &TrainPage::choosePython);
    connect(m_startButton, &QPushButton::clicked, this, &TrainPage::startClicked);
    connect(m_stopButton, &QPushButton::clicked, this, &TrainPage::stopClicked);
    connect(m_dataEdit, &QLineEdit::textChanged, this, [this](const QString &text) {
        m_startButton->setEnabled(!text.trimmed().isEmpty() && !isTraining());
    });
}

void TrainPage::refreshPythonLabel()
{
    const QString python = runnerPython();
    if (python.isEmpty()) {
        m_pythonLabel->setText(tr("<span style='color:#c0392b'>未配置 Python 解释器</span>"));
        m_pythonLabel->setToolTip(tr("请点击右侧按钮，或编辑 %1 的 [python] interpreter")
                                      .arg(QDir::toNativeSeparators(AppConfig::configFilePath())));
        return;
    }
    const bool exists = QFileInfo::exists(python);
    m_pythonLabel->setText(QStringLiteral("<span style='color:%1'>%2%3</span>")
                               .arg(exists ? QStringLiteral("#1e8449") : QStringLiteral("#c0392b"),
                                    exists ? QString() : tr("不存在："),
                                    QDir::toNativeSeparators(python).toHtmlEscaped()));
    m_pythonLabel->setToolTip(QDir::toNativeSeparators(python));
}

// --------------------------------------------------------------------------- //
// 路径 / 参数
// --------------------------------------------------------------------------- //
QString TrainPage::runnerPython() const
{
    if (!m_overridePython.isEmpty())
        return m_overridePython;
    return AppConfig::pythonInterpreter();
}

QString TrainPage::runnerScript() const
{
    if (!m_overrideScript.isEmpty())
        return m_overrideScript;
    return slashes(AppConfig::scriptsDir()) + QStringLiteral("/train_yolo.py");
}

QStringList TrainPage::buildArguments(const QString &script, const QString &name) const
{
    // 与 tools/train_yolo.py 的 argparse 对齐：
    //   --model（不是 --weights）、--qt-json（输出 Qt 能解析的逐行 JSON 协议）
    QStringList args;
    args << QStringLiteral("-u") << slashes(script);
    args << QStringLiteral("--data") << slashes(m_dataEdit->text().trimmed());
    args << QStringLiteral("--model") << QStringLiteral("yolo11n.pt");
    args << QStringLiteral("--epochs") << QString::number(m_epochsSpin->value());
    args << QStringLiteral("--batch") << QString::number(m_batchSpin->value());
    args << QStringLiteral("--imgsz") << m_imgszCombo->currentText();
    args << QStringLiteral("--project") << slashes(AppConfig::runsDir());
    args << QStringLiteral("--name") << name;
    args << QStringLiteral("--workers") << QStringLiteral("0");   // Windows 上最稳
    args << QStringLiteral("--qt-json");
    args << QStringLiteral("--exist-ok");

    const QString device = m_deviceCombo->currentText().trimmed();
    if (!device.isEmpty() && device.compare(QStringLiteral("auto"), Qt::CaseInsensitive) != 0)
        args << QStringLiteral("--device") << device;
    return args;
}

void TrainPage::browseData()
{
    const QString start = QFileInfo(m_dataEdit->text()).absolutePath();
    const QString path = QFileDialog::getOpenFileName(
        this, tr("选择 data.yaml"), start,
        tr("YOLO 数据集描述 (*.yaml *.yml);;所有文件 (*.*)"));
    if (path.isEmpty())
        return;
    m_dataEdit->setText(slashes(path));
    AppConfig::setDatasetYaml(path);
}

void TrainPage::choosePython()
{
    const QString start = QFileInfo(runnerPython()).absolutePath();
    const QString path = QFileDialog::getOpenFileName(
        this, tr("选择 conda 环境内的 python.exe"),
        start.isEmpty() ? QDir::homePath() : start,
        tr("Python 解释器 (python.exe);;所有文件 (*.*)"));
    if (path.isEmpty())
        return;
    AppConfig::setPythonInterpreter(path);
    m_overridePython.clear(); // 用户显式选择后回到 config.ini
    refreshPythonLabel();
    appendLog(tr("已保存 Python 解释器：%1").arg(QDir::toNativeSeparators(path)));
}

bool TrainPage::ensurePython(QString *pythonPath)
{
    QString python = runnerPython();
    if (python.isEmpty()) {
        const auto answer = QMessageBox::warning(
            this, tr("请先配置 Python 解释器"),
            tr("config.ini 中 [python] interpreter 为空。\n\n"
               "训练需要 conda 环境内的 python.exe 绝对路径"
               "（含 ultralytics + torch）。\n"
               "可运行 python/detect_env.py 自动探测，或点击“是”手动选择。"),
            QMessageBox::Yes | QMessageBox::No, QMessageBox::Yes);
        if (answer == QMessageBox::Yes)
            choosePython();
        python = runnerPython();
    }

    if (python.isEmpty()) {
        appendLog(tr("[错误] 未配置 Python 解释器，训练未启动"), true);
        return false;
    }

    if (!QFileInfo::exists(python)) {
        const auto answer = QMessageBox::warning(
            this, tr("Python 解释器不存在"),
            tr("配置的路径不存在：\n%1\n\n要重新选择吗？")
                .arg(QDir::toNativeSeparators(python)),
            QMessageBox::Yes | QMessageBox::No, QMessageBox::Yes);
        if (answer == QMessageBox::Yes)
            choosePython();
        python = runnerPython();
        if (!QFileInfo::exists(python)) {
            appendLog(tr("[错误] Python 解释器不存在：%1").arg(QDir::toNativeSeparators(python)), true);
            return false;
        }
    }

    *pythonPath = python;
    return true;
}

// --------------------------------------------------------------------------- //
// 进程控制
// --------------------------------------------------------------------------- //
void TrainPage::startClicked()
{
    startTraining();
}

void TrainPage::stopClicked()
{
    stopTraining();
}

void TrainPage::startTraining()
{
    if (isTraining())
        return;

    QString python;
    if (!ensurePython(&python))
        return;

    const QString script = runnerScript();
    if (!QFileInfo::exists(script)) {
        QMessageBox::critical(this, tr("找不到训练脚本"),
                              tr("未找到 %1\n请检查 config.ini 的 [paths] scripts。")
                                  .arg(QDir::toNativeSeparators(script)));
        return;
    }

    const QString data = m_dataEdit->text().trimmed();
    if (data.isEmpty() || !QFileInfo::exists(data)) {
        QMessageBox::warning(this, tr("数据集无效"),
                             tr("data.yaml 不存在：\n%1").arg(QDir::toNativeSeparators(data)));
        return;
    }

    if (m_process) {
        m_process->deleteLater();
        m_process = nullptr;
    }

    resetRunState();
    m_totalEpochs = m_epochsSpin->value();
    m_progressBar->setRange(0, m_totalEpochs);
    m_progressBar->setValue(0);

    const QString name = QStringLiteral("run_%1")
                             .arg(QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss")));
    m_runName = name;

    m_process = new QProcess(this);
    m_process->setProcessChannelMode(QProcess::SeparateChannels);
    m_process->setWorkingDirectory(AppConfig::projectRoot());

    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert(QStringLiteral("PYTHONUNBUFFERED"), QStringLiteral("1"));
    env.insert(QStringLiteral("PYTHONIOENCODING"), QStringLiteral("utf-8"));
    env.insert(QStringLiteral("PYTHONUTF8"), QStringLiteral("1"));
    // Ultralytics / matplotlib 默认往 %APPDATA% 写缓存，这里统一改到项目内可写目录
    env.insert(QStringLiteral("YOLO_CONFIG_DIR"),
               slashes(AppConfig::projectRoot()) + QStringLiteral("/.ultralytics"));
    env.insert(QStringLiteral("MPLCONFIGDIR"),
               slashes(AppConfig::projectRoot()) + QStringLiteral("/.cache/matplotlib"));
    m_process->setProcessEnvironment(env);

    connect(m_process, &QProcess::readyReadStandardOutput, this, &TrainPage::onStdout);
    connect(m_process, &QProcess::readyReadStandardError, this, &TrainPage::onStderr);
    connect(m_process, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &TrainPage::onFinished);
    connect(m_process, &QProcess::errorOccurred, this, &TrainPage::onProcessError);

    const QStringList args = buildArguments(script, name);
    appendLog(tr("==== 开始训练 ===="));
    appendLog(tr("工作目录：%1").arg(QDir::toNativeSeparators(AppConfig::projectRoot())));
    appendLog(tr("命令：\"%1\" %2").arg(QDir::toNativeSeparators(python), args.join(QLatin1Char(' '))));

    setRunning(true);
    m_statusLabel->setText(tr("训练中…"));
    connect(m_process, &QProcess::started, this, [this]() {
        createDatabaseRun();      // 等进程真的起来，train_run 里才有真实 pid
    });
    m_process->start(python, args);

    AppConfig::setValue(QStringLiteral("train/epochs"), QString::number(m_epochsSpin->value()));
    AppConfig::setValue(QStringLiteral("train/batch"), QString::number(m_batchSpin->value()));
    AppConfig::setValue(QStringLiteral("train/imgsz"), m_imgszCombo->currentText());
    AppConfig::setValue(QStringLiteral("train/device"), m_deviceCombo->currentText());
    AppConfig::setValue(QStringLiteral("train/group_by_stem"),
                        m_groupCheck->isChecked() ? QStringLiteral("true") : QStringLiteral("false"));
}

void TrainPage::stopTraining()
{
    if (!m_process || m_process->state() == QProcess::NotRunning)
        return;

    m_stopping = true;
    const qint64 pid = m_process->processId();
    appendLog(tr("正在停止训练（PID %1，杀进程树）…").arg(pid));
    m_statusLabel->setText(tr("正在停止…"));

    // python 会有 dataloader 子进程；Windows 上必须 taskkill /T 才能保证不残留 python.exe
#ifdef Q_OS_WIN
    if (pid > 0) {
        QProcess killer;
        killer.setProgram(QStringLiteral("taskkill"));
        killer.setArguments({QStringLiteral("/PID"), QString::number(pid),
                             QStringLiteral("/T"), QStringLiteral("/F")});
        killer.start();
        killer.waitForFinished(5000);
    }
#endif
    if (m_process->state() != QProcess::NotRunning) {
        m_process->kill();
        m_process->waitForFinished(3000);
    }
}

void TrainPage::shutdown()
{
    if (m_process && m_process->state() != QProcess::NotRunning) {
        if (!m_stopping)
            stopTraining();
        m_process->waitForFinished(3000);
    }
}

bool TrainPage::isTraining() const
{
    return m_process && m_process->state() != QProcess::NotRunning;
}

QString TrainPage::logText() const
{
    return m_logEdit ? m_logEdit->toPlainText() : QString();
}

void TrainPage::createDatabaseRun()
{
    m_dbRunId = -1;
    if (!AppContext::isDbOpen())
        return;

    TrainRun run;
    run.name = m_runName;
    run.datasetId = AppContext::currentDatasetId();
    run.baseModel = QStringLiteral("yolo11n.pt");
    run.epochs = m_epochsSpin->value();
    run.totalEpochs = run.epochs;
    run.batch = m_batchSpin->value();
    run.imgsz = m_imgszCombo->currentText().toInt();
    run.device = m_deviceCombo->currentText();
    run.status = QStringLiteral("running");
    run.startedAt = Db::nowIso();
    run.createdBy = AppContext::currentUserId();
    run.runDir = QDir(AppConfig::runsDir()).absoluteFilePath(m_runName);

    m_dbRunId = TrainRepo::createRun(run);
    if (m_dbRunId > 0) {
        TrainRepo::markRunning(m_dbRunId, static_cast<int>(m_process ? m_process->processId() : 0));
        appendLog(tr("已建训练记录 #%1（训练结束会自动写指标与模型）").arg(m_dbRunId));
    } else {
        appendLog(tr("建训练记录失败：%1（本次不入库）").arg(Db::instance().lastError()), true);
    }
}

void TrainPage::finishDatabaseRun(bool ok)
{
    if (m_dbRunId <= 0)
        return;

    const QString resultJson = QDir(AppConfig::runsDir())
                                   .absoluteFilePath(m_runName + QStringLiteral("/result.json"));
    if (ok && QFileInfo::exists(resultJson))
        TrainRepo::ingestResultJson(m_dbRunId, resultJson);

    TrainRun run;
    run.id = m_dbRunId;
    run.finishedAt = Db::nowIso();
    run.status = ok ? QStringLiteral("done") : QStringLiteral("failed");
    run.runDir = QDir(AppConfig::runsDir()).absoluteFilePath(m_runName);
    run.resultJson = QFileInfo::exists(resultJson) ? resultJson : QString();
    run.errorMsg = ok ? QString() : m_lastError;
    run.exitCode = m_lastRunOk ? 0 : -1;
    TrainRepo::finishRun(run, ok);

    // best.pt 登记成模型资产，推理/量化页就能直接选到它
    if (ok && !m_lastBest.isEmpty() && QFileInfo::exists(m_lastBest)) {
        bool exists = false;
        for (const ModelInfo &m : TrainRepo::models()) {
            if (QDir::cleanPath(m.filePath) == QDir::cleanPath(m_lastBest)) {
                exists = true;
                break;
            }
        }
        if (!exists) {
            ModelInfo info;
            info.trainRunId = m_dbRunId;
            info.name = QStringLiteral("%1_best").arg(m_runName);
            info.format = QStringLiteral("pt");
            info.filePath = QDir::cleanPath(m_lastBest);
            info.sizeBytes = QFileInfo(m_lastBest).size();
            info.note = QStringLiteral("训练产出");
            TrainRepo::insertModel(info);
        }
    }
    appendLog(ok ? tr("训练记录 #%1 已收尾").arg(m_dbRunId)
                 : tr("训练记录 #%1 标记为失败").arg(m_dbRunId));
}

void TrainPage::resetRunState()
{
    m_stdoutBuf.clear();    m_stderrBuf.clear();
    m_stopping = false;
    m_sawDone = false;
    m_lastRunOk = false;
    m_lastError.clear();
    m_lastBest.clear();
    m_map50Series->clear();
    m_map5095Series->clear();
    m_lossSeries->clear();
    m_epochAxis->setRange(0, 10);
    m_mapAxis->setRange(0.0, 1.0);
    m_lossAxis->setRange(0.0, 1.0);
    m_epochLabel->setText(tr("epoch -/-"));
    m_lossLabel->setText(tr("loss -"));
    m_mapLabel->setText(tr("mAP50 - / mAP50-95 -"));
}

void TrainPage::setRunning(bool running)
{
    m_startButton->setEnabled(!running);
    m_stopButton->setEnabled(running);
    m_pythonButton->setEnabled(!running);
    m_dataEdit->setEnabled(!running);
    m_groupCheck->setEnabled(!running);
}

// --------------------------------------------------------------------------- //
// 输出解析
// --------------------------------------------------------------------------- //
void TrainPage::onStdout()
{
    m_stdoutBuf.append(m_process->readAllStandardOutput());
    int idx;
    while ((idx = m_stdoutBuf.indexOf('\n')) >= 0) {
        QByteArray raw = m_stdoutBuf.left(idx);
        m_stdoutBuf.remove(0, idx + 1);
        if (raw.endsWith('\r'))
            raw.chop(1);
        handleLine(QString::fromUtf8(raw), false);
    }
    // JSON 行没有换行结尾的极端情况留给 finished 时兜底
    if (m_stdoutBuf.size() > 1024 * 1024)
        m_stdoutBuf.clear();
}

void TrainPage::onStderr()
{
    m_stderrBuf.append(m_process->readAllStandardError());
    int idx;
    while ((idx = m_stderrBuf.indexOf('\n')) >= 0) {
        QByteArray raw = m_stderrBuf.left(idx);
        m_stderrBuf.remove(0, idx + 1);
        handleLine(QString::fromUtf8(raw).trimmed(), true);
    }
}

void TrainPage::handleLine(const QString &line, bool stderrChannel)
{
    const QString text = line.trimmed();
    if (text.isEmpty())
        return;

    if (stderrChannel) {
        appendLog(QStringLiteral("[ERR] ") + text, true);
        return;
    }

    QJsonParseError err{};
    const QJsonDocument doc = QJsonDocument::fromJson(text.toUtf8(), &err);
    if (err.error != QJsonParseError::NoError || !doc.isObject()) {
        appendRaw(QStringLiteral("stdout"), text);
        return;
    }

    const QJsonObject obj = doc.object();
    const QString type = obj.value(QStringLiteral("type")).toString();
    const QJsonObject payload = obj.value(QStringLiteral("payload")).toObject();

    if (type == QStringLiteral("log")) {
        appendLog(payload.value(QStringLiteral("msg")).toString());
    } else if (type == QStringLiteral("progress")) {
        handleProgress(payload);
    } else if (type == QStringLiteral("result")) {
        handleResult(payload);
    } else if (type == QStringLiteral("metric")) {
        QStringList parts;
        for (auto it = payload.begin(); it != payload.end(); ++it)
            parts << QStringLiteral("%1=%2").arg(it.key(), it.value().toVariant().toString());
        appendLog(QStringLiteral("[metric] ") + parts.join(QStringLiteral(", ")));
    } else if (type == QStringLiteral("error")) {
        const QString msg = payload.value(QStringLiteral("msg")).toString();
        m_lastError = msg;
        appendLog(QStringLiteral("[ERROR] ") + msg, true);
        m_statusLabel->setText(tr("失败：%1").arg(msg.section(QLatin1Char('\n'), 0, 0)));
    } else if (type == QStringLiteral("done")) {
        m_sawDone = true;
        m_lastRunOk = true;
        const QString best = payload.value(QStringLiteral("best")).toString();
        m_lastBest = best;
        const double map50 = payload.value(QStringLiteral("final_mAP50")).toDouble();
        const double map5095 = payload.value(QStringLiteral("final_mAP50-95")).toDouble();
        m_outputDir = payload.value(QStringLiteral("save_dir")).toString();
        m_progressBar->setValue(m_progressBar->maximum());
        m_statusLabel->setText(tr("训练完成"));
        appendLog(QStringLiteral("==== 训练完成：best=%1  final mAP50=%2  mAP50-95=%3 ====")
                      .arg(QDir::toNativeSeparators(best))
                      .arg(map50, 0, 'f', 4)
                      .arg(map5095, 0, 'f', 4));
    } else {
        appendRaw(QStringLiteral("type=%1").arg(type), text);
    }
}

void TrainPage::handleProgress(const QJsonObject &payload)
{
    const int epoch = payload.value(QStringLiteral("epoch")).toInt();
    const int total = payload.value(QStringLiteral("total")).toInt();
    const double loss = payload.value(QStringLiteral("loss")).toDouble();
    const double map50 = payload.value(QStringLiteral("mAP50")).toDouble();
    const double map5095 = payload.value(QStringLiteral("mAP50-95")).toDouble();
    const bool finalEval = payload.value(QStringLiteral("final_eval")).toBool();

    if (total > 0 && m_progressBar->maximum() != total)
        m_progressBar->setRange(0, total);
    m_progressBar->setValue(std::min(epoch, m_progressBar->maximum()));
    m_epochLabel->setText(tr("epoch %1/%2").arg(epoch).arg(total));
    m_lossLabel->setText(tr("loss %1").arg(loss, 0, 'f', 4));
    m_mapLabel->setText(tr("mAP50 %1 / mAP50-95 %2")
                            .arg(map50, 0, 'f', 4)
                            .arg(map5095, 0, 'f', 4));
    m_statusLabel->setText(finalEval ? tr("训练结束，最终验证中…")
                                     : tr("训练中… epoch %1/%2").arg(epoch).arg(total));

    appendLog(tr("%1 loss=%2 mAP50=%3 mAP50-95=%4")
                  .arg(finalEval ? tr("[final eval]")
                                 : tr("[epoch %1/%2]").arg(epoch).arg(total),
                       QString::number(loss, 'f', 4),
                       QString::number(map50, 'f', 4),
                       QString::number(map5095, 'f', 4)));

    plotProgress(epoch, loss, map50, map5095);

    // 逐轮曲线同时落库：train_epoch 是"按 epoch 查历史曲线"的唯一来源，
    // 否则 result.json 只留最后一组指标，画不出过程。
    if (m_dbRunId > 0 && !finalEval) {
        TrainEpoch e;
        e.runId = m_dbRunId;
        e.epoch = epoch;
        e.mAP50 = map50;
        e.mAP50_95 = map5095;
        e.boxLoss = payload.value(QStringLiteral("box_loss")).toDouble();
        e.clsLoss = payload.value(QStringLiteral("cls_loss")).toDouble();
        e.dflLoss = payload.value(QStringLiteral("dfl_loss")).toDouble();
        e.lr = payload.value(QStringLiteral("lr")).toDouble();
        TrainRepo::appendEpoch(e);
        TrainRepo::updateProgress(m_dbRunId, epoch, total);
    }
}

void TrainPage::plotProgress(int epoch, double loss, double map50, double map5095)
{
    m_map50Series->append(epoch, map50);
    m_map5095Series->append(epoch, map5095);
    m_lossSeries->append(epoch, loss);

    if (epoch > m_epochAxis->max()) {
        const int upper = std::max(10, ((epoch / 5) + 1) * 5);
        m_epochAxis->setRange(0, upper);
        m_epochAxis->setTickCount(std::min(11, upper / 5 + 1));
    }
    m_mapAxis->setRange(0.0, 1.0);

    double maxLoss = 1.0;
    for (const QPointF &p : m_lossSeries->points())
        maxLoss = std::max(maxLoss, p.y());
    m_lossAxis->setRange(0.0, maxLoss * 1.15);
}

void TrainPage::handleResult(const QJsonObject &payload)
{
    const QString stage = payload.value(QStringLiteral("stage")).toString();
    if (stage == QStringLiteral("split")) {
        const int origTrain = payload.value(QStringLiteral("original_train")).toInt();
        const int origVal = payload.value(QStringLiteral("original_valid")).toInt();
        const int train = payload.value(QStringLiteral("train")).toInt();
        const int val = payload.value(QStringLiteral("val")).toInt();
        const int groups = payload.value(QStringLiteral("groups")).toInt();
        const int leaked = payload.value(QStringLiteral("leaked_stems")).toInt();
        appendLog(tr("[去泄漏] 原 train=%1 / valid=%2 → 分组 %3 个 stem 后 train=%4 / val=%5，"
                     "跨 split 泄漏 stem=%6")
                      .arg(origTrain).arg(origVal).arg(groups).arg(train).arg(val).arg(leaked));
        appendLog(tr("[去泄漏] 划分文件：%1")
                      .arg(QDir::toNativeSeparators(
                          payload.value(QStringLiteral("yaml")).toString())));
    } else if (stage == QStringLiteral("loaded")) {
        appendLog(tr("[加载] 实际装载 train=%1 / val=%2，device=%3")
                      .arg(payload.value(QStringLiteral("train")).toInt())
                      .arg(payload.value(QStringLiteral("val")).toInt())
                      .arg(payload.value(QStringLiteral("device")).toString()));
        m_outputDir = payload.value(QStringLiteral("save_dir")).toString();
    } else {
        appendRaw(QStringLiteral("result"),
                  QString::fromUtf8(QJsonDocument(payload).toJson(QJsonDocument::Compact)));
    }
}

void TrainPage::appendRaw(const QString &channel, const QString &line)
{
    appendLog(QStringLiteral("[%1] %2").arg(channel, line));
}

void TrainPage::appendLog(const QString &text, bool error)
{
    if (!m_logEdit)
        return;
    const QString stamp = timestamp();
    const QStringList lines = text.split(QLatin1Char('\n'));
    for (const QString &raw : lines) {
        const QString line = raw.trimmed().isEmpty() ? QString() : raw;
        QString html;
        if (error)
            html = QStringLiteral("<span style='color:#c0392b'>[%1] %2</span>")
                       .arg(stamp, line.toHtmlEscaped());
        else
            html = QStringLiteral("[%1] %2").arg(stamp, line.toHtmlEscaped());
        m_logEdit->appendHtml(html);
    }
    if (auto *bar = m_logEdit->verticalScrollBar())
        bar->setValue(bar->maximum());
}

// --------------------------------------------------------------------------- //
// 结束处理
// --------------------------------------------------------------------------- //
void TrainPage::onFinished(int exitCode, QProcess::ExitStatus status)
{
    onStdout(); // 冲刷残留
    onStderr();
    if (!m_stdoutBuf.isEmpty()) {
        handleLine(QString::fromUtf8(m_stdoutBuf), false);
        m_stdoutBuf.clear();
    }
    if (!m_stderrBuf.isEmpty()) {
        handleLine(QString::fromUtf8(m_stderrBuf).trimmed(), true);
        m_stderrBuf.clear();
    }

    setRunning(false);
    const bool ok = (status == QProcess::NormalExit) && exitCode == 0 && m_lastRunOk && !m_stopping;

    if (m_stopping) {
        appendLog(tr("==== 训练已停止（退出码 %1）====").arg(exitCode));
        m_statusLabel->setText(tr("已停止"));
    } else if (ok) {
        appendLog(tr("进程正常退出，best 权重：%1")
                      .arg(m_lastBest.isEmpty() ? tr("(未解析到)")
                                                : QDir::toNativeSeparators(m_lastBest)));
    } else {
        const QString reason = status == QProcess::CrashExit
            ? tr("进程崩溃")
            : tr("退出码 %1").arg(exitCode);
        appendLog(tr("==== 训练失败：%1 ====").arg(reason), true);
        m_statusLabel->setText(tr("失败（%1）").arg(reason));
        if (!m_lastError.isEmpty())
            QMessageBox::critical(this, tr("训练失败"), m_lastError.left(2000));
    }

    m_stopping = false;
    finishDatabaseRun(ok);
    emit trainingFinished(ok);
}

void TrainPage::onProcessError(QProcess::ProcessError error)
{
    if (error == QProcess::FailedToStart) {
        const QString python = runnerPython();
        appendLog(tr("[错误] 无法启动解释器：%1").arg(QDir::toNativeSeparators(python)), true);
        appendLog(tr("[错误] 请确认路径正确、且有执行权限（conda 环境内 python.exe）"), true);
        setRunning(false);
        m_statusLabel->setText(tr("启动失败"));
        QMessageBox::critical(this, tr("无法启动 Python"),
                              tr("QProcess 无法启动：\n%1\n\n错误：%2")
                                  .arg(QDir::toNativeSeparators(python),
                                       m_process ? m_process->errorString() : QString()));
        emit trainingFinished(false);
    } else {
        appendLog(tr("[错误] QProcess error=%1 %2")
                      .arg(int(error))
                      .arg(m_process ? m_process->errorString() : QString()),
                  true);
    }
}

// --------------------------------------------------------------------------- //
// 测试/命令行注入
// --------------------------------------------------------------------------- //
void TrainPage::setDataYaml(const QString &path)
{
    m_dataEdit->setText(slashes(path));
}

void TrainPage::setTrainingParams(int epochs, int batch, int imgsz,
                                  const QString &device, int limit)
{
    m_epochsSpin->setValue(epochs);
    m_batchSpin->setValue(batch);
    m_imgszCombo->setCurrentText(QString::number(imgsz));
    const int idx = m_deviceCombo->findText(device);
    if (idx >= 0)
        m_deviceCombo->setCurrentIndex(idx);
    else
        m_deviceCombo->setCurrentText(device);
    m_limitSpin->setValue(limit);
}

void TrainPage::setGroupByStem(bool on)
{
    m_groupCheck->setChecked(on);
}

void TrainPage::setRunnerOverride(const QString &pythonPath, const QString &scriptPath)
{
    m_overridePython = pythonPath;
    m_overrideScript = scriptPath;
    refreshPythonLabel();
}
