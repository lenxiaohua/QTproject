#pragma once

#include <QJsonObject>
#include <QProcess>
#include <QStringList>
#include <QWidget>

class QCheckBox;
class QComboBox;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QProgressBar;
class QPushButton;
class QSpinBox;

QT_BEGIN_NAMESPACE
class QChart;
class QChartView;
class QLineSeries;
class QValueAxis;
QT_END_NAMESPACE

/**
 * TrainPage — 阶段 2 训练页（QTabWidget 第 2 页，索引 1）。
 *
 * 职责：
 *   1. 用 config.ini 里的 python 绝对路径启动 python/train.py（纯 C++ QProcess）
 *   2. 逐行解析 stdout 的 JSON（log/progress/metric/result/error/done），实时刷新
 *      日志、进度条、mAP/loss 曲线
 *   3. 停止训练时 taskkill /T /F 杀掉整棵进程树，避免残留 python.exe
 *
 * 全局规则：不用 PyQt/PySide；不用 start("python", ...)；不用 conda run。
 */
class TrainPage : public QWidget
{
    Q_OBJECT

public:
    explicit TrainPage(QWidget *parent = nullptr);
    ~TrainPage() override;

    /// 主窗口关闭时调用：确保子进程不会变成孤儿。
    void shutdown();

    bool isTraining() const;
    QString logText() const;

    // ---- 供 --train-smoke 命令行与 QtTest 使用 ----
    void setDataYaml(const QString &path);
    void setTrainingParams(int epochs, int batch, int imgsz,
                           const QString &device, int limit);
    void setGroupByStem(bool on);
    void setRunnerOverride(const QString &pythonPath, const QString &scriptPath);
    void startTraining();
    void stopTraining();

signals:
    void trainingFinished(bool ok);

private slots:
    void browseData();
    void choosePython();
    void startClicked();
    void stopClicked();
    void onStdout();
    void onStderr();
    void onFinished(int exitCode, QProcess::ExitStatus status);
    void onProcessError(QProcess::ProcessError error);

private:
    void buildUi();
    void refreshPythonLabel();
    void setRunning(bool running);
    void resetRunState();
    void appendLog(const QString &text, bool error = false);
    void appendRaw(const QString &channel, const QString &line);
    void handleLine(const QString &line, bool stderrChannel);
    void handleProgress(const QJsonObject &payload);
    void handleResult(const QJsonObject &payload);
    bool ensurePython(QString *pythonPath);
    QString runnerPython() const;
    QString runnerScript() const;
    QStringList buildArguments(const QString &script, const QString &name) const;
    void plotProgress(int epoch, double loss, double map50, double map5095);

    // 控件
    QLineEdit *m_dataEdit = nullptr;
    QSpinBox *m_epochsSpin = nullptr;
    QSpinBox *m_batchSpin = nullptr;
    QComboBox *m_imgszCombo = nullptr;
    QComboBox *m_deviceCombo = nullptr;
    QSpinBox *m_limitSpin = nullptr;
    QCheckBox *m_groupCheck = nullptr;
    QPushButton *m_pythonButton = nullptr;
    QPushButton *m_startButton = nullptr;
    QPushButton *m_stopButton = nullptr;
    QLabel *m_pythonLabel = nullptr;
    QLabel *m_statusLabel = nullptr;
    QLabel *m_epochLabel = nullptr;
    QLabel *m_lossLabel = nullptr;
    QLabel *m_mapLabel = nullptr;
    QProgressBar *m_progressBar = nullptr;
    QPlainTextEdit *m_logEdit = nullptr;

    // 曲线（Qt Charts）
    QChartView *m_chartView = nullptr;
    QChart *m_chart = nullptr;
    QLineSeries *m_map50Series = nullptr;
    QLineSeries *m_map5095Series = nullptr;
    QLineSeries *m_lossSeries = nullptr;
    QValueAxis *m_epochAxis = nullptr;
    QValueAxis *m_mapAxis = nullptr;
    QValueAxis *m_lossAxis = nullptr;

    // 进程与解析
    QProcess *m_process = nullptr;
    QByteArray m_stdoutBuf;
    QByteArray m_stderrBuf;
    bool m_stopping = false;
    bool m_sawDone = false;
    bool m_lastRunOk = false;
    QString m_lastError;
    QString m_lastBest;
    QString m_outputDir;

    // 测试/命令行注入
    QString m_overridePython;
    QString m_overrideScript;

    // 数据库：本次训练对应的 train_run.id
    int m_dbRunId = -1;
    QString m_runName;

    void createDatabaseRun();
    void finishDatabaseRun(bool ok);

    int m_totalEpochs = 0;
};
