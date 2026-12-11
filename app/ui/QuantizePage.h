// ============================================================================
//  QuantizePage.h —— 量化页
//
//  本项目只有 tools/export_quantize.py 一个脚本，它一次做完
//  「导出 ONNX → INT8 静态量化 → FP32/INT8 基准对比 → 写 quant_report.json」，
//  所以界面上不再是上一版的「先导出、再量化」两步，而是一个按钮。
//
//  完成后做两件事：
//    1. 把 quant_report.json 的数字填进对比表（体积、耗时、压缩比、加速比）
//    2. 把 best.onnx / best_int8.onnx 登记成 model 记录，再写 quantize_record
//       —— quantize_record 的两个 model_id 都是 NOT NULL 外键，不能省
// ============================================================================

#pragma once

#include <QString>
#include <QWidget>

class QComboBox;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QProgressBar;
class QPushButton;
class QSpinBox;
class QTableWidget;
class QProcess;

class QuantizePage : public QWidget
{
    Q_OBJECT

public:
    explicit QuantizePage(QWidget *parent = nullptr);
    ~QuantizePage() override;

    void setWeights(const QString &path);
    void setOutDir(const QString &path);
    void setCalibSource(const QString &path);
    void setCalibCount(int count);

    void start();
    void stop();
    void shutdown();

    QString logText() const;
    bool isRunning() const;

signals:
    void finished(bool ok, const QString &message);

private slots:
    void browseWeights();
    void browseCalib();
    void onStdout();
    void onStderr();
    void onProcessFinished(int exitCode, int status);

private:
    void buildUi();
    void appendLog(const QString &text, bool error = false);
    void setRunning(bool running);
    bool parseReport(const QString &jsonPath);
    void writeDatabase(const QString &jsonPath);

    QLineEdit *m_weightsEdit = nullptr;
    QLineEdit *m_outEdit = nullptr;
    QLineEdit *m_calibEdit = nullptr;
    QSpinBox *m_calibCount = nullptr;
    QComboBox *m_methodCombo = nullptr;
    QComboBox *m_imgszCombo = nullptr;
    QPushButton *m_startButton = nullptr;
    QPushButton *m_stopButton = nullptr;
    QProgressBar *m_progress = nullptr;
    QLabel *m_statusLabel = nullptr;
    QTableWidget *m_table = nullptr;
    QPlainTextEdit *m_log = nullptr;

    QProcess *m_process = nullptr;
    QByteArray m_buffer;
    bool m_stopping = false;
};
