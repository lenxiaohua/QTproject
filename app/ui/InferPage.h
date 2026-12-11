// ============================================================================
//  InferPage.h —— 推理页（C++ ONNX Runtime，全程不走 Python）
//
//  和上一版 food_freshness 的区别：
//    · 上一版是 QProcess 起 python infer.py，把 json 回传给界面；
//      这一版直接加载 best_int8.onnx 在进程内推理，PPT slide 34 要求的
//      「python→C++」在这里才真正闭环。
//    · 每张图的检出框写进 detection_result 表，界面右下角同时给出
//      「本次任务写库几条」——这是原项目最大的数据缺口。
// ============================================================================

#pragma once

#include "OrtDetector.h"

#include <QString>
#include <QStringList>
#include <QVector>
#include <QWidget>

class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QProgressBar;
class QPushButton;
class QSpinBox;
class QTableWidget;

class InferPage : public QWidget
{
    Q_OBJECT

public:
    explicit InferPage(QWidget *parent = nullptr);
    ~InferPage() override;

    // ---- 命令行/测试注入 ----
    void setModel(const QString &path);
    void setSource(const QString &path);
    void setOutputDir(const QString &dir);
    void setParams(double conf, double iou, int imgsz, int limit);
    void setSuppressErrorDialogs(bool on);

    // ---- 运行控制 ----
    void startInfer();
    void stopInfer();
    void shutdown();

    QString logText() const;
    bool isRunning() const { return m_running; }

signals:
    void inferFinished(bool ok, const QString &message);

private slots:
    void browseModel();
    void browseSource();
    void browseOutput();

private:
    void buildUi();
    void appendLog(const QString &text, bool error = false);
    void setRunning(bool running);
    QStringList collectImages(QString *error) const;
    void showPreview(const QString &imagePath, const QVector<OrtDetection> &dets);
    void clearTable();
    void loadModelIfNeeded();
    void loadClassNames();
    /// 类别名以"模型类别数 == 数据集类别数"为前提；不一致时老实显示 class N，
    /// 不硬套 fresh/rotten（否则一个 80 类的 COCO 模型会把 person 画成 fresh）
    QString classNameFor(int classId) const;

    QLineEdit *m_modelEdit = nullptr;
    QLineEdit *m_sourceEdit = nullptr;
    QLineEdit *m_outputEdit = nullptr;
    QDoubleSpinBox *m_confSpin = nullptr;
    QDoubleSpinBox *m_iouSpin = nullptr;
    QSpinBox *m_limitSpin = nullptr;
    QComboBox *m_imgszCombo = nullptr;
    QPushButton *m_startButton = nullptr;
    QPushButton *m_stopButton = nullptr;
    QProgressBar *m_progress = nullptr;
    QLabel *m_preview = nullptr;
    QLabel *m_summary = nullptr;
    QTableWidget *m_table = nullptr;
    QPlainTextEdit *m_log = nullptr;

    OrtDetector *m_detector = nullptr;
    QStringList m_classNames;
    QString m_outputDir;
    bool m_running = false;
    bool m_stopRequested = false;
    bool m_suppressDialogs = false;
};
