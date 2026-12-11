// ============================================================================
//  DatasetPage.h —— 数据集页
//
//  对应 PPT slide 29「选择标注过的数据集（支持多个数据集，且分别放在不同文件夹中）」。
//
//  这一页把"文件夹"变成数据库里的 dataset 记录：
//    登记目录 → 建 dataset + 类别 → 导入图片（写 image 行）→ 切分生成 data.yaml
//
//  切分不自己实现，直接调 tools/split_dataset.py：它已经处理了分层抽样、
//  标签越界、重复 stem 这些坑，重复实现只会引入新的不一致。
// ============================================================================

#pragma once

#include <QString>
#include <QWidget>

class QLabel;
class QListWidget;
class QPlainTextEdit;
class QProcess;
class QPushButton;
class QTableWidget;

class DatasetPage : public QWidget
{
    Q_OBJECT

public:
    explicit DatasetPage(QWidget *parent = nullptr);
    ~DatasetPage() override;

    void refresh();
    void shutdown();

signals:
    /// 用户双击/点"打开标注"时，请主窗口把这个目录加载到标注页
    void requestOpenDataset(const QString &rootPath);
    /// 切分完成，主窗口可把 yaml 推给训练页
    void datasetSplit(const QString &yamlPath);

private slots:
    void registerFolder();
    void importImages();
    void openInAnnotator();
    void setAsCurrent();
    void exportLabels();
    void splitDataset();
    void addClass();

private:
    void buildUi();
    void appendLog(const QString &text, bool error = false);
    int  selectedDatasetId() const;
    QString selectedRootPath() const;
    void loadClasses();

    QTableWidget *m_table = nullptr;
    QListWidget *m_classList = nullptr;
    QPlainTextEdit *m_log = nullptr;
    QLabel *m_status = nullptr;
    QPushButton *m_splitButton = nullptr;
    QProcess *m_process = nullptr;
    QByteArray m_buffer;
    int m_pendingDatasetId = -1;
};
