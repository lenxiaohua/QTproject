// ============================================================================
//  DashboardPage.h —— 首页（统计信息）
//
//  对应 PPT slide 17「前端界面 1：统计信息」与 slide 40 的「算法处理结果的统计数据」。
//
//  这一页只做展示，不做任何写操作，数据全部来自：
//    · v_dataset_progress   —— 进度（总图/已标/待标）
//    · v_class_distribution —— fresh / rotten 各多少框
//    · v_labeler_workload   —— 谁标了多少、平均每图多少秒
//    · v_train_compare      —— 最近几次训练的超参与指标
//  右上角切换"当前用户"：不做密码，只切 current_user_id，标记者统计立刻成立。
// ============================================================================

#pragma once

#include <QWidget>

class QComboBox;
class QLabel;
class QTableWidget;
class QChartView;
class QChart;

class DashboardPage : public QWidget
{
    Q_OBJECT

public:
    explicit DashboardPage(QWidget *parent = nullptr);

    void refresh();

private slots:
    void onDatasetChanged(int index);
    void onUserChanged(int index);

private:
    void buildUi();
    QWidget *makeCard(const QString &title, QLabel **valueLabel, const QString &hint);
    void loadStats();
    void loadClassChart();
    void loadLabelerTable();
    void loadTrainTable();

    QComboBox *m_datasetCombo = nullptr;
    QComboBox *m_userCombo = nullptr;
    QLabel *m_hintLabel = nullptr;

    QLabel *m_images = nullptr;
    QLabel *m_labeled = nullptr;
    QLabel *m_pending = nullptr;
    QLabel *m_boxes = nullptr;
    QLabel *m_progress = nullptr;

    QChartView *m_classChartView = nullptr;
    QChart *m_classChart = nullptr;
    QTableWidget *m_labelerTable = nullptr;
    QTableWidget *m_trainTable = nullptr;

    bool m_updating = false;
};
