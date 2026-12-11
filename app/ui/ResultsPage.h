// ============================================================================
//  ResultsPage.h —— 推理结果可视化
//
//  对应 PPT slide 40「算法处理结果放入数据库 + 统计数据的可视化」。
//  数据来源：
//    · infer_task / detection_result   —— 每次推理的明细（已经由推理页写入）
//    · v_detect_summary / 分类别统计    —— 现场聚合，不冗余存储
//
//  三块内容：
//    1. 顶部任务下拉 + 五个数字（图数、目标数、fresh、rotten、平均置信度）
//    2. 左：类别占比饼图；右：置信度分布直方图（10 档）
//    3. 下：明细表（最多 500 行，可导出 CSV —— 报告里要贴）
// ============================================================================

#pragma once

#include <QWidget>

class QComboBox;
class QLabel;
class QTableWidget;
class QChart;
class QChartView;
class QPushButton;

class ResultsPage : public QWidget
{
    Q_OBJECT

public:
    explicit ResultsPage(QWidget *parent = nullptr);

    void refresh();

private slots:
    void onTaskChanged(int index);
    void exportCsv();

private:
    void buildUi();
    void loadCurrentTask();

    QComboBox *m_taskCombo = nullptr;
    QLabel *m_hint = nullptr;
    QLabel *m_images = nullptr;
    QLabel *m_objects = nullptr;
    QLabel *m_fresh = nullptr;
    QLabel *m_rotten = nullptr;
    QLabel *m_conf = nullptr;
    QChartView *m_pieView = nullptr;
    QChart *m_pieChart = nullptr;
    QChartView *m_histView = nullptr;
    QChart *m_histChart = nullptr;
    QTableWidget *m_table = nullptr;
    QPushButton *m_csvButton = nullptr;
    bool m_updating = false;
};
