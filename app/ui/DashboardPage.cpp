#include "DashboardPage.h"

#include "AppContext.h"
#include "CatalogRepo.h"
#include "Db.h"
#include "StatRepo.h"
#include "TrainRepo.h"
#include "UserRepo.h"

#include <QtCharts/QBarCategoryAxis>
#include <QtCharts/QBarSeries>
#include <QtCharts/QBarSet>
#include <QtCharts/QChart>
#include <QtCharts/QChartView>
#include <QComboBox>
#include <QFrame>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QPainter>
#include <QSignalBlocker>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QtCharts/QValueAxis>
#include <QVBoxLayout>

#if QT_VERSION < QT_VERSION_CHECK(6, 0, 0)
QT_CHARTS_USE_NAMESPACE
#endif

namespace {

QLabel *smallLabel(const QString &text, QWidget *parent)
{
    auto *label = new QLabel(text, parent);
    label->setStyleSheet(QStringLiteral("color:#666;font-size:12px;"));
    return label;
}

} // namespace

DashboardPage::DashboardPage(QWidget *parent)
    : QWidget(parent)
{
    buildUi();
}

QWidget *DashboardPage::makeCard(const QString &title, QLabel **valueLabel, const QString &hint)
{
    auto *card = new QFrame(this);
    card->setFrameShape(QFrame::StyledPanel);
    card->setStyleSheet(QStringLiteral(
        "QFrame{background:#fafafa;border:1px solid #e2e2e2;border-radius:8px;}"));
    auto *layout = new QVBoxLayout(card);
    layout->setContentsMargins(12, 10, 12, 10);
    layout->setSpacing(2);

    auto *caption = new QLabel(title, card);
    caption->setStyleSheet(QStringLiteral("color:#555;font-size:12px;border:none;"));

    auto *value = new QLabel(QStringLiteral("-"), card);
    value->setStyleSheet(QStringLiteral(
        "font-size:26px;font-weight:600;color:#1a1a1a;border:none;"));

    auto *note = new QLabel(hint, card);
    note->setStyleSheet(QStringLiteral("color:#999;font-size:11px;border:none;"));

    layout->addWidget(caption);
    layout->addWidget(value);
    layout->addWidget(note);

    *valueLabel = value;
    return card;
}

void DashboardPage::buildUi()
{
    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(10, 10, 10, 10);
    root->setSpacing(8);

    // ---- 顶部：数据集 / 当前用户 / 刷新 ----
    auto *top = new QHBoxLayout();
    top->addWidget(new QLabel(tr("数据集"), this));
    m_datasetCombo = new QComboBox(this);
    m_datasetCombo->setMinimumWidth(240);
    top->addWidget(m_datasetCombo);
    connect(m_datasetCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &DashboardPage::onDatasetChanged);

    top->addSpacing(16);
    top->addWidget(new QLabel(tr("当前用户"), this));
    m_userCombo = new QComboBox(this);
    m_userCombo->setMinimumWidth(160);
    m_userCombo->setToolTip(tr("不做密码登录，只切换 current_user_id；标记者统计依赖它"));
    top->addWidget(m_userCombo);
    connect(m_userCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &DashboardPage::onUserChanged);

    top->addStretch(1);
    m_hintLabel = smallLabel(QString(), this);
    top->addWidget(m_hintLabel);
    root->addLayout(top);

    // ---- 五张数字卡 ----
    auto *cards = new QGridLayout();
    cards->setSpacing(8);
    cards->addWidget(makeCard(tr("图片总数"), &m_images, tr("该数据集已登记")), 0, 0);
    cards->addWidget(makeCard(tr("已标注"), &m_labeled, tr("含伪标签与复核")), 0, 1);
    cards->addWidget(makeCard(tr("待标注"), &m_pending, tr("label_status=pending")), 0, 2);
    cards->addWidget(makeCard(tr("标注框"), &m_boxes, tr("bbox 表行数")), 0, 3);
    cards->addWidget(makeCard(tr("完成进度"), &m_progress, tr("已标 / 总数")), 0, 4);
    for (int c = 0; c < 5; ++c)
        cards->setColumnStretch(c, 1);
    root->addLayout(cards);

    // ---- 类别分布图 ----
    m_classChart = new QChart();
    m_classChart->setTitle(tr("类别分布（框数）"));
    m_classChart->legend()->setVisible(true);
    m_classChart->setAnimationOptions(QChart::NoAnimation);
    m_classChartView = new QChartView(m_classChart, this);
    m_classChartView->setRenderHint(QPainter::Antialiasing);
    m_classChartView->setMinimumHeight(200);
    root->addWidget(m_classChartView, 1);

    // ---- 标记者工作量 / 最近训练 ----
    auto *tables = new QHBoxLayout();

    m_labelerTable = new QTableWidget(this);
    m_labelerTable->setColumnCount(6);
    m_labelerTable->setHorizontalHeaderLabels(
        {tr("标记者"), tr("角色"), tr("图片"), tr("框数"), tr("总耗时(s)"), tr("秒/图")});
    m_labelerTable->horizontalHeader()->setStretchLastSection(true);
    m_labelerTable->verticalHeader()->setVisible(false);
    m_labelerTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    tables->addWidget(m_labelerTable, 1);

    m_trainTable = new QTableWidget(this);
    m_trainTable->setColumnCount(6);
    m_trainTable->setHorizontalHeaderLabels(
        {tr("训练"), tr("状态"), tr("epochs"), tr("mAP50"), tr("mAP50-95"), tr("P / R")});
    m_trainTable->horizontalHeader()->setStretchLastSection(true);
    m_trainTable->verticalHeader()->setVisible(false);
    m_trainTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    tables->addWidget(m_trainTable, 1);

    root->addLayout(tables, 1);
}

void DashboardPage::refresh()
{
    if (m_updating)
        return;

    m_updating = true;

    // 用户下拉
    if (AppContext::isDbOpen()) {
        const QSignalBlocker block(m_userCombo);
        m_userCombo->clear();
        const auto current = AppContext::currentUser();
        for (const User &u : UserRepo::all()) {
            m_userCombo->addItem(QStringLiteral("%1（%2）").arg(u.displayName, u.role), u.id);
            if (current && u.id == current->id)
                m_userCombo->setCurrentIndex(m_userCombo->count() - 1);
        }
    }

    // 数据集下拉
    {
        const QSignalBlocker block(m_datasetCombo);
        m_datasetCombo->clear();
        if (!AppContext::isDbOpen()) {
            m_datasetCombo->addItem(tr("（数据库未打开）"), -1);
        } else {
            const QVector<Dataset> list = CatalogRepo::datasets();
            for (const Dataset &d : list)
                m_datasetCombo->addItem(d.name, d.id);
            if (list.isEmpty())
                m_datasetCombo->addItem(tr("（还没有数据集，去「数据集」页登记）"), -1);

            const int current = AppContext::currentDatasetId();
            for (int i = 0; i < m_datasetCombo->count(); ++i) {
                if (m_datasetCombo->itemData(i).toInt() == current) {
                    m_datasetCombo->setCurrentIndex(i);
                    break;
                }
            }
        }
    }

    m_updating = false;

    if (!AppContext::isDbOpen()) {
        m_hintLabel->setText(tr("数据库未打开：检查 config.ini 的 [paths] database"));
        return;
    }

    const int datasetId = m_datasetCombo->currentData().toInt();
    if (datasetId > 0)
        AppContext::setCurrentDataset(datasetId);

    loadStats();
    loadClassChart();
    loadLabelerTable();
    loadTrainTable();
}

void DashboardPage::loadStats()
{
    const int datasetId = AppContext::currentDatasetId();
    const auto progress = StatRepo::datasetProgressOf(datasetId);

    if (!progress) {
        m_images->setText(QStringLiteral("-"));
        m_labeled->setText(QStringLiteral("-"));
        m_pending->setText(QStringLiteral("-"));
        m_boxes->setText(QStringLiteral("-"));
        m_progress->setText(QStringLiteral("-"));
        m_hintLabel->setText(tr("请先在「数据集」页登记目录并导入图片"));
        return;
    }

    m_images->setText(QString::number(progress->totalImages));
    m_labeled->setText(QString::number(progress->labeledImages));
    m_pending->setText(QString::number(progress->pendingImages));
    m_boxes->setText(QString::number(progress->totalBoxes));
    m_progress->setText(QStringLiteral("%1%").arg(progress->progressPct, 0, 'f', 1));
    m_hintLabel->setText(tr("%1 · 状态 %2 · %3 类")
                             .arg(progress->datasetName, progress->status)
                             .arg(progress->nc));
}

void DashboardPage::loadClassChart()
{
    m_classChart->removeAllSeries();
    for (auto *axis : m_classChart->axes())
        m_classChart->removeAxis(axis);

    const int datasetId = AppContext::currentDatasetId();
    const QVector<ClassDistribution> rows = StatRepo::classDistribution(datasetId);
    if (rows.isEmpty())
        return;

    auto *set = new QBarSet(tr("框数"));
    QStringList categories;
    double maxValue = 0.0;
    for (const ClassDistribution &row : rows) {
        *set << row.boxCount;
        categories << row.className;
        maxValue = qMax(maxValue, static_cast<double>(row.boxCount));
    }
    set->setColor(QColor(0x37, 0x8a, 0xdd));

    auto *series = new QBarSeries();
    series->append(set);
    m_classChart->addSeries(series);

    auto *axisX = new QBarCategoryAxis();
    axisX->append(categories);
    m_classChart->addAxis(axisX, Qt::AlignBottom);
    series->attachAxis(axisX);

    auto *axisY = new QValueAxis();
    // 下界给 5：柱状图数值是「框数」，全是 0 时如果按 0~1 画，
    // 整数标签会渲染成「0 0 1 1 1」这种重复刻度，看着像 bug。
    const double top = maxValue > 0 ? maxValue * 1.15 : 5.0;
    axisY->setRange(0, qMax(5.0, top));
    axisY->setTickCount(6);
    axisY->setLabelFormat(QStringLiteral("%.0f"));
    m_classChart->addAxis(axisY, Qt::AlignLeft);
    series->attachAxis(axisY);
}

void DashboardPage::loadLabelerTable()
{
    const QVector<LabelerWorkload> rows = StatRepo::labelerWorkload();
    m_labelerTable->setRowCount(rows.size());
    for (int i = 0; i < rows.size(); ++i) {
        const LabelerWorkload &r = rows.at(i);
        m_labelerTable->setItem(i, 0, new QTableWidgetItem(r.displayName));
        m_labelerTable->setItem(i, 1, new QTableWidgetItem(r.role));
        m_labelerTable->setItem(i, 2, new QTableWidgetItem(QString::number(r.labeledImages)));
        m_labelerTable->setItem(i, 3, new QTableWidgetItem(QString::number(r.boxesCreated)));
        m_labelerTable->setItem(i, 4, new QTableWidgetItem(QString::number(r.totalSeconds)));
        m_labelerTable->setItem(i, 5, new QTableWidgetItem(
            QString::number(r.avgSecondsPerImage, 'f', 1)));
    }
}

void DashboardPage::loadTrainTable()
{
    const QVector<TrainCompareRow> rows = StatRepo::trainCompare(10);
    m_trainTable->setRowCount(rows.size());
    for (int i = 0; i < rows.size(); ++i) {
        const TrainCompareRow &r = rows.at(i);
        m_trainTable->setItem(i, 0, new QTableWidgetItem(r.runName));
        m_trainTable->setItem(i, 1, new QTableWidgetItem(r.status));
        m_trainTable->setItem(i, 2, new QTableWidgetItem(QString::number(r.epochs)));
        m_trainTable->setItem(i, 3, new QTableWidgetItem(
            r.mAP50 >= 0 ? QString::number(r.mAP50, 'f', 4) : QStringLiteral("-")));
        m_trainTable->setItem(i, 4, new QTableWidgetItem(
            r.mAP50_95 >= 0 ? QString::number(r.mAP50_95, 'f', 4) : QStringLiteral("-")));
        m_trainTable->setItem(i, 5, new QTableWidgetItem(
            QStringLiteral("%1 / %2").arg(r.precision, 0, 'f', 3).arg(r.recall, 0, 'f', 3)));
    }
}

void DashboardPage::onDatasetChanged(int index)
{
    if (m_updating || index < 0)
        return;
    const int datasetId = m_datasetCombo->itemData(index).toInt();
    if (datasetId > 0)
        AppContext::setCurrentDataset(datasetId);
    loadStats();
    loadClassChart();
    loadLabelerTable();
}

void DashboardPage::onUserChanged(int index)
{
    if (m_updating || index < 0)
        return;
    const int userId = m_userCombo->itemData(index).toInt();
    if (userId > 0)
        AppContext::setCurrentUser(userId);
}
