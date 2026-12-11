#include "ResultsPage.h"

#include "AppContext.h"
#include "InferRepo.h"
#include "StatRepo.h"

#include <QtCharts/QBarCategoryAxis>
#include <QtCharts/QBarSeries>
#include <QtCharts/QBarSet>
#include <QtCharts/QChart>
#include <QtCharts/QChartView>
#include <QComboBox>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QMap>
#include <QFrame>
#include <QGridLayout>
#include <QHeaderView>
#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QtCharts/QPieSeries>
#include <QtCharts/QPieSlice>
#include <QPushButton>
#include <QSignalBlocker>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QTextStream>
#include <QtCharts/QValueAxis>
#include <QVBoxLayout>

#if QT_VERSION < QT_VERSION_CHECK(6, 0, 0)
QT_CHARTS_USE_NAMESPACE
#endif

namespace {

QWidget *card(const QString &title, QLabel **value, QWidget *parent)
{
    auto *frame = new QFrame(parent);
    frame->setFrameShape(QFrame::StyledPanel);
    frame->setStyleSheet(QStringLiteral(
        "QFrame{background:#fafafa;border:1px solid #e2e2e2;border-radius:8px;}"));
    auto *layout = new QVBoxLayout(frame);
    layout->setContentsMargins(12, 8, 12, 8);
    layout->setSpacing(0);
    auto *caption = new QLabel(title, frame);
    caption->setStyleSheet(QStringLiteral("color:#555;font-size:12px;border:none;"));
    auto *val = new QLabel(QStringLiteral("-"), frame);
    val->setStyleSheet(QStringLiteral("font-size:22px;font-weight:600;border:none;"));
    layout->addWidget(caption);
    layout->addWidget(val);
    *value = val;
    return frame;
}

} // namespace

ResultsPage::ResultsPage(QWidget *parent)
    : QWidget(parent)
{
    buildUi();
}

void ResultsPage::buildUi()
{
    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(8, 8, 8, 8);
    root->setSpacing(6);

    auto *top = new QHBoxLayout();
    top->addWidget(new QLabel(tr("推理任务"), this));
    m_taskCombo = new QComboBox(this);
    m_taskCombo->setMinimumWidth(320);
    top->addWidget(m_taskCombo);
    connect(m_taskCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &ResultsPage::onTaskChanged);
    auto *refreshButton = new QPushButton(tr("刷新"), this);
    top->addWidget(refreshButton);
    connect(refreshButton, &QPushButton::clicked, this, &ResultsPage::refresh);
    top->addStretch(1);
    m_csvButton = new QPushButton(tr("导出明细 CSV…"), this);
    top->addWidget(m_csvButton);
    connect(m_csvButton, &QPushButton::clicked, this, &ResultsPage::exportCsv);
    root->addLayout(top);

    m_hint = new QLabel(tr("推理页跑完一次任务后，这里就有数据。"), this);
    m_hint->setStyleSheet(QStringLiteral("color:#666;"));
    root->addWidget(m_hint);

    auto *cards = new QGridLayout();
    cards->setSpacing(8);
    cards->addWidget(card(tr("图片数"), &m_images, this), 0, 0);
    cards->addWidget(card(tr("目标数"), &m_objects, this), 0, 1);
    cards->addWidget(card(tr("fresh"), &m_fresh, this), 0, 2);
    cards->addWidget(card(tr("rotten"), &m_rotten, this), 0, 3);
    cards->addWidget(card(tr("平均置信度"), &m_conf, this), 0, 4);
    for (int c = 0; c < 5; ++c)
        cards->setColumnStretch(c, 1);
    root->addLayout(cards);

    auto *charts = new QHBoxLayout();
    m_pieChart = new QChart();
    m_pieChart->setTitle(tr("类别占比"));
    m_pieChart->legend()->setVisible(true);
    m_pieChart->setAnimationOptions(QChart::NoAnimation);
    m_pieView = new QChartView(m_pieChart, this);
    m_pieView->setRenderHint(QPainter::Antialiasing);
    charts->addWidget(m_pieView, 1);

    m_histChart = new QChart();
    m_histChart->setTitle(tr("置信度分布"));
    m_histChart->legend()->setVisible(false);
    m_histChart->setAnimationOptions(QChart::NoAnimation);
    m_histView = new QChartView(m_histChart, this);
    m_histView->setRenderHint(QPainter::Antialiasing);
    charts->addWidget(m_histView, 1);
    root->addLayout(charts, 2);

    m_table = new QTableWidget(this);
    m_table->setColumnCount(5);
    m_table->setHorizontalHeaderLabels(
        {tr("图片"), tr("类别"), tr("置信度"), tr("框 (x1,y1)"), tr("框 (x2,y2)")});
    m_table->horizontalHeader()->setStretchLastSection(true);
    m_table->verticalHeader()->setVisible(false);
    m_table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    root->addWidget(m_table, 2);
}

void ResultsPage::refresh()
{
    if (m_updating)
        return;
    if (!AppContext::isDbOpen()) {
        m_hint->setText(tr("数据库未打开"));
        return;
    }

    m_updating = true;
    const QSignalBlocker block(m_taskCombo);
    m_taskCombo->clear();
    const QVector<InferTask> tasks = InferRepo::tasks(50);
    for (const InferTask &t : tasks) {
        m_taskCombo->addItem(QStringLiteral("#%1 %2 · %3 张 · %4 目标 · %5")
                                 .arg(t.id)
                                 .arg(t.taskType)
                                 .arg(t.imageCount)
                                 .arg(t.totalObjects)
                                 .arg(t.startedAt),
                             t.id);
    }
    m_updating = false;

    if (tasks.isEmpty()) {
        m_hint->setText(tr("还没有推理记录：去「推理」页跑一次，或检查模型是否加载成功。"));
        m_pieChart->removeAllSeries();
        m_histChart->removeAllSeries();
        m_table->setRowCount(0);
        return;
    }

    loadCurrentTask();
}

void ResultsPage::loadCurrentTask()
{
    const int taskId = m_taskCombo->currentData().toInt();
    if (taskId <= 0)
        return;

    const auto task = InferRepo::taskById(taskId);
    if (!task)
        return;

    m_images->setText(QString::number(task->imageCount));
    m_objects->setText(QString::number(task->totalObjects));
    m_conf->setText(task->avgConf >= 0
                        ? QString::number(task->avgConf, 'f', 3)
                        : QStringLiteral("-"));
    m_hint->setText(tr("任务 #%1：%2 → %3，耗时 %4 s，状态 %5")
                        .arg(task->id)
                        .arg(task->startedAt)
                        .arg(task->finishedAt)
                        .arg(task->durationMs / 1000.0, 0, 'f', 1)
                        .arg(task->status));

    const QVector<DetectionResult> rows = InferRepo::results(taskId, 20000);

    // 类别名以库里存的 class_name 为准。
    // 早期版本按「classId == 0 就是 fresh，其余都是 rotten」硬分，
    // 只要模型类别数不是 2（比如拿 COCO 权重试跑），一堆无关类别会被算进 rotten，
    // 卡片和饼图全是假的。现在按名字前缀归类，认不出来的单列一类。
    auto classLabel = [](const DetectionResult &r) {
        if (!r.className.isEmpty())
            return r.className;
        return QStringLiteral("class %1").arg(r.classId);
    };

    int fresh = 0;
    int rotten = 0;
    QMap<QString, int> perClass;
    for (const DetectionResult &r : rows) {
        const QString label = classLabel(r);
        ++perClass[label];
        if (label.startsWith(QStringLiteral("fresh"), Qt::CaseInsensitive))
            ++fresh;
        else if (label.startsWith(QStringLiteral("rotten"), Qt::CaseInsensitive))
            ++rotten;
    }
    m_fresh->setText(QString::number(fresh));
    m_rotten->setText(QString::number(rotten));

    // ---- 饼图：按真实类别画，不做二分类假设 ----
    m_pieChart->removeAllSeries();
    auto *pie = new QPieSeries();
    // fresh/rotten 用语义色，其他类别（比如拿 COCO 权重试跑时的 apple/banana）
    // 依次从调色板取色，避免所有扇区一个颜色分不清
    static const QColor kPalette[] = {
        QColor(0x37, 0x8a, 0xdd), QColor(0xc0, 0x8a, 0x2e), QColor(0x6a, 0x4c, 0xc4),
        QColor(0x1f, 0x9e, 0xa8), QColor(0xb5, 0x4a, 0x8c), QColor(0x66, 0x7a, 0x88),
    };
    int paletteIndex = 0;
    for (auto it = perClass.cbegin(); it != perClass.cend(); ++it) {
        auto *slice = pie->append(QStringLiteral("%1 (%2)").arg(it.key()).arg(it.value()),
                                  it.value());
        if (it.key().startsWith(QStringLiteral("fresh"), Qt::CaseInsensitive)) {
            slice->setColor(QColor(0x1e, 0x84, 0x49));
        } else if (it.key().startsWith(QStringLiteral("rotten"), Qt::CaseInsensitive)) {
            slice->setColor(QColor(0xc0, 0x39, 0x2b));
        } else {
            slice->setColor(kPalette[paletteIndex % 6]);
            ++paletteIndex;
        }
        // 标签默认是不显示的，不开这个开关饼图就只剩一堆没有名字的色块
        slice->setLabelVisible(true);
        slice->setLabelPosition(QPieSlice::LabelOutside);
        slice->setLabel(QStringLiteral("%1 (%2)").arg(it.key()).arg(it.value()));
    }
    m_pieChart->addSeries(pie);

    // ---- 置信度直方图（10 档） ----
    m_histChart->removeAllSeries();
    for (auto *axis : m_histChart->axes())
        m_histChart->removeAxis(axis);

    int bins[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (const DetectionResult &r : rows) {
        int slot = static_cast<int>(r.conf * 10.0);
        slot = qBound(0, slot, 9);
        ++bins[slot];
    }
    auto *set = new QBarSet(tr("目标数"));
    set->setColor(QColor(0x37, 0x8a, 0xdd));
    QStringList categories;
    int maxBin = 0;
    for (int i = 0; i < 10; ++i) {
        *set << bins[i];
        categories << QStringLiteral("%1").arg(i / 10.0, 0, 'f', 1)
                          + QStringLiteral("~")
                          + QStringLiteral("%1").arg((i + 1) / 10.0, 0, 'f', 1);
        maxBin = qMax(maxBin, bins[i]);
    }
    auto *series = new QBarSeries();
    series->append(set);
    m_histChart->addSeries(series);

    auto *axisX = new QBarCategoryAxis();
    axisX->append(categories);
    m_histChart->addAxis(axisX, Qt::AlignBottom);
    series->attachAxis(axisX);

    auto *axisY = new QValueAxis();
    axisY->setRange(0, maxBin > 0 ? maxBin * 1.15 : 1.0);
    axisY->setLabelFormat(QStringLiteral("%.0f"));
    m_histChart->addAxis(axisY, Qt::AlignLeft);
    series->attachAxis(axisY);

    // ---- 明细表 ----
    const int shown = qMin(rows.size(), 500);
    m_table->setRowCount(shown);
    for (int i = 0; i < shown; ++i) {
        const DetectionResult &r = rows.at(i);
        m_table->setItem(i, 0, new QTableWidgetItem(QFileInfo(r.imagePath).fileName()));
        m_table->setItem(i, 1, new QTableWidgetItem(classLabel(r)));
        m_table->setItem(i, 2, new QTableWidgetItem(QString::number(r.conf, 'f', 3)));
        m_table->setItem(i, 3, new QTableWidgetItem(
            QStringLiteral("%1, %2").arg(r.x1, 0, 'f', 1).arg(r.y1, 0, 'f', 1)));
        m_table->setItem(i, 4, new QTableWidgetItem(
            QStringLiteral("%1, %2").arg(r.x2, 0, 'f', 1).arg(r.y2, 0, 'f', 1)));
    }
}

void ResultsPage::onTaskChanged(int index)
{
    if (m_updating || index < 0)
        return;
    loadCurrentTask();
}

void ResultsPage::exportCsv()
{
    const int taskId = m_taskCombo->currentData().toInt();
    if (taskId <= 0)
        return;

    const QString path = QFileDialog::getSaveFileName(
        this, tr("导出明细"), QStringLiteral("detect_%1.csv").arg(taskId),
        tr("CSV (*.csv)"));
    if (path.isEmpty())
        return;

    QFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        m_hint->setText(tr("写入失败：%1").arg(file.errorString()));
        return;
    }
    QTextStream ts(&file);
#if QT_VERSION < QT_VERSION_CHECK(6, 0, 0)
    ts.setCodec("UTF-8");
#endif
    ts << "image,class,conf,x1,y1,x2,y2\n";
    for (const DetectionResult &r : InferRepo::results(taskId, 20000)) {
        const QString label = r.className.isEmpty()
                                  ? QStringLiteral("class %1").arg(r.classId)
                                  : r.className;
        ts << '"' << QFileInfo(r.imagePath).fileName() << '"' << ','
           << label << ','
           << QString::number(r.conf, 'f', 4) << ','
           << QString::number(r.x1, 'f', 1) << ',' << QString::number(r.y1, 'f', 1) << ','
           << QString::number(r.x2, 'f', 1) << ',' << QString::number(r.y2, 'f', 1) << '\n';
    }
    m_hint->setText(tr("已导出：%1").arg(QDir::toNativeSeparators(path)));
}
