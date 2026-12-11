#include "ClassPanel.h"

#include <QDir>
#include <QFileInfo>
#include <QFont>
#include <QGridLayout>
#include <QLabel>
#include <QListWidget>
#include <QPushButton>
#include <QSignalBlocker>
#include <QVBoxLayout>

ClassPanel::ClassPanel(QWidget *parent)
    : QWidget(parent)
{
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(8, 8, 8, 8);
    layout->setSpacing(6);

    auto *title = new QLabel(tr("类别"), this);
    QFont titleFont = title->font();
    titleFont.setBold(true);
    title->setFont(titleFont);
    layout->addWidget(title);

    m_list = new QListWidget(this);
    m_list->setAlternatingRowColors(true);
    m_list->setSelectionMode(QAbstractItemView::SingleSelection);
    layout->addWidget(m_list, 1);

    auto *buttons = new QGridLayout();
    m_addButton = new QPushButton(tr("添加"), this);
    m_deleteButton = new QPushButton(tr("删除"), this);
    m_applyButton = new QPushButton(tr("应用到选中框"), this);
    buttons->addWidget(m_addButton, 0, 0);
    buttons->addWidget(m_deleteButton, 0, 1);
    buttons->addWidget(m_applyButton, 1, 0, 1, 2);
    layout->addLayout(buttons);

    m_pathLabel = new QLabel(this);
    m_pathLabel->setWordWrap(true);
    m_pathLabel->setTextInteractionFlags(Qt::TextSelectableByMouse);
    m_pathLabel->setStyleSheet(QStringLiteral("color:#666; font-size:11px;"));
    layout->addWidget(m_pathLabel);

    connect(m_list, &QListWidget::currentRowChanged,
            this, &ClassPanel::onCurrentRowChanged);
    connect(m_addButton, &QPushButton::clicked,
            this, &ClassPanel::addRequested);
    connect(m_deleteButton, &QPushButton::clicked,
            this, &ClassPanel::deleteRequested);
    connect(m_applyButton, &QPushButton::clicked,
            this, &ClassPanel::applyRequested);

    m_applyButton->setToolTip(tr("把当前类别应用到画布中已选中的框"));
    m_deleteButton->setToolTip(tr("删除当前类别；若被框使用，会先把这些框改到其他类别"));
    m_addButton->setToolTip(tr("在类别列表末尾追加新类别"));
}

void ClassPanel::setClasses(const QStringList &classes, const QString &current)
{
    const QString keep = current.isEmpty() ? currentClass() : current;

    {
        const QSignalBlocker blocker(m_list);
        m_list->clear();
        for (int i = 0; i < classes.size(); ++i) {
            auto *item = new QListWidgetItem(
                QStringLiteral("%1  %2").arg(i, 2, 10, QLatin1Char('0')).arg(classes.at(i)),
                m_list);
            item->setData(Qt::UserRole, classes.at(i));
        }

        int row = -1;
        if (!keep.isEmpty())
            row = classes.indexOf(keep);
        if (row < 0 && !classes.isEmpty())
            row = 0;
        m_list->setCurrentRow(row);
    }

    const int row = m_list->currentRow();
    if (row >= 0)
        emit classActivated(m_list->item(row)->data(Qt::UserRole).toString(), row);

    m_deleteButton->setEnabled(!classes.isEmpty());
    m_applyButton->setEnabled(!classes.isEmpty());
}

QString ClassPanel::currentClass() const
{
    const QListWidgetItem *item = m_list->currentItem();
    return item ? item->data(Qt::UserRole).toString() : QString();
}

int ClassPanel::currentIndex() const
{
    return m_list->currentRow();
}

void ClassPanel::selectClass(const QString &name)
{
    if (name.isEmpty())
        return;
    for (int i = 0; i < m_list->count(); ++i) {
        if (m_list->item(i)->data(Qt::UserRole).toString() != name)
            continue;
        // 行号没变时 setCurrentRow 不发信号，但画布的当前类别仍要确保一致，
        // 所以这里补一次显式通知。
        if (m_list->currentRow() == i) {
            emit classActivated(name, i);
        } else {
            m_list->setCurrentRow(i);   // 走 currentRowChanged → onCurrentRowChanged
        }
        return;
    }
}

void ClassPanel::setClassesFile(const QString &path)
{
    if (path.isEmpty()) {
        m_pathLabel->setText(tr("classes.txt：未找到"));
        m_pathLabel->setToolTip(QString());
        return;
    }
    m_pathLabel->setText(tr("classes.txt：\n%1").arg(QDir::toNativeSeparators(path)));
    m_pathLabel->setToolTip(QDir::toNativeSeparators(path));
}

void ClassPanel::onCurrentRowChanged(int row)
{
    if (row < 0)
        return;
    const QListWidgetItem *item = m_list->item(row);
    if (!item)
        return;
    emit classActivated(item->data(Qt::UserRole).toString(), row);
}
