#pragma once

#include <QWidget>

class QListWidget;
class QLabel;
class QPushButton;

class ClassPanel : public QWidget
{
    Q_OBJECT

public:
    explicit ClassPanel(QWidget *parent = nullptr);

    void setClasses(const QStringList &classes, const QString &current = QString());
    QString currentClass() const;
    int currentIndex() const;
    // 按名字切到某一类（会走和点击同一条信号链，画布的当前类别跟着变）
    void selectClass(const QString &name);
    void setClassesFile(const QString &path);

signals:
    void classActivated(const QString &name, int id);
    void addRequested();
    void deleteRequested();
    void applyRequested();

private slots:
    void onCurrentRowChanged(int row);

private:
    QListWidget *m_list = nullptr;
    QLabel *m_pathLabel = nullptr;
    QPushButton *m_addButton = nullptr;
    QPushButton *m_deleteButton = nullptr;
    QPushButton *m_applyButton = nullptr;
};
