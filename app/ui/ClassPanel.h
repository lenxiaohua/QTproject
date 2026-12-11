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
