#pragma once

#include <QMainWindow>
#include <QDateTime>
#include <QHash>
#include <QSet>
#include <QSize>
#include <QStringList>
#include <QVector>

#include "AnnotationBox.h"

class QAction;
class QLabel;
class QListWidget;
class QListWidgetItem;
class QTabWidget;
class CanvasView;
class CanvasScene;
class ClassPanel;
class TrainPage;
class QuantizePage;
class InferPage;
class DashboardPage;
class DatasetPage;
class ResultsPage;
class BoxItem;
class QCloseEvent;

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow() override;

    bool openFolderPath(const QString &path);
    QString diagnostics() const;
    bool runSelfTest(QString *report, QString *error);
    // 类别跟随自测：依次切到列表里的前 N 张图，报告每张的"推断类别 vs 面板类别"
    bool runClassFollowTest(int count, QString *report, QString *error);
    TrainPage *trainPage() const { return m_trainPage; }
    QuantizePage *quantizePage() const { return m_quantizePage; }
    InferPage *inferPage() const { return m_inferPage; }
    DashboardPage *dashboardPage() const { return m_dashboardPage; }
    DatasetPage *datasetPage() const { return m_datasetPage; }
    ResultsPage *resultsPage() const { return m_resultsPage; }
    void switchToTrainingTab();
    void switchToQuantizeTab();
    void switchToInferTab();
    void switchToDashboardTab();
    void switchToStatsTab();
    /// 按序号切页（0=首页 … 6=结果统计），冒烟测试逐页截图用
    void switchToTab(int index);
    /// 把当前数据集的图片目录装回来。必须在 show() 之后调用（画布要用视口尺寸）
    void restoreLastSession();

    /// 重新打开当前数据集目录（数据集页切换后调用，让标注页跟着换）
    bool reloadProject();

protected:
    void closeEvent(QCloseEvent *event) override;

private slots:
    void openFolder();
    void saveCurrent();
    void exportAll();
    void deleteSelected();
    void clearCurrent();
    void autoBoxCurrent();
    void addClass();
    void deleteClass();
    void applyClassToSelected();

    void onUnannotatedClicked(QListWidgetItem *item);
    void onAnnotatedClicked(QListWidgetItem *item);
    void onClassActivated(const QString &name, int id);
    void onBoxCreated(BoxItem *box);
    void onBoxesChanged();
    void onSelectionChanged();
    void onSelectionInfo(const QString &info);
    void onViewMousePos(const QPointF &pos);
    void onZoomChanged(int percent);
    void onDrawModeToggled(bool draw);
    void onTabChanged(int index);

private:
    struct ImageRecord {
        QString imagePath;
        QString relPath;
        QString labelPath;
        bool labelExists = false;
        int boxCount = 0;
        QSize size;
    };

    void buildActions();
    void buildUi();
    void buildMenus();
    void buildStatusBar();

    bool resolveDirs(const QString &selected, QString *imagesDir,
                     QString *labelsDir, QString *error) const;
    QString findClassesFile(const QString &imagesDir,
                            const QString &labelsDir) const;
    bool loadProject(const QString &imagesDir, const QString &labelsDir,
                     const QString &classesFile, QString *error);
    QVector<AnnotationBox> readLabelFile(const QString &labelPath,
                                         const QSize &imageSize,
                                         int *invalidLines = nullptr) const;
    bool writeLabelFile(const ImageRecord &record,
                        const QVector<AnnotationBox> &boxes,
                        QString *error);
    bool writeClassesFile(QString *error);

    bool loadClasses(QString *error);
    /// 解析 classes.txt（一行一类）。文件不存在返回空表，不报错。
    static QStringList readClassesFile(const QString &path, QString *error);
    bool maybeSaveCurrent();
    bool maybeSaveClasses();
    bool saveCurrentInternal(QString *error);
    bool exportAllInternal(QString *error);
    void syncCurrentSceneToModel();

    void rebuildLists();
    void updateTitlesAndStatus();
    void updateActions();
    void openImage(const QString &path);
    void updateCurrentItem();
    QString currentImagePath() const { return m_currentPath; }
    bool isCurrentDirty() const;
    int classIdForName(const QString &name) const;
    QString classNameForId(int id) const;
    // 看图猜这张图该用哪个类别：已有框以框为准，否则按文件名里的类别名匹配
    QString inferClassForImage(const QString &path) const;
    QVector<BoxItem *> sceneBoxes() const;
    void refreshSceneClassIds();
    int countBoxesUsingClass(const QString &name) const;
    void applyClassToBoxes(BoxItem *box, const QString &name);
    void markCurrentDirty();
    void showHint(const QString &text, int timeoutMs = 3000);
    QString findImageByPath(const QString &path) const;
    QString defaultClassesFile() const;

    CanvasView *m_view = nullptr;
    CanvasScene *m_scene = nullptr;
    ClassPanel *m_classPanel = nullptr;
    QTabWidget *m_tabs = nullptr;
    TrainPage *m_trainPage = nullptr;
    QuantizePage *m_quantizePage = nullptr;
    InferPage *m_inferPage = nullptr;
    DashboardPage *m_dashboardPage = nullptr;
    DatasetPage *m_datasetPage = nullptr;
    ResultsPage *m_resultsPage = nullptr;
    QWidget *m_annotationPage = nullptr;
    QListWidget *m_unannotatedList = nullptr;
    QListWidget *m_annotatedList = nullptr;
    QLabel *m_unannotatedTitle = nullptr;
    QLabel *m_annotatedTitle = nullptr;
    QLabel *m_statusLabel = nullptr;
    QLabel *m_hintLabel = nullptr;
    QLabel *m_zoomLabel = nullptr;
    QLabel *m_posLabel = nullptr;
    QLabel *m_selectionLabel = nullptr;

    QAction *m_openAction = nullptr;
    QAction *m_drawAction = nullptr;
    QAction *m_selectAction = nullptr;
    QAction *m_saveAction = nullptr;
    QAction *m_exportAction = nullptr;
    QAction *m_deleteAction = nullptr;
    QAction *m_clearAction = nullptr;
    QAction *m_autoBoxAction = nullptr;
    QAction *m_fitAction = nullptr;
    QAction *m_zoomInAction = nullptr;
    QAction *m_zoomOutAction = nullptr;
    QAction *m_helpAction = nullptr;

    QStringList m_classes;
    QVector<ImageRecord> m_images;
    QHash<QString, QVector<AnnotationBox>> m_boxes;
    QSet<QString> m_dirty;

    QString m_imagesDir;
    QString m_labelsDir;
    QString m_classesFile;
    QString m_currentPath;
    QString m_lastDir;
    int m_currentIndex = -1;
    QDateTime m_imageOpenedAt;      // 用于统计"每图标了多少秒"

    bool m_classesDirty = false;
    bool m_loading = false;
    bool m_updatingLists = false;
};
