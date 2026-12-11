#include "MainWindow.h"

#include "AppConfig.h"
#include "AppContext.h"
#include "AutoBoxer.h"
#include "BoxItem.h"
#include "CanvasScene.h"
#include "CanvasView.h"
#include "CatalogRepo.h"
#include "ClassPanel.h"
#include "DashboardPage.h"
#include "DatasetPage.h"
#include "Db.h"
#include "InferPage.h"
#include "QuantizePage.h"
#include "ResultsPage.h"
#include "TrainPage.h"

#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QCloseEvent>
#include <QDir>
#include <QDateTime>
#include <QDirIterator>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFont>
#include <QHash>
#include <QHBoxLayout>
#include <QIcon>
#include <QImage>
#include <QImageReader>
#include <QInputDialog>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QListWidgetItem>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QPushButton>
#include <QRegularExpression>
#include <QSaveFile>
#include <QSignalBlocker>
#include <QSplitter>
#include <QStatusBar>
#include <QStyle>
#include <QTabWidget>
#include <QTimer>
#include <QToolBar>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace {

const QSet<QString> kImageSuffixes = {
    QStringLiteral("jpg"), QStringLiteral("jpeg"), QStringLiteral("png"),
    QStringLiteral("bmp"), QStringLiteral("webp"), QStringLiteral("tif"),
    QStringLiteral("tiff")
};

QString normalizedPath(const QString &path)
{
    return QDir::cleanPath(QFileInfo(path).absoluteFilePath());
}

bool writeUtf8File(const QString &path, const QString &text, QString *error)
{
    const QFileInfo info(path);
    if (!QDir().mkpath(info.absolutePath())) {
        if (error)
            *error = QObject::tr("无法创建目录：%1")
                         .arg(QDir::toNativeSeparators(info.absolutePath()));
        return false;
    }

    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly)) {
        if (error)
            *error = QObject::tr("无法写入文件：%1\n%2")
                         .arg(QDir::toNativeSeparators(path), file.errorString());
        return false;
    }
    file.write(text.toUtf8());
    if (!file.commit()) {
        if (error)
            *error = QObject::tr("提交文件失败：%1\n%2")
                         .arg(QDir::toNativeSeparators(path), file.errorString());
        return false;
    }
    return true;
}

} // namespace

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
{
    setWindowTitle(tr("果蔬新鲜度检测 - 标注 / 训练 / 量化 / 推理 / 统计"));
    resize(1440, 900);

    buildUi();
    buildActions();
    buildMenus();
    buildStatusBar();

    updateTitlesAndStatus();
    m_view->setFocus();

    // 启动时把上次用的数据集接回来，统计页才有数可看
    if (AppContext::isDbOpen()) {
        const QString saved = Db::instance().setting(QStringLiteral("current_dataset_id"));
        if (!saved.isEmpty())
            AppContext::setCurrentDataset(saved.toInt());
    }

    // 首屏刷新：首页是第 0 个标签，构造完成时它已经是当前页，
    // currentChanged 不会触发，不主动刷一次的话打开就是空表。
    onTabChanged(m_tabs ? m_tabs->currentIndex() : 0);
}

void MainWindow::restoreLastSession()
{
    // 把当前数据集的图片目录装回来，否则标注页是空的（未标注 0 / 已标注 0），
    // 用户得自己去菜单点「打开图片目录」，明明库里有几千张图。
    //
    // 必须等窗口 show() 之后再调：画布自适应窗口靠的是视口尺寸，
    // 在构造函数里开图时视口还没排版，fitInView 会按错误尺寸算，
    // 结果就是画布一片空白、图片被推到视野外。
    if (!AppContext::isDbOpen() || !m_imagesDir.isEmpty())
        return;
    const int datasetId = AppContext::currentDatasetId();
    if (datasetId <= 0)
        return;
    const auto ds = CatalogRepo::datasetById(datasetId);
    if (ds && !ds->rootPath.isEmpty() && QFileInfo(ds->rootPath).isDir())
        openFolderPath(ds->rootPath);
}

MainWindow::~MainWindow() = default;

void MainWindow::buildUi()
{
    auto *annotationPage = new QWidget(this);
    auto *annotationLayout = new QVBoxLayout(annotationPage);
    annotationLayout->setContentsMargins(0, 0, 0, 0);
    annotationLayout->setSpacing(0);

    auto *splitter = new QSplitter(Qt::Horizontal, annotationPage);

    auto *leftPanel = new QWidget(splitter);
    auto *leftLayout = new QVBoxLayout(leftPanel);
    leftLayout->setContentsMargins(6, 6, 6, 6);
    leftLayout->setSpacing(4);

    m_unannotatedTitle = new QLabel(tr("未标注 (0)"), leftPanel);
    QFont bold = m_unannotatedTitle->font();
    bold.setBold(true);
    m_unannotatedTitle->setFont(bold);
    leftLayout->addWidget(m_unannotatedTitle);

    m_unannotatedList = new QListWidget(leftPanel);
    m_unannotatedList->setAlternatingRowColors(true);
    m_unannotatedList->setSelectionMode(QAbstractItemView::SingleSelection);
    leftLayout->addWidget(m_unannotatedList, 1);
    connect(m_unannotatedList, &QListWidget::itemClicked,
            this, &MainWindow::onUnannotatedClicked);

    m_annotatedTitle = new QLabel(tr("已标注 (0)"), leftPanel);
    m_annotatedTitle->setFont(bold);
    leftLayout->addWidget(m_annotatedTitle);

    m_annotatedList = new QListWidget(leftPanel);
    m_annotatedList->setAlternatingRowColors(true);
    m_annotatedList->setSelectionMode(QAbstractItemView::SingleSelection);
    leftLayout->addWidget(m_annotatedList, 1);
    connect(m_annotatedList, &QListWidget::itemClicked,
            this, &MainWindow::onAnnotatedClicked);

    auto *navLayout = new QHBoxLayout();
    auto *prevButton = new QPushButton(tr("上一张"), leftPanel);
    auto *nextButton = new QPushButton(tr("下一张"), leftPanel);
    navLayout->addWidget(prevButton);
    navLayout->addWidget(nextButton);
    leftLayout->addLayout(navLayout);

    connect(prevButton, &QPushButton::clicked, this, [this]() {
        if (m_images.isEmpty())
            return;
        const int index = m_currentIndex <= 0 ? m_images.size() - 1 : m_currentIndex - 1;
        const QString path = m_images.at(index).imagePath;
        if (path != m_currentPath && maybeSaveCurrent())
            openImage(path);
    });
    connect(nextButton, &QPushButton::clicked, this, [this]() {
        if (m_images.isEmpty())
            return;
        const int index = (m_currentIndex + 1) % m_images.size();
        const QString path = m_images.at(index).imagePath;
        if (path != m_currentPath && maybeSaveCurrent())
            openImage(path);
    });

    m_scene = new CanvasScene(this);
    m_view = new CanvasView(splitter);
    m_view->setCanvasScene(m_scene);
    m_classPanel = new ClassPanel(splitter);

    splitter->addWidget(leftPanel);
    splitter->addWidget(m_view);
    splitter->addWidget(m_classPanel);
    splitter->setStretchFactor(0, 0);
    splitter->setStretchFactor(1, 1);
    splitter->setStretchFactor(2, 0);
    splitter->setSizes({280, 900, 260});
    annotationLayout->addWidget(splitter);

    // 页序对应作业要求：首页(统计) → 数据集 → 标注 → 训练 → 量化 → 推理 → 结果
    m_annotationPage = annotationPage;
    m_dashboardPage = new DashboardPage(this);
    m_datasetPage = new DatasetPage(this);
    m_trainPage = new TrainPage(this);
    m_quantizePage = new QuantizePage(this);
    m_inferPage = new InferPage(this);
    m_resultsPage = new ResultsPage(this);

    m_tabs = new QTabWidget(this);
    m_tabs->addTab(m_dashboardPage, tr("首页"));
    m_tabs->addTab(m_datasetPage, tr("数据集"));
    m_tabs->addTab(annotationPage, tr("标注"));
    m_tabs->addTab(m_trainPage, tr("训练"));
    m_tabs->addTab(m_quantizePage, tr("量化"));
    m_tabs->addTab(m_inferPage, tr("推理"));
    m_tabs->addTab(m_resultsPage, tr("结果统计"));
    m_tabs->setTabToolTip(0, tr("统计信息：标注进度、类别分布、检测汇总"));
    m_tabs->setTabToolTip(1, tr("数据集管理：登记目录、类别、生成 data.yaml"));
    m_tabs->setTabToolTip(2, tr("YOLO 标注：画框、改类、保存 txt 并入库"));
    m_tabs->setTabToolTip(3, tr("YOLOv11 训练：QProcess 调用 python 脚本，逐轮曲线"));
    m_tabs->setTabToolTip(4, tr("ONNX 导出 + INT8 静态量化 + FP32/INT8 对比"));
    m_tabs->setTabToolTip(5, tr("C++ ONNX Runtime 推理，结果直接入库"));
    m_tabs->setTabToolTip(6, tr("推理结果可视化：类别分布、置信度直方图"));
    setCentralWidget(m_tabs);
    connect(m_tabs, &QTabWidget::currentChanged, this, &MainWindow::onTabChanged);

    connect(m_datasetPage, &DatasetPage::requestOpenDataset, this, [this](const QString &root) {
        if (openFolderPath(root))
            m_tabs->setCurrentWidget(m_annotationPage);
    });
    connect(m_datasetPage, &DatasetPage::datasetSplit, this, [this](const QString &yaml) {
        if (m_trainPage)
            m_trainPage->setDataYaml(yaml);
        showHint(tr("data.yaml 已就绪，训练页已填好路径：%1").arg(yaml), 6000);
    });

    connect(m_scene, &CanvasScene::boxCreated, this, &MainWindow::onBoxCreated);
    connect(m_scene, &CanvasScene::boxesChanged, this, &MainWindow::onBoxesChanged);
    connect(m_scene, &CanvasScene::drawBlocked, this, [this](const QString &reason) {
        showHint(reason, 4000);
    });
    connect(m_scene, &CanvasScene::selectionInfo, this, &MainWindow::onSelectionInfo);
    connect(m_scene, &QGraphicsScene::selectionChanged,
            this, &MainWindow::onSelectionChanged);
    connect(m_view, &CanvasView::zoomChanged, this, &MainWindow::onZoomChanged);
    connect(m_view, &CanvasView::mouseScenePos, this, &MainWindow::onViewMousePos);
    connect(m_classPanel, &ClassPanel::classActivated,
            this, &MainWindow::onClassActivated);
    connect(m_classPanel, &ClassPanel::addRequested, this, &MainWindow::addClass);
    connect(m_classPanel, &ClassPanel::deleteRequested, this, &MainWindow::deleteClass);
    connect(m_classPanel, &ClassPanel::applyRequested,
            this, &MainWindow::applyClassToSelected);
}

void MainWindow::buildActions()
{
    auto makeAction = [this](const QString &text, const QKeySequence &shortcut,
                             const QIcon &icon = QIcon()) {
        auto *action = new QAction(icon, text, this);
        action->setShortcut(shortcut);
        return action;
    };

    m_openAction = makeAction(tr("打开图片目录..."), QKeySequence::Open,
                              style()->standardIcon(QStyle::SP_DialogOpenButton));
    connect(m_openAction, &QAction::triggered, this, &MainWindow::openFolder);

    m_saveAction = makeAction(tr("保存当前标注"), QKeySequence::Save,
                              style()->standardIcon(QStyle::SP_DialogSaveButton));
    connect(m_saveAction, &QAction::triggered, this, &MainWindow::saveCurrent);

    m_exportAction = makeAction(tr("导出全部标注..."),
                                QKeySequence(QStringLiteral("Ctrl+Shift+S")));
    connect(m_exportAction, &QAction::triggered, this, &MainWindow::exportAll);

    m_deleteAction = makeAction(tr("删除选中框"), QKeySequence::Delete,
                                style()->standardIcon(QStyle::SP_TrashIcon));
    connect(m_deleteAction, &QAction::triggered, this, &MainWindow::deleteSelected);

    m_clearAction = makeAction(tr("清空当前图的框"), QKeySequence());
    connect(m_clearAction, &QAction::triggered, this, &MainWindow::clearCurrent);

    m_autoBoxAction = makeAction(tr("自动打框"), QKeySequence(QStringLiteral("A")));
    m_autoBoxAction->setToolTip(
        tr("按画面里的内容区域自动生成一个框（不需要模型，白底/浅色底的图最准）"));
    connect(m_autoBoxAction, &QAction::triggered, this, &MainWindow::autoBoxCurrent);

    auto *group = new QActionGroup(this);
    group->setExclusive(true);

    m_drawAction = makeAction(tr("绘制框"), QKeySequence(QStringLiteral("D")));
    m_drawAction->setCheckable(true);
    m_drawAction->setChecked(true);
    group->addAction(m_drawAction);

    m_selectAction = makeAction(tr("选择/编辑框"), QKeySequence(QStringLiteral("V")));
    m_selectAction->setCheckable(true);
    group->addAction(m_selectAction);
    connect(m_drawAction, &QAction::toggled, this, &MainWindow::onDrawModeToggled);

    m_fitAction = makeAction(tr("适应窗口"), QKeySequence(QStringLiteral("Ctrl+0")));
    connect(m_fitAction, &QAction::triggered, m_view, &CanvasView::fitToWindow);

    m_zoomInAction = makeAction(tr("放大"), QKeySequence::ZoomIn);
    connect(m_zoomInAction, &QAction::triggered, m_view, &CanvasView::zoomIn);

    m_zoomOutAction = makeAction(tr("缩小"), QKeySequence::ZoomOut);
    connect(m_zoomOutAction, &QAction::triggered, m_view, &CanvasView::zoomOut);

    m_helpAction = makeAction(tr("快捷键与说明"), QKeySequence());
    connect(m_helpAction, &QAction::triggered, this, [this]() {
        QMessageBox::information(
            this, tr("快捷键与说明"),
            tr("左键拖拽：绘制新框（需先选类别）\n"
               "左键点框：选中；拖动框内部：移动\n"
               "拖动框四角小方块：缩放\n"
               "Delete / Backspace：删除选中框\n"
               "中键拖拽 或 按住空格+左键拖拽：平移画布\n"
               "滚轮：以鼠标为中心缩放\n"
               "Ctrl+S：保存当前图；Ctrl+Shift+S：导出全部\n"
               "D：绘制模式；V：选择/编辑模式"));
    });

    auto *toolbar = addToolBar(tr("主工具栏"));
    toolbar->setObjectName(QStringLiteral("mainToolBar"));
    toolbar->setMovable(false);
    toolbar->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
    toolbar->addAction(m_openAction);
    toolbar->addAction(m_saveAction);
    toolbar->addAction(m_exportAction);
    toolbar->addSeparator();
    toolbar->addAction(m_drawAction);
    toolbar->addAction(m_selectAction);
    toolbar->addAction(m_deleteAction);
    toolbar->addAction(m_clearAction);
    toolbar->addAction(m_autoBoxAction);
    toolbar->addSeparator();
    toolbar->addAction(m_fitAction);
    toolbar->addAction(m_zoomInAction);
    toolbar->addAction(m_zoomOutAction);

    m_view->setDrawCursor(true);
}

void MainWindow::buildMenus()
{
    auto *fileMenu = menuBar()->addMenu(tr("文件(&F)"));
    fileMenu->addAction(m_openAction);
    fileMenu->addAction(m_saveAction);
    fileMenu->addAction(m_exportAction);
    fileMenu->addSeparator();

    auto *quitAction = new QAction(tr("退出"), this);
    quitAction->setShortcut(QKeySequence::Quit);
    connect(quitAction, &QAction::triggered, this, &QWidget::close);
    fileMenu->addAction(quitAction);

    auto *editMenu = menuBar()->addMenu(tr("编辑(&E)"));
    editMenu->addAction(m_deleteAction);
    editMenu->addAction(m_clearAction);
    editMenu->addAction(m_autoBoxAction);
    editMenu->addSeparator();

    auto *addClassAction = new QAction(tr("添加类别..."), this);
    connect(addClassAction, &QAction::triggered, this, &MainWindow::addClass);
    editMenu->addAction(addClassAction);

    auto *deleteClassAction = new QAction(tr("删除当前类别"), this);
    connect(deleteClassAction, &QAction::triggered, this, &MainWindow::deleteClass);
    editMenu->addAction(deleteClassAction);

    auto *viewMenu = menuBar()->addMenu(tr("视图(&V)"));
    viewMenu->addAction(m_drawAction);
    viewMenu->addAction(m_selectAction);
    viewMenu->addSeparator();
    viewMenu->addAction(m_fitAction);
    viewMenu->addAction(m_zoomInAction);
    viewMenu->addAction(m_zoomOutAction);

    auto *helpMenu = menuBar()->addMenu(tr("帮助(&H)"));
    helpMenu->addAction(m_helpAction);
}

void MainWindow::buildStatusBar()
{
    m_statusLabel = new QLabel(tr("未打开目录"), this);
    m_hintLabel = new QLabel(this);
    m_hintLabel->setStyleSheet(QStringLiteral("color:#555;"));
    m_selectionLabel = new QLabel(tr("未选中框"), this);
    // 拖动框时这里要实时显示坐标和尺寸，文本比"未选中框"长得多。
    // 不设下限的话，左侧状态消息一占位，它就被挤成"选中 1 个"这种残句。
    m_selectionLabel->setMinimumWidth(210);
    m_posLabel = new QLabel(tr("x: -  y: -"), this);
    m_posLabel->setMinimumWidth(118);
    m_zoomLabel = new QLabel(tr("100%"), this);
    m_zoomLabel->setMinimumWidth(46);

    statusBar()->addWidget(m_statusLabel, 0);
    statusBar()->addWidget(m_hintLabel, 1);
    statusBar()->addPermanentWidget(m_selectionLabel);
    statusBar()->addPermanentWidget(m_posLabel);
    statusBar()->addPermanentWidget(m_zoomLabel);
}

void MainWindow::openFolder()
{
    const QString dir = QFileDialog::getExistingDirectory(
        this, tr("选择图片目录（本项目默认 dataset_for_labeling）"),
        m_lastDir);
    if (!dir.isEmpty())
        openFolderPath(dir);
}

bool MainWindow::resolveDirs(const QString &selected, QString *imagesDir,
                             QString *labelsDir, QString *error) const
{
    const QFileInfo fi(selected);
    const QDir dir(selected);
    const QString name = fi.fileName();

    if (dir.exists(QStringLiteral("images"))) {
        *imagesDir = dir.absoluteFilePath(QStringLiteral("images"));
        *labelsDir = dir.absoluteFilePath(QStringLiteral("labels"));
    } else if (name.compare(QStringLiteral("images"), Qt::CaseInsensitive) == 0) {
        *imagesDir = dir.absolutePath();
        *labelsDir = fi.dir().absoluteFilePath(QStringLiteral("labels"));
    } else if (fi.dir().dirName().compare(QStringLiteral("images"), Qt::CaseInsensitive) == 0) {
        *imagesDir = dir.absolutePath();
        const QDir imagesParent = QFileInfo(fi.dir().absolutePath()).dir();
        *labelsDir = imagesParent.absoluteFilePath(QStringLiteral("labels/%1").arg(name));
    } else if (dir.exists(QStringLiteral("labels"))) {
        *imagesDir = dir.absolutePath();
        *labelsDir = dir.absoluteFilePath(QStringLiteral("labels"));
    } else {
        // 本项目的数据集是"一个文件夹 6008 张图、没有 labels 子目录"的形态。
        // txt 直接写在图片旁边：这是 YOLO 最常见的扁平布局，也是
        // tools/split_dataset.py 唯一能自动配对的形态（labels_dir == images_dir）。
        // 想保持原图目录干净的话，把下面改成 work/labels/<name>，
        // 但那样切分脚本就得先做一次暂存目录。
        *imagesDir = dir.absolutePath();
        *labelsDir = dir.absolutePath();
    }

    *imagesDir = QDir::cleanPath(*imagesDir);
    *labelsDir = QDir::cleanPath(*labelsDir);

    if (!QDir(*imagesDir).exists()) {
        if (error)
            *error = tr("图片目录不存在：\n%1").arg(QDir::toNativeSeparators(*imagesDir));
        return false;
    }
    return true;
}

QString MainWindow::findClassesFile(const QString &imagesDir,
                                    const QString &labelsDir) const
{
    const QStringList candidates = {
        QDir(labelsDir).absoluteFilePath(QStringLiteral("classes.txt")),
        QDir(labelsDir).absoluteFilePath(QStringLiteral("../classes.txt")),
        QDir(labelsDir).absoluteFilePath(QStringLiteral("../../classes.txt")),
        QDir(imagesDir).absoluteFilePath(QStringLiteral("classes.txt")),
        QDir(imagesDir).absoluteFilePath(QStringLiteral("../classes.txt")),
        QDir(imagesDir).absoluteFilePath(QStringLiteral("../../classes.txt")),
    };

    for (const QString &candidate : candidates) {
        const QFileInfo info(candidate);
        if (info.exists() && info.isFile())
            return QDir::cleanPath(info.absoluteFilePath());
    }
    return QString();
}

QString MainWindow::defaultClassesFile() const
{
    if (!m_labelsDir.isEmpty())
        return QDir::cleanPath(QDir(m_labelsDir).absoluteFilePath(QStringLiteral("../classes.txt")));
    if (!m_imagesDir.isEmpty())
        return QDir::cleanPath(QDir(m_imagesDir).absoluteFilePath(QStringLiteral("classes.txt")));
    return QString();
}

bool MainWindow::openFolderPath(const QString &path)
{
    if (path.isEmpty())
        return false;
    if (!maybeSaveCurrent() || !maybeSaveClasses())
        return false;

    QString imagesDir;
    QString labelsDir;
    QString error;
    if (!resolveDirs(path, &imagesDir, &labelsDir, &error)) {
        QMessageBox::warning(this, tr("打开失败"), error);
        return false;
    }

    const QString classesFile = findClassesFile(imagesDir, labelsDir);
    if (!loadProject(imagesDir, labelsDir, classesFile, &error)) {
        QMessageBox::warning(this, tr("打开失败"), error);
        return false;
    }

    m_lastDir = path;
    m_classPanel->setClassesFile(m_classesFile);
    m_classPanel->setClasses(m_classes,
                             m_classes.isEmpty() ? QString() : m_classes.first());

    // 登记/复用数据集：标注保存时 bbox 要落在 dataset_class 的 class_id 上
    if (AppContext::isDbOpen()) {
        QString dbError;
        const int datasetId = AppContext::ensureDatasetForFolder(m_imagesDir, m_classes, &dbError);
        if (datasetId > 0) {
            showHint(tr("已关联数据集 #%1（%2）").arg(datasetId).arg(AppContext::currentDatasetName()),
                     4000);
        } else if (!dbError.isEmpty()) {
            showHint(tr("数据库关联失败：%1").arg(dbError), 8000);
        }
    }

    if (m_dashboardPage)
        m_dashboardPage->refresh();

    if (m_classes.isEmpty())
        showHint(tr("未找到 classes.txt，请先在右侧添加类别。"), 6000);

    if (!m_images.isEmpty())
        openImage(m_images.first().imagePath);

    updateTitlesAndStatus();
    return true;
}

bool MainWindow::loadClasses(QString *error)
{
    m_classes.clear();
    const QStringList fromFile = readClassesFile(m_classesFile, error);
    if (!fromFile.isEmpty()) {
        m_classes = fromFile;
        return true;
    }
    if (error && !error->isEmpty())
        return false;

    // classes.txt 不存在时不要就此空着 —— 库里 dataset_class 已经是类别的权威源，
    // 直接拿它补上。否则用户明明在数据集页配好了 fresh/rotten，标注页却提示
    // 「未找到 classes.txt，请先在右侧添加类别」，等于让他再手工录一遍。
    if (AppContext::isDbOpen() && AppContext::currentDatasetId() > 0) {
        for (const DatasetClass &c : AppContext::currentClasses())
            m_classes.append(c.name);
    }
    return true;
}

// classes.txt 的解析（一行一个类名，按行序即 class_id）
QStringList MainWindow::readClassesFile(const QString &path, QString *error)
{
    QStringList out;
    if (path.isEmpty())
        return out;

    QFile file(path);
    if (!file.exists())
        return out;
    if (!file.open(QIODevice::ReadOnly)) {
        if (error)
            *error = tr("无法读取 classes.txt：\n%1").arg(file.errorString());
        return out;
    }

    QString text = QString::fromUtf8(file.readAll());
    if (!text.isEmpty() && text.at(0) == QChar(0xFEFF))
        text.remove(0, 1);

    const QStringList lines = text.split(QRegularExpression(QStringLiteral("[\r\n]+")),
                                         Qt::SkipEmptyParts);
    for (const QString &line : lines) {
        const QString name = line.trimmed();
        if (!name.isEmpty())
            out.append(name);
    }
    return out;
}

bool MainWindow::loadProject(const QString &imagesDir, const QString &labelsDir,
                             const QString &classesFile, QString *error)
{
    m_loading = true;
    m_classes.clear();
    m_images.clear();
    m_boxes.clear();
    m_dirty.clear();
    m_currentPath.clear();
    m_currentIndex = -1;
    m_classesDirty = false;

    m_imagesDir = QDir::cleanPath(imagesDir);
    m_labelsDir = QDir::cleanPath(labelsDir);
    m_classesFile = classesFile.isEmpty() ? defaultClassesFile() : QDir::cleanPath(classesFile);

    if (!loadClasses(error)) {
        m_loading = false;
        return false;
    }

    QDirIterator it(m_imagesDir, QDir::Files, QDirIterator::Subdirectories);
    int invalidLines = 0;
    while (it.hasNext()) {
        const QString imagePath = normalizedPath(it.next());
        const QFileInfo imageInfo(imagePath);
        if (!kImageSuffixes.contains(imageInfo.suffix().toLower()))
            continue;

        QImageReader reader(imagePath);
        reader.setAutoTransform(false);
        QSize size = reader.size();
        if (!size.isValid()) {
            QImage image;
            if (!image.load(imagePath))
                continue;
            size = image.size();
        }
        if (size.width() <= 0 || size.height() <= 0)
            continue;

        const QString relPath = QDir(m_imagesDir).relativeFilePath(imagePath);
        QString labelRel = QFileInfo(relPath).path();
        if (labelRel == QStringLiteral("."))
            labelRel.clear();
        else
            labelRel += QLatin1Char('/');
        labelRel += imageInfo.completeBaseName() + QStringLiteral(".txt");
        const QString labelPath = QDir(m_labelsDir).absoluteFilePath(labelRel);
        const bool labelExists = QFileInfo::exists(labelPath);

        int invalidForFile = 0;
        const QVector<AnnotationBox> boxes = readLabelFile(labelPath, size, &invalidForFile);
        invalidLines += invalidForFile;

        ImageRecord record;
        record.imagePath = imagePath;
        record.relPath = relPath;
        record.labelPath = QDir::cleanPath(labelPath);
        record.labelExists = labelExists;
        record.boxCount = boxes.size();
        record.size = size;
        m_images.append(record);
        m_boxes.insert(imagePath, boxes);
    }

    std::sort(m_images.begin(), m_images.end(),
              [](const ImageRecord &a, const ImageRecord &b) {
                  return a.relPath.compare(b.relPath, Qt::CaseInsensitive) < 0;
              });

    if (m_images.isEmpty()) {
        m_loading = false;
        if (error)
            *error = tr("目录中没有支持的图片：\n%1")
                         .arg(QDir::toNativeSeparators(m_imagesDir));
        return false;
    }

    if (invalidLines > 0)
        showHint(tr("有 %1 行标注因 class id/坐标/列数不合法被跳过。").arg(invalidLines), 8000);

    m_loading = false;
    rebuildLists();
    updateTitlesAndStatus();
    return true;
}

QVector<AnnotationBox> MainWindow::readLabelFile(const QString &labelPath,
                                                 const QSize &imageSize,
                                                 int *invalidLines) const
{
    QVector<AnnotationBox> boxes;
    if (invalidLines)
        *invalidLines = 0;

    QFile file(labelPath);
    if (!file.exists() || !file.open(QIODevice::ReadOnly))
        return boxes;

    const QString text = QString::fromUtf8(file.readAll());
    const QStringList lines = text.split(QRegularExpression(QStringLiteral("[\r\n]+")),
                                         Qt::SkipEmptyParts);
    const qreal width = imageSize.width();
    const qreal height = imageSize.height();
    const QRectF imageRect(0, 0, width, height);

    for (const QString &raw : lines) {
        const QString line = raw.trimmed();
        if (line.isEmpty() || line.startsWith(QLatin1Char('#')))
            continue;

        const QStringList parts = line.split(QRegularExpression(QStringLiteral("\\s+")),
                                             Qt::SkipEmptyParts);
        if (parts.size() != 5) {
            if (invalidLines)
                ++(*invalidLines);
            continue;
        }

        bool ok = false;
        const int classId = parts.at(0).toInt(&ok);
        if (!ok || classId < 0 || classId >= m_classes.size()) {
            if (invalidLines)
                ++(*invalidLines);
            continue;
        }

        const double cx = parts.at(1).toDouble(&ok);
        if (!ok) {
            if (invalidLines)
                ++(*invalidLines);
            continue;
        }
        const double cy = parts.at(2).toDouble(&ok);
        if (!ok) {
            if (invalidLines)
                ++(*invalidLines);
            continue;
        }
        const double bw = parts.at(3).toDouble(&ok);
        if (!ok) {
            if (invalidLines)
                ++(*invalidLines);
            continue;
        }
        const double bh = parts.at(4).toDouble(&ok);
        if (!ok) {
            if (invalidLines)
                ++(*invalidLines);
            continue;
        }

        if (!std::isfinite(cx) || !std::isfinite(cy)
            || !std::isfinite(bw) || !std::isfinite(bh)
            || cx < 0.0 || cx > 1.0 || cy < 0.0 || cy > 1.0
            || bw <= 0.0 || bh <= 0.0 || bw > 1.0 || bh > 1.0) {
            if (invalidLines)
                ++(*invalidLines);
            continue;
        }

        QRectF rect((cx - bw / 2.0) * width,
                    (cy - bh / 2.0) * height,
                    bw * width,
                    bh * height);
        rect = rect.intersected(imageRect);
        if (rect.width() < 0.5 || rect.height() < 0.5) {
            if (invalidLines)
                ++(*invalidLines);
            continue;
        }

        AnnotationBox box;
        box.rect = rect;
        box.className = m_classes.at(classId);
        boxes.append(box);
    }
    return boxes;
}

bool MainWindow::writeClassesFile(QString *error)
{
    if (m_classes.isEmpty()) {
        if (error)
            *error = tr("类别列表为空，无法写入 classes.txt。");
        return false;
    }
    if (m_classesFile.isEmpty())
        m_classesFile = defaultClassesFile();
    if (m_classesFile.isEmpty()) {
        if (error)
            *error = tr("无法确定 classes.txt 的输出路径。");
        return false;
    }

    QString text;
    for (const QString &name : m_classes)
        text += name + QLatin1Char('\n');

    if (!writeUtf8File(m_classesFile, text, error))
        return false;

    if (!m_labelsDir.isEmpty()) {
        const QString labelClasses =
            QDir::cleanPath(QDir(m_labelsDir).absoluteFilePath(QStringLiteral("classes.txt")));
        if (labelClasses != QDir::cleanPath(m_classesFile)) {
            if (!writeUtf8File(labelClasses, text, error))
                return false;
        }
    }

    m_classesDirty = false;
    return true;
}

bool MainWindow::writeLabelFile(const ImageRecord &record,
                                const QVector<AnnotationBox> &boxes,
                                QString *error)
{
    if (!record.size.isValid()) {
        if (error)
            *error = tr("图片尺寸无效：%1").arg(QDir::toNativeSeparators(record.imagePath));
        return false;
    }

    const qreal width = record.size.width();
    const qreal height = record.size.height();
    const QRectF imageRect(0, 0, width, height);

    QString text;
    for (const AnnotationBox &box : boxes) {
        const int classId = classIdForName(box.className);
        if (classId < 0)
            continue;

        QRectF rect = box.rect.normalized().intersected(imageRect);
        if (rect.width() < 0.5 || rect.height() < 0.5)
            continue;

        const double cx = qBound(0.0, rect.center().x() / width, 1.0);
        const double cy = qBound(0.0, rect.center().y() / height, 1.0);
        const double bw = qBound(0.0, rect.width() / width, 1.0);
        const double bh = qBound(0.0, rect.height() / height, 1.0);
        if (bw <= 0.0 || bh <= 0.0)
            continue;

        text += QStringLiteral("%1 %2 %3 %4 %5\n")
                    .arg(classId)
                    .arg(cx, 0, 'f', 6)
                    .arg(cy, 0, 'f', 6)
                    .arg(bw, 0, 'f', 6)
                    .arg(bh, 0, 'f', 6);
    }

    return writeUtf8File(record.labelPath, text, error);
}

QVector<BoxItem *> MainWindow::sceneBoxes() const
{
    return m_scene ? m_scene->boxItems() : QVector<BoxItem *>();
}

void MainWindow::syncCurrentSceneToModel()
{
    if (m_currentPath.isEmpty() || m_currentIndex < 0)
        return;

    QVector<AnnotationBox> boxes;
    const QVector<BoxItem *> items = sceneBoxes();
    boxes.reserve(items.size());
    for (BoxItem *item : items) {
        AnnotationBox box;
        box.rect = item->boxRect();
        box.className = item->className();
        boxes.append(box);
    }
    m_boxes.insert(m_currentPath, boxes);
}

bool MainWindow::saveCurrentInternal(QString *error)
{
    if (m_currentPath.isEmpty() || m_currentIndex < 0) {
        if (error)
            *error = tr("当前没有打开图片。");
        return false;
    }

    syncCurrentSceneToModel();

    if (!m_classes.isEmpty() || m_classesDirty) {
        if (!writeClassesFile(error))
            return false;
    }

    ImageRecord &record = m_images[m_currentIndex];
    const QVector<AnnotationBox> boxes = m_boxes.value(m_currentPath);
    if (!writeLabelFile(record, boxes, error))
        return false;

    // 同步入库：txt 是交换格式，bbox 表是权威源。库出问题只提示，不阻断标注。
    if (AppContext::isDbOpen()) {
        const int seconds = m_imageOpenedAt.isValid()
                                ? static_cast<int>(m_imageOpenedAt.secsTo(QDateTime::currentDateTime()))
                                : 0;
        QString dbError;
        if (!AppContext::saveAnnotations(record.imagePath, record.relPath, record.size,
                                         boxes, qMax(0, seconds), &dbError)) {
            showHint(tr("已写 txt，但入库失败：%1").arg(dbError), 8000);
        }
    }

    record.labelExists = true;
    record.boxCount = boxes.size();
    m_dirty.remove(m_currentPath);
    m_classesDirty = false;

    rebuildLists();
    updateTitlesAndStatus();
    showHint(tr("已保存：%1").arg(QFileInfo(m_currentPath).fileName()), 3000);
    return true;
}

void MainWindow::saveCurrent()
{
    QString error;
    if (!saveCurrentInternal(&error)) {
        if (!error.isEmpty())
            QMessageBox::warning(this, tr("保存失败"), error);
        return;
    }
    updateTitlesAndStatus();
}

bool MainWindow::exportAllInternal(QString *error)
{
    if (m_images.isEmpty()) {
        if (error)
            *error = tr("没有可导出的图片。");
        return false;
    }

    syncCurrentSceneToModel();

    if (!writeClassesFile(error))
        return false;

    for (ImageRecord &record : m_images) {
        const QVector<AnnotationBox> boxes = m_boxes.value(record.imagePath);
        const bool shouldWrite = !boxes.isEmpty()
                                 || record.labelExists
                                 || m_dirty.contains(record.imagePath);
        if (!shouldWrite)
            continue;

        if (!writeLabelFile(record, boxes, error))
            return false;

        record.labelExists = true;
        record.boxCount = boxes.size();
    }

    m_dirty.clear();
    m_classesDirty = false;

    rebuildLists();
    updateTitlesAndStatus();
    return true;
}

void MainWindow::exportAll()
{
    if (m_images.isEmpty()) {
        QMessageBox::information(this, tr("导出"), tr("请先打开图片目录。"));
        return;
    }

    const bool hasExisting = std::any_of(
        m_images.cbegin(), m_images.cend(),
        [](const ImageRecord &record) { return record.labelExists; });

    if (hasExisting) {
        const auto ret = QMessageBox::question(
            this, tr("导出全部标注"),
            tr("将覆盖 labels 目录中已有的 .txt，并写入 classes.txt：\n%1\n\n继续？")
                .arg(QDir::toNativeSeparators(m_labelsDir)),
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
        if (ret != QMessageBox::Yes)
            return;
    }

    QApplication::setOverrideCursor(Qt::WaitCursor);
    QString error;
    const bool ok = exportAllInternal(&error);
    QApplication::restoreOverrideCursor();

    if (!ok) {
        QMessageBox::warning(this, tr("导出失败"), error);
        return;
    }
    showHint(tr("已导出 %1 张图的标注。").arg(m_images.size()), 5000);
}

bool MainWindow::isCurrentDirty() const
{
    return !m_currentPath.isEmpty() && m_dirty.contains(m_currentPath);
}

bool MainWindow::maybeSaveCurrent()
{
    if (!isCurrentDirty())
        return true;

    const auto ret = QMessageBox::warning(
        this, tr("未保存的标注"),
        tr("当前图片的标注有修改，是否保存？\n%1")
            .arg(QFileInfo(m_currentPath).fileName()),
        QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel,
        QMessageBox::Save);

    if (ret == QMessageBox::Cancel)
        return false;
    if (ret == QMessageBox::Discard) {
        m_dirty.remove(m_currentPath);
        return true;
    }

    QString error;
    if (!saveCurrentInternal(&error)) {
        QMessageBox::warning(this, tr("保存失败"), error);
        return false;
    }
    return true;
}

bool MainWindow::maybeSaveClasses()
{
    if (!m_classesDirty)
        return true;

    const auto ret = QMessageBox::warning(
        this, tr("未保存的类别列表"),
        tr("classes.txt 有修改，是否保存？"),
        QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel,
        QMessageBox::Save);

    if (ret == QMessageBox::Cancel)
        return false;
    if (ret == QMessageBox::Discard) {
        m_classesDirty = false;
        return true;
    }

    QString error;
    if (!writeClassesFile(&error)) {
        QMessageBox::warning(this, tr("保存失败"), error);
        return false;
    }
    return true;
}

void MainWindow::rebuildLists()
{
    if (!m_unannotatedList || !m_annotatedList)
        return;

    m_updatingLists = true;
    {
        const QSignalBlocker block1(m_unannotatedList);
        const QSignalBlocker block2(m_annotatedList);
        m_unannotatedList->clear();
        m_annotatedList->clear();

        for (const ImageRecord &record : m_images) {
            // 列表里带上框数和类别：类别是"粘着保留"的，光看文件名看不出这张
            // 到底标成了 fresh 还是 rotten，一眼能扫出来才不会整批判错。
            const QVector<AnnotationBox> boxes = m_boxes.value(record.imagePath);
            QStringList classNames;
            for (const AnnotationBox &box : boxes) {
                if (!box.className.isEmpty() && !classNames.contains(box.className))
                    classNames.append(box.className);
            }
            QString suffix = record.boxCount > 0
                                 ? QStringLiteral("  [%1]").arg(record.boxCount)
                                 : QString();
            if (!classNames.isEmpty())
                suffix += QLatin1Char(' ') + classNames.join(QLatin1Char('+'));
            const QString dirty = m_dirty.contains(record.imagePath)
                                      ? QStringLiteral(" *")
                                      : QString();
            auto *item = new QListWidgetItem(
                QFileInfo(record.imagePath).fileName() + suffix + dirty);
            item->setData(Qt::UserRole, record.imagePath);
            item->setToolTip(QDir::toNativeSeparators(record.imagePath));
            if (record.labelExists)
                m_annotatedList->addItem(item);
            else
                m_unannotatedList->addItem(item);
        }

        m_unannotatedTitle->setText(tr("未标注 (%1)").arg(m_images.size() - m_annotatedList->count()));
        m_annotatedTitle->setText(tr("已标注 (%1)").arg(m_annotatedList->count()));

        if (!m_currentPath.isEmpty()) {
            QListWidget *target = nullptr;
            for (const ImageRecord &record : m_images) {
                if (record.imagePath == m_currentPath) {
                    target = record.labelExists ? m_annotatedList : m_unannotatedList;
                    break;
                }
            }
            if (target) {
                for (int i = 0; i < target->count(); ++i) {
                    if (target->item(i)->data(Qt::UserRole).toString() == m_currentPath) {
                        target->setCurrentItem(target->item(i));
                        break;
                    }
                }
            }
        }
    }
    m_updatingLists = false;
    updateTitlesAndStatus();
}

void MainWindow::updateTitlesAndStatus()
{
    int annotated = 0;
    for (const ImageRecord &record : m_images) {
        if (record.labelExists)
            ++annotated;
    }

    if (m_images.isEmpty()) {
        m_statusLabel->setText(tr("未打开目录"));
    } else {
        m_statusLabel->setText(
            tr("已加载 %1 张  |  已标注 %2  |  未标注 %3  |  当前框 %4")
                .arg(m_images.size())
                .arg(annotated)
                .arg(m_images.size() - annotated)
                .arg(m_scene ? m_scene->boxCount() : 0));
    }

    if (!m_currentPath.isEmpty()) {
        const QString star = isCurrentDirty() || m_classesDirty ? QStringLiteral(" *") : QString();
        setWindowTitle(tr("%1%2 - 果蔬新鲜度检测").arg(QFileInfo(m_currentPath).fileName(), star));
    } else {
        setWindowTitle(tr("果蔬新鲜度检测 - 标注 / 训练 / 量化 / 推理 / 统计"));
    }

    updateActions();
}

void MainWindow::updateActions()
{
    const bool hasProject = !m_images.isEmpty();
    const bool hasCurrent = !m_currentPath.isEmpty();
    if (m_saveAction)
        m_saveAction->setEnabled(hasCurrent);
    if (m_exportAction)
        m_exportAction->setEnabled(hasProject);
    if (m_clearAction)
        m_clearAction->setEnabled(hasCurrent);
    if (m_deleteAction)
        m_deleteAction->setEnabled(hasCurrent && m_scene && !m_scene->selectedItems().isEmpty());
}

void MainWindow::updateCurrentItem()
{
    if (m_currentPath.isEmpty())
        return;

    const int count = m_scene ? m_scene->boxCount() : 0;
    const QString suffix = count > 0 ? QStringLiteral("  [%1]").arg(count) : QString();
    const QString dirty = isCurrentDirty() ? QStringLiteral(" *") : QString();

    for (QListWidget *list : {m_unannotatedList, m_annotatedList}) {
        if (!list)
            continue;
        for (int i = 0; i < list->count(); ++i) {
            QListWidgetItem *item = list->item(i);
            if (item->data(Qt::UserRole).toString() == m_currentPath) {
                item->setText(QFileInfo(m_currentPath).fileName() + suffix + dirty);
                return;
            }
        }
    }
}

QString MainWindow::findImageByPath(const QString &path) const
{
    for (const ImageRecord &record : m_images) {
        if (record.imagePath == path)
            return record.imagePath;
    }
    return QString();
}

void MainWindow::openImage(const QString &path)
{
    const auto it = std::find_if(
        m_images.cbegin(), m_images.cend(),
        [&path](const ImageRecord &record) { return record.imagePath == path; });
    if (it == m_images.cend())
        return;
    const int index = static_cast<int>(std::distance(m_images.cbegin(), it));

    QImageReader reader(path);
    reader.setAutoTransform(false);
    QImage image = reader.read();
    if (image.isNull()) {
        QMessageBox::warning(this, tr("打开图片失败"),
                             tr("无法读取图片：\n%1\n%2")
                                 .arg(QDir::toNativeSeparators(path), reader.errorString()));
        return;
    }

    m_loading = true;
    m_currentPath = path;
    m_currentIndex = index;
    m_imageOpenedAt = QDateTime::currentDateTime();
    m_scene->setImage(QPixmap::fromImage(image));
    m_scene->setDrawMode(m_drawAction && m_drawAction->isChecked());
    m_scene->setCurrentClass(m_classPanel->currentClass(),
                             m_classPanel->currentIndex());

    const QVector<AnnotationBox> boxes = m_boxes.value(path);
    for (const AnnotationBox &box : boxes) {
        BoxItem *item = m_scene->addBox(box.rect, box.className,
                                        classIdForName(box.className));
        connect(item, &BoxItem::boxChanged, this, [this](BoxItem *) {
            markCurrentDirty();
            updateCurrentItem();
            updateTitlesAndStatus();
        });
    }
    m_scene->clearSelection();
    m_loading = false;

    // 类别跟着图片走。以前是"上一张选了什么，下一张就还是什么"——粘着保留，
    // 连续标同一组时省事，但苹果标完接着标秋葵就会整批错类，而且要等到
    // 存盘后翻列表才看得出来。
    const QString inferred = inferClassForImage(path);
    if (inferred.isEmpty()) {
        // 猜不出来（自定义类别、文件名不带类别名）就维持原样，别乱改
        m_scene->setCurrentClass(m_classPanel->currentClass(),
                                 m_classPanel->currentIndex());
    } else if (inferred != m_classPanel->currentClass()) {
        m_classPanel->selectClass(inferred);   // 会走 classActivated，画布同步
    } else {
        m_scene->setCurrentClass(inferred, m_classPanel->currentIndex());
    }

    QTimer::singleShot(0, m_view, &CanvasView::fitToWindow);
    updateCurrentItem();
    updateTitlesAndStatus();
    m_view->setFocus();
}

void MainWindow::onUnannotatedClicked(QListWidgetItem *item)
{
    if (m_updatingLists || !item)
        return;
    const QString path = item->data(Qt::UserRole).toString();
    if (path == m_currentPath)
        return;
    if (maybeSaveCurrent())
        openImage(path);
}

void MainWindow::onAnnotatedClicked(QListWidgetItem *item)
{
    if (m_updatingLists || !item)
        return;
    const QString path = item->data(Qt::UserRole).toString();
    if (path == m_currentPath)
        return;
    if (maybeSaveCurrent())
        openImage(path);
}

void MainWindow::onClassActivated(const QString &name, int id)
{
    if (!m_scene)
        return;
    m_scene->setCurrentClass(name, id);
    showHint(tr("当前类别：%1 (id=%2)").arg(name).arg(id), 2500);
}

void MainWindow::onBoxCreated(BoxItem *box)
{
    if (!box)
        return;
    box->setClassId(classIdForName(box->className()));
    connect(box, &BoxItem::boxChanged, this, [this](BoxItem *) {
        markCurrentDirty();
        updateCurrentItem();
        updateTitlesAndStatus();
    });
    markCurrentDirty();
    updateCurrentItem();
    updateTitlesAndStatus();
}

void MainWindow::onBoxesChanged()
{
    markCurrentDirty();
    updateCurrentItem();
    updateTitlesAndStatus();
}

void MainWindow::onSelectionChanged()
{
    updateActions();
    if (!m_selectionLabel || !m_scene)
        return;
    const int count = m_scene->selectedItems().size();
    m_selectionLabel->setText(count == 0 ? tr("未选中框")
                                         : tr("已选中 %1 个").arg(count));
}

void MainWindow::onSelectionInfo(const QString &info)
{
    if (m_selectionLabel)
        m_selectionLabel->setText(info);
}

void MainWindow::onViewMousePos(const QPointF &pos)
{
    if (m_posLabel)
        m_posLabel->setText(tr("x: %1  y: %2").arg(qRound(pos.x())).arg(qRound(pos.y())));
}

void MainWindow::onZoomChanged(int percent)
{
    if (m_zoomLabel)
        m_zoomLabel->setText(QStringLiteral("%1%").arg(percent));
}

void MainWindow::onDrawModeToggled(bool draw)
{
    if (!m_scene || !m_view)
        return;
    m_scene->setDrawMode(draw);
    m_view->setDrawCursor(draw);
    showHint(draw ? tr("绘制模式：左键拖拽画框")
                  : tr("选择模式：点框/拖框/拖角缩放"),
             2500);
}

void MainWindow::markCurrentDirty()
{
    if (m_loading || m_currentPath.isEmpty())
        return;
    if (m_dirty.contains(m_currentPath))
        return;
    m_dirty.insert(m_currentPath);
    updateTitlesAndStatus();
}

void MainWindow::showHint(const QString &text, int timeoutMs)
{
    if (!m_hintLabel)
        return;
    m_hintLabel->setText(text);
    m_hintLabel->setToolTip(text);
    if (timeoutMs > 0) {
        QTimer::singleShot(timeoutMs, this, [this, text]() {
            if (m_hintLabel && m_hintLabel->text() == text)
                m_hintLabel->clear();
        });
    }
}

void MainWindow::deleteSelected()
{
    if (!m_scene)
        return;
    if (m_scene->selectedItems().isEmpty()) {
        showHint(tr("没有选中的框。"), 2500);
        return;
    }
    m_scene->deleteSelectedBoxes();
    markCurrentDirty();
    updateCurrentItem();
    updateTitlesAndStatus();
}

void MainWindow::clearCurrent()
{
    if (!m_currentPath.isEmpty() && m_scene && m_scene->boxCount() > 0) {
        const auto ret = QMessageBox::question(
            this, tr("清空当前框"),
            tr("确定删除当前图片上的全部框吗？保存后才会写入文件。"),
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
        if (ret != QMessageBox::Yes)
            return;
    }
    if (m_scene)
        m_scene->clearBoxes();
    markCurrentDirty();
    updateCurrentItem();
    updateTitlesAndStatus();
}

void MainWindow::autoBoxCurrent()
{
    if (m_currentPath.isEmpty() || !m_scene) {
        statusBar()->showMessage(tr("请先打开一张图片"), 4000);
        return;
    }

    const QString cls = m_scene->currentClass();
    if (cls.isEmpty()) {
        statusBar()->showMessage(
            tr("请先在右侧类别面板选一个类别（自动打框只管位置，类别由你决定）"), 6000);
        return;
    }

    const QImage image(m_currentPath);
    if (image.isNull()) {
        QMessageBox::warning(this, tr("自动打框"),
                             tr("读不出这张图片：\n%1").arg(m_currentPath));
        return;
    }

    const QRectF box = AutoBoxer::detect(image);
    if (box.isEmpty()) {
        statusBar()->showMessage(
            tr("自动打框：没找到明确的内容区域（整幅都是主体？），请手动画框"), 6000);
        return;
    }

    if (m_scene->boxCount() > 0) {
        const auto ret = QMessageBox::question(
            this, tr("自动打框"),
            tr("当前图已有 %1 个框，自动打框会替换掉它们。继续？")
                .arg(m_scene->boxCount()),
            QMessageBox::Yes | QMessageBox::No, QMessageBox::Yes);
        if (ret != QMessageBox::Yes)
            return;
        m_scene->clearBoxes();
    }

    // 生成后立刻选中：选中态才画四角手柄，也才能直接拉着改大小。
    // 不选中的话，用户看到的只是一个画好的框，想收一点边无从下手。
    if (BoxItem *created = m_scene->addBox(box, cls, classIdForName(cls)))
        m_scene->selectBox(created);
    onBoxesChanged();

    const qreal areaRatio = box.width() * box.height()
                            / (static_cast<qreal>(image.width()) * image.height());
    statusBar()->showMessage(
        tr("自动打框：已生成 1 个 %1 框，占画面 %2%，按 Ctrl+S 保存")
            .arg(cls)
            .arg(QString::number(areaRatio * 100.0, 'f', 0)),
        6000);
}

// 这张图该用哪个类别？
//   1. 已经有框 —— 以框上标的类别为准（你手工改过的类别比文件名可信）
//   2. 没有框 —— 从文件名里找类别名：apple_fresh_0001 -> fresh
// 两种情况都失败就返回空串，界面保持原样，不硬猜。
QString MainWindow::inferClassForImage(const QString &path) const
{
    const QVector<AnnotationBox> boxes = m_boxes.value(path);
    if (!boxes.isEmpty()) {
        QHash<QString, int> votes;
        for (const AnnotationBox &b : boxes) {
            if (!b.className.isEmpty())
                ++votes[b.className];
        }
        QString best;
        int bestCount = 0;
        for (auto it = votes.cbegin(); it != votes.cend(); ++it) {
            if (it.value() > bestCount) {
                best = it.key();
                bestCount = it.value();
            }
        }
        if (!best.isEmpty())
            return best;
    }

    const QString stem = QFileInfo(path).completeBaseName().toLower();
    const QStringList tokens = stem.split(
        QRegularExpression(QStringLiteral("[^a-z0-9]+")), Qt::SkipEmptyParts);
    for (const QString &cls : m_classes) {
        if (!cls.isEmpty() && tokens.contains(cls.toLower()))
            return cls;
    }
    return QString();
}

int MainWindow::classIdForName(const QString &name) const
{
    return m_classes.indexOf(name);
}
QString MainWindow::classNameForId(int id) const
{
    if (id < 0 || id >= m_classes.size())
        return QString();
    return m_classes.at(id);
}

void MainWindow::refreshSceneClassIds()
{
    if (!m_scene)
        return;
    for (BoxItem *item : m_scene->boxItems())
        item->setClassId(classIdForName(item->className()));
}

int MainWindow::countBoxesUsingClass(const QString &name) const
{
    int count = 0;
    for (auto it = m_boxes.cbegin(); it != m_boxes.cend(); ++it) {
        for (const AnnotationBox &box : it.value()) {
            if (box.className == name)
                ++count;
        }
    }
    return count;
}

void MainWindow::applyClassToBoxes(BoxItem *box, const QString &name)
{
    if (!box)
        return;
    box->setClassName(name);
    box->setClassId(classIdForName(name));
}

void MainWindow::addClass()
{
    bool ok = false;
    QString name = QInputDialog::getText(
        this, tr("添加类别"), tr("类别名（顺序即 YOLO id）："),
        QLineEdit::Normal, QString(), &ok);
    if (!ok)
        return;
    name = name.trimmed();
    if (name.isEmpty())
        return;
    if (name.contains(QLatin1Char('\n')) || name.contains(QLatin1Char('\r'))) {
        QMessageBox::warning(this, tr("添加类别"), tr("类别名不能包含换行。"));
        return;
    }
    if (m_classes.contains(name)) {
        QMessageBox::warning(this, tr("添加类别"), tr("类别已存在：%1").arg(name));
        return;
    }

    m_classes.append(name);
    m_classesDirty = true;
    m_classPanel->setClasses(m_classes, name);
    showHint(tr("已添加类别 %1 (id=%2)，保存后写入 classes.txt")
                 .arg(name)
                 .arg(m_classes.size() - 1),
             4000);
    updateTitlesAndStatus();
}

void MainWindow::deleteClass()
{
    const QString name = m_classPanel->currentClass();
    if (name.isEmpty()) {
        QMessageBox::information(this, tr("删除类别"), tr("当前没有类别。"));
        return;
    }

    syncCurrentSceneToModel();
    const int used = countBoxesUsingClass(name);
    const int index = m_classes.indexOf(name);
    if (index < 0)
        return;

    if (m_classes.size() == 1) {
        QMessageBox::warning(this, tr("删除类别"),
                             tr("至少保留一个类别。请先添加新类别，再删除当前类别。"));
        return;
    }

    QString fallback;
    if (used > 0) {
        fallback = m_classes.at((index + 1) % m_classes.size());
        if (fallback == name)
            fallback.clear();
        if (fallback.isEmpty()) {
            QMessageBox::warning(this, tr("删除类别"), tr("没有可替换的类别，无法删除。"));
            return;
        }
    }

    const QString prompt = used > 0
        ? tr("类别“%1”被 %2 个框使用。\n删除后这些框将改为“%3”，并重新导出全部标注。\n\n继续？")
              .arg(name).arg(used).arg(fallback)
        : tr("删除类别“%1”？\n其后的类别 id 会前移，并重新导出全部标注。\n\n继续？")
              .arg(name);

    if (QMessageBox::question(this, tr("删除类别"), prompt,
                              QMessageBox::Yes | QMessageBox::No,
                              QMessageBox::No) != QMessageBox::Yes) {
        return;
    }

    m_classes.removeAt(index);

    if (used > 0) {
        for (auto it = m_boxes.begin(); it != m_boxes.end(); ++it) {
            for (AnnotationBox &box : it.value()) {
                if (box.className == name)
                    box.className = fallback;
            }
        }
        for (BoxItem *box : sceneBoxes()) {
            if (box->className() == name)
                applyClassToBoxes(box, fallback);
        }
    }

    m_classesDirty = true;
    m_classPanel->setClasses(m_classes,
                             fallback.isEmpty() && !m_classes.isEmpty()
                                 ? m_classes.first()
                                 : fallback);
    refreshSceneClassIds();

    for (const ImageRecord &record : m_images) {
        if (!m_boxes.value(record.imagePath).isEmpty())
            m_dirty.insert(record.imagePath);
    }

    if (!m_classes.isEmpty()) {
        QApplication::setOverrideCursor(Qt::WaitCursor);
        QString error;
        const bool ok = exportAllInternal(&error);
        QApplication::restoreOverrideCursor();
        if (!ok) {
            QMessageBox::warning(this, tr("重新导出失败"),
                                 tr("类别已删除，但标注重新导出失败：\n%1").arg(error));
        }
    } else {
        m_dirty.clear();
    }

    updateCurrentItem();
    updateTitlesAndStatus();
}

void MainWindow::applyClassToSelected()
{
    const QString name = m_classPanel->currentClass();
    if (name.isEmpty()) {
        QMessageBox::information(this, tr("应用类别"), tr("请先选择一个类别。"));
        return;
    }
    if (!m_scene)
        return;

    int changed = 0;
    for (BoxItem *box : sceneBoxes()) {
        if (!box->isSelected())
            continue;
        applyClassToBoxes(box, name);
        ++changed;
    }
    if (changed == 0) {
        QMessageBox::information(this, tr("应用类别"),
                                 tr("请先在画布中选中一个或多个框。"));
        return;
    }
    markCurrentDirty();
    updateCurrentItem();
    updateTitlesAndStatus();
    showHint(tr("已把 %1 个框改为类别 %2").arg(changed).arg(name), 3000);
}

void MainWindow::switchToTrainingTab()
{
    if (m_tabs && m_trainPage)
        m_tabs->setCurrentWidget(m_trainPage);
}

void MainWindow::switchToQuantizeTab()
{
    if (m_tabs && m_quantizePage)
        m_tabs->setCurrentWidget(m_quantizePage);
}

void MainWindow::switchToInferTab()
{
    if (m_tabs && m_inferPage)
        m_tabs->setCurrentWidget(m_inferPage);
}

void MainWindow::switchToDashboardTab()
{
    if (m_tabs && m_dashboardPage)
        m_tabs->setCurrentWidget(m_dashboardPage);
}

void MainWindow::switchToStatsTab()
{
    if (m_tabs && m_resultsPage)
        m_tabs->setCurrentWidget(m_resultsPage);
}

void MainWindow::switchToTab(int index)
{
    if (!m_tabs || index < 0 || index >= m_tabs->count())
        return;
    m_tabs->setCurrentIndex(index);
}

void MainWindow::onTabChanged(int index)
{
    QWidget *page = m_tabs ? m_tabs->widget(index) : nullptr;
    if (!page)
        return;
    if (page == m_dashboardPage && m_dashboardPage)
        m_dashboardPage->refresh();
    else if (page == m_resultsPage && m_resultsPage)
        m_resultsPage->refresh();
    else if (page == m_datasetPage && m_datasetPage)
        m_datasetPage->refresh();
}

bool MainWindow::reloadProject()
{
    if (m_imagesDir.isEmpty())
        return false;
    const QString dir = m_imagesDir;
    m_currentPath.clear();      // 强制重新打开，避免旧索引指向已换的数据集
    m_currentIndex = -1;
    return openFolderPath(dir);
}

void MainWindow::closeEvent(QCloseEvent *event)
{
    if (!maybeSaveCurrent() || !maybeSaveClasses()) {
        event->ignore();
        return;
    }
    // 关闭窗口前杀掉训练/量化子进程（含 dataloader 孙进程），避免残留 python.exe
    if (m_trainPage)
        m_trainPage->shutdown();
    if (m_quantizePage)
        m_quantizePage->shutdown();
    if (m_inferPage)
        m_inferPage->shutdown();
    event->accept();
}

QString MainWindow::diagnostics() const
{
    int annotated = 0;
    for (const ImageRecord &record : m_images) {
        if (record.labelExists)
            ++annotated;
    }

    QStringList lines;
    lines << QStringLiteral("images_dir=%1").arg(QDir::toNativeSeparators(m_imagesDir));
    lines << QStringLiteral("labels_dir=%1").arg(QDir::toNativeSeparators(m_labelsDir));
    lines << QStringLiteral("classes_file=%1").arg(QDir::toNativeSeparators(m_classesFile));
    lines << QStringLiteral("images=%1").arg(m_images.size());
    lines << QStringLiteral("classes=%1").arg(m_classes.size());
    lines << QStringLiteral("annotated=%1").arg(annotated);
    lines << QStringLiteral("unannotated=%1").arg(m_images.size() - annotated);
    lines << QStringLiteral("current=%1").arg(m_currentPath);
    lines << QStringLiteral("current_boxes=%1").arg(m_scene ? m_scene->boxCount() : 0);
    lines << QStringLiteral("class_names=%1").arg(m_classes.join(QStringLiteral("|")));
    return lines.join(QLatin1Char('\n'));
}

bool MainWindow::runSelfTest(QString *report, QString *error)
{
    if (m_images.isEmpty() || m_currentPath.isEmpty() || !m_scene) {
        if (error)
            *error = tr("自测需要先打开一个图片目录。");
        return false;
    }
    if (m_classes.isEmpty()) {
        if (error)
            *error = tr("自测需要至少一个类别。");
        return false;
    }

    const int classId = m_classes.size() > 9 ? 9 : 0;
    const QString className = m_classes.at(classId);
    const QRectF imageRect = m_scene->sceneRect();

    m_scene->clearBoxes();
    auto addTestBox = [&](qreal x, qreal y, qreal w, qreal h) {
        const QRectF rect(imageRect.left() + x * imageRect.width(),
                          imageRect.top() + y * imageRect.height(),
                          w * imageRect.width(),
                          h * imageRect.height());
        BoxItem *item = m_scene->addBox(rect, className, classId);
        item->setSelected(false);
    };
    addTestBox(0.10, 0.15, 0.18, 0.22);
    addTestBox(0.40, 0.20, 0.16, 0.25);
    addTestBox(0.62, 0.58, 0.20, 0.18);
    m_dirty.insert(m_currentPath);

    if (!saveCurrentInternal(error))
        return false;

    if (report) {
        *report = QStringLiteral("image=%1\nlabel=%2\nclasses=%3\nclass_id=%4\nclass_name=%5\nboxes=%6")
                      .arg(QDir::toNativeSeparators(m_currentPath))
                      .arg(QDir::toNativeSeparators(m_images.at(m_currentIndex).labelPath))
                      .arg(QDir::toNativeSeparators(m_classesFile))
                      .arg(classId)
                      .arg(className)
                      .arg(3);
    }
    return true;
}

// 类别跟随自测：依次切到前 count 张图，看面板与画布的当前类别是否等于这张图
// "该有"的类别。这不是走 UI 的点击路径，但它覆盖了 openImage 里真正改类别那段。
bool MainWindow::runClassFollowTest(int count, QString *report, QString *error)
{
    if (m_images.isEmpty() || !m_scene) {
        if (error)
            *error = tr("自测需要先打开一个图片目录。");
        return false;
    }
    if (m_classes.isEmpty()) {
        if (error)
            *error = tr("自测需要至少一个类别。");
        return false;
    }

    QStringList lines;
    int mismatch = 0;
    const int n = qMin(count, m_images.size());
    for (int i = 0; i < n; ++i) {
        const QString path = m_images.at(i).imagePath;
        openImage(path);

        const QString expect = inferClassForImage(path);
        const QString panel = m_classPanel->currentClass();
        const QString canvas = m_scene->currentClass();
        const bool ok = expect.isEmpty() || (panel == expect && canvas == expect);
        if (!ok)
            ++mismatch;

        lines << QStringLiteral("%1  expect=%2  panel=%3  canvas=%4  %5")
                     .arg(QFileInfo(path).fileName())
                     .arg(expect.isEmpty() ? QStringLiteral("(不猜)") : expect)
                     .arg(panel.isEmpty() ? QStringLiteral("(空)") : panel)
                     .arg(canvas.isEmpty() ? QStringLiteral("(空)") : canvas)
                     .arg(ok ? QStringLiteral("OK") : QStringLiteral("MISMATCH"));
    }

    if (report)
        *report = lines.join(QLatin1Char('\n'));
    if (mismatch > 0 && error)
        *error = tr("%1/%2 张类别不符").arg(mismatch).arg(n);
    return mismatch == 0;
}
