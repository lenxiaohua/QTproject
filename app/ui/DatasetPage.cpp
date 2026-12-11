#include "DatasetPage.h"

#include "AppConfig.h"
#include "AppContext.h"
#include "CatalogRepo.h"
#include "Db.h"
#include "ImageRepo.h"
#include "StatRepo.h"

#include <QApplication>
#include <QDateTime>
#include <QDir>
#include <QDirIterator>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QImageReader>
#include <QInputDialog>
#include <QItemSelectionModel>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QProcess>
#include <QProcessEnvironment>
#include <QProgressDialog>
#include <QPushButton>
#include <QSet>
#include <QSplitter>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QTime>
#include <QVBoxLayout>

#include <algorithm>

namespace {

const QSet<QString> kImageSuffixes = {
    QStringLiteral("jpg"), QStringLiteral("jpeg"), QStringLiteral("png"),
    QStringLiteral("bmp"), QStringLiteral("webp"), QStringLiteral("tif"),
    QStringLiteral("tiff")
};

QString slashes(const QString &path)
{
    QString p = path;
    p.replace(QLatin1Char('\\'), QLatin1Char('/'));
    return p;
}

} // namespace

DatasetPage::DatasetPage(QWidget *parent)
    : QWidget(parent)
{
    buildUi();
}

DatasetPage::~DatasetPage()
{
    shutdown();
}

void DatasetPage::buildUi()
{
    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(8, 8, 8, 8);
    root->setSpacing(6);

    auto *buttons = new QHBoxLayout();
    auto *registerButton = new QPushButton(tr("登记目录…"), this);
    auto *importButton = new QPushButton(tr("导入图片到库"), this);
    auto *openButton = new QPushButton(tr("打开到标注页"), this);
    auto *currentButton = new QPushButton(tr("设为当前数据集"), this);
    auto *exportButton = new QPushButton(tr("导出 YOLO txt"), this);
    m_splitButton = new QPushButton(tr("切分并生成 data.yaml"), this);
    auto *refreshButton = new QPushButton(tr("刷新"), this);

    buttons->addWidget(registerButton);
    buttons->addWidget(importButton);
    buttons->addWidget(openButton);
    buttons->addWidget(currentButton);
    buttons->addWidget(exportButton);
    buttons->addWidget(m_splitButton);
    buttons->addStretch(1);
    buttons->addWidget(refreshButton);
    root->addLayout(buttons);

    connect(registerButton, &QPushButton::clicked, this, &DatasetPage::registerFolder);
    connect(importButton, &QPushButton::clicked, this, &DatasetPage::importImages);
    connect(openButton, &QPushButton::clicked, this, &DatasetPage::openInAnnotator);
    connect(currentButton, &QPushButton::clicked, this, &DatasetPage::setAsCurrent);
    connect(exportButton, &QPushButton::clicked, this, &DatasetPage::exportLabels);
    connect(m_splitButton, &QPushButton::clicked, this, &DatasetPage::splitDataset);
    connect(refreshButton, &QPushButton::clicked, this, &DatasetPage::refresh);

    m_status = new QLabel(tr("数据库未连接"), this);
    root->addWidget(m_status);

    auto *splitter = new QSplitter(Qt::Horizontal, this);

    m_table = new QTableWidget(splitter);
    m_table->setColumnCount(7);
    m_table->setHorizontalHeaderLabels({tr("ID"), tr("名称"), tr("状态"), tr("图片"),
                                        tr("已标注"), tr("类别"), tr("根目录")});
    m_table->horizontalHeader()->setStretchLastSection(true);
    m_table->verticalHeader()->setVisible(false);
    m_table->setSelectionBehavior(QAbstractItemView::SelectRows);
    m_table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    connect(m_table, &QTableWidget::itemSelectionChanged, this, &DatasetPage::loadClasses);
    connect(m_table, &QTableWidget::cellDoubleClicked, this, [this](int, int) {
        openInAnnotator();
    });

    auto *classPanel = new QWidget(splitter);
    auto *classLayout = new QVBoxLayout(classPanel);
    classLayout->setContentsMargins(0, 0, 0, 0);
    classLayout->addWidget(new QLabel(tr("类别（顺序即 YOLO class id）"), classPanel));
    m_classList = new QListWidget(classPanel);
    classLayout->addWidget(m_classList, 1);
    auto *addClassButton = new QPushButton(tr("添加类别…"), classPanel);
    classLayout->addWidget(addClassButton);
    connect(addClassButton, &QPushButton::clicked, this, &DatasetPage::addClass);

    splitter->addWidget(m_table);
    splitter->addWidget(classPanel);
    splitter->setStretchFactor(0, 3);
    splitter->setStretchFactor(1, 1);
    root->addWidget(splitter, 2);

    m_log = new QPlainTextEdit(this);
    m_log->setReadOnly(true);
    m_log->setMaximumBlockCount(3000);
    m_log->setMaximumHeight(180);
    root->addWidget(m_log, 1);
}

void DatasetPage::appendLog(const QString &text, bool error)
{
    if (!m_log)
        return;
    const QString stamp = QTime::currentTime().toString(QStringLiteral("HH:mm:ss"));
    if (error)
        m_log->appendHtml(QStringLiteral("<span style='color:#c0392b'>[%1] %2</span>")
                              .arg(stamp, text.toHtmlEscaped()));
    else
        m_log->appendPlainText(QStringLiteral("[%1] %2").arg(stamp, text));
}

void DatasetPage::refresh()
{
    if (!AppContext::isDbOpen()) {
        m_status->setText(tr("数据库未打开：检查 config.ini 的 [paths] database"));
        return;
    }

    const QVector<Dataset> list = CatalogRepo::datasets();
    m_table->setRowCount(list.size());
    for (int i = 0; i < list.size(); ++i) {
        const Dataset &d = list.at(i);
        m_table->setItem(i, 0, new QTableWidgetItem(QString::number(d.id)));
        m_table->setItem(i, 1, new QTableWidgetItem(d.name));
        m_table->setItem(i, 2, new QTableWidgetItem(d.status));
        m_table->setItem(i, 3, new QTableWidgetItem(QString::number(d.imageCount)));
        m_table->setItem(i, 4, new QTableWidgetItem(QString::number(d.labeledCount)));
        m_table->setItem(i, 5, new QTableWidgetItem(QString::number(d.nc)));
        m_table->setItem(i, 6, new QTableWidgetItem(QDir::toNativeSeparators(d.rootPath)));
        m_table->item(i, 0)->setData(Qt::UserRole, d.id);
    }
    m_table->resizeColumnsToContents();

    // 选中行决定右侧类别列表，而 refresh 只是把数据填进表格、并不会自动选中。
    // 不补这一步，列表永远是空的（selectedDatasetId() 返回 -1，loadClasses 直接返回）。
    // 优先选「当前数据集」，找不到就选第一行。
    if (list.isEmpty()) {
        m_table->clearSelection();
    } else if (m_table->selectionModel()->selectedRows().isEmpty()) {
        int row = 0;
        const int current = AppContext::currentDatasetId();
        for (int i = 0; i < list.size(); ++i) {
            if (list.at(i).id == current) {
                row = i;
                break;
            }
        }
        m_table->selectRow(row);
    }

    m_status->setText(tr("共 %1 个数据集；当前数据集 #%2")
                          .arg(list.size())
                          .arg(AppContext::currentDatasetId()));
    loadClasses();
}

int DatasetPage::selectedDatasetId() const
{
    const auto rows = m_table->selectionModel()
                          ? m_table->selectionModel()->selectedRows()
                          : QModelIndexList();
    if (rows.isEmpty())
        return -1;
    const int row = rows.first().row();
    return m_table->item(row, 0) ? m_table->item(row, 0)->data(Qt::UserRole).toInt() : -1;
}

QString DatasetPage::selectedRootPath() const
{
    const int id = selectedDatasetId();
    if (id < 0)
        return QString();
    const auto ds = CatalogRepo::datasetById(id);
    return ds ? ds->rootPath : QString();
}

void DatasetPage::loadClasses()
{
    if (!m_classList)
        return;
    m_classList->clear();
    const int id = selectedDatasetId();
    if (id < 0)
        return;
    const auto ds = CatalogRepo::datasetById(id);
    m_classList->addItem(tr("—— %1 ——").arg(ds ? ds->name : QString()));
    for (const DatasetClass &c : CatalogRepo::classes(id)) {
        m_classList->addItem(QStringLiteral("%1 : %2").arg(c.classId).arg(c.name));
    }
}

void DatasetPage::registerFolder()
{
    if (!AppContext::isDbOpen()) {
        QMessageBox::warning(this, tr("数据库未打开"), tr("请先检查 config.ini 与数据库路径。"));
        return;
    }
    const QString dir = QFileDialog::getExistingDirectory(
        this, tr("选择数据集图片目录"), AppConfig::projectRoot());
    if (dir.isEmpty())
        return;

    QString error;
    const int id = AppContext::ensureDatasetForFolder(dir, QStringList(), &error);
    if (id < 0) {
        QMessageBox::warning(this, tr("登记失败"), error);
        return;
    }
    appendLog(tr("已登记 #%1：%2").arg(id).arg(QDir::toNativeSeparators(dir)));
    refresh();
}

void DatasetPage::addClass()
{
    const int id = selectedDatasetId();
    if (id < 0) {
        QMessageBox::information(this, tr("添加类别"), tr("请先选中一个数据集。"));
        return;
    }
    bool ok = false;
    const QString name = QInputDialog::getText(this, tr("添加类别"),
                                               tr("类别名（新类别追加到末尾）："),
                                               QLineEdit::Normal, QString(), &ok)
                             .trimmed();
    if (!ok || name.isEmpty())
        return;

    for (const DatasetClass &c : CatalogRepo::classes(id)) {
        if (c.name == name) {
            QMessageBox::warning(this, tr("添加类别"), tr("类别已存在：%1").arg(name));
            return;
        }
    }
    DatasetClass c;
    c.datasetId = id;
    c.classId = -1;          // 自动取 MAX+1
    c.name = name;
    if (CatalogRepo::addClass(c) > 0) {
        CatalogRepo::refreshCounters(id);
        appendLog(tr("已添加类别 %1").arg(name));
        refresh();
    } else {
        QMessageBox::warning(this, tr("添加失败"), Db::instance().lastError());
    }
}

void DatasetPage::setAsCurrent()
{
    const int id = selectedDatasetId();
    if (id < 0)
        return;
    AppContext::setCurrentDataset(id);
    m_status->setText(tr("当前数据集已切换为 #%1").arg(id));
}

void DatasetPage::openInAnnotator()
{
    const QString root = selectedRootPath();
    if (root.isEmpty()) {
        QMessageBox::information(this, tr("打开标注"), tr("请先选中一个数据集。"));
        return;
    }
    if (!QDir(root).exists()) {
        QMessageBox::warning(this, tr("目录不存在"), QDir::toNativeSeparators(root));
        return;
    }
    AppContext::setCurrentDataset(selectedDatasetId());
    emit requestOpenDataset(root);
}

void DatasetPage::importImages()
{
    const int id = selectedDatasetId();
    if (id < 0) {
        QMessageBox::information(this, tr("导入图片"), tr("请先选中一个数据集。"));
        return;
    }
    const QString root = selectedRootPath();
    QStringList files;
    QDirIterator it(root, QDir::Files, QDirIterator::Subdirectories);
    while (it.hasNext()) {
        const QString path = it.next();
        if (kImageSuffixes.contains(QFileInfo(path).suffix().toLower()))
            files << path;
    }
    std::sort(files.begin(), files.end());
    if (files.isEmpty()) {
        QMessageBox::information(this, tr("导入图片"), tr("目录里没有支持的图片。"));
        return;
    }

    QProgressDialog progress(tr("正在登记图片…"), tr("取消"), 0, files.size(), this);
    progress.setWindowModality(Qt::WindowModal);
    progress.setMinimumDuration(0);

    ImportBatch batch;
    batch.datasetId = id;
    batch.uploaderId = AppContext::currentUserId();
    batch.sourceDir = root;
    batch.scannedCount = files.size();
    const int batchId = CatalogRepo::beginImport(batch);

    int imported = 0;
    int dup = 0;
    int cancelled = 0;

    // 分块提交：6000 张塞进一个事务，进度条每 50 张 processEvents() 一次，
    // 而 processEvents 会把重入事件放进来（用户又点了一次「导入」就嵌套事务了），
    // 而且整段写锁一直不放。改成每 200 张一个事务：取消能及时生效，锁也只占很短。
    const int kChunk = 200;
    for (int base = 0; base < files.size() && cancelled == 0; base += kChunk) {
        const int end = qMin(base + kChunk, static_cast<int>(files.size()));
        const bool ok = Db::instance().transaction([&]() {
            for (int i = base; i < end; ++i) {
                const QString path = files.at(i);
                const QFileInfo info(path);

                Image img;
                img.datasetId = id;
                img.importBatchId = batchId;
                img.uploaderId = AppContext::currentUserId();
                img.fileName = info.fileName();
                img.filePath = QDir(root).relativeFilePath(path);
                img.fileSize = info.size();

                QImageReader reader(path);
                const QSize size = reader.size();
                if (size.isValid()) {
                    img.width = size.width();
                    img.height = size.height();
                }
                const int newId = ImageRepo::insert(img);
                if (newId > 0)
                    ++imported;
                else
                    ++dup;
            }
            return true;
        });
        if (!ok) {
            appendLog(tr("导入事务失败：%1").arg(Db::instance().lastError()));
            break;
        }
        progress.setValue(end);
        QApplication::processEvents();
        if (progress.wasCanceled())
            cancelled = 1;
    }

    progress.setValue(files.size());
    if (batchId > 0)
        CatalogRepo::finishImport(batchId, imported, dup,
                                  QStringLiteral("由数据集页导入"), cancelled == 0);
    CatalogRepo::refreshCounters(id);

    appendLog(tr("导入完成：新增 %1，重复/失败 %2%3")
                  .arg(imported).arg(dup)
                  .arg(cancelled ? tr("（已取消）") : QString()));
    refresh();
}

void DatasetPage::exportLabels()
{
    const int id = selectedDatasetId();
    const QString root = selectedRootPath();
    if (id < 0 || root.isEmpty()) {
        QMessageBox::information(this, tr("导出标注"), tr("请先选中一个数据集。"));
        return;
    }
    QString error;
    if (ImageRepo::exportYoloLabels(id, root, &error))
        appendLog(tr("已把 bbox 表导出为 YOLO txt：%1").arg(QDir::toNativeSeparators(root)));
    else
        appendLog(tr("导出失败：%1").arg(error), true);
}

void DatasetPage::splitDataset()
{
    const int id = selectedDatasetId();
    const QString root = selectedRootPath();
    if (id < 0 || root.isEmpty()) {
        QMessageBox::information(this, tr("生成 data.yaml"), tr("请先选中一个数据集。"));
        return;
    }

    const QString python = AppConfig::pythonInterpreter();
    if (python.isEmpty() || !QFileInfo::exists(python)) {
        QMessageBox::warning(this, tr("缺少 Python"),
                             tr("请先在 config.ini 配置 [python] interpreter。"));
        return;
    }

    const QString script = slashes(QDir(AppConfig::scriptsDir()).absoluteFilePath(
        QStringLiteral("split_dataset.py")));
    if (!QFileInfo::exists(script)) {
        QMessageBox::critical(this, tr("脚本缺失"), QDir::toNativeSeparators(script));
        return;
    }

    const auto ds = CatalogRepo::datasetById(id);
    const QString outDir = slashes(QDir(AppConfig::dataDir())
                                       .absoluteFilePath(ds ? ds->name : QStringLiteral("dataset")));

    QStringList args;
    args << QStringLiteral("-u") << script;
    args << QStringLiteral("--source") << slashes(root);
    args << QStringLiteral("--out") << outDir;
    args << QStringLiteral("--val") << QStringLiteral("0.2");
    args << QStringLiteral("--names");
    for (const DatasetClass &c : CatalogRepo::classes(id))
        args << c.name;
    args << QStringLiteral("--force");

    if (m_process) {
        m_process->deleteLater();
        m_process = nullptr;
    }
    m_buffer.clear();
    m_pendingDatasetId = id;

    m_process = new QProcess(this);
    m_process->setProcessChannelMode(QProcess::MergedChannels);
    m_process->setWorkingDirectory(AppConfig::projectRoot());
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert(QStringLiteral("PYTHONIOENCODING"), QStringLiteral("utf-8"));
    env.insert(QStringLiteral("PYTHONUTF8"), QStringLiteral("1"));
    m_process->setProcessEnvironment(env);

    connect(m_process, &QProcess::readyReadStandardOutput, this, [this]() {
        m_buffer.append(m_process->readAllStandardOutput());
        int idx = 0;
        while ((idx = m_buffer.indexOf('\n')) >= 0) {
            QByteArray line = m_buffer.left(idx);
            m_buffer.remove(0, idx + 1);
            if (line.endsWith('\r'))
                line.chop(1);
            const QString text = QString::fromUtf8(line).trimmed();
            if (!text.isEmpty())
                appendLog(text);
        }
    });

    connect(m_process, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, [this](int exitCode, QProcess::ExitStatus status) {
                m_splitButton->setEnabled(true);
                const bool ok = status == QProcess::NormalExit && exitCode == 0;
                if (!ok) {
                    appendLog(tr("切分失败，退出码 %1").arg(exitCode), true);
                    return;
                }
                const auto ds = CatalogRepo::datasetById(m_pendingDatasetId);
                const QString outDir = slashes(QDir(AppConfig::dataDir())
                                                   .absoluteFilePath(ds ? ds->name
                                                                        : QStringLiteral("dataset")));
                const QString yamlPath = QDir(outDir).absoluteFilePath(QStringLiteral("data.yaml"));
                if (QFileInfo::exists(yamlPath)) {
                    AppConfig::setDatasetYaml(yamlPath);
                    appendLog(tr("切分完成，data.yaml：%1").arg(QDir::toNativeSeparators(yamlPath)));
                    emit datasetSplit(yamlPath);
                } else {
                    appendLog(tr("切分结束但没找到 data.yaml"), true);
                }
            });

    m_splitButton->setEnabled(false);
    appendLog(tr("开始切分：\"%1\" %2")
                  .arg(QDir::toNativeSeparators(python), args.join(QLatin1Char(' '))));
    m_process->start(python, args);
}

void DatasetPage::shutdown()
{
    if (m_process && m_process->state() != QProcess::NotRunning) {
        m_process->kill();
        m_process->waitForFinished(2000);
    }
}
