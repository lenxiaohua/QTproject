// ============================================================================
//  main.cpp —— 果蔬新鲜度检测桌面应用（Qt Widgets）
//
//  和上一版 food_freshness/qt_app 的入口相比，只多了三件事：
//    1. 启动时打开 SQLite（失败不致命：界面照常能用，只是统计页为空）
//    2. --db 可以临时指定库文件，方便答辩时用一份预置数据的库
//    3. --smoke-test 逐页截图后退出，没有 Qt 交互也能验证界面能建起来
// ============================================================================

#include "AppConfig.h"
#include "AppContext.h"
#include "MainWindow.h"

#include <QApplication>
#include <QCommandLineOption>
#include <QCommandLineParser>
#include <QDebug>
#include <QDir>
#include <QFont>
#include <QTimer>

int main(int argc, char *argv[])
{
#if QT_VERSION < QT_VERSION_CHECK(6, 0, 0)
    QCoreApplication::setAttribute(Qt::AA_EnableHighDpiScaling);
    QCoreApplication::setAttribute(Qt::AA_UseHighDpiPixmaps);
#endif

    QApplication app(argc, argv);

    // Windows 下显式指定中文字体，避免个别环境中文显示成方框
    QFont uiFont(QStringLiteral("Microsoft YaHei"));
    uiFont.setPointSize(9);
    app.setFont(uiFont);

    QCoreApplication::setApplicationName(QStringLiteral("FruitFreshnessDetector"));
    QCoreApplication::setApplicationVersion(QStringLiteral("0.3.0"));
    QCoreApplication::setOrganizationName(QStringLiteral("QTproject"));

    QCommandLineParser parser;
    parser.setApplicationDescription(
        QStringLiteral("果蔬新鲜度检测：数据集 / 标注 / 训练 / 量化 / C++ 推理 / 统计"));
    parser.addHelpOption();
    parser.addVersionOption();

    QCommandLineOption dbOption(
        {QStringLiteral("d"), QStringLiteral("db")},
        QStringLiteral("指定 SQLite 数据库文件（默认取 config.ini 的 paths/database）"),
        QStringLiteral("file"));
    parser.addOption(dbOption);

    QCommandLineOption openOption(
        {QStringLiteral("o"), QStringLiteral("open")},
        QStringLiteral("启动时直接打开图片目录"), QStringLiteral("dir"));
    parser.addOption(openOption);

    QCommandLineOption smokeOption(
        QStringLiteral("smoke-test"),
        QStringLiteral("无界面冒烟测试：逐页截图后退出，日志写到 app/docs/smoke.log"));
    parser.addOption(smokeOption);

    parser.process(app);

    if (parser.isSet(dbOption))
        AppConfig::setValue(QStringLiteral("paths/database"), parser.value(dbOption));

    // 数据库打不开不是致命错误：标注/推理只走文件也能用，只是统计页没有数据。
    QString dbError;
    if (!AppContext::openDatabase(&dbError)) {
        qWarning().noquote() << QStringLiteral("[数据库] %1").arg(dbError);
        qWarning().noquote() << QStringLiteral("[数据库] 界面继续可用，统计页将为空。");
    } else {
        qInfo().noquote() << QStringLiteral("[数据库] %1")
                                 .arg(QDir::toNativeSeparators(AppConfig::databasePath()));
    }

    MainWindow window;
    window.show();

    bool opened = true;
    if (parser.isSet(openOption))
        opened = window.openFolderPath(parser.value(openOption));

    if (parser.isSet(smokeOption)) {
        const QString docsDir = QDir(AppConfig::projectRoot()).absoluteFilePath(
            QStringLiteral("app/docs"));
        QDir().mkpath(docsDir);

        auto shot = [&window, docsDir](const QString &name) {
            window.grab().save(QDir(docsDir).absoluteFilePath(name));
        };

        QTimer::singleShot(900, &window, [&window, &shot, &opened]() {
            shot(QStringLiteral("ui_home.png"));
            window.switchToDashboardTab();
            Q_UNUSED(opened)
        });
        QTimer::singleShot(1400, &window, [&window, &shot]() {
            shot(QStringLiteral("ui_dashboard.png"));
            window.switchToStatsTab();
        });
        QTimer::singleShot(1900, &window, [&window, &shot]() {
            shot(QStringLiteral("ui_stats.png"));
            if (window.inferPage())
                window.switchToInferTab();
        });
        QTimer::singleShot(2400, &window, [&window, &shot]() {
            shot(QStringLiteral("ui_infer.png"));
            QCoreApplication::quit();
        });
    }

    return app.exec();
}
