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
#include "AutoBoxer.h"
#include "BoxItem.h"
#include "CanvasScene.h"
#include "CanvasView.h"
#include "MainWindow.h"
#include "OrtDetector.h"

#include <QApplication>
#include <QCommandLineOption>
#include <QCommandLineParser>
#include <QDebug>
#include <QDir>
#include <QFont>
#include <QFileInfo>
#include <QFontDatabase>
#include <QGraphicsScene>
#include <QImage>
#include <QMouseEvent>
#include <cstdio>
#include <cstdlib>
#include <QTimer>

// 显式登记一款中文字体。
// 正常情况下 Windows 平台插件会自己从系统字体库挑字体，但无界面运行时
// （QT_QPA_PLATFORM=offscreen，比如 CI 里跑 --smoke-test 截图）Qt 会退回到
// 内置字体，中文全部变成方框 —— 截图看着像功能坏了，其实只是没字体。
// 这里主动加载一次系统里的中文字体，有就用，没有就只告警，不影响启动。
static QString installChineseFont()
{
    const QStringList candidates = {
        QStringLiteral("C:/Windows/Fonts/msyh.ttc"),    // 微软雅黑
        QStringLiteral("C:/Windows/Fonts/deng.ttf"),    // 等线
        QStringLiteral("C:/Windows/Fonts/simhei.ttf"),  // 黑体
        QStringLiteral("C:/Windows/Fonts/simsun.ttc"),  // 宋体
    };
    for (const QString &path : candidates) {
        if (!QFileInfo::exists(path))
            continue;
        const int id = QFontDatabase::addApplicationFont(path);
        if (id < 0)
            continue;
        const QStringList families = QFontDatabase::applicationFontFamilies(id);
        if (!families.isEmpty())
            return families.first();
    }
    return QString();
}

int main(int argc, char *argv[])
{
#if QT_VERSION < QT_VERSION_CHECK(6, 0, 0)
    QCoreApplication::setAttribute(Qt::AA_EnableHighDpiScaling);
    QCoreApplication::setAttribute(Qt::AA_UseHighDpiPixmaps);
#endif

    QApplication app(argc, argv);

    // 字体选择顺序：系统里能加载的中文字体 > 家族名 "Microsoft YaHei" > Qt 默认
    const QString family = installChineseFont();
    QFont uiFont(family.isEmpty() ? QStringLiteral("Microsoft YaHei") : family);
    uiFont.setPointSize(9);
    app.setFont(uiFont);
    if (family.isEmpty())
        qWarning().noquote() << QStringLiteral("[字体] 没找到中文字体，界面可能显示为方框");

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

    // 下面两个是「让 C++ 自己证明自己能用」的开关。
    // 平时用不到，但没有它们，标注入库和 ORT 推理这两条链路就只能靠手点验证。
    QCommandLineOption selfTestOption(
        QStringLiteral("self-test"),
        QStringLiteral("标注链路自测：给当前首图写 3 个框并存 txt + 入库，打印结果后退出"));
    parser.addOption(selfTestOption);

    QCommandLineOption inferTestOption(
        QStringLiteral("infer-test"),
        QStringLiteral("推理链路自测：用 C++ 推理器跑一张图，打印检出结果后退出"),
        QStringLiteral("image"));
    parser.addOption(inferTestOption);

    QCommandLineOption modelOption(
        QStringLiteral("model"),
        QStringLiteral("--infer-test 使用的 onnx（默认 work/deploy/best.onnx）"),
        QStringLiteral("file"));
    parser.addOption(modelOption);

    QCommandLineOption autoBoxTestOption(
        QStringLiteral("autobox-test"),
        QStringLiteral("自动打框自测：对一张图跑前景分割，打印像素框与面积占比后退出"),
        QStringLiteral("image"));
    parser.addOption(autoBoxTestOption);

    QCommandLineOption autoBoxUiOption(
        QStringLiteral("autobox-ui"),
        QStringLiteral("自动打框界面自测：打开目录、点一次「自动打框」、截图后退出"));
    parser.addOption(autoBoxUiOption);

    QCommandLineOption dragTestOption(
        QStringLiteral("drag-test"),
        QStringLiteral("框交互自测：给当前首图放一个框，模拟鼠标拖动与拉角，打印前后坐标后退出"));
    parser.addOption(dragTestOption);

    QCommandLineOption classTestOption(
        QStringLiteral("class-test"),
        QStringLiteral("类别跟随自测：依次切前 N 张图，报告推断类别与面板/画布是否一致"),
        QStringLiteral("count"));
    parser.addOption(classTestOption);

    parser.process(app);

    // 用 setOverride 而不是 setValue：--db 是一次性参数，写回 config.ini 的话
    // 下次不带宽参数启动就会去打开那个（可能早就删掉的）临时库
    if (parser.isSet(dbOption))
        AppConfig::setOverride(QStringLiteral("paths/database"), parser.value(dbOption));

    // ---- 自动打框自测：把 C++ 前景分割的结果打出来，方便和 tools/auto_box.py 对照 ----
    if (parser.isSet(autoBoxTestOption)) {
        const QString imagePath = parser.value(autoBoxTestOption);
        const QImage image(imagePath);
        if (image.isNull()) {
            qCritical().noquote() << QStringLiteral("[打框自测] 读不了图片：") << imagePath;
            return 3;
        }
        const QRectF box = AutoBoxer::detect(image);
        if (box.isEmpty()) {
            qInfo().noquote() << QStringLiteral("[打框自测] %1：没找到内容区域").arg(imagePath);
            return 4;
        }
        const qreal area = box.width() * box.height()
                           / (static_cast<qreal>(image.width()) * image.height());
        qInfo().noquote()
            << QStringLiteral("[打框自测] %1\n  图片 %2x%3\n  "
                              "像素框 x=%4 y=%5 w=%6 h=%7\n  "
                              "YOLO 归一化 xc=%8 yc=%9 bw=%10 bh=%11  面积占比=%12")
                   .arg(imagePath)
                   .arg(image.width()).arg(image.height())
                   .arg(box.x(), 0, 'f', 1).arg(box.y(), 0, 'f', 1)
                   .arg(box.width(), 0, 'f', 1).arg(box.height(), 0, 'f', 1)
                   .arg(box.center().x() / image.width(), 0, 'f', 6)
                   .arg(box.center().y() / image.height(), 0, 'f', 6)
                   .arg(box.width() / image.width(), 0, 'f', 6)
                   .arg(box.height() / image.height(), 0, 'f', 6)
                   .arg(area, 0, 'f', 4);
        return 0;
    }

    // ---- 推理自测：不需要窗口，直接把 OrtDetector 跑起来 ----
    // 这条路径（letterbox / RGB-CHW / 输出布局 / NMS）在拿到 Qt 之前一次都没执行过，
    // 有了这个开关就能在命令行里验证，不用靠界面上点「开始推理」猜。
    if (parser.isSet(inferTestOption)) {
        QCoreApplication::setApplicationName(QStringLiteral("FruitFreshnessDetector"));

        QString modelPath = parser.value(modelOption);
        if (modelPath.isEmpty())
            modelPath = QDir(AppConfig::deployDir()).absoluteFilePath(QStringLiteral("best.onnx"));
        const QString imagePath = parser.value(inferTestOption);

        QImage image(imagePath);
        if (image.isNull()) {
            qCritical().noquote() << QStringLiteral("[推理自测] 读不了图片：") << imagePath;
            return 3;
        }

        OrtDetector detector;
        QString error;
        if (!detector.load(modelPath, 640, 4, &error)) {
            qCritical().noquote() << QStringLiteral("[推理自测] 加载模型失败：") << error;
            return 2;
        }

        const QVector<OrtDetection> dets = detector.detect(image, 0.25f, 0.45f, &error);
        if (!error.isEmpty()) {
            qCritical().noquote() << QStringLiteral("[推理自测] 推理失败：") << error;
            return 4;
        }

        qInfo().noquote() << QStringLiteral("[推理自测] 模型：") << modelPath;
        qInfo().noquote() << QStringLiteral("[推理自测] 图片：") << imagePath
                          << QStringLiteral("%1x%2").arg(image.width()).arg(image.height());
        qInfo().noquote() << QStringLiteral("[推理自测] 模型类别数：") << detector.classCount()
                          << QStringLiteral("耗时：") << detector.lastInferenceMs()
                          << QStringLiteral("ms 检出：") << dets.size();
        float best = 0.0f;
        for (const OrtDetection &d : dets) {
            best = qMax(best, d.conf);
            qInfo().noquote() << QStringLiteral("  class=%1 conf=%2 box=(%3,%4 %5x%6)")
                                     .arg(d.classId)
                                     .arg(double(d.conf), 0, 'f', 4)
                                     .arg(d.box.x(), 0, 'f', 1)
                                     .arg(d.box.y(), 0, 'f', 1)
                                     .arg(d.box.width(), 0, 'f', 1)
                                     .arg(d.box.height(), 0, 'f', 1);
        }
        qInfo().noquote() << QStringLiteral("[推理自测] 最高置信度：")
                          << QString::number(double(best), 'f', 4);
        return 0;
    }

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

    // 恢复上次会话放在 show() 之后、事件循环开始时执行：
    // 画布自适应窗口需要真实的视口尺寸，构造函数里做会算出错误缩放。
    // 已经用 --open 指定了目录时 restoreLastSession() 会自动跳过（m_imagesDir 非空）
    QTimer::singleShot(0, &window, [&window]() { window.restoreLastSession(); });

    if (parser.isSet(selfTestOption)) {
        // 等恢复会话把图打开、类别就位后再自测，所以排到恢复之后
        QTimer::singleShot(50, &window, [&window]() {
            QString report;
            QString error;
            if (!window.runSelfTest(&report, &error)) {
                qCritical().noquote() << QStringLiteral("[标注自测] 失败：") << error;
                QCoreApplication::exit(5);
                return;
            }
            qInfo().noquote() << QStringLiteral("[标注自测] 通过");
            for (const QString &line : report.split(QLatin1Char('\n'), Qt::SkipEmptyParts))
                qInfo().noquote() << QStringLiteral("  ") + line;
            QCoreApplication::quit();
        });
    }

    if (parser.isSet(openOption))
        window.openFolderPath(parser.value(openOption));

    // ---- 类别跟随自测：切图时右侧面板有没有跟着图片走 ----
    if (parser.isSet(classTestOption)) {
        const int count = parser.value(classTestOption).toInt();
        QTimer::singleShot(100, &window, [&window, count]() {
            QString report;
            QString error;
            const bool ok = window.runClassFollowTest(count > 0 ? count : 8, &report,
                                                      &error);
            qInfo().noquote() << (ok ? QStringLiteral("[类别跟随自测] 全部一致")
                                     : QStringLiteral("[类别跟随自测] 有不一致"));
            for (const QString &line : report.split(QLatin1Char('\n'), Qt::SkipEmptyParts))
                qInfo().noquote() << QStringLiteral("  ") + line;
            if (!ok)
                qCritical().noquote() << QStringLiteral("[类别跟随自测]") << error;
            std::fflush(nullptr);
            std::exit(ok ? 0 : 7);
        });
    }

    // ---- 自动打框的界面自测：真正走一遍按钮那条路 ----
    // 单元级别的算法验证有 --autobox-test，但"能编过 ≠ 点得动"是这个项目
    // 反复出现的坑（选中类别、事件循环时机、画布重绘都可能让按钮变成摆设），
    // 所以这里直接调到 private slot，再截图存档。
    if (parser.isSet(autoBoxUiOption)) {
        auto *once = new QTimer(&window);
        QObject::connect(once, &QTimer::timeout, [&window, once]() {
            once->stop();
            window.switchToTab(2);
            QMetaObject::invokeMethod(&window, "autoBoxCurrent", Qt::DirectConnection);
            QTimer::singleShot(600, &window, [&window]() {
                const QString dir = QDir(AppConfig::projectRoot())
                                        .absoluteFilePath(QStringLiteral("app/docs"));
                QDir().mkpath(dir);
                const QString path = dir + QStringLiteral("/autobox_ui.png");
                const bool ok = window.grab().toImage().save(path, "PNG");
                qInfo().noquote() << QStringLiteral("[打框界面自测]")
                                  << (ok ? QStringLiteral("已截图")
                                         : QStringLiteral("截图失败"))
                                  << path;
                // 这里不能走 QCoreApplication::quit()：autoBoxCurrent 会把当前图
                // 标脏，退出流程里又有别的东西在等事件循环，实测 quit() 直接不返回
                // （进程挂住，只能 kill）。自测路径本来就只关心截图有没有出来，
                // 直接结束进程最干脆。
                std::fflush(nullptr);
                std::exit(ok ? 0 : 5);
            });
        });
        once->start(900);
    }

    // ---- 框交互自测：拖动 / 拉角到底能不能用 ----
    // "能编过 ≠ 点得动" 在这个项目里出过太多次。这里用真的 QMouseEvent 打给
    // viewport，走完 QGraphicsView → QGraphicsScene → BoxItem 整条分发链，
    // 打印拖前拖后的坐标。故意不贴边放框，否则 clamp 会把位移吃掉、看不出效果。
    if (parser.isSet(dragTestOption)) {
        auto *once = new QTimer(&window);
        QObject::connect(once, &QTimer::timeout, [&window, once]() {
            once->stop();
            window.switchToTab(2);

            auto *view = window.findChild<CanvasView *>();
            auto *scene = view ? qobject_cast<CanvasScene *>(view->scene()) : nullptr;
            if (!view || !scene || scene->imageSize().isEmpty()) {
                qCritical().noquote() << QStringLiteral("[框交互自测] 画布没准备好");
                std::fflush(nullptr);
                std::exit(6);
            }
            view->setFocus();
            view->viewport()->setFocus();

            const QSize img = scene->imageSize();
            const QRectF probe(img.width() * 0.25, img.height() * 0.25,
                               img.width() * 0.30, img.height() * 0.30);
            scene->clearBoxes();
            BoxItem *box = scene->addBox(probe, QStringLiteral("fresh"), 0);
            scene->clearSelection();

            auto toViewport = [view](const QPointF &scenePos) {
                return view->viewport()->mapFrom(view, view->mapFromScene(scenePos));
            };
            auto sendMouse = [view](QEvent::Type type, const QPoint &pos,
                                    Qt::MouseButton button, Qt::MouseButtons buttons) {
                QMouseEvent ev(type, QPointF(pos),
                               QPointF(view->viewport()->mapToGlobal(pos)),
                               button, buttons, Qt::NoModifier);
                QApplication::sendEvent(view->viewport(), &ev);
            };
            auto drag = [&](const QPoint &from, const QPoint &to) {
                sendMouse(QEvent::MouseButtonPress, from, Qt::LeftButton, Qt::LeftButton);
                for (int i = 1; i <= 4; ++i) {
                    const QPoint mid(from.x() + (to.x() - from.x()) * i / 4,
                                     from.y() + (to.y() - from.y()) * i / 4);
                    sendMouse(QEvent::MouseMove, mid, Qt::NoButton, Qt::LeftButton);
                }
                sendMouse(QEvent::MouseButtonRelease, to, Qt::LeftButton, Qt::NoButton);
            };
            auto report = [box](const char *what, const QRectF &r) {
                qInfo().noquote()
                    << QStringLiteral("[框交互自测] %1 rect=%2,%3 %4x%5")
                           .arg(QLatin1String(what))
                           .arg(r.x(), 0, 'f', 1).arg(r.y(), 0, 'f', 1)
                           .arg(r.width(), 0, 'f', 1).arg(r.height(), 0, 'f', 1);
                Q_UNUSED(box)
            };

            const QRectF before = box->boxRect();
            report("起始", before);

            // 1) 拖框内部：应该整体平移
            const QPoint center = toViewport(before.center());
            drag(center, center + QPoint(40, 30));
            report("拖内部后", box->boxRect());

            // 2) 未选中时拉右下角
            box->setBoxRect(before);
            scene->clearSelection();
            const QPoint corner = toViewport(box->boxRect().bottomRight());
            drag(corner, corner + QPoint(-40, -40));
            report("未选中拉右下角后", box->boxRect());

            // 3) 选中后拉右下角
            box->setBoxRect(before);
            scene->selectBox(box);
            const QPoint corner2 = toViewport(box->boxRect().bottomRight());
            drag(corner2, corner2 + QPoint(-40, -40));
            report("选中拉右下角后", box->boxRect());

            // 4) 自动打框生成之后，框必须已经是选中态 —— 有手柄才改得动
            scene->clearBoxes();
            QMetaObject::invokeMethod(&window, "autoBoxCurrent", Qt::DirectConnection);
            const QVector<BoxItem *> created = scene->boxItems();
            qInfo().noquote()
                << QStringLiteral("[框交互自测] 自动打框后 框数=%1 选中=%2")
                       .arg(created.size())
                       .arg(created.isEmpty()
                                ? QStringLiteral("无框")
                                : (created.first()->isSelected() ? QStringLiteral("是")
                                                                 : QStringLiteral("否")));

            window.grab().toImage().save(
                QDir(AppConfig::projectRoot())
                    .absoluteFilePath(QStringLiteral("work/_drag.png")),
                "PNG");

            std::fflush(nullptr);
            std::exit(0);
        });
        once->start(1200);
    }

    if (parser.isSet(smokeOption)) {
        // 冒烟测试：切一遍七个标签，每页存一张图，然后退出。
        //
        // 两个刻意写法：
        //  1. 截图目录每次触发时现算，不捕获 QString 跨事件循环 —— 早期版本捕获了
        //     docsDir，结果字符串在事件循环里被覆盖成野指针数据，一张都存不下来。
        //  2. 文件名用 const char* 常量数组，同样是为了不持有 QString。
        static const char *kPages[] = {"ui_1_home.png",     "ui_2_dataset.png",
                                       "ui_3_annotate.png", "ui_4_train.png",
                                       "ui_5_quantize.png", "ui_6_infer.png",
                                       "ui_7_results.png"};

        auto shot = [&window](const char *name) {
            const QString dir = QDir(AppConfig::projectRoot())
                                    .absoluteFilePath(QStringLiteral("app/docs"));
            QDir().mkpath(dir);
            const QString path = dir + QLatin1Char('/') + QLatin1String(name);
            const QImage img = window.grab().toImage();
            if (!img.save(path, "PNG"))
                qWarning().noquote() << QStringLiteral("[冒烟测试] 截图失败:") << path;
            else
                qInfo().noquote() << QStringLiteral("[冒烟测试] 已保存") << path;
        };

        // tabIndex 是 main() 栈上的局部变量，事件循环期间一直有效
        int tabIndex = 0;
        const int totalPages = int(sizeof(kPages) / sizeof(kPages[0]));
        // 注意：必须挂到 window 上（或堆上），写成栈上的 QTimer 会在 if 块结束时
        // 就被析构 —— 事件循环里没有定时器，既不截图也永远不退出，表现为程序卡死。
        auto *timer = new QTimer(&window);
        QObject::connect(timer, &QTimer::timeout, [&]() {
            if (tabIndex >= totalPages) {
                timer->stop();
                QCoreApplication::quit();
                return;
            }
            window.switchToTab(tabIndex);
            shot(kPages[tabIndex]);
            ++tabIndex;
        });
        timer->start(600);
    }

    return app.exec();
}
