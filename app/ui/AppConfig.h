// ============================================================================
//  AppConfig.h —— app/config.ini 的唯一入口
//
//  约定：Python 解释器、数据库文件、脚本目录都从配置文件读，代码里不硬编码
//  任何盘符。这样换机器（或交给老师）只需要改 config.ini 一行。
//
//  配置文件定位顺序：
//    1. 环境变量 QTPROJECT_CONFIG
//    2. 可执行文件同目录的 config.ini（发布形态）
//    3. <项目根>/app/config.ini（开发形态）
//
//  项目根定位顺序：
//    1. 环境变量 QTPROJECT_ROOT
//    2. 编译期宏 QTPROJECT_ROOT（CMake 注入）
//    3. 从 exe 向上最多 6 层，找同时有 app/db/schema.sql 的目录
// ============================================================================

#pragma once

#include <QString>

class AppConfig
{
public:
    static QString configFilePath();
    static QString projectRoot();

    static QString pythonInterpreter();
    static void setPythonInterpreter(const QString &path);

    static QString scriptsDir();       // tools/
    static QString modelsDir();        // work/models
    static QString runsDir();          // work/runs
    static QString deployDir();        // work/deploy
    static QString databasePath();     // work/qtproject.db
    static QString datasetYaml();      // work/data/data.yaml
    static void setDatasetYaml(const QString &path);
    static QString labelsRoot();       // work/labels（导出的 YOLO txt）
    static QString dataDir();          // work/data（切分后的 images/labels/data.yaml）

    static QString value(const QString &key, const QString &fallback = QString());

    /// 只在本次进程内覆盖某个配置项（命令行参数用），不写回 config.ini
    static void setOverride(const QString &key, const QString &value);
    static void clearOverride(const QString &key);
    static void setValue(const QString &key, const QString &value);

    static int intValue(const QString &key, int fallback);
    static bool boolValue(const QString &key, bool fallback);

    /// 相对路径按项目根解析；绝对路径原样返回（统一成正斜杠）。
    static QString resolvePath(const QString &path);
    static QString toSlashes(const QString &path);
};
