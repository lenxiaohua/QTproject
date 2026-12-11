#pragma once

#include <QJsonObject>
#include <QObject>
#include <QProcess>
#include <QStringList>

/**
 * JsonProcessJob — 阶段 3/4 复用的 Python 子进程执行器。
 *
 * 与 TrainPage 内联的解析逻辑保持一致（那份先不动，避免回归）：
 *   - 用 config.ini 里的 python 绝对路径启动（调用方传入）
 *   - stdout 逐行 QJsonDocument 解析，按 type 分发：log / progress / result / error / done
 *   - stderr 逐行以 error=true 抛出（上层加 [ERR] 前缀）
 *   - 非 JSON 行降级为普通日志，不丢内容
 *   - stop() 用 taskkill /T /F 杀进程树，避免残留 python.exe
 *
 * 典型用法：
 *     JsonProcessJob job;
 *     connect(&job, &JsonProcessJob::progressEvent, ...);
 *     job.start(python, {"-u", script, "--weights", ...}, projectRoot);
 */
class JsonProcessJob : public QObject
{
    Q_OBJECT

public:
    explicit JsonProcessJob(QObject *parent = nullptr);
    ~JsonProcessJob() override;

    bool start(const QString &python, const QStringList &arguments,
               const QString &workDir);
    void stop();
    void shutdown();
    bool isRunning() const;

    qint64 processId() const;

signals:
    void logLine(const QString &text, bool isError);
    void progressEvent(int current, int total, const QJsonObject &payload);
    void resultEvent(const QString &stage, const QJsonObject &payload);
    void doneEvent(const QJsonObject &payload);
    void errorEvent(const QString &message);

    /// 进程结束（ok 表示正常退出且收到过 done）
    void finished(bool ok, int exitCode);

private slots:
    void onStdout();
    void onStderr();
    void onFinished(int exitCode, QProcess::ExitStatus status);
    void onProcessError(QProcess::ProcessError error);

private:
    void handleLine(const QString &line, bool stderrChannel);
    void flushBuffers();

    QProcess *m_process = nullptr;
    QByteArray m_stdoutBuf;
    QByteArray m_stderrBuf;
    bool m_stopping = false;
    bool m_sawDone = false;
};
