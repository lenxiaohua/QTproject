#include "JsonProcessJob.h"

#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QProcessEnvironment>

JsonProcessJob::JsonProcessJob(QObject *parent)
    : QObject(parent)
{
}

JsonProcessJob::~JsonProcessJob()
{
    shutdown();
}

bool JsonProcessJob::isRunning() const
{
    return m_process && m_process->state() != QProcess::NotRunning;
}

qint64 JsonProcessJob::processId() const
{
    return m_process ? m_process->processId() : 0;
}

bool JsonProcessJob::start(const QString &python, const QStringList &arguments,
                           const QString &workDir)
{
    if (isRunning()) {
        emit logLine(tr("已有任务在运行，忽略本次启动"), true);
        return false;
    }
    if (python.isEmpty() || !QFileInfo::exists(python)) {
        emit errorEvent(tr("Python 解释器不存在：%1").arg(QDir::toNativeSeparators(python)));
        return false;
    }

    if (m_process) {
        m_process->deleteLater();
        m_process = nullptr;
    }
    m_stdoutBuf.clear();
    m_stderrBuf.clear();
    m_stopping = false;
    m_sawDone = false;

    m_process = new QProcess(this);
    m_process->setProcessChannelMode(QProcess::SeparateChannels);
    if (!workDir.isEmpty())
        m_process->setWorkingDirectory(workDir);

    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert(QStringLiteral("PYTHONUNBUFFERED"), QStringLiteral("1"));
    env.insert(QStringLiteral("PYTHONIOENCODING"), QStringLiteral("utf-8"));
    env.insert(QStringLiteral("PYTHONUTF8"), QStringLiteral("1"));
    env.insert(QStringLiteral("YOLO_CONFIG_DIR"),
               QDir(workDir).filePath(QStringLiteral(".ultralytics")));
    env.insert(QStringLiteral("MPLCONFIGDIR"),
               QDir(workDir).filePath(QStringLiteral(".cache/matplotlib")));
    m_process->setProcessEnvironment(env);

    connect(m_process, &QProcess::readyReadStandardOutput, this, &JsonProcessJob::onStdout);
    connect(m_process, &QProcess::readyReadStandardError, this, &JsonProcessJob::onStderr);
    connect(m_process, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this, &JsonProcessJob::onFinished);
    connect(m_process, &QProcess::errorOccurred, this, &JsonProcessJob::onProcessError);

    m_process->start(python, arguments);
    return true;
}

void JsonProcessJob::stop()
{
    if (!isRunning())
        return;
    m_stopping = true;
    const qint64 pid = m_process->processId();
    emit logLine(tr("正在停止任务（PID %1，杀进程树）…").arg(pid), false);

#ifdef Q_OS_WIN
    if (pid > 0) {
        QProcess killer;
        killer.setProgram(QStringLiteral("taskkill"));
        killer.setArguments({QStringLiteral("/PID"), QString::number(pid),
                             QStringLiteral("/T"), QStringLiteral("/F")});
        killer.start();
        killer.waitForFinished(5000);
    }
#endif
    if (m_process->state() != QProcess::NotRunning) {
        m_process->kill();
        m_process->waitForFinished(3000);
    }
}

void JsonProcessJob::shutdown()
{
    if (isRunning()) {
        if (!m_stopping)
            stop();
        m_process->waitForFinished(3000);
    }
}

void JsonProcessJob::onStdout()
{
    m_stdoutBuf.append(m_process->readAllStandardOutput());
    int idx;
    while ((idx = m_stdoutBuf.indexOf('\n')) >= 0) {
        QByteArray raw = m_stdoutBuf.left(idx);
        m_stdoutBuf.remove(0, idx + 1);
        if (raw.endsWith('\r'))
            raw.chop(1);
        handleLine(QString::fromUtf8(raw), false);
    }
    if (m_stdoutBuf.size() > 4 * 1024 * 1024)
        m_stdoutBuf.clear();
}

void JsonProcessJob::onStderr()
{
    m_stderrBuf.append(m_process->readAllStandardError());
    int idx;
    while ((idx = m_stderrBuf.indexOf('\n')) >= 0) {
        QByteArray raw = m_stderrBuf.left(idx);
        m_stderrBuf.remove(0, idx + 1);
        handleLine(QString::fromUtf8(raw).trimmed(), true);
    }
}

void JsonProcessJob::handleLine(const QString &line, bool stderrChannel)
{
    const QString text = line.trimmed();
    if (text.isEmpty())
        return;

    if (stderrChannel) {
        emit logLine(text, true);
        return;
    }

    QJsonParseError err{};
    const QJsonDocument doc = QJsonDocument::fromJson(text.toUtf8(), &err);
    if (err.error != QJsonParseError::NoError || !doc.isObject()) {
        emit logLine(QStringLiteral("[stdout] ") + text, false);
        return;
    }

    const QJsonObject obj = doc.object();
    const QString type = obj.value(QStringLiteral("type")).toString();
    const QJsonObject payload = obj.value(QStringLiteral("payload")).toObject();

    if (type == QStringLiteral("log")) {
        emit logLine(payload.value(QStringLiteral("msg")).toString(), false);
    } else if (type == QStringLiteral("progress")) {
        emit progressEvent(payload.value(QStringLiteral("current")).toInt(),
                           payload.value(QStringLiteral("total")).toInt(), payload);
    } else if (type == QStringLiteral("result")) {
        emit resultEvent(payload.value(QStringLiteral("stage")).toString(), payload);
    } else if (type == QStringLiteral("error")) {
        emit errorEvent(payload.value(QStringLiteral("msg")).toString());
    } else if (type == QStringLiteral("done")) {
        m_sawDone = true;
        emit doneEvent(payload);
    } else {
        emit logLine(QStringLiteral("[%1] %2").arg(
                         type.isEmpty() ? QStringLiteral("json") : type,
                         QString::fromUtf8(QJsonDocument(payload).toJson(QJsonDocument::Compact))),
                     false);
    }
}

void JsonProcessJob::flushBuffers()
{
    if (!m_stdoutBuf.isEmpty()) {
        handleLine(QString::fromUtf8(m_stdoutBuf), false);
        m_stdoutBuf.clear();
    }
    if (!m_stderrBuf.isEmpty()) {
        handleLine(QString::fromUtf8(m_stderrBuf).trimmed(), true);
        m_stderrBuf.clear();
    }
}

void JsonProcessJob::onFinished(int exitCode, QProcess::ExitStatus status)
{
    onStdout();
    onStderr();
    flushBuffers();

    const bool ok = (status == QProcess::NormalExit) && exitCode == 0 && m_sawDone && !m_stopping;
    if (m_stopping)
        emit logLine(tr("任务已停止（退出码 %1）").arg(exitCode), false);
    else if (!ok && status == QProcess::CrashExit)
        emit logLine(tr("任务崩溃（退出码 %1）").arg(exitCode), true);

    m_stopping = false;
    emit finished(ok, exitCode);
}

void JsonProcessJob::onProcessError(QProcess::ProcessError error)
{
    if (error == QProcess::FailedToStart) {
        emit errorEvent(tr("无法启动 Python：%1")
                            .arg(m_process ? m_process->errorString() : QString()));
        emit finished(false, -1);
    } else {
        emit logLine(tr("QProcess error=%1 %2")
                         .arg(int(error))
                         .arg(m_process ? m_process->errorString() : QString()),
                     true);
    }
}
