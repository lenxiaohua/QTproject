#include "CanvasView.h"
#include "CanvasScene.h"

#include <QKeyEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QResizeEvent>
#include <QScrollBar>
#include <QShowEvent>
#include <QWheelEvent>
#include <QtMath>

CanvasView::CanvasView(QWidget *parent)
    : QGraphicsView(parent)
{
    setRenderHints(QPainter::Antialiasing | QPainter::SmoothPixmapTransform);
    setTransformationAnchor(QGraphicsView::NoAnchor);
    setResizeAnchor(QGraphicsView::NoAnchor);
    setDragMode(QGraphicsView::NoDrag);
    setViewportUpdateMode(QGraphicsView::BoundingRectViewportUpdate);
    setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    setMouseTracking(true);
    setFocusPolicy(Qt::StrongFocus);
    setFrameShape(QFrame::NoFrame);
    viewport()->setCursor(Qt::CrossCursor);
}

void CanvasView::setCanvasScene(CanvasScene *scene)
{
    setScene(scene);
}

CanvasScene *CanvasView::canvasScene() const
{
    return qobject_cast<CanvasScene *>(scene());
}

void CanvasView::fitToWindow()
{
    if (!scene())
        return;
    const QRectF r = scene()->sceneRect();
    if (r.isEmpty())
        return;
    fitInView(r, Qt::KeepAspectRatio);
    emitZoom();

    // 视口还不可用时（页面在后台标签里、窗口还没 show），fitInView 拿到的是
    // 错误的视口尺寸，会把图片缩成一个点。记下这件事，等真正可见或尺寸变化时再补。
    m_fitPending = !isVisible() || viewport()->width() < 50 || viewport()->height() < 50;
}

void CanvasView::showEvent(QShowEvent *event)
{
    QGraphicsView::showEvent(event);
    if (m_fitPending)
        fitToWindow();
}

void CanvasView::resizeEvent(QResizeEvent *event)
{
    QGraphicsView::resizeEvent(event);
    if (m_fitPending)
        fitToWindow();
}

void CanvasView::zoomIn()
{
    scale(1.2, 1.2);
    emitZoom();
}

void CanvasView::zoomOut()
{
    scale(1.0 / 1.2, 1.0 / 1.2);
    emitZoom();
}

void CanvasView::resetZoom()
{
    setTransform(QTransform());
    emitZoom();
}

int CanvasView::zoomPercent() const
{
    return qRound(transform().m11() * 100.0);
}

void CanvasView::emitZoom()
{
    emit zoomChanged(zoomPercent());
}

void CanvasView::setDrawCursor(bool drawMode)
{
    m_drawCursorEnabled = drawMode;
    if (!m_spacePressed && !m_panning)
        viewport()->setCursor(drawMode ? Qt::CrossCursor : Qt::ArrowCursor);
}

void CanvasView::wheelEvent(QWheelEvent *event)
{
    if (!scene()) {
        QGraphicsView::wheelEvent(event);
        return;
    }

    const int delta = event->angleDelta().y();
    if (delta == 0) {
        QGraphicsView::wheelEvent(event);
        return;
    }

    const double factor = qPow(1.0015, delta);
    const double current = transform().m11();
    const double next = current * factor;
    if (next < 0.05 || next > 20.0) {
        event->accept();
        return;
    }

#if QT_VERSION >= QT_VERSION_CHECK(5, 14, 0)
    const QPoint viewPos = event->position().toPoint();
#else
    const QPoint viewPos = event->pos();
#endif
    const QPointF before = mapToScene(viewPos);
    scale(factor, factor);
    const QPointF after = mapToScene(viewPos);
    const QPointF diff = after - before;
    translate(diff.x(), diff.y());

    emitZoom();
    event->accept();
}

void CanvasView::mousePressEvent(QMouseEvent *event)
{
    if (event->button() == Qt::MiddleButton
        || (event->button() == Qt::LeftButton && m_spacePressed)) {
        startPan(event->pos());
        event->accept();
        return;
    }
    QGraphicsView::mousePressEvent(event);
}

void CanvasView::mouseMoveEvent(QMouseEvent *event)
{
    emit mouseScenePos(mapToScene(event->pos()));

    if (m_panning) {
        const QPoint delta = event->pos() - m_lastPanPoint;
        m_lastPanPoint = event->pos();
        horizontalScrollBar()->setValue(horizontalScrollBar()->value() - delta.x());
        verticalScrollBar()->setValue(verticalScrollBar()->value() - delta.y());
        event->accept();
        return;
    }
    QGraphicsView::mouseMoveEvent(event);
}

void CanvasView::mouseReleaseEvent(QMouseEvent *event)
{
    if (m_panning && (event->button() == Qt::MiddleButton
                      || event->button() == Qt::LeftButton)) {
        stopPan();
        event->accept();
        return;
    }
    QGraphicsView::mouseReleaseEvent(event);
}

void CanvasView::keyPressEvent(QKeyEvent *event)
{
    if (event->key() == Qt::Key_Space && !event->isAutoRepeat()) {
        m_spacePressed = true;
        if (!m_panning)
            viewport()->setCursor(Qt::OpenHandCursor);
        event->accept();
        return;
    }
    QGraphicsView::keyPressEvent(event);
}

void CanvasView::keyReleaseEvent(QKeyEvent *event)
{
    if (event->key() == Qt::Key_Space && !event->isAutoRepeat()) {
        m_spacePressed = false;
        if (!m_panning)
            setDrawCursor(m_drawCursorEnabled);
        event->accept();
        return;
    }
    QGraphicsView::keyReleaseEvent(event);
}

void CanvasView::startPan(const QPoint &pos)
{
    m_panning = true;
    m_lastPanPoint = pos;
    viewport()->setCursor(Qt::ClosedHandCursor);
}

void CanvasView::stopPan()
{
    m_panning = false;
    setDrawCursor(m_drawCursorEnabled);
}
