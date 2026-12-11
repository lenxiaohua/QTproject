#pragma once

#include <QGraphicsView>

class CanvasScene;
class QWheelEvent;
class QMouseEvent;
class QKeyEvent;

class CanvasView : public QGraphicsView
{
    Q_OBJECT

public:
    explicit CanvasView(QWidget *parent = nullptr);

    void setCanvasScene(CanvasScene *scene);
    CanvasScene *canvasScene() const;

    void fitToWindow();
    void zoomIn();
    void zoomOut();
    void resetZoom();
    int zoomPercent() const;

    void setDrawCursor(bool drawMode);

signals:
    void zoomChanged(int percent);
    void mouseScenePos(const QPointF &pos);

protected:
    void showEvent(QShowEvent *event) override;
    void resizeEvent(QResizeEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void keyPressEvent(QKeyEvent *event) override;
    void keyReleaseEvent(QKeyEvent *event) override;

private:
    void startPan(const QPoint &pos);
    void stopPan();
    void emitZoom();

    bool m_fitPending = false;   ///< 上次 fit 时视口不可用，等可见/尺寸变了再补一次
    bool m_panning = false;
    bool m_spacePressed = false;
    bool m_drawCursorEnabled = true;
    QPoint m_lastPanPoint;
};
