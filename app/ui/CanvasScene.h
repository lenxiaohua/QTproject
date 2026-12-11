#pragma once

#include <QGraphicsScene>
#include <QPointF>
#include <QSize>
#include <QVector>

class QGraphicsPixmapItem;
class QGraphicsRectItem;
class QGraphicsSceneMouseEvent;
class QKeyEvent;
class BoxItem;

class CanvasScene : public QGraphicsScene
{
    Q_OBJECT

public:
    explicit CanvasScene(QObject *parent = nullptr);

    void setImage(const QPixmap &pixmap);
    QSize imageSize() const { return m_imageSize; }

    void setCurrentClass(const QString &className, int classId);
    QString currentClass() const { return m_currentClass; }

    void setDrawMode(bool enabled);
    bool drawMode() const { return m_drawMode; }

    BoxItem *addBox(const QRectF &rect, const QString &className, int classId);
    QVector<BoxItem *> boxItems() const;
    int boxCount() const;

    void clearBoxes();
    void deleteSelectedBoxes();
    void selectBox(BoxItem *box);

signals:
    void boxCreated(BoxItem *box);
    void boxesChanged();
    void drawBlocked(const QString &reason);
    void mouseScenePos(const QPointF &pos);
    void selectionInfo(const QString &info);

protected:
    void mousePressEvent(QGraphicsSceneMouseEvent *event) override;
    void mouseMoveEvent(QGraphicsSceneMouseEvent *event) override;
    void mouseReleaseEvent(QGraphicsSceneMouseEvent *event) override;
    void keyPressEvent(QKeyEvent *event) override;

private:
    QPointF clampToImage(const QPointF &p) const;
    void startDrawing(const QPointF &scenePos);
    void updateDrawing(const QPointF &scenePos);
    void finishDrawing();
    void cancelDrawing();
    void emitSelectionInfo();

    QGraphicsPixmapItem *m_pixmap = nullptr;
    QSize m_imageSize;
    QString m_currentClass;
    int m_currentClassId = -1;
    bool m_drawMode = true;
    bool m_drawing = false;
    QPointF m_drawStart;
    QGraphicsRectItem *m_rubber = nullptr;
};
