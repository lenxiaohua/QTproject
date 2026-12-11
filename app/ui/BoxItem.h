#pragma once

#include <QGraphicsObject>
#include <QColor>
#include <QSizeF>

class BoxItem : public QGraphicsObject
{
    Q_OBJECT

public:
    enum { Type = UserType + 1 };

    BoxItem(const QRectF &sceneRect, const QString &className, int classId,
            QGraphicsItem *parent = nullptr);

    int type() const override { return Type; }

    QRectF boundingRect() const override;
    QPainterPath shape() const override;
    void paint(QPainter *painter, const QStyleOptionGraphicsItem *option,
               QWidget *widget = nullptr) override;

    QRectF boxRect() const;                 // 场景/图像像素坐标
    void setBoxRect(const QRectF &rect);

    QString className() const { return m_className; }
    void setClassName(const QString &name);

    int classId() const { return m_classId; }
    void setClassId(int id);

    static QColor colorForClass(const QString &className);

signals:
    void boxChanged(BoxItem *item);

protected:
    void mousePressEvent(QGraphicsSceneMouseEvent *event) override;
    void mouseMoveEvent(QGraphicsSceneMouseEvent *event) override;
    void mouseReleaseEvent(QGraphicsSceneMouseEvent *event) override;
    void hoverMoveEvent(QGraphicsSceneHoverEvent *event) override;
    void hoverLeaveEvent(QGraphicsSceneHoverEvent *event) override;

private:
    enum Handle {
        NoHandle,
        TopLeft,
        TopRight,
        BottomLeft,
        BottomRight
    };

    Handle handleAt(const QPointF &localPos) const;
    QRectF handleRect(Handle handle) const;
    void applyMove(const QPointF &scenePos);
    void applyResize(const QPointF &scenePos);
    void updateHoverCursor(const QPointF &localPos);

    static constexpr qreal HandleSize = 9.0;
    static constexpr qreal MinSize = 4.0;

    QSizeF m_size;
    QString m_className;
    int m_classId = -1;

    Handle m_resizeHandle = NoHandle;
    bool m_moving = false;
    bool m_hoverOnHandle = false;   // 鼠标停在角上：未选中也把手柄显出来
    QPointF m_dragStartScene;
    QPointF m_dragStartPos;
    QRectF m_startRect;
};
