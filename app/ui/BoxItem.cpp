#include "BoxItem.h"

#include <QFontMetricsF>
#include <QGraphicsScene>
#include <QGraphicsSceneHoverEvent>
#include <QGraphicsSceneMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QStyleOptionGraphicsItem>
#include <QtMath>

BoxItem::BoxItem(const QRectF &sceneRect, const QString &className, int classId,
                 QGraphicsItem *parent)
    : QGraphicsObject(parent)
    , m_size(sceneRect.normalized().size())
    , m_className(className)
    , m_classId(classId)
{
    if (m_size.width() < MinSize)
        m_size.setWidth(MinSize);
    if (m_size.height() < MinSize)
        m_size.setHeight(MinSize);

    setPos(sceneRect.normalized().topLeft());
    setFlags(ItemIsSelectable | ItemIsFocusable);
    setAcceptHoverEvents(true);
    setZValue(1.0);
}

QRectF BoxItem::boundingRect() const
{
    const qreal extra = HandleSize / 2.0 + 2.0;
    return QRectF(-extra, -extra,
                  m_size.width() + 2.0 * extra,
                  m_size.height() + 2.0 * extra);
}

QPainterPath BoxItem::shape() const
{
    QPainterPath path;
    path.addRect(QRectF(0, 0, m_size.width(), m_size.height()));
    // 四个角始终参与命中，不跟着 isSelected 走。
    //
    // 原来的写法只在选中时才把手柄算进 shape，可自动打框生成的框是未选中的，
    // 而四角恰好落在矩形边界上 —— QRectF 的右/下边界是开区间，QPainterPath
    // 的 contains() 在边界上返回 false，于是"按在角上想拉一下"整个事件穿透
    // 到下面的图片，变成了画新框。实测：未选中拉右下角，框一点没变。
    path.addRect(handleRect(TopLeft));
    path.addRect(handleRect(TopRight));
    path.addRect(handleRect(BottomLeft));
    path.addRect(handleRect(BottomRight));
    return path;
}

QRectF BoxItem::boxRect() const
{
    return QRectF(pos(), m_size);
}

void BoxItem::setBoxRect(const QRectF &rect)
{
    QRectF r = rect.normalized();
    if (r.width() < MinSize)
        r.setWidth(MinSize);
    if (r.height() < MinSize)
        r.setHeight(MinSize);

    prepareGeometryChange();
    setPos(r.topLeft());
    m_size = r.size();
    update();
}

void BoxItem::setClassName(const QString &name)
{
    if (m_className == name)
        return;
    m_className = name;
    update();
}

void BoxItem::setClassId(int id)
{
    if (m_classId == id)
        return;
    m_classId = id;
    update();
}

QColor BoxItem::colorForClass(const QString &className)
{
    const uint h = qHash(className);
    return QColor::fromHsv(static_cast<int>(h % 360u), 190, 225);
}

QRectF BoxItem::handleRect(Handle handle) const
{
    const qreal h = HandleSize;
    const qreal w = m_size.width();
    const qreal ht = m_size.height();
    switch (handle) {
    case TopLeft:
        return QRectF(-h / 2.0, -h / 2.0, h, h);
    case TopRight:
        return QRectF(w - h / 2.0, -h / 2.0, h, h);
    case BottomLeft:
        return QRectF(-h / 2.0, ht - h / 2.0, h, h);
    case BottomRight:
        return QRectF(w - h / 2.0, ht - h / 2.0, h, h);
    default:
        return QRectF();
    }
}

void BoxItem::paint(QPainter *painter, const QStyleOptionGraphicsItem *option, QWidget *)
{
    Q_UNUSED(option)
    painter->setRenderHint(QPainter::Antialiasing, true);

    const QColor color = colorForClass(m_className);
    const bool selected = isSelected();

    QPen pen(color, selected ? 2.2 : 1.4);
    pen.setCosmetic(true);
    painter->setPen(pen);

    QColor fill = color;
    fill.setAlpha(selected ? 52 : 26);
    painter->setBrush(fill);
    painter->drawRect(QRectF(0, 0, m_size.width(), m_size.height()));

    // 框内左上角标签，避免超出图像/场景。
    QFont font = painter->font();
    font.setPointSizeF(8.5);
    font.setBold(selected);
    painter->setFont(font);

    const QString text = QStringLiteral("%1 [%2]")
                             .arg(m_className)
                             .arg(m_classId >= 0 ? QString::number(m_classId)
                                                 : QStringLiteral("?"));
    const QFontMetricsF fm(font);
    const qreal textWidth = qMin(fm.horizontalAdvance(text) + 10.0,
                                 qMax<qreal>(0.0, m_size.width() - 4.0));
    const qreal textHeight = fm.height() + 4.0;
    const QRectF textRect(2.0, 2.0, textWidth, textHeight);
    painter->fillRect(textRect, QColor(0, 0, 0, 165));
    painter->setPen(Qt::white);
    painter->drawText(textRect.adjusted(5, 0, -3, 0),
                      Qt::AlignVCenter | Qt::AlignLeft, text);

    if (selected || m_hoverOnHandle) {
        painter->setPen(QPen(color.darker(170), 1.0));
        painter->setBrush(Qt::white);
        painter->drawRect(handleRect(TopLeft));
        painter->drawRect(handleRect(TopRight));
        painter->drawRect(handleRect(BottomLeft));
        painter->drawRect(handleRect(BottomRight));
    }
}

BoxItem::Handle BoxItem::handleAt(const QPointF &localPos) const
{
    // 不判断 isSelected：mousePressEvent 里已经先 setSelected(true) 了，
    // 但 hover 判断发生在选中之前，加上这个条件会让"未选中时悬停到角"
    // 拿不到对角光标，用户看不出这里能拉。
    const qreal pad = 3.0;
    if (handleRect(TopLeft).adjusted(-pad, -pad, pad, pad).contains(localPos))
        return TopLeft;
    if (handleRect(TopRight).adjusted(-pad, -pad, pad, pad).contains(localPos))
        return TopRight;
    if (handleRect(BottomLeft).adjusted(-pad, -pad, pad, pad).contains(localPos))
        return BottomLeft;
    if (handleRect(BottomRight).adjusted(-pad, -pad, pad, pad).contains(localPos))
        return BottomRight;
    return NoHandle;
}

void BoxItem::mousePressEvent(QGraphicsSceneMouseEvent *event)
{
    if (event->button() != Qt::LeftButton) {
        QGraphicsObject::mousePressEvent(event);
        return;
    }

    setSelected(true);

    const Handle handle = handleAt(event->pos());
    if (handle != NoHandle) {
        m_resizeHandle = handle;
        m_startRect = boxRect();
        m_dragStartScene = event->scenePos();
        event->accept();
        return;
    }

    // 边界放宽 1px：QRectF::contains 对右/下边界是开区间，正好按在边线上
    // 会既不算手柄也不算框内，白白吞掉一次拖动。
    if (QRectF(0, 0, m_size.width(), m_size.height())
            .adjusted(-1.0, -1.0, 1.0, 1.0).contains(event->pos())) {
        m_moving = true;
        m_dragStartScene = event->scenePos();
        m_dragStartPos = pos();
        event->accept();
        return;
    }

    QGraphicsObject::mousePressEvent(event);
}

void BoxItem::mouseMoveEvent(QGraphicsSceneMouseEvent *event)
{
    if (m_resizeHandle != NoHandle) {
        applyResize(event->scenePos());
        emit boxChanged(this);
        event->accept();
        return;
    }
    if (m_moving) {
        applyMove(event->scenePos());
        emit boxChanged(this);
        event->accept();
        return;
    }
    QGraphicsObject::mouseMoveEvent(event);
}

void BoxItem::mouseReleaseEvent(QGraphicsSceneMouseEvent *event)
{
    if (m_moving || m_resizeHandle != NoHandle) {
        emit boxChanged(this);
        m_moving = false;
        m_resizeHandle = NoHandle;
        event->accept();
        return;
    }
    QGraphicsObject::mouseReleaseEvent(event);
}

void BoxItem::hoverMoveEvent(QGraphicsSceneHoverEvent *event)
{
    updateHoverCursor(event->pos());
    QGraphicsObject::hoverMoveEvent(event);
}

void BoxItem::hoverLeaveEvent(QGraphicsSceneHoverEvent *event)
{
    if (m_hoverOnHandle) {
        m_hoverOnHandle = false;
        update();
    }
    QGraphicsObject::hoverLeaveEvent(event);
}

void BoxItem::updateHoverCursor(const QPointF &localPos)
{
    const Handle handle = handleAt(localPos);

    const bool onHandle = handle != NoHandle;
    if (onHandle != m_hoverOnHandle) {
        m_hoverOnHandle = onHandle;
        update();
    }

    switch (handle) {
    case TopLeft:
    case BottomRight:
        setCursor(Qt::SizeFDiagCursor);
        return;
    case TopRight:
    case BottomLeft:
        setCursor(Qt::SizeBDiagCursor);
        return;
    default:
        break;
    }

    if (QRectF(0, 0, m_size.width(), m_size.height()).contains(localPos))
        setCursor(Qt::SizeAllCursor);
    else
        unsetCursor();
}

void BoxItem::applyMove(const QPointF &scenePos)
{
    if (!scene())
        return;

    QPointF target = m_dragStartPos + (scenePos - m_dragStartScene);
    const QRectF sr = scene()->sceneRect();

    const qreal maxX = qMax(sr.left(), sr.right() - m_size.width());
    const qreal maxY = qMax(sr.top(), sr.bottom() - m_size.height());

    target.setX(qBound(sr.left(), target.x(), maxX));
    target.setY(qBound(sr.top(), target.y(), maxY));
    setPos(target);
}

void BoxItem::applyResize(const QPointF &scenePos)
{
    if (!scene())
        return;

    const QRectF sr = scene()->sceneRect();
    qreal left = m_startRect.left();
    qreal top = m_startRect.top();
    qreal right = m_startRect.right();
    qreal bottom = m_startRect.bottom();

    switch (m_resizeHandle) {
    case TopLeft:
        left = qBound(sr.left(), scenePos.x(), right - MinSize);
        top = qBound(sr.top(), scenePos.y(), bottom - MinSize);
        break;
    case TopRight:
        right = qBound(left + MinSize, scenePos.x(), sr.right());
        top = qBound(sr.top(), scenePos.y(), bottom - MinSize);
        break;
    case BottomLeft:
        left = qBound(sr.left(), scenePos.x(), right - MinSize);
        bottom = qBound(top + MinSize, scenePos.y(), sr.bottom());
        break;
    case BottomRight:
        right = qBound(left + MinSize, scenePos.x(), sr.right());
        bottom = qBound(top + MinSize, scenePos.y(), sr.bottom());
        break;
    default:
        return;
    }

    setBoxRect(QRectF(QPointF(left, top), QPointF(right, bottom)));
}
