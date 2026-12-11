#include "CanvasScene.h"
#include "BoxItem.h"

#include <QColor>
#include <QGraphicsPixmapItem>
#include <QGraphicsRectItem>
#include <QGraphicsSceneMouseEvent>
#include <QKeyEvent>
#include <QPen>
#include <QTransform>

CanvasScene::CanvasScene(QObject *parent)
    : QGraphicsScene(parent)
{
    setBackgroundBrush(QColor(38, 40, 44));
}

void CanvasScene::setImage(const QPixmap &pixmap)
{
    clear();
    m_pixmap = nullptr;
    m_rubber = nullptr;
    m_drawing = false;
    m_imageSize = pixmap.size();

    m_pixmap = addPixmap(pixmap);
    m_pixmap->setZValue(-1000.0);
    m_pixmap->setTransformationMode(Qt::SmoothTransformation);
    setSceneRect(QRectF(0, 0, pixmap.width(), pixmap.height()));
    update();
}

void CanvasScene::setCurrentClass(const QString &className, int classId)
{
    m_currentClass = className;
    m_currentClassId = classId;
}

void CanvasScene::setDrawMode(bool enabled)
{
    if (m_drawMode == enabled)
        return;
    m_drawMode = enabled;
    if (!m_drawMode)
        cancelDrawing();
}

BoxItem *CanvasScene::addBox(const QRectF &rect, const QString &className, int classId)
{
    auto *box = new BoxItem(rect, className, classId);
    addItem(box);
    // 拖动 / 拉角时实时把新坐标送到状态栏。BoxItem 每帧都 emit boxChanged，
    // 不连这一步的话，拖完框只有尺寸变了、界面文字纹丝不动，看着像没生效。
    connect(box, &BoxItem::boxChanged, this, [this](BoxItem *) { emitSelectionInfo(); });
    return box;
}

QVector<BoxItem *> CanvasScene::boxItems() const
{
    QVector<BoxItem *> result;
    const QList<QGraphicsItem *> all = items(Qt::AscendingOrder);
    for (QGraphicsItem *item : all) {
        if (item->type() == BoxItem::Type)
            result.append(static_cast<BoxItem *>(item));
    }
    return result;
}

int CanvasScene::boxCount() const
{
    return boxItems().size();
}

void CanvasScene::clearBoxes()
{
    const QVector<BoxItem *> boxes = boxItems();
    if (boxes.isEmpty())
        return;
    for (BoxItem *box : boxes) {
        removeItem(box);
        delete box;
    }
    emit boxesChanged();
    emitSelectionInfo();
}

void CanvasScene::deleteSelectedBoxes()
{
    const QList<QGraphicsItem *> selected = selectedItems();
    int removed = 0;
    for (QGraphicsItem *item : selected) {
        if (item->type() != BoxItem::Type)
            continue;
        removeItem(item);
        delete item;
        ++removed;
    }
    if (removed > 0) {
        emit boxesChanged();
        emitSelectionInfo();
    }
}

void CanvasScene::selectBox(BoxItem *box)
{
    if (!box)
        return;
    clearSelection();
    box->setSelected(true);
    emitSelectionInfo();
}

void CanvasScene::mousePressEvent(QGraphicsSceneMouseEvent *event)
{
    emit mouseScenePos(event->scenePos());

    if (m_drawMode && event->button() == Qt::LeftButton) {
        QGraphicsItem *hit = itemAt(event->scenePos(), QTransform());
        if (hit && hit->type() == BoxItem::Type) {
            QGraphicsScene::mousePressEvent(event);
            emitSelectionInfo();
            return;
        }

        if (m_currentClass.isEmpty() || m_currentClassId < 0) {
            emit drawBlocked(tr("请先在右侧选择一个类别，再画框。"));
            event->accept();
            return;
        }

        if (hit == nullptr || hit == m_pixmap) {
            startDrawing(event->scenePos());
            event->accept();
            return;
        }
    }

    QGraphicsScene::mousePressEvent(event);
    emitSelectionInfo();
}

void CanvasScene::mouseMoveEvent(QGraphicsSceneMouseEvent *event)
{
    emit mouseScenePos(event->scenePos());
    if (m_drawing) {
        updateDrawing(event->scenePos());
        event->accept();
        return;
    }
    QGraphicsScene::mouseMoveEvent(event);
}

void CanvasScene::mouseReleaseEvent(QGraphicsSceneMouseEvent *event)
{
    if (m_drawing) {
        finishDrawing();
        event->accept();
        return;
    }
    QGraphicsScene::mouseReleaseEvent(event);
    emitSelectionInfo();
}

void CanvasScene::keyPressEvent(QKeyEvent *event)
{
    if (event->key() == Qt::Key_Delete || event->key() == Qt::Key_Backspace) {
        deleteSelectedBoxes();
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Escape) {
        cancelDrawing();
        clearSelection();
        emitSelectionInfo();
        event->accept();
        return;
    }
    QGraphicsScene::keyPressEvent(event);
}

QPointF CanvasScene::clampToImage(const QPointF &p) const
{
    const QRectF r = sceneRect();
    return QPointF(qBound(r.left(), p.x(), r.right()),
                   qBound(r.top(), p.y(), r.bottom()));
}

void CanvasScene::startDrawing(const QPointF &scenePos)
{
    m_drawStart = clampToImage(scenePos);
    m_rubber = addRect(QRectF(m_drawStart, m_drawStart),
                       QPen(QColor(255, 196, 0), 1.4, Qt::DashLine));
    m_rubber->setZValue(1000.0);
    m_drawing = true;
}

void CanvasScene::updateDrawing(const QPointF &scenePos)
{
    if (!m_rubber)
        return;
    const QPointF p = clampToImage(scenePos);
    QRectF r(m_drawStart, p);
    r = r.normalized().intersected(sceneRect());
    m_rubber->setRect(r);
}

void CanvasScene::finishDrawing()
{
    if (!m_rubber)
        return;

    QRectF r = m_rubber->rect().normalized().intersected(sceneRect());
    removeItem(m_rubber);
    delete m_rubber;
    m_rubber = nullptr;
    m_drawing = false;

    if (r.width() < 4.0 || r.height() < 4.0) {
        emitSelectionInfo();
        return;
    }

    clearSelection();
    BoxItem *box = addBox(r, m_currentClass, m_currentClassId);
    box->setSelected(true);
    emit boxCreated(box);
    emit boxesChanged();
    emitSelectionInfo();
}

void CanvasScene::cancelDrawing()
{
    if (m_rubber) {
        removeItem(m_rubber);
        delete m_rubber;
        m_rubber = nullptr;
    }
    m_drawing = false;
}

void CanvasScene::emitSelectionInfo()
{
    BoxItem *only = nullptr;
    int count = 0;
    for (QGraphicsItem *item : selectedItems()) {
        if (item->type() != BoxItem::Type)
            continue;
        only = static_cast<BoxItem *>(item);
        ++count;
    }
    if (count == 0) {
        emit selectionInfo(tr("未选中框"));
        return;
    }
    if (count > 1 || !only) {
        emit selectionInfo(tr("选中 %1 个框").arg(count));
        return;
    }
    const QRectF r = only->boxRect();
    emit selectionInfo(tr("%1[%2]  x=%3 y=%4  %5x%6")
                           .arg(only->className())
                           .arg(only->classId())
                           .arg(qRound(r.x()))
                           .arg(qRound(r.y()))
                           .arg(qRound(r.width()))
                           .arg(qRound(r.height())));
}
