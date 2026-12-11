#pragma once

#include <QRectF>
#include <QString>

// 一个标注框：rect 使用图像像素坐标（与场景坐标一致）。
struct AnnotationBox
{
    QRectF rect;
    QString className;
};
