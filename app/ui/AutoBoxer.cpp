#include "AutoBoxer.h"

#include <QImage>
#include <QRectF>
#include <QVector>
#include <QtGlobal>

namespace {

// 分割在降采样图上做：4K 图直接扫一遍是 800 万像素，界面会卡；
// 长边 1024 足够定位"内容区域"的边界（边界精度 ±2 像素，再乘回原图也才几像素）。
constexpr int kMaxSide = 1024;

// 3x3 邻域里至少要有这么多前景像素才保留——简易开运算。
// JPEG 的白底边缘会有大量孤立噪点，不去掉会把框撑到图片四角。
constexpr int kOpenThreshold = 5;

// 最大连通域小于这个像素数就判定"没找到内容"（纯白图/纯色图）
constexpr int kMinArea = 8;

}  // namespace

QRectF AutoBoxer::detect(const QImage &image, int thr, int pad)
{
    if (image.isNull() || image.width() < 8 || image.height() < 8)
        return QRectF();

    const int srcW = image.width();
    const int srcH = image.height();

    QImage small = image;
    if (qMax(srcW, srcH) > kMaxSide) {
        small = image.scaled(kMaxSide, kMaxSide, Qt::KeepAspectRatio,
                             Qt::FastTransformation);
    }
    if (small.format() != QImage::Format_RGB32)
        small = small.convertToFormat(QImage::Format_RGB32);

    const int w = small.width();
    const int h = small.height();
    if (w < 4 || h < 4)
        return QRectF();

    // ---- 1. 非白掩码 ----
    // 用 min(r,g,b) 而不是均值：浅灰底、淡黄底这类"接近白但不等于白"的
    // 画布也能被抓出来，而均值会把它们平均成接近白，颜色就丢了。
    QVector<quint8> mask(static_cast<int>(w) * h, 0);
    for (int y = 0; y < h; ++y) {
        const auto *line = reinterpret_cast<const QRgb *>(small.constScanLine(y));
        quint8 *row = mask.data() + static_cast<int>(y) * w;
        for (int x = 0; x < w; ++x) {
            const QRgb c = line[x];
            const int mn = qMin(qMin(qRed(c), qGreen(c)), qBlue(c));
            row[x] = (mn < thr) ? 1 : 0;
        }
    }

    // ---- 2. 去噪（开运算的一次腐蚀+膨胀，合并成"邻域计数"一步）----
    QVector<quint8> clean(static_cast<int>(w) * h, 0);
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            const int idx = y * w + x;
            if (!mask[idx])
                continue;
            int cnt = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                const int base = (y + dy) * w + x;
                for (int dx = -1; dx <= 1; ++dx)
                    cnt += mask[base + dx];
            }
            if (cnt >= kOpenThreshold)
                clean[idx] = 1;
        }
    }

    // ---- 3. 最大连通域（4 连通，显式栈，避免递归爆栈）----
    QVector<quint8> visited(static_cast<int>(w) * h, 0);
    QVector<int> stack;
    stack.reserve(4096);

    int bestArea = 0;
    int bx1 = 0, by1 = 0, bx2 = 0, by2 = 0;

    for (int start = 0; start < w * h; ++start) {
        if (!clean[start] || visited[start])
            continue;

        stack.clear();
        stack.append(start);
        visited[start] = 1;

        int area = 0;
        int x1 = w, y1 = h, x2 = 0, y2 = 0;

        while (!stack.isEmpty()) {
            const int idx = stack.takeLast();
            const int x = idx % w;
            const int y = idx / w;

            ++area;
            if (x < x1) x1 = x;
            if (x > x2) x2 = x;
            if (y < y1) y1 = y;
            if (y > y2) y2 = y;

            if (x > 0 && clean[idx - 1] && !visited[idx - 1]) {
                visited[idx - 1] = 1;
                stack.append(idx - 1);
            }
            if (x < w - 1 && clean[idx + 1] && !visited[idx + 1]) {
                visited[idx + 1] = 1;
                stack.append(idx + 1);
            }
            if (y > 0 && clean[idx - w] && !visited[idx - w]) {
                visited[idx - w] = 1;
                stack.append(idx - w);
            }
            if (y < h - 1 && clean[idx + w] && !visited[idx + w]) {
                visited[idx + w] = 1;
                stack.append(idx + w);
            }
        }

        if (area > bestArea) {
            bestArea = area;
            bx1 = x1; by1 = y1; bx2 = x2; by2 = y2;
        }
    }

    if (bestArea < kMinArea)
        return QRectF();

    // ---- 4. 映射回原图坐标系 ----
    const qreal sx = static_cast<qreal>(srcW) / w;
    const qreal sy = static_cast<qreal>(srcH) / h;
    QRectF box(bx1 * sx - pad, by1 * sy - pad,
               (bx2 - bx1 + 1) * sx + 2 * pad,
               (by2 - by1 + 1) * sy + 2 * pad);

    const QRectF bounds(0, 0, srcW, srcH);
    box = box.intersected(bounds);
    if (box.width() < 4 || box.height() < 4)
        return QRectF();
    return box;
}
