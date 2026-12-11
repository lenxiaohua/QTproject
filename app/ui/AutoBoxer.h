#pragma once

#include <QRectF>

class QImage;

/**
 * @brief 自动打框：找出图片里"内容区域"的外接矩形。
 *
 * 为什么不是"用 YOLO 检测"：
 *   work/deploy 下那份 COCO 权重只认识 80 个常见类别。实测在本数据集上
 *   苹果新鲜样本检出 82%，**腐烂苹果只有 30%**，秋葵几乎为 0（框出来
 *   的 2.5% 小方块全是噪声）。而本数据集的构图高度一致——白色/浅色画布
 *   中间嵌一张照片，四组都是这样，主体与画布之间有干净的白边。
 *   于是"非白像素的最大连通域"就能稳定切出那块内容区域，
 *   100% 覆盖、与人工画框 IoU 中位 0.86，且不需要模型、不需要 GPU。
 *
 * 类别不在这里判断：数据集的类别本来就是图片级的（目录名/文件名已知），
 * 自动化的只有"位置"这一件事。调用方用当前选中的类别即可。
 */
namespace AutoBoxer
{
/**
 * @param image  原始图片
 * @param thr    白底阈值：min(r,g,b) 低于它算内容，默认 238
 * @param pad    框向外扩的像素，默认 2
 * @return 图片坐标系下的框；识别失败返回空 QRectF
 */
QRectF detect(const QImage &image, int thr = 238, int pad = 2);
}
