# 数据集勘察、类别设计与 data.yaml 说明

> 本文件记录对 `archive/dataset` 的实际勘察结果，以及 YOLO 类别设计的建议。
> 数据均来自本次对磁盘的实测统计，可直接引用到作业报告中。

---

## 1. 实际目录结构

```
archive/dataset/
    Train/
        freshapples/     freshokra/     rottenapples/   rottenokra/
        ...（共 9 种果蔬 × fresh/rotten）
    Test/
        freshapples/     freshokra/     rottenapples/   rottenokra/
        ...（同样的 18 个类别文件夹）
```

两个要点：

- **只有 `Train` 和 `Test` 两个划分，没有 `Valid`。** 验证集需要你自己从数据里切出来。
- 目录是「按类别分文件夹」的**图像分类**式组织方式，**没有任何标注文件**
  （没有 `.xml` / `.txt` / `.json`）。也就是说这批数据原本只够做分类，
  拿来做 YOLO 检测必须**从零手工标注边界框**——这正是你要写 Qt 标注工具的原因。

---

## 2. 选中的 4 个类别，实测图片数量

| 类别文件夹 | 水果 | 状态 | Train | Test | 合计 |
|---|---|---:|---:|---:|---:|
| `freshokra`    | okra  | fresh  |  635 | 370 | 1005 |
| `rottenokra`   | okra  | rotten |  338 | 224 |  562 |
| `freshapples`  | apple | fresh  | 2424 | 791 | 3215 |
| `rottenapples` | apple | rotten | 3248 | 988 | 4236 |
| **合计** | | | **6645** | **2373** | **9018** |

注意类别 **严重不平衡**：`rottenokra`(562) 只有 `rottenapples`(4236) 的 13%。
这会影响后面的训练策略（见第 5 节）。

---

## 3. 两个必须先知道的坑

### 3.1 `Train` 和 `Test` 内容重叠 —— 不能直接合并

同名文件在两个划分目录里都存在，而且**内容完全相同**（实测 SHA-256 一致）：

| 文件 | SHA-256 |
|---|---|
| `Train/freshokra/o_f001.png` | `faa895d59c4e72295b81b6d235b18e93cbda6139ef9412b765f80f524198a90a` |
| `Test/freshokra/o_f001.png`  | `faa895d59c4e72295b81b6d235b18e93cbda6139ef9412b765f80f524198a90a` |
| `Train/freshapples/a_f001.png` | `f1b8936404a8e8afd170ffa559a3d2d160702e0ef98ea8b070e17b19b0d6ed39` |
| `Test/freshapples/a_f001.png`  | `f1b8936404a8e8afd170ffa559a3d2d160702e0ef98ea8b070e17b19b0d6ed39` |

后果：

1. 直接合并 → 同一张图被标注两遍，白干一倍工作量；
2. 更严重的是**数据泄漏**：如果沿用原来的 Train/Test 划分，同一张图会同时出现在
   训练集和验证集里，验证指标会虚高，作业答辩时被问到会很被动。

**处理方式**：`tools/prepare_labeling_workspace.py` 按文件内容的 SHA-256 去重，
而不是按文件名去重。去重后**原始 Train/Test 划分作废**，标注完成后必须由脚本
重新随机划分 train/val。

### 3.2 `.png` 扩展名不可信

实测：`freshokra/o_f001.png` 的文件头是 `FF D8 FF`，**内部其实是 JPEG 数据**；
而 `freshapples/a_f001.png` 是真正的 PNG。

- 对训练**没影响**：OpenCV / PIL / ultralytics 都是按内容解码。
- 对你**自己写的 Qt 工具影响很大**：不要用 `QPixmap("xx.png")` 这种依赖扩展名的写法，
  要坚持用 `QImageReader`（它会嗅探文件头）。否则 okra 的图会加载失败。

脚本提供了 `--fix-extension`，可以按文件头把扩展名改对。

---

## 4. YOLO 类别设计建议

### 4.1 为什么 `produce` / `defect` 这个方案不推荐

你原来的想法是定义 `produce`（正常果蔬）和 `defect`（腐烂/有瑕疵）。问题有三点：

1. **两个类不是互斥的，而是两个维度。** 一个烂苹果既是 produce（它是果蔬）
   又是 defect（它是坏的）。让标注员在两者间二选一，等于让同一类物体被贴上两个
   矛盾的标签，模型学到的是自相矛盾的监督信号。
2. **框的粒度不一致。** 按字面理解，`produce` 框的是**整个果蔬**，而 `defect`
   框的是果蔬上的**那块烂斑**。同一张图里一个框大、一个框小，标准完全不同，
   模型很难学。这是这个方案最致命的问题。
3. **类别名有歧义。** `defect` 到底是「腐烂的果蔬」还是「果蔬上的缺陷区域」？
   标注时每个人理解不同，标注一致性会崩。

### 4.2 推荐方案：`fresh` / `rotten`（2 类，互斥，整物体）

```
nc: 2
names:
  0: fresh     # 完好、可食用的果蔬，框住整个果蔬
  1: rotten    # 已腐烂/明显变质的果蔬，同样框住整个果蔬
```

理由：

- **互斥且穷尽**：每个框只能属于一类，标注规则一句话说清，标注一致性高。
- **粒度统一**：两类都框「整个果蔬」，模型学的是同一个任务。
- **和老师的"目标检测"要求天然契合**：检测框 = 果蔬个体，类别 = 新鲜度。
  这也正是「Fresh and Rotten」这个数据集本来的语义。
- **你的数据里有"多根果蔬混在一起"的图**，正好发挥检测的优势：分类模型对
  这种图只能给一个整图标签，而检测能给每个果蔬单独一个框和新鲜度判断 ——
  这就是你作业里"为什么用检测而不是分类"的最强论据。

### 4.3 备选方案：`fresh_apple` / `rotten_apple` / `fresh_okra` / `rotten_okra`（4 类）

```
nc: 4
names:
  0: fresh_apple
  1: rotten_apple
  2: fresh_okra
  3: rotten_okra
```

- 优点：模型同时输出「是什么水果」和「新不新鲜」，信息更丰富。
- 缺点：类别数翻倍、每类样本变少，`rotten_okra` 只有 562 张，训练更容易过拟合；
  标注时还要多判断一步水果种类。
- 适合作为**对照实验**：先交 2 类的基线结果，再加 4 类的对比，报告里就是一组
  干净的控制变量实验。

### 4.4 不要把「腐烂程度」拆成 3 类

比如 `fresh` / `slightly_rotten` / `heavily_rotten`。这类**有序类别**的边界极其
主观，不同标注员对「轻微腐烂」的判断差异巨大，标注一致性（IoU 之外的
inter-annotator agreement）会很难看。课程作业用 2 类最稳。

### 4.5 标注规范（建议写进报告，也写在 Qt 工具里提示）

1. 框必须**紧贴果蔬外轮廓**，不留大片背景，也不要切掉果蔬边缘。
2. **一个果蔬一个框**，重叠时允许框相交，不要合并成一个大框。
3. 被遮挡但仍能辨认的果蔬**也要框**，边界取可见部分，并在报告里说明。
4. 完全看不清、无法判断新鲜度的，**不框**（当作背景）。
5. 判据：**以"是否可食用"为准**。轻微碰伤但整体完好 → `fresh`；
   出现明显霉斑、软烂、大面积变色 → `rotten`。

---

## 5. 训练前的两个注意点

### 5.1 类别不平衡

`rotten_okra`(562) 与 `rotten_apple`(4236) 相差 7.5 倍。可选做法：

- 训练时按类别频率做**过采样**（ultralytics 支持 `--frac`、也可自写 sampler）；
- 或调整损失权重；
- 最简单也最该做的：在报告里**分开报告每类的 AP / mAP**，
  而不是只看总体 mAP —— 总体 mAP 会被大类主导，掩盖小类的糟糕表现。

### 5.2 数据集划分

去重后**不要**沿用原 `Train`/`Test`。建议按 8:1:1 或 7:2:1 重新随机划分
train/val/test，并保证划分是**按图片**随机、不是按果蔬个体随机
（否则同一果蔬的不同角度会跨集泄漏）。

---

## 6. `data.yaml` 模板

见项目根目录的 `data_template.yaml`。核心内容：

```yaml
path: D:/projects/QTproject/yolo_dataset   # 数据集根目录，绝对路径
train: images/train                        # 相对 path
val:   images/val
nc: 2
names:
  0: fresh
  1: rotten
```

目录结构：

```
yolo_dataset/
    images/train/   o_f0123.png ...
    images/val/     ...
    labels/train/   o_f0123.txt ...    <- 与图片同名，扩展名换成 .txt
    labels/val/     ...
```

YOLO 会自动把路径里的 `/images/` 替换成 `/labels/` 去找标签，所以
`labels` 目录不用写在 yaml 里。

标签文件每行格式（坐标是 0~1 的归一化值）：

```
<class_id> <x_center> <y_center> <width> <height>
```

---

## 7. 建议的执行顺序

1. `python tools/prepare_labeling_workspace.py --dry-run` —— 先看统计，不写文件
2. `python tools/prepare_labeling_workspace.py --link` —— 正式生成标注工作区
   （`--link` 用硬链接，省一份硬盘空间）
3. 打开 `dataset_for_labeling/summary.txt` 确认数量和重复情况
4. 用 LabelImg / 你的 Qt 工具标注 `dataset_for_labeling/` 里的图片
5. 标注完成后：随机划分 train/val → 生成 `images/` + `labels/` 目录树 → 写 `data.yaml`
6. 训练 YOLO，**按类别分别报告指标**
