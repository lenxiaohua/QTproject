# 自动打标 + 人工微调 流水线

本项目 PPT 要求的是「Qt C++ 桌面应用 + 集成 AI 算法」。本文件说明数据侧脚本如何
配合 Qt 应用，以及每一步和 PPT 要求的对应关系。

---

## 1. 目录布局

```
D:\projects\QTproject\
├── archive\dataset\                    原始数据集（只读，不要改）
│     Train\  Test\  各 18 个类别文件夹
│
├── dataset_for_labeling\               ← 脚本①产出：6004 张唯一图片 + 清单
│     okra_fresh_0001.png ...
│     image_list.txt  manifest.csv  duplicates.csv  summary.txt
│
├── work\                               流水线工作区
│   ├── seed\                           你手工标注的 50 张（种子数据）
│   │     images\   labels\
│   ├── seed_yolo\                      ← 脚本③产出：划分好的训练集 + data.yaml
│   │     images\{train,val}\  labels\{train,val}\  data.yaml
│   ├── runs\                           ← 脚本②产出：训练输出（best.pt 在这里）
│   ├── pseudo\                         ← 脚本④产出：自动打标结果，待人工微调
│   │     images\  labels\  conf\
│   ├── reviewed\                      人工微调后的最终数据
│   └── final_yolo\                    ← 脚本③再跑一次：最终训练集 + data.yaml
│
└── tools\
      prepare_labeling_workspace.py    ① 数据清洗合并去重
      split_dataset.py                 ③ 划分 train/val + 生成 data.yaml
      train_yolo.py                    ② 训练
      auto_label.py                    ④ 批量自动打标
      export_quantize.py               ⑤ ONNX 导出 + INT8 量化 + 对比报告
      yolo_utils.py                    上面几个脚本的共用工具

└── deploy\cpp\
      main.cpp                         C++/Qt 端加载量化模型推理的完整示例
      yolo_ort_demo.pro                qmake 工程文件
      README.md                        编译部署说明（含 ONNX Runtime 的坑）
```

---

## 2. 完整流程（5 步）

### 第 0 步：生成标注工作区（脚本①）

```powershell
cd D:\projects\QTproject

# 先试运行，只统计不写文件
python tools\prepare_labeling_workspace.py --dry-run

# 正式执行（--link 会尽量建硬链接省硬盘；若源目录不可写或跨分区会自动退回复制）
python tools\prepare_labeling_workspace.py --link
```

> **关于 `--link` 的实测结果**：本项目里硬链接**全部失败**并自动退回了复制
> （源目录 `archive\dataset` 的权限不允许在受限环境下创建硬链接）。
> 所以 `dataset_for_labeling` 实际占用 **703.6 MB** 独立硬盘空间。
> 这其实更安全：标注工作区和原始数据集互相独立，不怕误改。
> 省略 `--link` 直接用默认的复制，行为完全一样。

**实测结果：9018 个文件 → 6004 张唯一图片**（3014 张重复，占 33.4%）。
详见 `dataset_for_labeling\summary.txt`。

### 第 1 步：手工标注 50 张

从 `dataset_for_labeling\` 里挑 50 张，用 LabelImg 或你的 Qt 工具标注，
存到 `work\seed\`：

```
work\seed\
    images\   你挑的 50 张图（从 dataset_for_labeling 复制过来）
    labels\   对应的 .txt（YOLO 格式）
```

**挑图建议**（这 50 张决定了种子模型的质量）：

- 两个类别都要有，比例大致按 1:1 或跟随真实分布（`apple_rotten` 偏多）
- 一定要有**多根果蔬混在一张图**的，这正是检测要解决的问题
- 一定要有**背景杂乱**的（原始 `Screen Shot ...` 那批），不要全是白底单物体
- 一定要有**边界情况**：轻微碰伤的、部分遮挡的

### 第 2 步：划分并生成 data.yaml（脚本③）

```powershell
python tools\split_dataset.py --source work\seed --out work\seed_yolo `
       --val 0.2 --names fresh rotten
```

- 50 张 → 40 训练 / 10 验证
- **分层抽样**：保证「含 rotten 的图」train 和 val 里都有
- 输出 `work\seed_yolo\data.yaml`，训练脚本直接吃

### 第 3 步：训练种子模型（脚本②）

```powershell
python tools\train_yolo.py --data work\seed_yolo\data.yaml `
       --name seed50 --qt-mode
```

产物：`work\runs\seed50\weights\best.pt` 和 `work\runs\seed50\result.json`。

### 第 4 步：批量自动打标（脚本④）

```powershell
python tools\auto_label.py `
    --weights work\runs\seed50\weights\best.pt `
    --source  dataset_for_labeling `
    --out     work\pseudo `
    --skip-labeled-dir work\seed\labels `
    --expect-names fresh rotten
```

- `--skip-labeled-dir` 自动跳过你已经手标的那 50 张，不会重复劳动
- `--expect-names` 会校验模型的类别顺序，不一致直接报错退出，
  防止 class id 错位（这是最隐蔽也最致命的坑）
- 产物：`work\pseudo\images\`、`labels\`、`conf\`、`no_detection.txt`、
  `needs_review.txt`、`pseudo_report.csv`

### 第 5 步：人工微调，然后训练最终模型

在 Qt 工具里打开 `work\pseudo\`，**先复核 `needs_review.txt` 和 `no_detection.txt`
里的图**，改完存到 `work\reviewed\`，然后：

```powershell
python tools\split_dataset.py --source work\reviewed --out work\final_yolo `
       --val 0.15 --test 0.15 --names fresh rotten --mode link

python tools\train_yolo.py --data work\final_yolo\data.yaml `
       --name final --epochs 150 --batch 16 --qt-mode
```

**交作业报成绩，要用这一步的模型**，不是种子模型。

### 第 6 步：导出 ONNX 并做 INT8 量化（PPT 必做项）

```powershell
python tools\export_quantize.py `
    --weights work\runs\final\weights\best.pt `
    --data    work\final_yolo\data.yaml `
    --out     work\deploy `
    --calib-count 200
```

产物：`work\deploy\best.onnx`（FP32）、`best_int8.onnx`（INT8）、
`quant_report.json`（体积/速度/精度的量化前后对比，可直接抄进报告）。

然后按 `deploy\cpp\README.md` 编译 C++ 端，用 `best_int8.onnx` 做推理。

> 量化脚本会**分层抽样**校准集：按文件名前缀（`apple_fresh` / `okra_rotten` …）
> 分组后按比例抽取。这一步很关键 —— 本项目类别极不平衡，
> 纯随机抽 200 张可能一张 rotten 都没有，量化出的激活范围覆盖不到 rotten，
> 会导致该类精度塌方。

**实测结果**（yolo11n + 200 张校准图，RTX 3060 Laptop / CPU 推理）：

| 指标 | FP32 | INT8 | 变化 |
|---|---|---|---|
| 模型体积 | 10.2 MB | **3.1 MB** | **-69.9%** |
| 平均推理耗时 | 213.76 ms | **146.22 ms** | **-31.6%** |
| FPS | 4.7 | **6.8** | **×1.46** |

> 换成 `--device cuda` 和 GPU 版 onnxruntime 后，速度差距会大得多（CPU 上
> INT8 的收益本来就受限）。量化本身约 80 秒（200 张校准）。

#### 量化环节踩过的坑（都已在脚本里处理）

| 现象 | 根因 | 脚本里的处理 |
|---|---|---|
| `TypeError: quantize_static() got an unexpected keyword argument 'optimize_model'` | onnxruntime 1.31 移除了该参数 | 按函数签名自省过滤参数，版本无关 |
| `PermissionError: ... augmented_model.onnx` | `tempfile.mkdtemp` 用 `os.mkdir(path, 0o700)`，Windows 上会写「只授权当前用户 + 关闭继承」的权限表，受限环境下目录建得出、文件写不进 | ① 临时目录搬到 `<输出目录>/_tmp`；② 量化期间临时让 `os.mkdir` 忽略 mode |
| `INVALID_GRAPH: Unrecognized attribute: axis for operator DequantizeLinear` | `axis` 属性是 **opset 13** 才有的，而逐通道量化必须用它；opset 12 导出的模型量化后 ORT 自己都加载不了 | 默认 opset 改为 17，并在检测到冲突时自动提升 |
| 进程退出码偶发为 1（但工作已全部完成） | torch 与 onnxruntime 同进程时的解释器关闭阶段问题 | 全部输出落盘后显式 flush + `os._exit(0)`，保证 Qt 端判断可靠 |

---

## 3. PPT 要求对照表

| PPT 要求 | 页 | 本流水线怎么满足 |
|---|---|---|
| 标注（必做） | 2, 27, 28 | Qt 标注工具；`labels\` 目录就是它的读写格式 |
| **自动打标、编辑、管理** | 18 | `tools\auto_label.py` + Qt 的编辑界面 |
| 训练（必做） | 2, 29 | `tools\train_yolo.py` |
| **支持多个数据集，分别放在不同文件夹** | 29 | 每个数据集一个独立目录 + 自己的 `data.yaml`；`--data` 指向哪个就训哪个 |
| **界面上设置训练参数** | 29 | 所有参数都走命令行（`--epochs/--batch/--lr0/...`），Qt 用表单拼参数即可 |
| **实时显示训练过程信息** | 29, 31 | `--qt-mode` + 行缓冲；QProcess 的 `readyReadStandardOutput` → `QTextEdit` |
| **模型文件及信息保存到数据库** | 29, 40 | `<run_dir>\result.json`，另外 stdout 会打一行 `TRAIN_RESULT_JSON={...}` 便于抓取 |
| 图像分析（必做） | 35 | 默认模型已改为 **`yolo11n.pt`**（PPT 指定 YOLOv11） |
| **模型量化（必做）** | 2, 33, 34 | ✅ `tools/export_quantize.py`（ONNX 导出 + INT8 静态/动态量化 + 对比报告）+ `deploy/cpp/`（C++ 端加载推理） |
| 视频分析（可选） | 36 | 未做 |
| 数据库与结果可视化 | 40 | `result.json` 字段可直接映射成训练记录表 |

---

## 4. Qt 工具需要遵守的接口约定

### 读

| 文件 | 格式 |
|---|---|
| `images\<name>.png` | 用 **`QImageReader`** 加载，**不要**按扩展名选解码器 |
| `labels\<name>.txt` | 每行 `<class_id> <x_center> <y_center> <width> <height>`，坐标是 **0~1 归一化**值 |
| `conf\<name>.txt` | 每行一个置信度，**行序与 labels 严格一一对应** |

> **为什么必须用 QImageReader**：本数据集里 okra 的 `.png` 文件内部其实是 JPEG
> 数据，`QPixmap("x.png")` 这种依赖扩展名的写法会加载失败。

### 写

只写 `labels\<name>.txt`，格式同上，建议保留 6 位小数。
没有目标的图写一个**空文件**（YOLO 靠空 txt 识别负样本）。

### 类别

```yaml
0: fresh     # 完好可食用，框住整个果蔬
1: rotten    # 已腐烂变质，同样框住整个果蔬
```

**顺序一旦定了就不能改**，否则所有标签错位。

---

## 5. 质量控制的几个坑

### 5.1 种子模型的伪标签不能直接当训练数据

用 50 张训出来的模型，mAP50 大概只有 0.2~0.5，漏检和误检都会有不少。
**人工微调这一步在 PPT 里是评分点，不能省**。否则错误标签会被最终模型
当成真理学进去，指标反而比不用自动打标更差。

建议复核优先级：`needs_review.txt`（所有框置信度都低）> `no_detection.txt`
（一个框都没检出）> 其余。

### 5.2 `--conf` 故意调低到 0.15

伪标签宁滥勿缺：**漏掉的框人工很难补，多余的框人工一删就行**。
如果发现框太碎太多，再往上调到 0.25~0.3。

### 5.3 类别不平衡仍然存在

去重后 `okra_rotten` 只有 338 张，`apple_rotten` 有 2943 张，差 8.7 倍。
**交作业必须分类别报告 AP**（`train_yolo.py` 已经会自动打印分类别指标），
否则小类的糟糕表现会被总体 mAP 掩盖。

### 5.4 划分要按图片随机，不能按果蔬个体随机

同一根果蔬的不同角度照片如果跨了 train/val，就是数据泄漏。
本项目每张图都是独立文件、没有个体 ID，所以按图片随机即可；
但如果后续你自己补拍同一果蔬的多张照片，要按个体分组划分。

---

## 6. 实测数据（供报告引用）

### 数据集清洗结果

| 类别 | 原始文件数 | 去重后 | 重复数 |
|---|---:|---:|---:|
| okra_fresh | 1005 | 635 | 370 |
| okra_rotten | 562 | 338 | 224 |
| apple_fresh | 3215 | 2088 | 1127 |
| apple_rotten | 4236 | 2943 | 1293 |
| **合计** | **9018** | **6004** | **3014（33.4%）** |

- okra 的 `Test` 目录 **100% 是 `Train` 的副本**（370/370、224/224）
- 去重后总体积约 **703.6 MB**
- **原始 Train/Test 划分作废**，必须重新划分

### 重复的证据（SHA-256 完全相同）

| 文件 | SHA-256 |
|---|---|
| `Train/freshokra/o_f001.png` | `faa895d59c4e72295b81b6d235b18e93cbda6139ef9412b765f80f524198a90a` |
| `Test/freshokra/o_f001.png` | `faa895d59c4e72295b81b6d235b18e93cbda6139ef9412b765f80f524198a90a` |
| `Train/freshapples/a_f001.png` | `f1b8936404a8e8afd170ffa559a3d2d160702e0ef98ea8b070e17b19b0d6ed39` |
| `Test/freshapples/a_f001.png` | `f1b8936404a8e8afd170ffa559a3d2d160702e0ef98ea8b070e17b19b0d6ed39` |
