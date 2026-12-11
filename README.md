# 果蔬新鲜度检测桌面应用（Qt + YOLO11 + ONNX Runtime + SQLite）

课程作业「集成 AI 算法的桌面应用程序研发」的实现。一个 Qt Widgets 桌面程序，
把果蔬的 fresh / rotten 检测从**标注**一路串到**部署**，中间每一步都在界面上可操作、
可观察、可复现。

## 一条链路

```
数据集(6008 张) → Qt 标注工具 → 切分 data.yaml → YOLO11 训练 → INT8 量化
                              → C++ ONNX Runtime 推理 → 结果入库 → 统计可视化
```

对应 PPT 的必做项：标注 / 训练 / 模型量化 / 图像分析 + 数据库与结果可视化。
可选加分项里的「视频分析」保留了 `track_id` / `frame_index` 两个字段，暂未实现界面。

## 七个页面

| 页面 | 干什么 | 关键实现 |
|---|---|---|
| 首页 | 统计信息：总数 / 已标 / 待标 / 框数 / 进度，类别分布柱状图，标记者工作量 | `v_dataset_progress` 等 6 个视图 |
| 数据集 | 登记目录、导入图片、管类别、切分生成 `data.yaml` | `dataset` / `dataset_class` / `image` |
| 标注 | 放大缩小旋转平移、画框改类、导出 YOLO txt | 保存时同时写 txt 与 `bbox` 表 |
| 训练 | 选 `data.yaml`、设参数、实时看 loss/mAP 曲线、可停止 | QProcess 调 `tools/train_yolo.py --qt-json` |
| 量化 | 导出 ONNX + INT8 静态量化 + FP32/INT8 对比表 | `tools/export_quantize.py` |
| 推理 | **C++ 进程内** ONNX Runtime，不再走 Python | `app/infer/OrtDetector` |
| 结果统计 | 任务下拉、类别占比饼图、置信度直方图、明细导出 CSV | `infer_task` / `detection_result` |

## 目录

```
app/
  CMakeLists.txt        唯一的构建入口
  config.ini            唯一需要改的文件（python 路径、数据库位置）
  ui/                   Qt 界面层（7 个页面 + 标注画布）
  db/                   SQLite 数据层：schema.sql + 7 个 Repo
  infer/                ONNX Runtime 推理器（不依赖 OpenCV）
tools/                  Python 侧：切分、训练、量化、自动打标、自检脚本
deploy/                 单机部署脚本 + C++ 命令行推理 demo
docs/                   数据库设计、数据集勘察、部署说明、prompt 复盘
work/                   运行产物（数据、模型、数据库），不入库
```

## 快速开始

1. 装 Qt 6.5+（含 Qt Charts / Qt SQL 模块）与 ONNX Runtime（CPU 版即可）
2. 改 `app/config.ini` 里的 `[python] interpreter`
3. 先给数据库灌数据，否则首页五张卡片全是 0：

```bash
# 从 dataset_for_labeling/manifest.csv 登记数据集，纯 stdlib，6004 张约 0.7s
python tools/import_dataset.py
# 只统计不写库：加 --dry-run；想按 4 类建库：加 --class-by group
```

4. 构建：

```bash
cmake -S app -B build -DCMAKE_PREFIX_PATH=E:/Qt/6.8.0/mingw_64 -DONNXRUNTIME_ROOT=E:/ort
cmake --build build -j 8
./build/bin/FruitFreshnessDetector.exe
```

5. 想先看界面不点鼠标：

```bash
./build/bin/FruitFreshnessDetector.exe --smoke-test
# 截图写到 app/docs/ui_home.png 等
```

## 数据流的两条约定

1. **数据库是权威源，txt 是交换格式**。保存标注时先写 `bbox` 表，再写 YOLO txt；
   两者不一致时以库为准。txt 存在图片旁边，是为了让 `split_dataset.py` 能直接配对。
2. **统计不落冗余列**。当前状态全部由视图现算（4 万行毫秒级），只有"每天的趋势"
   写 `daily_stat` 快照 —— 明细只记最后修改时间，"昨天标了多少"过一天就算不出来了。

## 和 `food_freshness`（上一版）的关系

上一版用的是 VegQual 数据集（自带 14 类 YOLO 框），推理走 Python 子进程，没有数据库。
这一版换成学校给的**无标注**数据（去重后 6004 张，原始 4 个类别目录归并为 fresh/rotten 两类），因此多出三件事：
必须自己做标注工具、必须加数据库、推理必须落到 C++。
画布交互、进程管理这些经过验证的代码是从上一版搬过来的，但数据、类别、权重都不能复用。

## 已知限制

- 本机没有 Qt 与 ORT，**C++ 未编译验证**。已做静态检查（头文件、括号、声明实现一致、
  SQL 列名、Python 语法、JSON 协议键名），见 `tools/check_app.py`。
- 视频分析、三维数据、音频、大模型 API 属于可选加分项，未实现。
- 训练/量化需要本机装 `ultralytics` + `torch`，脚本会自动检测并给出安装提示。
- **`work/deploy/*.onnx` 不是本项目训练出来的权重**。`tools/check_onnx.py` 实测输出
  张量是 `(1, 84, 8400)` —— 84 = 4 框 + **80 类 COCO**，`quant_report.json` 里
  `names` 为空、`data_yaml` 为 null、量化校准只用了 8 张图；INT8 版本所有分数为 0，
  一张目标都检不出来。要跑通推理页，必须先在 6004 张图上训练出 2 类 `best.pt` 再导出。
