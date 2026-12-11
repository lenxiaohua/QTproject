# 果蔬新鲜度检测桌面应用（Qt + YOLO11 + ONNX Runtime + SQLite）

课程作业「集成 AI 算法的桌面应用程序研发」的实现。一个 Qt Widgets 桌面程序，
把果蔬的 fresh / rotten 检测从**标注**一路串到**部署**，中间每一步都在界面上可操作、
可观察、可复现。

## 一条链路

```
数据集(6004 张) → Qt 标注工具 → 切分 data.yaml → YOLO11 训练 → INT8 量化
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

**本机已验证过的组合**（2026-12，Windows 10 x64）：

| 组件 | 版本 / 位置 |
|---|---|
| Qt | 6.12.0 mingw_64（含 Widgets / Sql / Charts）`E:/Qt/6.12.0/mingw_64` |
| 编译器 | GCC 13.1.0（Qt 自带 `E:/Qt/Tools/mingw1310_64`） |
| CMake / Ninja | 3.30.5 / `E:/Qt/Tools` |
| ONNX Runtime | 1.20.1 CPU 版，解压到 `E:/ort`（`include/` + `lib/onnxruntime.dll/.lib`） |
| SQLite | Qt 自带 `sqldrivers/qsqlite.dll`，无需另装 |
| Python | Anaconda `H:/anaconda3`，环境 **`dl312`**：Python 3.12.16 + torch 2.15.0+cu132 + ultralytics 8.4.210 + onnx 1.23 + onnxruntime 1.31 |
| GPU | RTX 5060 Ti 8 GB（`torch.cuda.is_available()` 为 True） |


1. 装 Qt（含 Qt Charts / Qt SQL 模块）与 ONNX Runtime
2. 给数据库灌数据，否则首页五张卡片全是 0：

```bash
# 从 dataset_for_labeling/manifest.csv 登记数据集，纯 stdlib，6004 张约 0.7s
python tools/import_dataset.py
# 只统计不写库：加 --dry-run；想按 4 类建库：加 --class-by group
```

3. 构建（两条路，选一条）：

```bat
build.bat            :: 一键：Release 到 build\bin
build.bat Debug      :: 控制台子系统，能看到 qDebug 输出
build.bat clean      :: 清掉 build 与 build-dbg 两个目录
```

换机器只改 `build.bat` 顶部的 `QT_DIR` / `MINGW_DIR` / `ORT_ROOT` 三行。

启动用 `run.bat`：它把 Qt 的 `bin` 塞进 PATH 再拉起程序 —— `build\bin` 里只有 exe 和
onnxruntime，没有 Qt 的 DLL，**直接双击 exe 会报找不到 `Qt6Widgets.dll`**。
想双击也能跑，就 `windeployqt build\bin\FruitFreshnessDetector.exe` 把运行库摊进去。

不想用脚本就手敲：

```bash
cmake -S app -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH=E:/Qt/6.12.0/mingw_64 \
      -DONNXRUNTIME_ROOT=E:/ort
cmake --build build -j 8
./build/bin/FruitFreshnessDetector.exe
```

### Python 环境

Python 侧统一用 Anaconda 的 `dl312`（`torch` / `ultralytics` / `onnx` 都在里面）。
`H:\anaconda3\envs\dl312` 已写进用户级 `PATH` 最前面，**新开的终端里 `python` 就是它**：

```bat
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
:: 2.15.0+cu132 True
```

`app/config.ini` 的 `[python] interpreter` 也已指向
`H:/anaconda3/envs/dl312/python.exe`，训练页 / 量化页调子进程时不用再手填。

已经在用的终端（包括 IDE 里的集成终端）不会自动刷新 PATH，用 `tools\env.bat` 补一下：

```bat
tools\env.bat                                   :: 开一个已激活的 cmd
tools\env.bat python tools\check_schema.py      :: 只跑一条命令
```

工作目录在 `H:` 之外（比如本项目在 `G:`）时，`conda activate` 需要先 `conda init`；
`env.bat` 直接改 PATH，不依赖 conda 的 hook，任何盘符都能用。

### 先手标 100 张种子

数据集本身**一张标注都没有**，全标 6004 张不现实，所以走这条路：
人工标 100 张 → 训种子模型 → `auto_label.py` 批量伪标签 → 人工只复核低置信度那批。

```bash
python tools/pick_seed.py       # 分层挑图到 work/seed：硬链接，几乎不占硬盘
# apple_fresh 28 / apple_rotten 28 / okra_fresh 24 / okra_rotten 20
# okra_rotten 全库只有 338 张，故意多给 —— 按比例抽只剩 6 张，稀有一类直接学不会
```

然后打开程序 → **文件 → 打开图片目录 → `work/seed`**，左侧「未标注(100)」逐张画框：

- 类别面板里先点中 `fresh` 或 `rotten`，新画的框就用这个类；
- 一张图里有几个果子就画几个框，框住**果实轮廓**、不要把背景框进来；
- `Ctrl+S` 保存（同时写 txt 和 `bbox` 表），再点「下一张」；
- 100 张按每张 15 秒算，约 25 分钟。

种子目录会被自动登记成一条数据集（`root_path` 指过去），所以标注页顶部的
「已标注 / 未标注」和首页进度条都能看到真实进度。

> `build.bat` 里必须保持纯 ASCII。cmd.exe 按系统 ANSI 码页（中文 Windows 是 GBK）
> 解析批处理，写成 UTF-8 中文注释会把后面的命令切碎，报一堆
> `'_DIR' 不是内部或外部命令`。

调试时加 `-DAPP_CONSOLE=ON`：换成控制台子系统，`qDebug` 才能打到终端
（GUI 子系统进程没有 stdout，启动失败时窗口一闪而过什么都看不到）。

## 命令行开关

界面之外留了几个自证开关，答辩和排错时比手点快：

| 开关 | 作用 |
|---|---|
| `--smoke-test` | 逐页切 7 个标签截图到 `app/docs/ui_*.png` 后退出（页面截图就是这么来的） |
| `--self-test` | 给首图写 3 个框，同时落 txt 和数据库，打印路径与框数后退出 |
| `--infer-test <图片>` | 用 C++ 推理器跑一张图，打印类别/置信度/框/耗时后退出 |
| `--model <onnx>` | 配合 `--infer-test` 指定权重 |
| `--db <文件>` | 临时换库。**只影响本次进程**，不写回 `config.ini` |
| `--open <目录>` | 启动时直接打开图片目录 |

无界面环境下截图要加 `QT_QPA_PLATFORM=offscreen`，并让 Qt 把日志写到 stderr：

```bash
QT_QPA_PLATFORM=offscreen QT_ASSUME_STDERR_HAS_CONSOLE=1 \
  ./build/bin/FruitFreshnessDetector.exe --smoke-test
```

## 界面

| 首页 | 标注 |
|---|---|
| ![首页](app/docs/ui_1_home.png) | ![标注](app/docs/ui_3_annotate.png) |

| 数据集 | 量化 |
|---|---|
| ![数据集](app/docs/ui_2_dataset.png) | ![量化](app/docs/ui_5_quantize.png) |

| 训练 | 推理 | 结果统计 |
|---|---|---|
| ![训练](app/docs/ui_4_train.png) | ![推理](app/docs/ui_6_infer.png) | ![统计](app/docs/ui_7_results.png) |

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

- **训练还没真正跑过**：依赖已经就绪（Anaconda `dl312` 里有 torch 2.15 + ultralytics 8.4 + CUDA），
  卡住的是数据——`work/data/data.yaml` 尚未切分、`bbox` 表 0 条标注。
  流程是：标注（或自动打标）→ `tools/split_dataset.py` 生成 `data.yaml` → 训练页开跑。
- **`work/deploy/*.onnx` 不是本项目训练出来的权重**，不要拿它演示「新鲜度」。
  两条独立路径（`tools/check_onnx.py` 走 Python onnxruntime，`--infer-test` 走 C++）
  测出同一结论：输出张量 `(1, 84, 8400)`，84 = 4 框 + **80 类 COCO**；
  `quant_report.json` 里 `names` 为空、`data_yaml` 为 null、量化校准只用了 8 张图。
  FP32 能检出 COCO 的 apple（`class=47`，conf≈0.80），但 **INT8 版本在四类样本上
  全部 0 检出**——这份 INT8 权重是坏的。要跑通推理页，必须先在 6004 张图上训练
  出 2 类 `best.pt` 再导出、再量化。
  > 界面不会替它编造类别名：模型类别数与数据集不一致时，类别列显示 `class 47`
  > 而不是硬套 fresh/rotten，统计页也按真实类名分组。
- **数据库目前 0 条标注**。`image` 表有 6004 行，`bbox` 是空的——这是真实状态，
  首页的 0.0% 不是 bug。填标注要么用标注页手工标，要么等训练出模型后跑自动打标。
- 视频分析、三维数据、音频、大模型 API 属于可选加分项，未实现
  （`detection_result` 已留 `track_id` / `frame_index` 两个字段）。

## 已经验证过什么

| 验证项 | 手段 | 结果 |
|---|---|---|
| 能否编译链接 | GCC 13.1 + Qt 6.12 + ORT 1.20.1，Release/Debug 两套 | 通过，产物 1.4 MB |
| 界面能否建起来 | `--smoke-test` 逐页截图 7 张 | 通过，截图见上 |
| 标注 → txt → 数据库 | `--self-test` 写 3 个框后查库 | txt 3 行、`bbox` 3 行、视图联动正确 |
| C++ ORT 推理 | `--infer-test` 跑真实图片 | 通过，28~66 ms/张，框位置正确 |
| C/S 服务端 | `python tools/api_server.py --selftest` | 10 条断言全过 |
| 数据库结构 | `python tools/check_schema.py` | 建表/视图/约束全过 |
| 静态一致性 | `python tools/check_app.py` | 33 个 C++ 文件 + 工具脚本 + schema，无问题 |
