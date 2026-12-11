# 果蔬新鲜度检测桌面应用（Qt + YOLO11 + ONNX Runtime + SQLite）

课程作业「集成 AI 算法的桌面应用程序研发」的实现。一个 Qt Widgets 桌面程序，
把果蔬的 fresh / rotten 检测从**标注**一路串到**部署**，中间每一步都在界面上可操作、
可观察、可复现。

## 一条链路

```
数据集(6004 张) → Qt 标注工具(自动打框 + 人工补漏) → 切分 data.yaml → YOLO11 训练
               → INT8 量化 → C++ ONNX Runtime 推理 → 结果入库 → 统计可视化
```

对应 PPT 的必做项：标注 / 训练 / 模型量化 / 图像分析 + 数据库与结果可视化。
可选加分项里的「视频分析」保留了 `track_id` / `frame_index` 两个字段，暂未实现界面。

## 七个页面

| 页面 | 干什么 | 关键实现 |
|---|---|---|
| 首页 | 统计信息：总数 / 已标 / 待标 / 框数 / 进度，类别分布柱状图，标记者工作量 | `v_dataset_progress` 等 6 个视图 |
| 数据集 | 登记目录、导入图片、管类别、切分生成 `data.yaml` | `dataset` / `dataset_class` / `image` |
| 标注 | 放大缩小旋转平移、画框改类、**自动打框**、导出 YOLO txt | 保存时同时写 txt 与 `bbox` 表 |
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

### 数据标注：先自动打框，再人工补漏

数据集本身**一张标注都没有**。6004 张全手标不现实，默认走这条：

```bash
# 1. 全量生成预标注框（不需要模型、不需要 GPU，48 秒跑完 6000 张）
python tools/auto_box.py --source dataset_for_labeling --out work/pseudo \
       --skip-labeled-dir work/seed

# 2. 打开程序复核：文件 → 打开图片目录 → work/pseudo
#    6004 张已经全带框了，你只需要看框正不正、类别对不对，改完 Ctrl+S
#    单张重框按 A（自动打框）

# 3. 切分成训练集
python tools/split_dataset.py --source work/pseudo --out work/dataset \
       --val 0.2 --names fresh rotten --mode link
```

**这一步没有用 YOLO，是有原因的。** 拿 `work/deploy/best.onnx`（COCO 80 类）实测了 160 张：

| 组 | 检出「apple」的比例 | 说明 |
|---|---|---|
| apple_fresh | 82% | conf 中位 0.65，可以用 |
| apple_rotten | **30%** | 腐烂后外观变了，COCO 的 apple 认不出 |
| okra_fresh | 2% | 框只有全图 2.5% 面积，纯噪声 |
| okra_rotten | 5% | 同上 |

只能覆盖全库 28%，而 6004 张里 16% 是秋葵，等于白跑一半。

改用**非白像素的最大连通域**定位「内容区域」。抽样看下来，四组图全部是
「白色/浅色画布 + 中间嵌一张照片」的构图（电商图、实拍图、田间照都这样），
主体和画布之间有一条干净白边。实测：

- 与你手标的 7 个框：**IoU 中位 0.86**（最低 0.777）
- 全量 5997 张：**0 失败**，48 秒
- 无监督质检（框内前景填充率 0.816、框外残留 0.115）：0 张可疑

类别不靠模型猜 —— 数据集的标签本来就是图片级的，`apple_fresh_0001.png`
的类别从文件名就能读出来，自动化的只有「位置」这一件事。

**框生成后可以直接改。** 自动打框生成的那个框是**选中态**，四角带白色手柄：

| 想做什么 | 操作 |
|---|---|
| 整个框挪位置 | 在框内按住左键拖 |
| 缩小/放大框 | 拽四角的白色手柄（不用先点选中，鼠标停在角上就有对角光标） |
| 收掉框进去的背景 | 拖手柄往里收，框贴住主体外轮廓即可 |
| 删掉重画 | `Delete` 删框，`D` 回到画框模式重新拉 |
| 改类别 | `V` 点中框 → 右侧点类别 → 「应用到选中框」→ `Ctrl+S` |

拖动过程中状态栏右侧会**实时显示**当前框的 `x/y` 与宽×高，改没改对一眼就能看出来。

#### 类别跟着图片走

切图时右侧类别面板会**自动跳到这张图该有的类别**，不用手动点：

| 情况 | 依据 | 例子 |
|---|---|---|
| 这张图已有框 | 以框上标的类别为准（多数票） | 你手工把 `okra_rotten_0157` 改成了 rotten，再进来还是 rotten |
| 没有框 | 从文件名里认类别名 | `apple_fresh_0001.png` → fresh；`okra_rotten_0330.png` → rotten |
| 都认不出 | 保持原样，不硬猜 | 自定义类别名、文件名不带类别 |

文件名匹配是按分隔符切词后比对，`apple_freshness.png` 这种不会误判成 `fresh`。
**已经粘着标错的那批，现在逐张翻一遍就能修**：切到图 → 类别已对 → 拉个框按 `Ctrl+S`；
或者 `V` 点中已有的框 → 右侧选对类别 → 「应用到选中框」→ `Ctrl+S`。

框的语义要说清：它框的是**画面里那张内容照片的区域**，不是果实的精确轮廓。
主体撑满画幅的图（678 张，占 11%）框会退化成整图，这是对的，不是 bug ——
这种图想收窄就自己拽手柄，或者干脆不框（整图即主体）。

#### 手工标种子（可选，想要更高质量时）

```bash
python tools/pick_seed.py       # 分层挑图到 work/seed：硬链接，几乎不占硬盘
# apple_fresh 28 / apple_rotten 28 / okra_fresh 24 / okra_rotten 20
```

然后 **文件 → 打开图片目录 → `work/seed`**，左侧「未标注(100)」逐张画框：

- 类别**不用手动点**：切到哪张图，右侧就自动选中这张图的类别（见上一节的规则）；
  只有想整体改成另一类时才去点面板
- 一张图里有几个果子就画几个框，框住**果实轮廓**、不要把背景框进来
- `Ctrl+S` 保存（同时写 txt 和 `bbox` 表），再点「下一张」
- 100 张按每张 15 秒算，约 25 分钟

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
| `--autobox-test <图片>` | 只跑自动打框算法，打印像素框与 YOLO 归一化坐标 |
| `--autobox-ui` | 打开目录 → 真调一次「自动打框」→ 截图 `app/docs/autobox_ui.png` 后退出 |
| `--drag-test` | 用真鼠标事件拖框、拉角，打印前后坐标，验证框真的能改 |
| `--class-test <N>` | 依次切前 N 张图，报告推断类别与面板/画布是否一致 |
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
  伪标签也已经生成并切分好（`work/dataset`，train 4803 / val 1201），
  只差最后一步 `tools/train_yolo.py` 开跑。
- **伪标签是「位置对、语义弱」**：框来自前景分割，类别来自文件名。训出来的模型
  学到的是「框住画面里的主体」，不是「挑剔地找果实」。对课程作业够用，
  但它不会比人工标注训出来的更准 —— 这是用 48 秒换 25 小时的代价，要讲清楚。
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
| 自动打框算法 | `--autobox-test` 与 `tools/auto_box.py` 对同一张图 | 坐标一致（xc 完全相同），面积差 0.6% |
| 自动打框按钮 | `--autobox-ui` 真调一次再截图 | 已生成 1 个 fresh 框，占画面 85%，列表同步标 `[1] *`，框为选中态 |
| 框能拖能改 | `--drag-test` 用真鼠标事件拖内部 / 拉右下角 | 拖动位移 +21.9,+16.4；拉角 141×116 → 119×94；未选中也能直接拉角 |
| 类别跟着图走 | `--class-test 8` 连切 8 张不同类别的图 | 8/8 一致；框标 rotten 的 `apple_fresh_*` 也按框走，不被文件名覆盖 |
| 全量预标注 | `tools/auto_box.py` 跑 5997 张 | 0 失败，48 秒，类别数与数据集完全对得上 |
| C/S 服务端 | `python tools/api_server.py --selftest` | 10 条断言全过 |
| 数据库结构 | `python tools/check_schema.py` | 建表/视图/约束全过 |
| 静态一致性 | `python tools/check_app.py` | 33 个 C++ 文件 + 工具脚本 + schema，无问题 |
