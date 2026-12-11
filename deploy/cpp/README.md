# C++ / Qt 端部署：加载量化后的 YOLO ONNX 模型

对应 PPT slide 34：「Python 端量化，C++ 端加载量化后的模型并进行推理」。

---

## 0. 文件说明

| 文件 | 作用 |
|---|---|
| `main.cpp` | 单文件完整示例：letterbox 预处理 → ORT 推理 → 解码 → NMS → 画框 |
| `yolo_ort_demo.pro` | qmake 工程文件，Qt Creator 直接打开即可 |

**这个示例包含的是完整可用的推理链路**，不是伪代码。三件必须自己做的事：
1. **letterbox 预处理**——和 Python 端逐行对齐
2. **解码检测头**——输出是原始 head，不是最终框
3. **NMS**——见下

> ⚠️ **为什么 NMS 要自己写**：ultralytics 导出时如果加 `nms=True`，会引入
> `EfficientNMS_TRT` 算子，**只有 TensorRT 支持，ONNX Runtime 的 CPU 端会直接
> 报错**。所以 `tools/export_quantize.py` 固定 `nms=False`，NMS 放在这里做。

---

## 1. 准备依赖

### 1.1 ONNX Runtime

去 https://github.com/microsoft/onnxruntime/releases 下载：

| 用途 | 下载哪个 |
|---|---|
| 只用 CPU | `onnxruntime-win-x64-1.17.0.zip` |
| 有 NVIDIA GPU | `onnxruntime-win-x64-gpu-1.17.0.zip` |

解压后放到比如 `D:\third_party\onnxruntime\`，目录结构应为：

```
D:\third_party\onnxruntime\
    include\   onnxruntime_cxx_api.h  onnxruntime_c_api.h ...
    lib\       onnxruntime.lib
    bin\       onnxruntime.dll
```

然后设环境变量（或直接改 `.pro` 里的 `ORT_DIR`）：

```powershell
[Environment]::SetEnvironmentVariable('ORT_DIR', 'D:\third_party\onnxruntime', 'User')
```

### 1.2 OpenCV

用你 Qt 套件对应的那份：

| Qt 套件 | 用 OpenCV 的哪个目录 |
|---|---|
| **MinGW** | `opencv\build\x64\mingw\lib` |
| **MSVC** | `opencv\build\x64\vc16\lib` |

```powershell
[Environment]::SetEnvironmentVariable('OPENCV_DIR', 'D:\opencv\build', 'User')
```

> ⚠️ **编译器必须一致**：MSVC 编译的 OpenCV 不能配 MinGW 用，反之亦然。
> 混用会在链接期报一堆 `undefined reference`。

---

## 2. ⚠️ 最大的一个坑：MinGW 链接 ONNX Runtime

**ONNX Runtime 官网发的 Windows 预编译包是 MSVC 编译的**。MinGW 的 `ld` 去链
MSVC 生成的 `.lib` 导入库，**经常失败**（报 `undefined reference to
OrtGetApiBase` 之类）。

三个解决方案，按推荐顺序：

### 方案 A（最推荐）：这个子项目用 MSVC 套件

ONNX Runtime 官方就是 MSVC 生态，用 MSVC 零折腾。在 Qt Creator 里给这个工程
单独选 MSVC 套件即可（注意 OpenCV 也要换成 `vc16` 那份）。

### 方案 B：给 MinGW 生成专用的导入库

在 ONNX Runtime 的 `bin` 目录下执行（MinGW 自带这两个工具）：

```bash
gendef onnxruntime.dll
dlltool -d onnxruntime.def -l libonnxruntime.a -D onnxruntime.dll
```

把生成的 `libonnxruntime.a` 放到一个目录，然后 `.pro` 里改成：

```qmake
LIBS += -L$$PWD/mingw_import -lonnxruntime
```

### 方案 C：运行时动态加载

用 `QLibrary` / `LoadLibrary` 手动取 `OrtGetApiBase` 函数指针。代码量翻几倍，
除非有特殊需求否则不建议。

---

## 3. 编译

### 方式一：Qt Creator

1. 用 Qt Creator 打开 `yolo_ort_demo.pro`
2. 选好套件（建议 MSVC），确保 `ORT_DIR` / `OPENCV_DIR` 环境变量已设
3. 构建运行

### 方式二：命令行（MinGW）

```bash
cd deploy/cpp
qmake yolo_ort_demo.pro
mingw32-make release
```

---

## 4. 运行前必须拷 DLL

把下面这些 DLL 拷到**可执行文件所在目录**（`release\` 或 `build\...\`），
否则一运行就弹「找不到 xxx.dll」：

```
onnxruntime.dll                         <- 从 ORT 的 bin\ 拷
libopencv_core460.dll                   <- MinGW 版（MSVC 版叫 opencv_core460.dll）
libopencv_imgproc460.dll
libopencv_imgcodecs460.dll
```

如果用 GPU 版 ORT，还要额外拷：

```
onnxruntime_providers_shared.dll
onnxruntime_providers_cuda.dll
```

---

## 5. 运行

```bash
# 用零参数以外的最简形式（默认类别名 fresh / rotten）
yolo_ort_demo.exe best_int8.onnx ..\..\dataset_for_labeling\okra_fresh_0001.png

# 显式指定类别名（顺序必须和 data.yaml 里 names 的顺序一致！）
yolo_ort_demo.exe best_int8.onnx test.png fresh rotten
```

输出示例：

```
[输入] 图片尺寸: 450 x 320
[ORT] 模型加载成功: best_int8.onnx
[ORT] 输入: images
[ORT] 输出数: 1
[结果] 检出目标数: 2
  #1 fresh 0.87  bbox=[120,88,96,104]
  #2 rotten 0.41  bbox=[280,150,88,92]
[输出] 结果图已保存: test.png_result.jpg
```

`fresh` 画绿框，`rotten` 画红框，方便肉眼检查。

---

## 6. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `undefined reference to OrtGetApiBase` | MinGW 链 MSVC 导入库，见第 2 节 |
| `Ort::Session` 构造抛异常 | 模型路径含中文时用宽字符串（代码已处理）；确认 onnxruntime.dll 在位 |
| 检出全是乱七八糟的框 | 预处理没对齐：letterbox 的 114 填充、BGR→RGB、/255，三者缺一不可 |
| 一个框都检不出 | 置信度阈值太高（示例用 0.25）；或类别数取错 |
| 报 `EfficientNMS_TRT not implemented` | 模型导出时误用了 `nms=True`，重新导出 |
| INT8 模型和 FP32 结果差很多 | 校准集太少或不均衡，加大 `--calib-count`，或改用 `--method dynamic` |

---

## 7. ★ 一个重要但反直觉的事实

**INT8 量化模型的输入输出依然是 float32。**

量化/反量化算子（`QuantizeLinear` / `DequantizeLinear`）已经嵌进 ONNX 图里了。
所以：

- C++ 端代码**一行都不用改**，`best.onnx` 和 `best_int8.onnx` 用同一个
  程序就能跑；
- 速度提升来自图内部用 INT8 做矩阵乘，不是来自你传进去的数据类型。

所以你不需要在 C++ 里做任何 `int8` 转换——看到「量化模型」就以为要自己转
数据类型，是个很常见的误解。

---

## 8. 接进 Qt Widgets 界面

`main.cpp` 末尾有 `QImage ↔ cv::Mat` 互转的示例代码（注意 `clone()` 那个坑：
不 clone 的话 `QImage` 析构后指针悬空）。

长任务（训练、自动打标、视频批量推理）**不要卡在 UI 线程**，否则界面假死：

- 训练 / 打标 → `QProcess` 起 Python 子进程，信号连到 `QTextEdit`
  （见 `tools/train_yolo.py` 的 `--qt-mode`）
- 视频逐帧推理 → `QThread` + 信号槽回传每一帧的结果
