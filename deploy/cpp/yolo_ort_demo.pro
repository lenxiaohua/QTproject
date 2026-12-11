# ============================================================================
#  yolo_ort_demo.pro —— Qt 控制台程序，加载量化后的 YOLO ONNX 模型做推理
#  对应 PPT slide 34「C++ 端加载量化后的模型并进行推理」
#
#  用法：
#     1. 先按 README.md 把 OpenCV 和 ONNX Runtime 放到下面指定的位置
#     2. qmake yolo_ort_demo.pro && mingw32-make      (MinGW)
#        或直接用 Qt Creator 打开本文件
# ============================================================================

QT       += core
QT       -= gui                    # 控制台程序，不需要 GUI 模块
CONFIG   += console c++17
CONFIG   -= app_bundle
TEMPLATE  = app
TARGET    = yolo_ort_demo

SOURCES  += main.cpp

# ---------------------------------------------------------------------------
#  依赖路径：改成你自己机器上的实际路径
#  建议在系统环境变量里设 OPENCV_DIR 和 ORT_DIR，这样 .pro 不用改
# ---------------------------------------------------------------------------

# ---- OpenCV ----
# 例如 OPENCV_DIR = D:/opencv/build
OPENCV_DIR = $$(OPENCV_DIR)
isEmpty(OPENCV_DIR) {
    OPENCV_DIR = $$PWD/../../third_party/opencv
    message("未设置 OPENCV_DIR，回退到 $$OPENCV_DIR")
}

INCLUDEPATH += $$OPENCV_DIR/include

win32 {
    # MinGW 用这个目录；MSVC 的话改成 $$OPENCV_DIR/x64/vc16/lib
    OPENCV_LIBDIR = $$OPENCV_DIR/x64/mingw/lib
    LIBS += -L$$OPENCV_LIBDIR \
            -lopencv_core460 \
            -lopencv_imgproc460 \
            -lopencv_imgcodecs460
}

# ---- ONNX Runtime ----
# 例如 ORT_DIR = D:/onnxruntime/onnxruntime-win-x64-1.17.0
ORT_DIR = $$(ORT_DIR)
isEmpty(ORT_DIR) {
    ORT_DIR = $$PWD/../../third_party/onnxruntime
    message("未设置 ORT_DIR，回退到 $$ORT_DIR")
}

INCLUDEPATH += $$ORT_DIR/include
LIBS        += -L$$ORT_DIR/lib -lonnxruntime

# ---------------------------------------------------------------------------
#  想启用 GPU（CUDA Execution Provider）就取消下面两行的注释
#  前提：用的是 onnxruntime-gpu（GPU 版），且装了对应版本的 CUDA + cuDNN
# ---------------------------------------------------------------------------
# DEFINES += USE_CUDA_EP
# LIBS    += -lonnxruntime_providers_cuda -lonnxruntime_providers_shared
