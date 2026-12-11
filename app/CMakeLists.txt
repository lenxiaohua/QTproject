cmake_minimum_required(VERSION 3.21)

project(FruitFreshnessDetector
    VERSION 0.3.0
    DESCRIPTION "果蔬新鲜度检测：Qt Widgets + YOLO11 + ONNX Runtime + SQLite"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_AUTOUIC ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# ---------------------------------------------------------------------------
# Qt：不写死任何安装路径。
#   Qt Creator 会自动传 CMAKE_PREFIX_PATH；
#   命令行：cmake -S app -B build -DCMAKE_PREFIX_PATH=E:/Qt/6.8.0/mingw_64
# ---------------------------------------------------------------------------
find_package(QT NAMES Qt6 Qt5 REQUIRED COMPONENTS Widgets Sql Charts)
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Widgets Sql Charts)

# ---------------------------------------------------------------------------
# ONNX Runtime：优先读缓存变量，其次读环境变量 ONNXRUNTIME_ROOT
#   目录结构要求：
#       <ORT>/include/onnxruntime_cxx_api.h
#       <ORT>/lib/onnxruntime.lib   （或 .so）
#   没有 ORT 就编译不了推理页，这里直接报错并给出提示，而不是悄悄跳过。
# ---------------------------------------------------------------------------
set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "ONNX Runtime 根目录")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    HINTS ${ONNXRUNTIME_ROOT}/include)
find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    HINTS ${ONNXRUNTIME_ROOT}/lib ${ONNXRUNTIME_ROOT}/lib/x64)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
    message(FATAL_ERROR
        "找不到 ONNX Runtime。\n"
        "  1) 下载 onnxruntime-win-x64-*.zip（CPU 版即可）\n"
        "  2) 解压后 cmake -DONNXRUNTIME_ROOT=<解压目录> 重新配置\n"
        "  或设置环境变量 ONNXRUNTIME_ROOT\n"
        "  目录里应当有 include/onnxruntime_cxx_api.h 与 lib/onnxruntime.lib")
endif()

set(APP_SOURCES
    ui/main.cpp
    ui/MainWindow.cpp        ui/MainWindow.h
    ui/AppConfig.cpp         ui/AppConfig.h
    ui/AppContext.cpp        ui/AppContext.h
    ui/DashboardPage.cpp     ui/DashboardPage.h
    ui/DatasetPage.cpp       ui/DatasetPage.h
    ui/TrainPage.cpp         ui/TrainPage.h
    ui/QuantizePage.cpp      ui/QuantizePage.h
    ui/InferPage.cpp         ui/InferPage.h
    ui/ResultsPage.cpp       ui/ResultsPage.h
    ui/JsonProcessJob.cpp    ui/JsonProcessJob.h
    ui/CanvasView.cpp        ui/CanvasView.h
    ui/CanvasScene.cpp       ui/CanvasScene.h
    ui/AutoBoxer.cpp         ui/AutoBoxer.h
    ui/BoxItem.cpp           ui/BoxItem.h
    ui/ClassPanel.cpp        ui/ClassPanel.h
    ui/AnnotationBox.h
    infer/OrtDetector.cpp    infer/OrtDetector.h
    db/Db.cpp                db/Db.h
    db/UserRepo.cpp          db/UserRepo.h
    db/CatalogRepo.cpp       db/CatalogRepo.h
    db/ImageRepo.cpp         db/ImageRepo.h
    db/TrainRepo.cpp         db/TrainRepo.h
    db/InferRepo.cpp         db/InferRepo.h
    db/StatRepo.cpp          db/StatRepo.h
    db/Entities.h
    db/db.qrc
)

# 默认按 GUI 子系统构建（双击不弹黑框）。调试时用 -DAPP_CONSOLE=ON 换成控制台
# 子系统，这样 qDebug / qWarning 才能打到终端 —— GUI 子系统的进程没有 stdout，
# 启动失败时窗口一闪而过，什么都看不到。
option(APP_CONSOLE "以控制台子系统构建，便于看到 qDebug 输出（调试用）" OFF)

if(WIN32 AND NOT APP_CONSOLE)
    add_executable(FruitFreshnessDetector WIN32 ${APP_SOURCES})
else()
    add_executable(FruitFreshnessDetector ${APP_SOURCES})
endif()

target_include_directories(FruitFreshnessDetector PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/ui
    ${CMAKE_CURRENT_SOURCE_DIR}/db
    ${CMAKE_CURRENT_SOURCE_DIR}/infer
    ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_libraries(FruitFreshnessDetector PRIVATE
    Qt${QT_VERSION_MAJOR}::Widgets
    Qt${QT_VERSION_MAJOR}::Sql
    Qt${QT_VERSION_MAJOR}::Charts
    ${ONNXRUNTIME_LIBRARY}
)

# 项目根：用于定位 tools/、dataset_for_labeling/、app/config.ini
target_compile_definitions(FruitFreshnessDetector PRIVATE
    QTPROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/.."
)

if(MSVC)
    target_compile_options(FruitFreshnessDetector PRIVATE /utf-8 /W3)
else()
    # 不要加 -fexec-charset=UTF-8：它会让 GCC 在处理 Qt 的 u"" 字面量
    # （QStringLiteral 在 Qt6 展开成 u"..."）时把数据写坏，表现为中文变乱码、
    # QString 长度对但内容是垃圾、QString::toUtf8() 出空字节。
    # MinGW 的窄字符串默认就是 UTF-8，Qt6 也一律按 UTF-8 解释 const char*，
    # 所以只需要声明源文件是 UTF-8 就够了。
    target_compile_options(FruitFreshnessDetector PRIVATE
        -finput-charset=UTF-8 -Wall -Wextra)
endif()

set_target_properties(FruitFreshnessDetector PROPERTIES WIN32_EXECUTABLE TRUE)

# Windows 下把 onnxruntime.dll 拷到 exe 旁边，双击才能跑起来
if(WIN32)
    get_filename_component(_ort_dir "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
    file(GLOB _ort_dlls "${_ort_dir}/onnxruntime*.dll")
    if(_ort_dlls)
        add_custom_command(TARGET FruitFreshnessDetector POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_ort_dlls}
                    $<TARGET_FILE_DIR:FruitFreshnessDetector>)
    endif()
endif()

install(TARGETS FruitFreshnessDetector RUNTIME DESTINATION bin)
