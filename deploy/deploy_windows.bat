@echo off
setlocal EnableExtensions EnableDelayedExpansion
pushd "%~dp0.."

REM ===========================================================================
REM  单机部署：把 exe 变成"拷到别人电脑双击就能跑"的绿色目录
REM
REM  用法：
REM    deploy\deploy_windows.bat
REM    deploy\deploy_windows.bat build  E:\Qt\6.8.0\mingw_64
REM
REM  做四件事：
REM    1) windeployqt 补齐 Qt DLL 与 plugins
REM    2) 拷 onnxruntime.dll（漏了它，推理页一开就崩）
REM    3) 校验平台插件 qt6sql/qsqlite（漏了它，数据库打不开）
REM    4) 放一份 config.ini 和模型，让 config 里的相对路径能解析
REM
REM  退出码：0 成功 / 2 找不到 exe / 3 找不到 windeployqt / 4 windeployqt 失败
REM          5 缺 platforms 插件 / 6 缺关键 DLL
REM ===========================================================================

set "BUILD_DIR=%~1"
if "%BUILD_DIR%"=="" set "BUILD_DIR=build"

set "QT_PREFIX=%~2"
if "%QT_PREFIX%"=="" if defined CMAKE_PREFIX_PATH set "QT_PREFIX=%CMAKE_PREFIX_PATH%"
if "%QT_PREFIX%"=="" if defined QTDIR set "QT_PREFIX=%QTDIR%"
if not "%QT_PREFIX%"=="" if "%QT_PREFIX:~-1%"=="\" set "QT_PREFIX=%QT_PREFIX:~0,-1%"

set "EXE=%BUILD_DIR%\bin\FruitFreshnessDetector.exe"
if not exist "%EXE%" (
    echo [ERROR] not found: %EXE%
    echo         build first:  cmake --build %BUILD_DIR% -j 8
    set "RC=2"
    goto :done
)

set "WINDEPLOYQT="
if not "%QT_PREFIX%"=="" if exist "%QT_PREFIX%\bin\windeployqt.exe" set "WINDEPLOYQT=%QT_PREFIX%\bin\windeployqt.exe"
if not defined WINDEPLOYQT (
    for /f "delims=" %%i in ('where windeployqt.exe 2^>nul') do (
        if not defined WINDEPLOYQT set "WINDEPLOYQT=%%i"
    )
)
if not defined WINDEPLOYQT (
    echo [ERROR] windeployqt.exe not found
    echo         usage: deploy\deploy_windows.bat %BUILD_DIR% ^<Qt prefix^>
    set "RC=3"
    goto :done
)

echo [1/4] windeployqt
"%WINDEPLOYQT%" --release --no-translations --no-system-d3d-compiler --no-opengl-sw "%EXE%"
if errorlevel 1 (
    echo [ERROR] windeployqt failed
    set "RC=4"
    goto :done
)

set "BIN=%BUILD_DIR%\bin"
if not exist "%BIN%\platforms\qwindows.dll" (
    echo [ERROR] missing "%BIN%\platforms\qwindows.dll"
    echo         this is the direct cause of "no Qt platform plugin could be initialized"
    set "RC=5"
    goto :done
)
echo [2/4] platform plugin qwindows.dll OK

REM ---- SQLite 驱动：Qt 的 SQL 是插件式的，没有 qsqlite.dll 就 "driver not loaded"
if not exist "%BIN%\sqldrivers\qsqlite.dll" (
    echo [ERROR] missing "%BIN%\sqldrivers\qsqlite.dll"
    echo         Qt SQL 驱动是插件，windeployqt 有时漏拷，手工从
    echo         ^<Qt^>\plugins\sqldrivers\qsqlite.dll 复制到 %BIN%\sqldrivers\
    set "RC=6"
    goto :done
)
echo [3/4] SQLite 驱动 qsqlite.dll OK

REM ---- onnxruntime.dll：不在 PATH 里也能跑；有就拷，没有给出提示
set "ORT_FOUND="
if defined ONNXRUNTIME_ROOT if exist "%ONNXRUNTIME_ROOT%\lib\onnxruntime.dll" set "ORT_FOUND=%ONNXRUNTIME_ROOT%\lib\onnxruntime.dll"
if not defined ORT_FOUND if exist "%BIN%\onnxruntime.dll" set "ORT_FOUND=%BIN%\onnxruntime.dll"
if not defined ORT_FOUND (
    for /f "delims=" %%i in ('where onnxruntime.dll 2^>nul') do (
        if not defined ORT_FOUND set "ORT_FOUND=%%i"
    )
)
if defined ORT_FOUND (
    if /I not "%ORT_FOUND%"=="%BIN%\onnxruntime.dll" copy /Y "%ORT_FOUND%" "%BIN%" >nul
    echo [4/4] onnxruntime.dll OK
) else (
    echo [WARN] 没找到 onnxruntime.dll：推理页会加载失败，其余页面正常。
    echo        把 ONNXRUNTIME_ROOT 指向解压目录，或手工拷到 %BIN%\
)

for %%d in (Qt6Core.dll Qt6Gui.dll Qt6Widgets.dll Qt6Sql.dll Qt6Charts.dll) do (
    if not exist "%BIN%\%%d" (
        echo [ERROR] missing %%d
        echo         Qt Charts / Qt SQL 没链接上？检查 CMake 的 COMPONENTS
        set "RC=6"
        goto :done
    )
)

REM ---- 配置与模型：放进来才能用相对路径解析（config.ini 的 paths 相对"项目根"）
if not exist "%BIN%\config.ini" copy /Y "app\config.ini" "%BIN%" >nul
if exist "work\deploy\best_int8.onnx" (
    if not exist "%BIN%\models" mkdir "%BIN%\models"
    copy /Y "work\deploy\best_int8.onnx" "%BIN%\models\" >nul
    echo       模型已拷到 %BIN%\models\best_int8.onnx
)

echo.
echo 部署完成。运行：
echo    "%EXE%"
echo.
echo 注意：config.ini 里的路径是相对的，默认相对"项目根"。
echo       要单独拷走这个目录，请把 [paths] database 改成绝对路径，
echo       或把 work\qtproject.db 一起带上。
set "RC=0"

:done
popd
exit /b %RC%
