@echo off
rem ============================================================================
rem  build.bat -- one-click build (Windows + Qt mingw kit + ONNX Runtime)
rem
rem  Why this file exists: the Qt mingw kit is not on PATH, and cmake/ninja live
rem  under Qt\Tools. Typing three export lines by hand every time invites typos.
rem
rem  Usage:
rem    build.bat            build Release into build\
rem    build.bat Debug      build Debug into build-dbg\ (console subsystem)
rem    build.bat clean      remove both build directories
rem
rem  On a new machine only the three variables below need changing.
rem
rem  NOTE: keep this file pure ASCII. cmd.exe parses .bat with the system ANSI
rem  code page (GBK on Chinese Windows), so UTF-8 Chinese comments corrupt the
rem  commands that follow them.
rem ============================================================================
setlocal

set QT_DIR=E:\Qt\6.12.0\mingw_64
set MINGW_DIR=E:\Qt\Tools\mingw1310_64
set ORT_ROOT=E:\ort
set CMAKE_DIR=E:\Qt\Tools\CMake_64\bin
set NINJA_DIR=E:\Qt\Tools\Ninja

set MODE=%~1
if "%MODE%"=="" set MODE=Release

if /I "%MODE%"=="clean" (
    echo [build] removing build directories...
    if exist build     rmdir /s /q build
    if exist build-dbg rmdir /s /q build-dbg
    echo [build] done
    exit /b 0
)

rem ---- Preflight: say what is missing instead of dumping compiler noise ----
if not exist "%QT_DIR%\bin\qmake.exe" (
    echo [ERROR] Qt not found: %QT_DIR%
    echo         edit QT_DIR at the top of build.bat
    exit /b 2
)
if not exist "%MINGW_DIR%\bin\g++.exe" (
    echo [ERROR] MinGW not found: %MINGW_DIR%
    exit /b 2
)
if not exist "%ORT_ROOT%\include\onnxruntime_cxx_api.h" (
    echo [ERROR] ONNX Runtime not found: %ORT_ROOT%
    echo         download onnxruntime-win-x64-*.zip ^(CPU^), extract, set ORT_ROOT
    exit /b 3
)

set PATH=%MINGW_DIR%\bin;%QT_DIR%\bin;%NINJA_DIR%;%CMAKE_DIR%;%PATH%

if /I "%MODE%"=="Debug" (
    set BUILD_DIR=build-dbg
    set BUILD_TYPE=Debug
    set EXTRA=-DAPP_CONSOLE=ON
) else (
    set BUILD_DIR=build
    set BUILD_TYPE=Release
    set EXTRA=
)

echo [build] Qt   = %QT_DIR%
echo [build] ORT  = %ORT_ROOT%
echo [build] mode = %BUILD_TYPE%  -^>  %BUILD_DIR%\

cmake -S app -B %BUILD_DIR% -G Ninja -DCMAKE_BUILD_TYPE=%BUILD_TYPE% -DCMAKE_PREFIX_PATH=%QT_DIR% -DONNXRUNTIME_ROOT=%ORT_ROOT% %EXTRA%
if errorlevel 1 (
    echo [ERROR] cmake configure failed
    exit /b 4
)

cmake --build %BUILD_DIR% -j 8
if errorlevel 1 (
    echo [ERROR] build failed
    exit /b 5
)

echo.
echo [build] OK: %BUILD_DIR%\bin\FruitFreshnessDetector.exe
echo [build] self check: %BUILD_DIR%\bin\FruitFreshnessDetector.exe --smoke-test
endlocal
