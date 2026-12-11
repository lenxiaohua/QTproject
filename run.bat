@echo off
REM ---------------------------------------------------------------
REM  Run the app with the Qt runtime on PATH.
REM  build\bin only contains the exe + onnxruntime, Qt DLLs are not
REM  bundled, so double-clicking the exe gives "Qt6Widgets.dll missing".
REM
REM  Usage:
REM    run.bat                 normal start
REM    run.bat --open work\seed
REM    run.bat --db work\ui_test.db
REM
REM  Keep pure ASCII (cmd.exe reads .bat with the OEM code page).
REM ---------------------------------------------------------------
setlocal
set "QT_BIN=E:\Qt\6.12.0\mingw_64\bin"
set "MINGW_BIN=E:\Qt\Tools\mingw1310_64\bin"
set "EXE=%~dp0build\bin\FruitFreshnessDetector.exe"

if not exist "%EXE%" (
  echo [run.bat] not built yet: %EXE%
  echo [run.bat] run build.bat first
  exit /b 1
)
if not exist "%QT_BIN%\Qt6Widgets.dll" (
  echo [run.bat] Qt runtime not found: %QT_BIN%
  exit /b 1
)

set "PATH=%QT_BIN%;%MINGW_BIN%;%PATH%"
"%EXE%" %*
