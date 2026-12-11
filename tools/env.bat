@echo off
REM ---------------------------------------------------------------
REM  Activate the Anaconda environment this project depends on.
REM  Env "dl312": Python 3.12.16 + torch 2.15.0 (cu132) + ultralytics 8.4
REM
REM  Usage:
REM    tools\env.bat                            open a cmd with the env active
REM    tools\env.bat python tools\check_app.py   run one command inside the env
REM
REM  Keep this file pure ASCII: cmd.exe reads .bat with the OEM code page
REM  (GBK on zh-CN), so UTF-8 Chinese comments would split the commands.
REM ---------------------------------------------------------------
setlocal
set "CONDA_ROOT=H:\anaconda3"
set "CONDA_ENV=dl312"
set "ENV_ROOT=%CONDA_ROOT%\envs\%CONDA_ENV%"

if not exist "%ENV_ROOT%\python.exe" (
  echo [env.bat] missing interpreter: %ENV_ROOT%\python.exe
  exit /b 1
)

set "PATH=%ENV_ROOT%;%ENV_ROOT%\Library\mingw-w64\bin;%ENV_ROOT%\Library\usr\bin;%ENV_ROOT%\Library\bin;%ENV_ROOT%\Scripts;%CONDA_ROOT%;%CONDA_ROOT%\Library\mingw-w64\bin;%CONDA_ROOT%\Library\usr\bin;%CONDA_ROOT%\Library\bin;%CONDA_ROOT%\Scripts;%CONDA_ROOT%\condabin;%PATH%"
set "CONDA_PREFIX=%ENV_ROOT%"
set "CONDA_DEFAULT_ENV=%CONDA_ENV%"
set "CONDA_SHLVL=1"

if "%~1"=="" (
  echo [env.bat] Anaconda %CONDA_ENV% active
  echo [env.bat] python = %ENV_ROOT%\python.exe
  cmd /k
  exit /b 0
)

%*
