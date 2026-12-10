@echo off
setlocal EnableExtensions DisableDelayedExpansion
title RoboWarehouse Studio
color 0B

echo(
echo(        .-O---O.       ROBOWAREHOUSE STUDIO
echo(       /      :        Workcell Simulator
echo(      O       []
echo(    [___]
echo(

pushd "%~dp0" >nul 2>&1
if errorlevel 1 (
    echo(  The project folder could not be opened.
    pause
    exit /b 1
)

set "RW_LAUNCHER=%~f0"
set "RW_FOLDER=%~dp0"
set "RW_ICON=%~dp0warehouse_sim\assets\robowarehouse.ico"
set "RW_SHORTCUT=%~dp0RoboWarehouse Studio.lnk"
powershell.exe -NoLogo -NoProfile -NonInteractive -Command "$ErrorActionPreference = 'Stop'; $shell = New-Object -ComObject WScript.Shell; $link = $shell.CreateShortcut($env:RW_SHORTCUT); if ($link.TargetPath -ne $env:RW_LAUNCHER -or ($link.IconLocation -replace ',\s*0$', '') -ne $env:RW_ICON) { $link.TargetPath = $env:RW_LAUNCHER; $link.WorkingDirectory = $env:RW_FOLDER; $link.IconLocation = $env:RW_ICON + ',0'; $link.Description = 'Launch RoboWarehouse Studio'; $link.Save() }" >nul 2>&1
if errorlevel 1 echo(  The shortcut could not be created. Launching from the batch file.

set "RW_PYTHON=python.exe"
set "RW_PYTHON_ARGS="
if exist ".venv\Scripts\python.exe" (
    set "RW_PYTHON=%CD%\.venv\Scripts\python.exe"
) else (
    where python.exe >nul 2>&1
    if errorlevel 1 (
        set "RW_PYTHON=py.exe"
        set "RW_PYTHON_ARGS=-3"
    )
)

"%RW_PYTHON%" %RW_PYTHON_ARGS% -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if errorlevel 1 (
    echo(  Python 3.10 or newer is required. See README.md for setup.
    goto :failed
)

"%RW_PYTHON%" %RW_PYTHON_ARGS% -c "import mujoco, numpy, tkinter" >nul 2>&1
if errorlevel 1 (
    echo(  Install Python with Tk support and run this command from the project folder:
    echo(  "%RW_PYTHON%" %RW_PYTHON_ARGS% -m pip install -r requirements.txt
    goto :failed
)

echo(  Starting the workcell...
"%RW_PYTHON%" %RW_PYTHON_ARGS% app.py
if errorlevel 1 (
    echo(
    echo(  RoboWarehouse Studio closed with an error. See the details above.
    goto :failed
)
popd
exit /b 0

:failed
popd
pause
exit /b 1
