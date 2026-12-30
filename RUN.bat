@echo off
cd /d "%~dp0"
set "VENV=%LOCALAPPDATA%\ReachTrack\venv"
if not exist "%VENV%\Scripts\activate.bat" (
    echo Setting up for the first time. This can take several minutes.
    set "PY=python"
    py -3.13 -c "" >nul 2>&1 && set "PY=py -3.13"
    py -3.12 -c "" >nul 2>&1 && set "PY=py -3.12"
    call %%PY%% -m venv "%VENV%" || goto :problem
)
call "%VENV%\Scripts\activate.bat" || goto :problem
python -m pip install --upgrade pip
python -m pip install -r requirements.txt || goto :problem
python check_setup.py
python main.py || goto :problem
goto :end
:problem
echo.
echo Something went wrong. Send a screenshot of this window, setup_report.txt and reachtrack_log.txt.
:end
pause
