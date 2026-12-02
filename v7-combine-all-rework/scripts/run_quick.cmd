@echo off
REM Small end-to-end run (about 20-25 minutes the first time) to check that
REM everything works. Results go to outputs\quick. Double-click this file or
REM run it from the Anaconda Prompt.
cd /d "%~dp0.."
call "%~dp0_activate.cmd" || goto :error
python -m stockai all --config config/quick.yaml || goto :error
echo.
echo Finished. Start the dashboard with scripts\start_dashboard.cmd
pause
exit /b 0
:error
echo Something failed; read the messages above.
pause
exit /b 1
