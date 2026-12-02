@echo off
REM The main experiment: full download, all timeframes and universes, all
REM models. The first run downloads several GB and takes a few hours in total;
REM later runs skip finished steps. Results go to outputs\full.
cd /d "%~dp0.."
call "%~dp0_activate.cmd" || goto :error
python -m stockai all --config config/default.yaml || goto :error
echo.
echo Finished. Start the dashboard with scripts\start_dashboard.cmd
pause
exit /b 0
:error
echo Something failed; read the messages above.
pause
exit /b 1
