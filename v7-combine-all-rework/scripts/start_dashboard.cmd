@echo off
REM Opens the Stock AI dashboard in your web browser (http://localhost:8501).
REM Close this window to stop it.
cd /d "%~dp0.."
call "%~dp0_activate.cmd" || goto :error
streamlit run app/streamlit_app.py
exit /b 0
:error
echo Could not activate the stockai environment; see docs\SETUP_AND_RUN.md
pause
exit /b 1
