@echo off
REM Activates the "stockai" conda environment. Works from a normal Command
REM Prompt or a double-click, where conda is often not on the PATH.
where conda >nul 2>nul
if %errorlevel%==0 (
    call conda activate stockai
) else if exist "%USERPROFILE%\anaconda3\condabin\conda.bat" (
    call "%USERPROFILE%\anaconda3\condabin\conda.bat" activate stockai
) else if exist "%USERPROFILE%\miniconda3\condabin\conda.bat" (
    call "%USERPROFILE%\miniconda3\condabin\conda.bat" activate stockai
) else (
    echo Could not find conda. Open the "Anaconda Prompt" and run this script from there.
    exit /b 1
)
python -c "import stockai" 2>nul || (
    echo The stockai environment is not set up yet; see docs\SETUP_AND_RUN.md
    exit /b 1
)
exit /b 0
