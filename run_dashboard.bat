@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: The project Python interpreter was not found at .venv\Scripts\python.exe.
    echo Create the virtual environment with: py -3.12 -m venv .venv
    pause
    exit /b 1
)

if exist "data\processed\abbottabad_merged_base_2022-08-05_to_2025-12-31.csv" goto data_available
if exist "deployment_data\abbottabad_merged_base_2022-08-05_to_2025-12-31.csv" goto data_available

echo ERROR: The historical CSV is missing from both supported locations:
echo data\processed\abbottabad_merged_base_2022-08-05_to_2025-12-31.csv
echo deployment_data\abbottabad_merged_base_2022-08-05_to_2025-12-31.csv
echo Restore an authorized copy. The launcher will not download data.
pause
exit /b 1

:data_available

echo Starting the historical-only AgentWeather dashboard.
echo To stop Streamlit, press Ctrl+C in this window.
echo.
".venv\Scripts\python.exe" -m streamlit run "src\agentweather\dashboard\app.py" --server.address=127.0.0.1
set "DASHBOARD_EXIT_CODE=%ERRORLEVEL%"

echo.
echo Streamlit exited with code %DASHBOARD_EXIT_CODE%.
pause
exit /b %DASHBOARD_EXIT_CODE%
