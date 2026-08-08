@echo off
cd /d "%~dp0"

echo Creating virtual environment...
python -m venv .venv
if errorlevel 1 (
    echo Failed to create venv. Try: py -3.11 -m venv .venv
    exit /b 1
)

echo Installing dependencies...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\pip.exe install -r requirements.txt
if errorlevel 1 exit /b 1

echo.
echo Setup complete!
echo.
echo Next steps:
echo   1. Put PDF files in data\pdfs\
echo   2. Run: .venv\Scripts\activate
echo   3. Run: python -m src.main ingest
echo   4. Run: python -m src.main chat
