@echo off
REM =========================================================
REM  AnomalyLens Backend — Setup & Run Script
REM  Run this from the 'backend' directory
REM =========================================================
echo.
echo [AnomalyLens] Setting up Python virtual environment...

REM Try common Python locations in order
set PYTHON_EXE=
if exist "C:\Python312\python.exe"   set PYTHON_EXE=C:\Python312\python.exe
if exist "C:\Python311\python.exe"   set PYTHON_EXE=C:\Python311\python.exe
if exist "C:\Python310\python.exe"   set PYTHON_EXE=C:\Python310\python.exe
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python311\python.exe

if "%PYTHON_EXE%"=="" (
    echo [ERROR] Could not find a standard Python installation.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    echo Then run:  python -m venv venv_std
    echo           venv_std\Scripts\pip install -r requirements.txt
    echo           venv_std\Scripts\uvicorn main:app --reload
    pause
    exit /b 1
)

echo [AnomalyLens] Using Python: %PYTHON_EXE%
echo.

if not exist "venv_std\" (
    echo [AnomalyLens] Creating virtual environment...
    "%PYTHON_EXE%" -m venv venv_std
)

echo [AnomalyLens] Installing dependencies...
venv_std\Scripts\pip install fastapi "uvicorn[standard]" python-multipart motor dnspython pydantic pydantic-settings python-dotenv aiofiles --quiet

echo [AnomalyLens] Installing torch (CPU)...
echo   For CUDA support, see: https://pytorch.org/get-started/locally/
venv_std\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --quiet

echo [AnomalyLens] Installing OpenCV...
venv_std\Scripts\pip install opencv-python-headless scipy numpy --quiet

echo.
echo [AnomalyLens] Setup complete! Starting server...
echo   API: http://localhost:8000
echo   Docs: http://localhost:8000/docs
echo.

venv_std\Scripts\uvicorn main:app --host 0.0.0.0 --port 8000 --reload
