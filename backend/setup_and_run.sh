#!/usr/bin/env bash
# =========================================================
#  AnomalyLens Backend — Setup & Run (Linux/macOS/WSL)
# =========================================================
set -e

echo ""
echo "[AnomalyLens] Creating Python virtual environment..."
python3 -m venv venv_std

echo "[AnomalyLens] Installing dependencies..."
venv_std/bin/pip install -q \
    fastapi "uvicorn[standard]" python-multipart \
    motor dnspython \
    pydantic pydantic-settings python-dotenv \
    aiofiles \
    torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    opencv-python-headless scipy numpy

echo ""
echo "[AnomalyLens] Starting backend server..."
echo "  API:  http://localhost:8000"
echo "  Docs: http://localhost:8000/docs"
echo ""

venv_std/bin/uvicorn main:app --host 0.0.0.0 --port 8000 --reload
