# AnomalyLens — Video Anomaly Detection SaaS

> **MNAD v3 Dual-Memory Autoencoder** · 81% AUC on CUHK Avenue Dataset  
> Unsupervised video anomaly detection with Farneback optical flow

---

## 🏗️ Architecture

```
Frontend (Next.js 14 + Tailwind)
    ↓ POST /upload-video/
Backend (FastAPI + BackgroundTasks)
    ↓ async
Video Processor (MNAD v3 PyTorch inference)
    ↓
MongoDB Atlas (task status + timestamps)
    ↑ GET /status/{task_id}  (polling every 2s)
Frontend (ResultsViewer + HTML5 video player)
```

---

## 📂 Project Structure

```
webProject/
├── backend/
│   ├── main.py              FastAPI app + endpoints
│   ├── ml_model.py          MNAD v3 model classes + inference
│   ├── video_processor.py   Full pipeline (flow → infer → annotate → encode)
│   ├── database.py          MongoDB Motor async client
│   ├── models.py            Pydantic schemas
│   ├── config.py            Settings from .env
│   ├── .env                 MongoDB URI + paths
│   ├── requirements.txt
│   ├── setup_and_run.bat    Windows setup script (double-click to run)
│   ├── setup_and_run.sh     Linux/macOS setup script
│   └── weights/             ← Place mnad_v3_best.pth here
│       └── mnad_v3_best.pth
└── frontend/
    ├── app/
    │   ├── page.tsx          Upload / Landing page
    │   └── dashboard/[taskId]/page.tsx  Progress + Results
    ├── components/
    │   ├── VideoUploader.tsx
    │   ├── ProgressDashboard.tsx
    │   └── ResultsViewer.tsx
    └── package.json
```

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.10+** (standard install from python.org — NOT MSYS2)
- **Node.js 18+**
- **MongoDB Atlas** account (connection string already configured in `.env`)

### 1. Backend

**Windows (double-click):**
```
backend\setup_and_run.bat
```

**Manual:**
```powershell
cd backend
python -m venv venv_std
venv_std\Scripts\pip install fastapi "uvicorn[standard]" python-multipart motor dnspython pydantic pydantic-settings python-dotenv aiofiles
# For CUDA GPU:
venv_std\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# For CPU only:
venv_std\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
venv_std\Scripts\pip install opencv-python-headless scipy numpy
venv_std\Scripts\uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

API docs → http://localhost:8000/docs

### 2. Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open → http://localhost:3000

---

## 🎯 Model Weights

Place your trained `mnad_v3_best.pth` file at:
```
backend/weights/mnad_v3_best.pth
```

> **Without weights**: The model uses random initialization. Anomaly detection will work structurally but scores will be meaningless until real weights are loaded.

To train the model: run the provided Jupyter notebook `MNAD_v3_84_85pct(1).ipynb` on a GPU runtime (e.g., Google Colab T4) and download the saved `.pth` file.

---

## ⚙️ Configuration

**backend/.env**
```env
MONGODB_URI=mongodb+srv://...
MONGODB_DB=anomaly_detection
WEIGHTS_PATH=weights/mnad_v3_best.pth
UPLOAD_DIR=uploads
OUTPUT_DIR=outputs
```

**frontend/.env.local**
```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/upload-video/` | Upload video, returns `{task_id}` |
| `GET`  | `/status/{task_id}` | Poll status + anomaly timestamps |
| `GET`  | `/video/{task_id}` | Stream annotated output video |
| `GET`  | `/health` | Liveness check |

---

## 🧠 Model Details

| Parameter | Value |
|-----------|-------|
| Architecture | Dual-Memory MNAD |
| Input | `(B, 10, 128, 128)` — 5 raw + 5 flow frames |
| Memory | 2× MemoryModule (128-dim mid + 256-dim bottleneck), 100 slots each |
| Parameters | ~2M |
| AUC | **80.97%** on CUHK Avenue Dataset |
| Preprocessing | BGR→Gray→GaussianBlur→CLAHE→[0,1] |
| Flow | Farneback dense optical flow (normalized magnitude) |
| Anomaly Score | `MSE_raw + 0.3×MSE_flow + 0.0002×entropy` |
| AMP | `torch.amp.autocast('cuda')` for T4-class GPUs |
