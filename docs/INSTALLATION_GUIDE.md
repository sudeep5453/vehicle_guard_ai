# Installation Guide — VEHICLE GUARD AI

## System Requirements
- **Operating System:** Windows 10/11 (64-bit) or Ubuntu 20.04+/macOS
- **Python:** 3.11+
- **Node.js:** 18+ (npm 9+)
- **RAM:** 8 GB minimum, 16 GB recommended (when loading Intel DPT-Large alongside YOLO11)
- **Storage:** 6 GB free for environment, pretrained weights, and demonstration dataset (20+ GB for extended VIRAT/MEVA training subsets)
- **Accelerator:** Optional NVIDIA CUDA GPU (automatic fallback to multi-core CPU)

## One-Click Automated Setup

### Windows
```bat
setup.bat
```

### Linux / macOS
```bash
chmod +x setup.sh run.sh
./setup.sh
```

## Manual Step-by-Step Setup

1. **Create & Activate Virtual Environment**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```
2. **Install Python Dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Configure Environment Variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` if you want optional SMTP email alerts or custom RTSP camera URLs. Never commit `.env` with credentials.
4. **Download Pretrained Model Weights**
   ```bash
   python scripts/download_models.py --all
   ```
   This downloads `models/yolo11n.pt`, `models/yolo11s.pt`, and `Intel/dpt-large` (`models/dpt-large/`).
5. **Acquire & Prepare Dataset**
   ```bash
   python scripts/download_datasets.py --dataset demo --max-videos 4
   python scripts/generate_demo_data.py
   python scripts/extract_frames.py
   python scripts/convert_annotations.py
   python scripts/prepare_dataset.py --include-synthetic-demo
   python scripts/validate_dataset.py
   ```
6. **Install & Build Frontend**
   ```bash
   cd frontend
   npm install
   npm run build
   cd ..
   ```
7. **Initialize Database & Launch Application**
   - Windows: `run.bat`
   - Linux/macOS: `./run.sh`
   - Open `http://127.0.0.1:5173` in your browser.
