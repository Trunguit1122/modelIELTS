# 🎯 IELTS AI Scoring System

[![Docker](https://img.shields.io/badge/Docker-Ready-blue?logo=docker)](https://www.docker.com/)
[![Python](https://img.shields.io/badge/Python-3.11+-green?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Latest-teal?logo=fastapi)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

API chấm điểm IELTS Writing và Speaking tự động sử dụng AI Deep Learning models (RoBERTa + Whisper).

## ✨ Features

- ✍️ **Writing Scoring**: Chấm bài IELTS Writing Task 2 (Band 3.5-9.0)
- 🎤 **Speaking Scoring**: Đánh giá trình độ Speaking (CEFR A1-C2 → IELTS)
- 🎙️ **Speech-to-Text**: Nhận diện giọng nói với OpenAI Whisper
- 🐳 **Docker Ready**: Đóng gói sẵn, deploy dễ dàng
- 📊 **Real-time API**: FastAPI với Swagger UI documentation

---

## 📋 Table of Contents

- [Quick Start](#-quick-start)
- [API Documentation](#-api-documentation)
- [Docker Deployment](#-docker-deployment)
- [Development Setup](#-development-setup)
- [API Endpoints](#-api-endpoints)
- [Model Information](#-model-information)
- [Project Structure](#-project-structure)
- [Technical Docs](#-technical-documentation)

---

## 🚀 Quick Start

### Method 1: Docker (Recommended)

```bash
# Clone repository
git clone <your-repo-url>
cd modelAI

# Run with Docker Compose
docker-compose up -d

# Check logs
docker logs -f ielts-scoring-api
```

✅ API running at: **http://localhost:8000**

### Method 2: Local Python

```bash
# Install dependencies
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run server
uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## 📖 API Documentation

Sau khi khởi động server:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

---

## 🐳 Docker Deployment

### Build & Run

```bash
# Build image
docker build -t ielts-scoring-api:latest .

# Run container
docker run -d \
  --name ielts-api \
  -p 8000:8000 \
  --memory="4g" \
  ielts-scoring-api:latest
```

### Export & Share

```bash
# Export image to file (~3-4GB)
docker save -o ielts-api.tar ielts-scoring-api:latest

# Load on another machine
docker load -i ielts-api.tar
docker run -d -p 8000:8000 ielts-scoring-api:latest
```

📚 Chi tiết: Xem [DEPLOYMENT.md](DEPLOYMENT.md)

---

## 💻 Development Setup

### Requirements

- Python 3.11+
- CUDA (optional, for GPU acceleration)
- Docker (for containerized deployment)
- 4GB+ RAM
- ~2GB disk space for models

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Training Models (Optional)

```bash
# Train Writing model
python train_writing_model.py

# Train Speaking model
python train_speaking_level.py
```

---

## 🔧 API Endpoints

### Health Check
```bash
GET /health
```

### Writing Scoring
```bash
POST /api/writing/score
Content-Type: application/json

{
  "prompt": "optional essay prompt",
  "essay": "your essay text (min 50 chars)..."
}
```

**Response:**
```json
{
  "overall_band": 6.5,
  "confidence": 0.85,
  "top_predictions": [...],
  "feedback": {
    "task_response": "...",
    "coherence_cohesion": "...",
    "vocabulary": "...",
    "grammar": "..."
  }
}
```

### Speaking Scoring (Text)
```bash
POST /api/speaking/score-text
Content-Type: application/json

{
  "answer_text": "your speaking transcript..."
}
```

**Response:**
```json
{
  "cefr_level": "B2",
  "ielts_band": 6.0,
  "confidence": 0.78,
  "predictions": {...}
}
```

### Speaking Scoring (Audio)
```bash
POST /api/speaking/score-audio
Content-Type: multipart/form-data

# Supported formats: mp3, wav, flac, m4a, webm, mp4, ogg
```

### Transcribe Audio
```bash
POST /api/transcribe
Content-Type: multipart/form-data
```
---

## 📁 Project Structure

```
ielts-ai-scoring/
├── 📄 app.py                               # Main FastAPI application
├── 📄 requirements.txt                     # Python dependencies  
├── 📄 Dockerfile                           # Docker image definition
├── 📄 docker-compose.yml                   # Docker Compose config
├── 📄 .dockerignore                        # Docker build exclusions
├── 📄 .gitignore                           # Git exclusions
├── 📄 run_server.sh                        # Server launcher script
├── 📄 README.md                            # Project overview (this file)
├── 📄 DEPLOYMENT.md                        # Docker deployment guide
├── 📄 AI_MODEL_DOCUMENTATION.md            # Technical model docs
├── 📄 MODEL_REPORT.md                      # Training & performance report
│
├── 📁 services/                            # Service modules
│   ├── __init__.py
│   ├── writing_service.py                  # Writing scoring service
│   ├── speaking_service.py                 # Speaking CEFR scoring
│   └── speech_service.py                   # Whisper ASR transcription
│
├── 📁 ielts-writing-v3-classification/     # Writing model (RoBERTa)
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── ...
│
├── 📁 speaking-cefr-roberta/               # Speaking model (RoBERTa)
│   ├── config.json
│   ├── model.safetensors  
│   ├── tokenizer.json
│   └── ...
│
└── 📁 train_*.py                           # Model training scripts
```

---

## 🤖 Model Information

| Model | Base Architecture | Task Type | Classes | Output | Size |
|-------|------------------|-----------|---------|--------|------|
| **Writing** | `roberta-base` | Multi-class Classification | 12 | Band 3.5-9.0 | ~481 MB |
| **Speaking** | `roberta-base` | Multi-class Classification | 6 | CEFR A1-C2 | ~478 MB |
| **ASR** | `openai/whisper-base` | Speech Recognition | - | Text transcript | ~140 MB |

### CEFR to IELTS Band Mapping

| CEFR Level | IELTS Band | Description |
|------------|------------|-------------|
| **A1** | 2.5 | Beginner |
| **A2** | 3.5 | Elementary |
| **B1** | 5.0 | Intermediate |
| **B2** | 6.0 | Upper Intermediate |
| **C1** | 7.5 | Advanced |
| **C2** | 8.5 | Proficient |

### Audio Support

**Supported Formats:** MP3, WAV, M4A, FLAC, OGG, WebM, MP4  
**Max File Size:** 25 MB  
**Max Duration:** 5 minutes  
**Languages:** en, vi, zh, ja, ko, fr, de, es, etc.

---

## 🧪 Testing Examples

### cURL Examples

```bash
# 1. Health Check
curl http://localhost:8000/health

# 2. Writing Scoring
curl -X POST "http://localhost:8000/api/writing/score" \
  -H "Content-Type: application/json" \
  -d '{
    "essay": "Technology has revolutionized education in numerous ways. Online learning platforms provide access to quality education for students worldwide. However, excessive screen time may negatively impact student health and social skills."
  }'

# 3. Speaking Scoring (Text)
curl -X POST "http://localhost:8000/api/speaking/score-text" \
  -H "Content-Type: application/json" \
  -d '{
    "answer_text": "I think education is very important for everyone because it helps people get better jobs and improve their living standards."
  }'

# 4. Speaking Scoring (Audio)
curl -X POST "http://localhost:8000/api/speaking/score-audio" \
  -F "audio=@my_recording.wav" \
  -F "language=en"

# 5. Transcribe Audio Only
curl -X POST "http://localhost:8000/api/transcribe" \
  -F "audio=@my_recording.mp3" \
  -F "language=en"
```

### Python Example

```python
import requests

# Writing scoring
response = requests.post(
    "http://localhost:8000/api/writing/score",
    json={
        "essay": "Your essay text here..."
    }
)
result = response.json()
print(f"Band Score: {result['overall_band']}")
print(f"Confidence: {result['confidence']}")

# Speaking scoring with audio
with open("recording.wav", "rb") as audio_file:
    response = requests.post(
        "http://localhost:8000/api/speaking/score-audio",
        files={"audio": audio_file},
        data={"language": "en"}
    )
result = response.json()
print(f"CEFR: {result['cefr_level']}, IELTS: {result['ielts_band']}")
```

---

## 📚 Technical Documentation

- **[AI_MODEL_DOCUMENTATION.md](AI_MODEL_DOCUMENTATION.md)** - Tài liệu kỹ thuật chi tiết về models
- **[MODEL_REPORT.md](MODEL_REPORT.md)** - Báo cáo training, metrics và performance
- **[DEPLOYMENT.md](DEPLOYMENT.md)** - Hướng dẫn deployment với Docker chi tiết

---

## 🛠️ Troubleshooting

### Port already in use
```bash
# Change port in docker-compose.yml or:
docker run -d -p 8080:8000 ielts-scoring-api:latest
```

### Out of memory
```bash
# Increase memory limit
docker run -d --memory="8g" -p 8000:8000 ielts-scoring-api:latest
```

### Models not loading
```bash
# Check logs
docker logs -f ielts-scoring-api

# Verify models exist
ls -lh ielts-writing-v3-classification/
ls -lh speaking-cefr-roberta/
```

---

## 📄 License

MIT License - See [LICENSE](LICENSE) for details

---

## 👨‍💻 Author

AI Development Team  
**Date:** December 2025

---

## 🙏 Acknowledgments

- Hugging Face Transformers
- OpenAI Whisper
- FastAPI Framework
- IELTS Dataset Contributors

# Transcribe
curl -X POST "http://localhost:8000/api/transcribe" \
  -F "audio=@recording.wav"
```

## ⚙️ Configuration

Trong `app.py`:
```python
ENABLE_WHISPER = True  # Set False to disable ASR (saves memory)
```

Trong `services/speech_service.py`:
```python
WHISPER_MODEL_SIZE = "base"  # tiny, base, small, medium, large
MAX_AUDIO_DURATION_SECONDS = 300  # 5 minutes
```

## 📄 License

This project is part of an IELTS Practice Web Application.
