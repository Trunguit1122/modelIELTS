# 📚 Documentation Index

Complete documentation for IELTS AI Scoring System.

---

## 🚀 Getting Started

Start here if you're new to the project:

1. **[README.md](README.md)** - Project overview, quick start, API endpoints
2. **[DEPLOYMENT.md](DEPLOYMENT.md)** - Docker deployment guide (production-ready)
3. **[GIT_SETUP.md](GIT_SETUP.md)** - GitHub repository setup & Git workflow

---

## 📖 Documentation Files

### For Users

| File | Description | When to Read |
|------|-------------|--------------|
| **[README.md](README.md)** | Project overview & quick start | First time setup |
| **[DEPLOYMENT.md](DEPLOYMENT.md)** | Docker deployment guide | Deploying to production |
| API Docs at `/docs` | Interactive API documentation | Using the API |

### For Developers

| File | Description | When to Read |
|------|-------------|--------------|
| **[CONTRIBUTING.md](CONTRIBUTING.md)** | How to contribute | Contributing code |
| **[GIT_SETUP.md](GIT_SETUP.md)** | Git & GitHub workflow | Setting up Git repo |
| **[AI_MODEL_DOCUMENTATION.md](AI_MODEL_DOCUMENTATION.md)** | Technical AI model details | Understanding models |
| **[MODEL_REPORT.md](MODEL_REPORT.md)** | Training results & metrics | Model performance |

---

## 🗂️ Quick Navigation

### I want to...

**...run the API locally**
→ See [README.md - Quick Start](README.md#-quick-start)

**...deploy with Docker**
→ See [DEPLOYMENT.md - Method 1](DEPLOYMENT.md#method-1-docker-compose-recommended)

**...deploy to production**
→ See [DEPLOYMENT.md - Production Deployment](DEPLOYMENT.md#production-deployment)

**...understand the models**
→ See [AI_MODEL_DOCUMENTATION.md](AI_MODEL_DOCUMENTATION.md)

**...see model performance**
→ See [MODEL_REPORT.md](MODEL_REPORT.md)

**...contribute code**
→ See [CONTRIBUTING.md](CONTRIBUTING.md)

**...setup GitHub repo**
→ See [GIT_SETUP.md](GIT_SETUP.md)

**...test the API**
→ See [README.md - API Endpoints](README.md#-api-endpoints)

**...troubleshoot issues**
→ See [DEPLOYMENT.md - Troubleshooting](DEPLOYMENT.md#troubleshooting)

---

## 📁 File Structure

```
docs/
├── README.md                      # 👈 Start here
├── DEPLOYMENT.md                  # Docker & production deployment
├── GIT_SETUP.md                   # Git & GitHub setup
├── AI_MODEL_DOCUMENTATION.md      # Technical model docs
├── MODEL_REPORT.md                # Training & performance
├── CONTRIBUTING.md                # Contribution guidelines
└── DOCS_INDEX.md                  # This file
```

---

## 🎯 Common Tasks

### Setup & Installation

1. Clone repository
2. Read [README.md](README.md)
3. Follow [Quick Start](README.md#-quick-start)

### Development

1. Read [CONTRIBUTING.md](CONTRIBUTING.md)
2. Setup Git workflow from [GIT_SETUP.md](GIT_SETUP.md)
3. Make changes
4. Test locally
5. Submit PR

### Deployment

**Development:**
```bash
docker-compose up -d
```
See [DEPLOYMENT.md - Quick Start](DEPLOYMENT.md#quick-start)

**Production:**
- Follow [Production Deployment Guide](DEPLOYMENT.md#production-deployment)
- Setup NGINX reverse proxy
- Configure SSL
- Enable monitoring

### Understanding Models

**Writing Model:**
- Architecture: RoBERTa-base
- Task: Multi-class classification (12 bands)
- See [AI_MODEL_DOCUMENTATION.md - Writing Model](AI_MODEL_DOCUMENTATION.md#2-writing-model---chi-tiết-kỹ-thuật)

**Speaking Model:**
- Architecture: RoBERTa-base
- Task: CEFR classification (A1-C2)
- See [AI_MODEL_DOCUMENTATION.md - Speaking Model](AI_MODEL_DOCUMENTATION.md#3-speaking-model---chi-tiết-kỹ-thuật)

**Whisper ASR:**
- Model: openai/whisper-base
- Task: Speech-to-text
- See [AI_MODEL_DOCUMENTATION.md - Whisper](AI_MODEL_DOCUMENTATION.md#4-whisper-asr---speech-recognition)

---

## 🔗 External Resources

- **API Interactive Docs:** http://localhost:8000/docs (after running)
- **FastAPI Documentation:** https://fastapi.tiangolo.com/
- **Docker Documentation:** https://docs.docker.com/
- **Hugging Face Transformers:** https://huggingface.co/docs/transformers
- **OpenAI Whisper:** https://github.com/openai/whisper

---

## 📞 Getting Help

1. Check documentation above
2. Read [Troubleshooting](DEPLOYMENT.md#troubleshooting)
3. Search [GitHub Issues](https://github.com/YOUR_USERNAME/ielts-ai-scoring/issues)
4. Open new issue with details

---

## 📝 Documentation Updates

This documentation is maintained alongside the codebase.

**Last Updated:** December 6, 2025  
**Version:** 1.0.0

---

**Happy coding!** 🚀
