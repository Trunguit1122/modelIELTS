# Git Setup & GitHub Repository Guide

## 📋 Bước 1: Khởi tạo Git Repository

```bash
cd /home/tung/modelAI

# Initialize git (if not already)
git init

# Add all files
git add .

# First commit
git commit -m "🎉 Initial commit: IELTS AI Scoring System with Docker support"
```

## 📋 Bước 2: Tạo Repository trên GitHub

### Option A: Via GitHub Website

1. Truy cập https://github.com/new
2. Điền thông tin:
   - **Repository name**: `ielts-ai-scoring`
   - **Description**: `🎯 AI-powered IELTS Writing & Speaking scoring system using RoBERTa + Whisper`
   - **Visibility**: Public hoặc Private
   - **⚠️ KHÔNG** tích "Add README" (vì đã có sẵn)
3. Click **Create repository**

### Option B: Via GitHub CLI

```bash
# Install GitHub CLI (nếu chưa có)
# https://cli.github.com/

# Login
gh auth login

# Create repo
gh repo create ielts-ai-scoring --public --source=. --remote=origin --push
```

## 📋 Bước 3: Push lên GitHub

```bash
# Add remote
git remote add origin https://github.com/YOUR_USERNAME/ielts-ai-scoring.git

# Push to GitHub
git branch -M main
git push -u origin main
```

## 📋 Bước 4: Tối ưu Repository

### A. Xử lý Large Files (Models)

Models (~1GB) có thể quá lớn cho GitHub. Có 2 lựa chọn:

#### Option 1: Sử dụng Git LFS (Large File Storage)

```bash
# Install Git LFS
git lfs install

# Track model files
git lfs track "*.safetensors"
git lfs track "*.bin"
git lfs track "ielts-writing-v3-classification/*"
git lfs track "speaking-cefr-roberta/*"

# Commit .gitattributes
git add .gitattributes
git commit -m "🔧 Add Git LFS tracking for models"

# Push with LFS
git push origin main
```

#### Option 2: Exclude Models (Upload to Hugging Face Hub)

```bash
# Add to .gitignore
echo "ielts-writing-v3-classification/" >> .gitignore
echo "speaking-cefr-roberta/" >> .gitignore

git add .gitignore
git commit -m "🙈 Exclude large model files"
git push origin main
```

Sau đó upload models lên Hugging Face:
```bash
# Install huggingface-hub
pip install huggingface-hub

# Upload (cần HF token)
huggingface-cli login
huggingface-cli upload YOUR_USERNAME/ielts-writing-v3 ./ielts-writing-v3-classification
huggingface-cli upload YOUR_USERNAME/speaking-cefr-roberta ./speaking-cefr-roberta
```

Update `app.py` để download từ HF Hub:
```python
WRITING_MODEL_DIR = "YOUR_USERNAME/ielts-writing-v3"
SPEAKING_MODEL_DIR = "YOUR_USERNAME/speaking-cefr-roberta"
```

### B. Setup GitHub Actions (Optional - CI/CD)

Tạo `.github/workflows/docker-build.yml`:

```yaml
name: Docker Build

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Build Docker image
        run: docker build -t ielts-scoring-api:latest .
      
      - name: Test health endpoint
        run: |
          docker run -d -p 8000:8000 --name test-api ielts-scoring-api:latest
          sleep 30
          curl http://localhost:8000/health
```

## 📋 Bước 5: Cấu hình GitHub Repository

### Repository Settings

1. **About Section** (trang chính repo):
   - Description: `🎯 AI-powered IELTS Writing & Speaking scoring API`
   - Website: Your demo URL (nếu có)
   - Topics: `ielts`, `ai`, `nlp`, `fastapi`, `docker`, `transformers`, `whisper`

2. **Social Preview Image**:
   - Upload ảnh preview đẹp cho repo

3. **Features**:
   - ✅ Issues
   - ✅ Discussions (optional)
   - ✅ Wiki (optional)

## 📋 Bước 6: Create Releases

```bash
# Tag version
git tag -a v1.0.0 -m "🚀 Release v1.0.0: Initial release with Writing + Speaking models"

# Push tag
git push origin v1.0.0
```

Trên GitHub:
- Go to **Releases** → **Draft a new release**
- Select tag `v1.0.0`
- Title: `v1.0.0 - Initial Release`
- Description: Release notes
- Attach Docker image (optional): `ielts-api.tar`

## 📋 Git Workflow Best Practices

### Daily Development

```bash
# Pull latest changes
git pull origin main

# Create feature branch
git checkout -b feature/improve-scoring

# Make changes...
git add .
git commit -m "✨ Improve scoring algorithm"

# Push branch
git push origin feature/improve-scoring

# Create Pull Request on GitHub
```

### Commit Message Convention

```
✨ feat: New feature
🐛 fix: Bug fix
📝 docs: Documentation
🎨 style: Formatting
♻️  refactor: Code restructuring
🚀 perf: Performance improvement
✅ test: Adding tests
🔧 chore: Maintenance
```

### Example Commits

```bash
git commit -m "✨ feat: Add support for IELTS Task 1 scoring"
git commit -m "🐛 fix: Handle empty audio files gracefully"
git commit -m "📝 docs: Update API examples in README"
git commit -m "🚀 perf: Optimize model loading time"
git commit -m "🐳 chore: Update Docker base image to Python 3.12"
```

## 📋 Useful Git Commands

```bash
# Check status
git status

# View changes
git diff

# View commit history
git log --oneline --graph --all

# Undo last commit (keep changes)
git reset --soft HEAD~1

# Discard local changes
git checkout -- filename.py

# Update from remote
git fetch origin
git merge origin/main

# Clean untracked files
git clean -fd
```

## 🔒 Security Best Practices

### Never commit:
- API keys / tokens
- Passwords
- `.env` files
- Large binary files (without LFS)

### Use environment variables:
```python
# ❌ Bad
API_KEY = "sk-1234567890abcdef"

# ✅ Good
import os
API_KEY = os.getenv("API_KEY")
```

Add to `.gitignore`:
```
.env
.env.local
secrets/
*.key
```

## 📊 Repository Statistics

Enable GitHub Insights:
- **Traffic** - View visitors
- **Community** - Contribution stats
- **Dependency graph** - Security alerts

## 🎯 Next Steps

1. ✅ Push code to GitHub
2. ✅ Write comprehensive README
3. ✅ Add LICENSE file
4. ✅ Setup GitHub Actions (optional)
5. ✅ Create first release
6. 🔄 Share with community!

---

**Happy Coding!** 🚀
