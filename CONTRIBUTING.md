# Contributing to IELTS AI Scoring System

Thank you for your interest in contributing! 🎉

## How to Contribute

### Reporting Bugs
- Use GitHub Issues
- Describe the bug clearly
- Include steps to reproduce
- Provide API request/response examples

### Suggesting Features
- Open a GitHub Issue with tag `enhancement`
- Describe the feature and use case
- Explain expected behavior

### Pull Requests

1. **Fork** the repository
2. **Create** a feature branch: `git checkout -b feature/amazing-feature`
3. **Commit** changes: `git commit -m 'Add amazing feature'`
4. **Push** to branch: `git push origin feature/amazing-feature`
5. **Open** a Pull Request

### Code Style

- Follow PEP 8 for Python code
- Add docstrings to functions
- Include type hints where possible
- Write clear commit messages

### Testing

Before submitting PR:
```bash
# Test API endpoints
curl http://localhost:8000/health

# Test models
python -m pytest tests/  # if tests exist
```

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/ielts-ai-scoring.git
cd ielts-ai-scoring

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run in development mode
uvicorn app:app --reload
```

## Areas for Contribution

- 🐛 Bug fixes
- 📝 Documentation improvements
- 🎨 UI/UX for API responses
- 🧪 Adding tests
- 🚀 Performance optimizations
- 🌐 Multi-language support
- 📊 New model architectures

## Questions?

Open an issue or discussion on GitHub!

---

Thank you for contributing! 🙏
