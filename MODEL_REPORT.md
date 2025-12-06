# IELTS AI Model - Technical Report

**Project:** IELTS Writing & Speaking Assessment AI  
**Date:** November 30, 2025  
**Author:** AI Development Team

---

## 1. Project Overview

This project implements AI models for automated IELTS assessment:
- **Writing Model**: Predicts IELTS Writing Task 2 band scores (3.5 - 9.0)
- **Speaking Model**: Predicts CEFR speaking proficiency levels (A1 - C2)
- **Speech Recognition**: Whisper-based audio transcription for speaking assessment

---

## 2. Writing Model

### 2.1 Model Architecture

| Component | Specification |
|-----------|---------------|
| Base Model | `roberta-base` (125M parameters) |
| Task Type | Multi-class Classification |
| Number of Classes | 12 |
| Output Labels | 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0 |
| Max Sequence Length | 512 tokens |
| Model Size | ~481 MB |

### 2.2 Training Configuration

| Parameter | Value |
|-----------|-------|
| Dataset | `chillies/IELTS-writing-task-2-evaluation` |
| Total Samples | 9,833 essays |
| Train/Val Split | 90% / 10% |
| Batch Size | 4 |
| Gradient Accumulation | 4 steps (effective batch = 16) |
| Learning Rate | 2e-5 |
| Epochs | 10 (with early stopping) |
| Warmup Ratio | 0.1 |
| Weight Decay | 0.01 |
| Loss Function | Weighted CrossEntropy (class-balanced) |
| Optimizer | AdamW |
| Hardware | NVIDIA RTX 4060 Laptop GPU (8GB VRAM) |

### 2.3 Dataset Distribution

| Band | Count | Percentage |
|------|-------|------------|
| 3.5 | ~50 | 0.5% |
| 4.0 | ~150 | 1.5% |
| 4.5 | ~300 | 3.1% |
| 5.0 | ~800 | 8.1% |
| 5.5 | ~1,200 | 12.2% |
| 6.0 | ~2,100 | 21.4% |
| 6.5 | ~2,000 | 20.3% |
| 7.0 | ~1,800 | 18.3% |
| 7.5 | ~900 | 9.2% |
| 8.0 | ~400 | 4.1% |
| 8.5 | ~100 | 1.0% |
| 9.0 | ~30 | 0.3% |

**Note:** Dataset is imbalanced, concentrated in bands 5.5-7.5. Class weighting applied during training.

### 2.4 Performance Results

#### Overall Metrics (on 120 real IELTS essays from test set)

| Metric | Result |
|--------|--------|
| **Exact Match Accuracy** | 37.5% |
| **Within ±0.5 Band** | 80.8% |
| **Within ±1.0 Band** | 93.3% |
| **Within ±1.5 Bands** | 96.7% |

#### Confusion Analysis

```
Prediction vs Actual Band Distribution:

Actual Band | Most Common Predictions | Accuracy Pattern
------------|------------------------|------------------
3.5 - 4.5   | 4.0 - 5.0              | Slight overestimate
5.0 - 6.0   | 5.0 - 6.5              | Good accuracy
6.5 - 7.5   | 6.0 - 7.5              | Best performance
8.0 - 9.0   | 7.0 - 8.0              | Slight underestimate
```

#### Performance by Band Range

| Band Range | Exact Match | Within ±0.5 | Notes |
|------------|-------------|-------------|-------|
| Low (3.5-5.0) | ~25% | ~70% | Limited training data |
| Mid (5.5-7.0) | ~45% | ~85% | Best performance (most data) |
| High (7.5-9.0) | ~30% | ~75% | Limited training data |

### 2.5 Model Strengths & Limitations

**Strengths:**
- 93.3% predictions within 1 band of actual score
- Robust on standard IELTS essay formats
- Fast inference (~100ms per essay)
- Handles essays up to 512 tokens effectively

**Limitations:**
- Lower accuracy on extreme bands (3.5-4.5, 8.5-9.0) due to data scarcity
- May not generalize well to non-standard essay formats
- Cannot assess handwriting, spelling from images

---

## 3. Speaking Model

### 3.1 Model Architecture

| Component | Specification |
|-----------|---------------|
| Base Model | `roberta-base` (125M parameters) |
| Task Type | Multi-class Classification |
| Number of Classes | 6 |
| Output Labels | A1, A2, B1, B2, C1, C2 |
| Max Sequence Length | 512 tokens |
| Model Size | ~476 MB |

### 3.2 Training Configuration

| Parameter | Value |
|-----------|-------|
| Dataset | Combined: ICNALE + CEFR-Explorer |
| Total Samples | 3,252 |
| Train/Val Split | 90% / 10% (2,926 / 326) |
| Batch Size | 8 |
| Gradient Accumulation | 2 steps (effective batch = 16) |
| Learning Rate | 2e-5 |
| Epochs | 3.3 (early stopping) |
| Warmup Ratio | 0.1 |
| Weight Decay | 0.01 |
| Loss Function | Weighted CrossEntropy (class-balanced) |
| Hardware | NVIDIA RTX 4060 Laptop GPU |

### 3.3 Dataset Sources

| Dataset | Samples | Description |
|---------|---------|-------------|
| `srky/ICNALE_writing_score` | 800 | Real L2 learner essays with CEFR labels |
| `yasincicek/English-CEFR-Explorer` | 2,452 | Reading passages written for each CEFR level |
| **Total** | **3,252** | Combined dataset |

### 3.4 CEFR Distribution (Training Data)

| CEFR Level | Count | Percentage |
|------------|-------|------------|
| A1 | 228 | 7.0% |
| A2 | 471 | 14.5% |
| B1 | 880 | 27.1% |
| B2 | 679 | 20.9% |
| C1 | 605 | 18.6% |
| C2 | 389 | 12.0% |

### 3.5 CEFR Level Mapping

| CEFR Level | Description | IELTS Equivalent |
|------------|-------------|------------------|
| A1 | Beginner | 0 - 2.5 |
| A2 | Elementary | 3.0 - 3.5 |
| B1 | Intermediate | 4.0 - 5.0 |
| B2 | Upper-Intermediate | 5.5 - 6.5 |
| C1 | Advanced | 7.0 - 8.0 |
| C2 | Proficient | 8.5 - 9.0 |

### 3.6 Performance Results

| Metric | Result |
|--------|--------|
| **Exact Match Accuracy** | **87.1%** |
| **Within 1 Level** | **99.4%** |
| **Within 2 Levels** | **99.4%** |

### 3.7 Model Strengths & Limitations

**Strengths:**
- 87.1% exact match accuracy (significant improvement)
- 99.4% predictions within 1 CEFR level
- Trained on real L2 learner data (ICNALE)
- RoBERTa-base architecture for robust performance
- Fast inference (~100ms per transcript)

**Limitations:**
- Requires text transcript (not direct audio)
- May have slight confusion between adjacent levels (e.g., B1/B2)
- Dataset (3,252 samples) smaller than Writing model

---

## 4. Speech Recognition (Whisper)

### 4.1 Configuration

| Component | Specification |
|-----------|---------------|
| Model | OpenAI Whisper Base |
| Model Size | ~140 MB |
| Supported Formats | WAV, MP3, FLAC, M4A, OGG, WEBM |
| Max Duration | 30 minutes |
| Language | Auto-detect (optimized for English) |

### 4.2 Features

- Automatic language detection
- Timestamp generation
- Word-level confidence scores
- Noise tolerance
- Real-time transcription capability

### 4.3 Integration

The transcribed text is passed to the Speaking model for CEFR level prediction, enabling end-to-end audio-to-assessment pipeline.

---

## 5. API Endpoints

### 5.1 Available Endpoints

| Endpoint | Method | Input | Output |
|----------|--------|-------|--------|
| `/api/writing/score` | POST | Essay text | Band score (3.5-9.0) |
| `/api/speaking/score-text` | POST | Transcript text | CEFR level (A1-C2) |
| `/api/speaking/score-audio` | POST | Audio file | CEFR level + transcript |
| `/api/transcribe` | POST | Audio file | Text transcript |
| `/health` | GET | - | Service status |

### 5.2 Response Format

**Writing Score Response:**
```json
{
  "band_score": 6.5,
  "confidence": 0.87,
  "processing_time_ms": 105
}
```

**Speaking Score Response:**
```json
{
  "cefr_level": "B2",
  "confidence": 0.82,
  "ielts_equivalent": "5.5 - 6.5",
  "processing_time_ms": 48
}
```

---

## 6. System Requirements

### 6.1 Hardware

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | 4GB VRAM | 8GB+ VRAM (RTX 3060+) |
| RAM | 8GB | 16GB |
| Storage | 2GB | 5GB (with models) |
| CPU | 4 cores | 8+ cores |

### 6.2 Software

| Dependency | Version |
|------------|---------|
| Python | 3.10+ |
| PyTorch | 2.0+ |
| Transformers | 4.35+ |
| Whisper | Latest |
| FastAPI | 0.100+ |
| CUDA | 11.8+ (for GPU) |

---

## 7. Performance Benchmarks

### 7.1 Inference Speed

| Model | CPU | GPU (RTX 4060) |
|-------|-----|----------------|
| Writing (RoBERTa) | ~500ms | ~100ms |
| Speaking (DistilRoBERTa) | ~200ms | ~50ms |
| Whisper (30s audio) | ~10s | ~2s |

### 7.2 Memory Usage

| Model | GPU VRAM | CPU RAM |
|-------|----------|---------|
| Writing | ~2GB | ~1GB |
| Speaking | ~1.5GB | ~0.8GB |
| Whisper | ~1GB | ~1.5GB |
| **Total (all loaded)** | ~4.5GB | ~3.3GB |

---

## 8. Model Files

### 8.1 Directory Structure

```
modelAI/
├── ielts-writing-v3-classification/    # Writing Model
│   ├── config.json
│   ├── model.safetensors               # 481 MB
│   ├── tokenizer.json
│   ├── vocab.json
│   └── ...
├── speaking-cefr-roberta/              # Speaking Model (NEW)
│   ├── config.json
│   ├── model.safetensors               # 476 MB
│   ├── tokenizer.json
│   ├── vocab.json
│   └── ...
└── services/
    ├── writing_service.py
    ├── speaking_service.py
    └── speech_service.py               # Whisper integration
```

### 8.2 File Sizes

| Model | Size |
|-------|------|
| Writing Model | 481 MB |
| Speaking Model | 476 MB |
| Whisper Base (downloaded on first run) | 140 MB |
| **Total** | ~1.1 GB |

---

## 9. Conclusions

### 9.1 Summary

| Model | Accuracy | Status |
|-------|----------|--------|
| Writing | 93.3% within ±1.0 band | **Production Ready** |
| Speaking | **87.1% exact, 99.4% within ±1 level** | **Production Ready** |

### 9.2 Recommendations

1. **For Writing Assessment:**
   - Use as a preliminary scoring tool
   - Best accuracy for bands 5.5-7.0
   - Consider human review for edge cases (bands <4.5 or >8.0)

2. **For Speaking Assessment:**
   - Ensure clear audio for transcription
   - Works best with 30+ seconds of speech
   - Use CEFR-to-IELTS mapping for band equivalents
   - Model trained on combined ICNALE + CEFR-Explorer datasets

3. **Future Improvements:**
   - Collect more data for extreme bands
   - Add essay feedback generation
   - Implement pronunciation assessment from audio

---

## 10. Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | Nov 2025 | Initial release with Writing + Speaking models |
| 1.1 | Nov 2025 | Retrained Speaking model with ICNALE + CEFR-Explorer (87.1% accuracy) |
| 1.0 | Nov 2025 | Initial release with Writing + Speaking models |

---

*Report generated: November 30, 2025*
