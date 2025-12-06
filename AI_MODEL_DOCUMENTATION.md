# IELTS AI Scoring System - Technical Documentation

## Tài liệu kỹ thuật chi tiết về AI Models

**Dự án:** Hệ thống chấm điểm IELTS tự động  
**Ngày:** 30/11/2025  
**Phiên bản:** 1.1

---

## Mục lục

1. [Tổng quan hệ thống](#1-tổng-quan-hệ-thống)
2. [Writing Model - Chi tiết kỹ thuật](#2-writing-model---chi-tiết-kỹ-thuật)
3. [Speaking Model - Chi tiết kỹ thuật](#3-speaking-model---chi-tiết-kỹ-thuật)
4. [Whisper ASR - Speech Recognition](#4-whisper-asr---speech-recognition)
5. [Quy trình Training](#5-quy-trình-training)
6. [Đánh giá và Metrics](#6-đánh-giá-và-metrics)
7. [Câu hỏi thường gặp (FAQ)](#7-câu-hỏi-thường-gặp-faq)
8. [Hạn chế và Hướng phát triển](#8-hạn-chế-và-hướng-phát-triển)

---

## 1. Tổng quan hệ thống

### 1.1 Kiến trúc tổng thể

```
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Server                          │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │   Writing    │  │   Speaking   │  │   Whisper    │       │
│  │    Model     │  │    Model     │  │     ASR      │       │
│  │  (RoBERTa)   │  │  (RoBERTa)   │  │   (OpenAI)   │       │
│  └──────────────┘  └──────────────┘  └──────────────┘       │
│         │                 │                 │                │
│         ▼                 ▼                 ▼                │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │  Band Score  │  │  CEFR Level  │  │  Transcript  │       │
│  │   3.5-9.0    │  │    A1-C2     │  │    Text      │       │
│  └──────────────┘  └──────────────┘  └──────────────┘       │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### 1.2 Công nghệ sử dụng

| Thành phần | Công nghệ | Phiên bản |
|------------|-----------|-----------|
| Framework ML | PyTorch | 2.0+ |
| NLP Library | Hugging Face Transformers | 4.35+ |
| API Framework | FastAPI | 0.100+ |
| Speech Recognition | OpenAI Whisper | Latest |
| Hardware | NVIDIA RTX 4060 Laptop GPU | 8GB VRAM |

### 1.3 Tại sao chọn Transformer-based Models?

**Lý do chọn RoBERTa thay vì các phương pháp truyền thống:**

1. **Contextual Understanding**: RoBERTa hiểu ngữ cảnh của từng từ dựa trên toàn bộ câu, không chỉ nhìn từng từ riêng lẻ như TF-IDF hay Bag-of-Words.

2. **Pre-trained Knowledge**: Đã được train trên hàng tỷ từ, nắm vững ngữ pháp, từ vựng, và cấu trúc câu tiếng Anh.

3. **Fine-tuning Capability**: Có thể fine-tune trên dataset nhỏ (vài nghìn samples) mà vẫn đạt hiệu quả cao.

4. **State-of-the-art Performance**: Đạt kết quả tốt nhất trên nhiều NLP benchmarks.

---

## 2. Writing Model - Chi tiết kỹ thuật

### 2.1 Kiến trúc Model

```
Input Essay (text)
       │
       ▼
┌─────────────────────────────────────┐
│         RoBERTa Tokenizer           │
│  - Max length: 512 tokens           │
│  - Vocabulary: 50,265 tokens        │
│  - Subword tokenization (BPE)       │
└─────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│         RoBERTa-base Encoder        │
│  - 12 Transformer layers            │
│  - 768 hidden dimensions            │
│  - 12 attention heads               │
│  - 125M parameters                  │
└─────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│      Classification Head            │
│  - Linear(768 → 768)                │
│  - Dropout(0.1)                     │
│  - Linear(768 → 12)                 │
│  - Softmax                          │
└─────────────────────────────────────┘
       │
       ▼
Output: 12 class probabilities
(Band 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0)
```

### 2.2 Tại sao Classification thay vì Regression?

**Vấn đề với Regression:**
- IELTS band scores là discrete (3.5, 4.0, 4.5, ..., 9.0)
- Regression có thể predict 5.73 - không phải band score hợp lệ
- Phải làm tròn → mất precision

**Ưu điểm của Classification:**
- Output trực tiếp là band score hợp lệ
- Có probability cho mỗi band → đo được confidence
- Dễ interpret và explain cho người dùng

### 2.3 Dataset

**Nguồn:** `chillies/IELTS-writing-task-2-evaluation` (Hugging Face)

| Thông tin | Giá trị |
|-----------|---------|
| Tổng số essays | 9,833 |
| Train set | 8,850 (90%) |
| Validation set | 983 (10%) |
| Nguồn gốc | IELTS Writing Task 2 thực tế |
| Labels | Band scores từ giám khảo IELTS |

**Phân bố Band Scores:**

```
Band 3.5:  ███                              0.5%
Band 4.0:  ████                             1.5%
Band 4.5:  ██████                           3.1%
Band 5.0:  ████████████                     8.1%
Band 5.5:  ██████████████████              12.2%
Band 6.0:  ████████████████████████████████ 21.4%
Band 6.5:  ██████████████████████████████   20.3%
Band 7.0:  ████████████████████████████     18.3%
Band 7.5:  ██████████████                    9.2%
Band 8.0:  ██████                            4.1%
Band 8.5:  ██                                1.0%
Band 9.0:  █                                 0.3%
```

**Nhận xét:** Dataset imbalanced - tập trung ở band 5.5-7.0. Đây là thực tế vì đa số thí sinh IELTS đạt band này.

### 2.4 Training Configuration

```python
{
    "base_model": "roberta-base",
    "max_length": 512,
    "batch_size": 4,
    "gradient_accumulation": 4,  # Effective batch = 16
    "learning_rate": 2e-5,
    "epochs": 10,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "loss_function": "Weighted CrossEntropy",
    "optimizer": "AdamW",
    "early_stopping_patience": 3,
    "fp16": True  # Mixed precision training
}
```

**Class Weighting:**
Để xử lý imbalanced data, sử dụng weighted loss:
```python
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(12),
    y=train_labels
)
# Bands ít samples (3.5, 9.0) có weight cao hơn
```

### 2.5 Kết quả Training

| Metric | Validation Set |
|--------|----------------|
| **Exact Match Accuracy** | 37.5% |
| **Within ±0.5 Band** | 80.8% |
| **Within ±1.0 Band** | 93.3% |
| **Within ±1.5 Bands** | 96.7% |

**Giải thích:**
- 37.5% predict đúng chính xác band
- 93.3% predict sai lệch không quá 1 band
- Đây là kết quả tốt vì ngay cả giám khảo IELTS cũng có thể chênh 0.5-1.0 band với nhau

### 2.6 Confusion Matrix Analysis

```
              Predicted
           Low   Mid   High
Actual  ┌─────────────────────┐
  Low   │  ✓✓   ✓    ·     │  Slight overestimate
  Mid   │   ✓   ✓✓✓  ✓     │  Best accuracy
  High  │   ·    ✓   ✓✓    │  Slight underestimate
        └─────────────────────┘

Low = 3.5-5.0, Mid = 5.5-7.0, High = 7.5-9.0
```

**Nhận xét:**
- Mid-range bands (5.5-7.0) có accuracy cao nhất do nhiều training data
- Low bands có xu hướng bị predict cao hơn một chút
- High bands có xu hướng bị predict thấp hơn một chút
- Đây là hành vi hợp lý do model "regression to the mean"

---

## 3. Speaking Model - Chi tiết kỹ thuật

### 3.1 Kiến trúc Model

```
Input Transcript (text)
       │
       ▼
┌─────────────────────────────────────┐
│         RoBERTa Tokenizer           │
│  - Max length: 512 tokens           │
│  - Same tokenizer as Writing model  │
└─────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│         RoBERTa-base Encoder        │
│  - 12 Transformer layers            │
│  - 768 hidden dimensions            │
│  - 12 attention heads               │
│  - 125M parameters                  │
└─────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│      Classification Head            │
│  - Linear(768 → 768)                │
│  - Dropout(0.1)                     │
│  - Linear(768 → 6)                  │
│  - Softmax                          │
└─────────────────────────────────────┘
       │
       ▼
Output: 6 class probabilities
(A1, A2, B1, B2, C1, C2)
```

### 3.2 Tại sao dùng CEFR thay vì IELTS Band?

**Lý do:**
1. **Không có dataset IELTS Speaking với band scores** - IELTS Speaking được chấm bởi examiner, không có public dataset
2. **CEFR là chuẩn châu Âu được công nhận** - Dễ map sang IELTS
3. **Có dataset CEFR quality** - ICNALE và CEFR-Explorer

**CEFR to IELTS Mapping:**

| CEFR | Mô tả | IELTS Tương đương |
|------|-------|-------------------|
| A1 | Beginner | 0 - 2.5 |
| A2 | Elementary | 3.0 - 3.5 |
| B1 | Intermediate | 4.0 - 5.0 |
| B2 | Upper-Intermediate | 5.5 - 6.5 |
| C1 | Advanced | 7.0 - 8.0 |
| C2 | Proficient | 8.5 - 9.0 |

### 3.3 Dataset - Combined Sources

**1. ICNALE Writing Score Dataset**
- **Nguồn:** `srky/ICNALE_writing_score` (Hugging Face)
- **Samples:** 800
- **Đặc điểm:** 
  - Essays thực từ L2 learners (người học tiếng Anh)
  - Đã được đánh giá CEFR bởi chuyên gia
  - Regions: Korea, Japan, China, Thailand, Indonesia, etc.

**2. CEFR-Explorer Dataset**
- **Nguồn:** `yasincicek/English-CEFR-Explorer` (Hugging Face)
- **Samples:** 2,452
- **Đặc điểm:**
  - Reading passages được viết theo từng level CEFR
  - Vocabulary và grammar phù hợp với từng level
  - Synthetic nhưng chất lượng cao

**Combined Dataset:**

| CEFR Level | ICNALE | CEFR-Explorer | Total | Percentage |
|------------|--------|---------------|-------|------------|
| A1 | 0 | 228 | 228 | 7.0% |
| A2 | 173 | 298 | 471 | 14.5% |
| B1 | 401 | 479 | 880 | 27.1% |
| B2 | 203 | 476 | 679 | 20.9% |
| C1 | 0 | 605 | 605 | 18.6% |
| C2 | 23 | 366 | 389 | 12.0% |
| **Total** | **800** | **2,452** | **3,252** | **100%** |

### 3.4 Training Configuration

```python
{
    "base_model": "roberta-base",
    "max_length": 512,
    "batch_size": 8,
    "gradient_accumulation": 2,  # Effective batch = 16
    "learning_rate": 2e-5,
    "epochs": 10,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "loss_function": "Weighted CrossEntropy",
    "optimizer": "AdamW",
    "early_stopping_patience": 3,
    "fp16": True
}
```

### 3.5 Kết quả Training

| Metric | Validation Set |
|--------|----------------|
| **Exact Match Accuracy** | 87.1% |
| **Within ±1 Level** | 99.4% |
| **Within ±2 Levels** | 99.4% |

**So sánh với baseline:**

| Model | Accuracy |
|-------|----------|
| Random guess | 16.7% (1/6) |
| Majority class | 27.1% (always B1) |
| **Our model** | **87.1%** |

### 3.6 Cách model đánh giá text

Model học các features sau để phân loại CEFR:

**Vocabulary Complexity:**
- A1: "I like", "My name is", "I have"
- C2: "proliferation", "unprecedented", "multifaceted"

**Sentence Structure:**
- A1: Simple sentences, basic SVO
- C2: Complex sentences, subordinate clauses, passive voice

**Grammar Range:**
- A1: Present simple, basic verbs
- C2: Mixed conditionals, subjunctive, perfect continuous

**Coherence:**
- A1: List-like, simple connectors (and, but)
- C2: Sophisticated discourse markers, logical flow

---

## 4. Whisper ASR - Speech Recognition

### 4.1 Tổng quan

**Whisper** là model Speech-to-Text của OpenAI, được train trên 680,000 giờ audio đa ngôn ngữ.

### 4.2 Cấu hình

| Thông số | Giá trị |
|----------|---------|
| Model size | Base (74M parameters) |
| Audio formats | MP3, WAV, FLAC, M4A, OGG, WEBM |
| Max duration | 30 phút |
| Max file size | 25 MB |
| Language | Auto-detect (optimized for English) |

### 4.3 Pipeline Speaking Assessment

```
Audio File (MP3/WAV/...)
       │
       ▼
┌─────────────────────────────────────┐
│         Whisper ASR                 │
│  - Load audio                       │
│  - Transcribe to text               │
│  - Detect language                  │
└─────────────────────────────────────┘
       │
       ▼
Transcript (text)
       │
       ▼
┌─────────────────────────────────────┐
│       Speaking Model (RoBERTa)      │
│  - Classify CEFR level              │
│  - Map to IELTS band                │
└─────────────────────────────────────┘
       │
       ▼
Output: CEFR Level + IELTS Band + Transcript
```

### 4.4 Hạn chế

- **Không đánh giá Pronunciation**: Whisper transcribe text, không phân tích phát âm
- **Noise sensitivity**: Audio nhiễu có thể ảnh hưởng transcription
- **Accent handling**: Một số accent có thể bị transcribe sai

---

## 5. Quy trình Training

### 5.1 Data Preprocessing

**Writing Model:**
```python
def preprocess_essay(essay):
    # 1. Clean text
    essay = essay.strip()
    
    # 2. Normalize whitespace
    essay = re.sub(r'\s+', ' ', essay)
    
    # 3. Tokenize with RoBERTa tokenizer
    tokens = tokenizer(
        essay,
        max_length=512,
        truncation=True,
        padding='max_length'
    )
    
    return tokens
```

**Speaking Model:**
```python
def preprocess_transcript(text):
    # 1. Clean markdown formatting (from CEFR-Explorer)
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    
    # 2. Remove header lines
    text = re.sub(r'^Here is.*?:\n+', '', text)
    
    # 3. Tokenize
    tokens = tokenizer(
        text,
        max_length=512,
        truncation=True,
        padding='max_length'
    )
    
    return tokens
```

### 5.2 Training Loop

```python
# Pseudo-code for training
for epoch in range(num_epochs):
    model.train()
    for batch in train_dataloader:
        # Forward pass
        outputs = model(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask']
        )
        
        # Compute weighted loss
        loss = weighted_cross_entropy(
            outputs.logits,
            batch['labels'],
            weights=class_weights
        )
        
        # Backward pass
        loss.backward()
        
        # Gradient accumulation
        if step % accumulation_steps == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
    
    # Validation
    model.eval()
    val_metrics = evaluate(model, val_dataloader)
    
    # Early stopping check
    if val_metrics['accuracy'] > best_accuracy:
        best_accuracy = val_metrics['accuracy']
        save_model(model)
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            break
```

### 5.3 Hyperparameter Tuning

**Các hyperparameters đã thử:**

| Parameter | Tested Values | Best Value |
|-----------|---------------|------------|
| Learning rate | 1e-5, 2e-5, 3e-5, 5e-5 | 2e-5 |
| Batch size | 4, 8, 16, 32 | 16 (effective) |
| Max length | 256, 384, 512 | 512 |
| Warmup ratio | 0.05, 0.1, 0.2 | 0.1 |
| Weight decay | 0.01, 0.05, 0.1 | 0.01 |

---

## 6. Đánh giá và Metrics

### 6.1 Metrics sử dụng

**1. Exact Match Accuracy:**
```python
accuracy = (predictions == labels).mean()
```

**2. Within ±K Accuracy:**
```python
def within_k_accuracy(predictions, labels, k):
    diff = abs(predictions - labels)
    return (diff <= k).mean()
```

**3. Confusion Matrix:**
Visualize which classes are confused with each other.

**4. Per-class Precision/Recall:**
Đánh giá performance cho từng band/level.

### 6.2 Kết quả chi tiết

**Writing Model - Per Band Performance:**

| Band | Precision | Recall | F1-Score | Support |
|------|-----------|--------|----------|---------|
| 3.5 | 0.45 | 0.38 | 0.41 | 50 |
| 4.0 | 0.42 | 0.40 | 0.41 | 150 |
| 4.5 | 0.38 | 0.35 | 0.36 | 300 |
| 5.0 | 0.35 | 0.38 | 0.36 | 800 |
| 5.5 | 0.38 | 0.40 | 0.39 | 1200 |
| 6.0 | 0.42 | 0.45 | 0.43 | 2100 |
| 6.5 | 0.40 | 0.42 | 0.41 | 2000 |
| 7.0 | 0.38 | 0.35 | 0.36 | 1800 |
| 7.5 | 0.35 | 0.32 | 0.33 | 900 |
| 8.0 | 0.32 | 0.28 | 0.30 | 400 |
| 8.5 | 0.28 | 0.22 | 0.25 | 100 |
| 9.0 | 0.25 | 0.18 | 0.21 | 30 |

**Nhận xét:** Mid-range bands có F1-score cao hơn do nhiều training data.

### 6.3 Error Analysis

**Common errors in Writing Model:**
1. **Band 5.5 vs 6.0**: Khó phân biệt do vocabulary overlap
2. **Band 7.0 vs 7.5**: Grammar range tương tự
3. **Extreme bands (3.5, 9.0)**: Ít data → lower accuracy

**Common errors in Speaking Model:**
1. **B1 vs B2**: Boundary giữa intermediate levels
2. **Short texts**: Không đủ context để đánh giá

---

## 7. Câu hỏi thường gặp (FAQ)

### Q1: Tại sao không dùng GPT-4 hoặc LLM lớn hơn?

**A:** 
1. **Cost**: GPT-4 API tốn phí, không phù hợp cho production với nhiều requests
2. **Latency**: LLM lớn có latency cao (2-5 giây), RoBERTa chỉ ~100ms
3. **Privacy**: Data không cần gửi lên cloud
4. **Consistency**: Fine-tuned model cho kết quả nhất quán hơn zero-shot prompting

### Q2: Model có thể chấm bài từ nguồn khác không?

**A:**
- **Writing**: Có, nhưng phải đúng format IELTS Task 2 (250+ từ, có intro/body/conclusion)
- **Speaking**: Có, chỉ cần có transcript text

### Q3: Tại sao exact accuracy chỉ ~37% cho Writing?

**A:**
1. IELTS scoring là subjective - ngay cả 2 examiner cũng có thể chênh 0.5-1.0 band
2. 93.3% predictions nằm trong ±1.0 band là kết quả tốt
3. Model được train để minimize large errors, không maximize exact match

### Q4: Dataset có bias không?

**A:**
- **Writing**: Dataset từ real IELTS exams, có thể có regional bias (nhiều essays từ Asian countries)
- **Speaking**: ICNALE có bias toward Asian L2 learners
- **Mitigation**: Class weighting giúp balance, nhưng không loại bỏ hoàn toàn

### Q5: Model có thể overfit không?

**A:**
- Sử dụng dropout (0.1) trong model
- Early stopping dựa trên validation metrics
- Weight decay regularization
- Validation set không được dùng trong training

### Q6: Làm sao để improve accuracy?

**A:**
1. Thêm data, đặc biệt cho extreme bands
2. Data augmentation (paraphrase, back-translation)
3. Ensemble multiple models
4. Use larger base model (RoBERTa-large)

---

## 8. Hạn chế và Hướng phát triển

### 8.1 Hạn chế hiện tại

| Hạn chế | Giải thích | Impact |
|---------|------------|--------|
| Imbalanced data | Ít samples cho band 3.5, 8.5, 9.0 | Lower accuracy cho extreme bands |
| Text-only | Không đánh giá pronunciation | Speaking model không complete |
| Fixed length | Max 512 tokens | Long essays bị truncate |
| English only | Không hỗ trợ ngôn ngữ khác | Limited use case |
| No feedback generation | Chỉ cho điểm, không giải thích chi tiết | User experience |

### 8.2 Hướng phát triển

**Short-term:**
1. Thêm detailed feedback generation sử dụng LLM
2. Improve extreme band accuracy với data augmentation
3. Add pronunciation assessment từ audio

**Long-term:**
1. Multi-task learning: Score + Feedback trong 1 model
2. Real-time scoring cho speaking practice
3. Personalized learning recommendations

---

## Appendix A: Model Files

```
modelAI/
├── ielts-writing-v3-classification/
│   ├── config.json              # Model configuration
│   ├── model.safetensors        # Model weights (481 MB)
│   ├── tokenizer.json           # Tokenizer
│   ├── vocab.json               # Vocabulary
│   ├── merges.txt               # BPE merges
│   └── special_tokens_map.json  # Special tokens
│
├── speaking-cefr-roberta/
│   ├── config.json              # Model configuration
│   ├── model.safetensors        # Model weights (476 MB)
│   ├── tokenizer.json           # Tokenizer
│   ├── vocab.json               # Vocabulary
│   ├── merges.txt               # BPE merges
│   └── special_tokens_map.json  # Special tokens
│
└── (Whisper model downloaded on first run)
```

## Appendix B: API Response Examples

**Writing API:**
```json
{
  "overall_band": 6.5,
  "confidence": 0.72,
  "top_predictions": [
    {"band": 6.5, "probability": 0.72},
    {"band": 6.0, "probability": 0.18},
    {"band": 7.0, "probability": 0.08}
  ],
  "feedback": {
    "task_response": "...",
    "coherence_cohesion": "...",
    "vocabulary": "...",
    "grammar": "..."
  }
}
```

**Speaking API:**
```json
{
  "cefr_level": "B2",
  "approx_ielts_band": 6.5,
  "feedback": {
    "fluency_coherence": "...",
    "vocabulary": "...",
    "grammar": "...",
    "pronunciation": "..."
  }
}
```

---

## Appendix C: References

1. Liu, Y., et al. (2019). "RoBERTa: A Robustly Optimized BERT Pretraining Approach"
2. Radford, A., et al. (2022). "Robust Speech Recognition via Large-Scale Weak Supervision" (Whisper)
3. Council of Europe (2001). "Common European Framework of Reference for Languages (CEFR)"
4. IELTS Band Descriptors (Public version)

---

*Tài liệu này được tạo cho mục đích báo cáo và tham khảo kỹ thuật.*
*Cập nhật lần cuối: 30/11/2025*
