# 🎙️ Hệ Thống Phát Hiện Stress Qua Giọng Nói

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Đồ án tốt nghiệp (DATN)** — Ứng dụng AI phân tích cảm xúc giọng nói và đánh giá mức độ stress theo thời gian thực, sử dụng mô hình CNN-LSTM được huấn luyện trên tập dữ liệu RAVDESS.

---

## 📋 Mục Lục

- [Tổng quan](#-tổng-quan)
- [Tính năng](#-tính-năng)
- [Kiến trúc hệ thống](#-kiến-trúc-hệ-thống)
- [Cài đặt & Chạy](#-cài-đặt--chạy)
- [Cấu trúc dự án](#-cấu-trúc-dự-án)
- [API Endpoints](#-api-endpoints)
- [Mô hình AI](#-mô-hình-ai)
- [Dataset](#-dataset)
- [Kết quả](#-kết-quả)

---

## 🧠 Tổng Quan

Hệ thống sử dụng **MFCC (Mel-Frequency Cepstral Coefficients)** kết hợp với mô hình **1D-CNN + LSTM** để phân tích âm thanh giọng nói và phân loại cảm xúc thành 5 nhóm:

| Cảm xúc | Mức Stress | Score |
|---------|-----------|-------|
| 😠 Tức giận | Cao | 90 |
| 😌 Bình tĩnh | Thấp | 10 |
| 😨 Sợ hãi | Cao | 85 |
| 😊 Vui vẻ | Thấp | 5 |
| 😢 Buồn bã | Trung bình | 50 |

---

## ✨ Tính Năng

- 🎤 **Ghi âm trực tiếp** từ trình duyệt web
- ⚡ **Phân tích thời gian thực** với độ trễ thấp
- 📊 **Hiển thị xác suất** cho tất cả các nhóm cảm xúc
- 🔄 **Phát hiện dự đoán mơ hồ** (uncertain) để tránh kết luận sai
- 📱 **Giao diện web responsive** không cần cài đặt thêm

---

## 🏗️ Kiến Trúc Hệ Thống

```
[Trình duyệt] → [FastAPI Backend] → [CNN-LSTM Model] → [Kết quả JSON]
     ↑                                                        ↓
[Jinja2 Template] ←──────────────────────────────── [Phân tích cảm xúc]
```

**Stack công nghệ:**
- **Backend:** FastAPI + Python
- **AI/ML:** TensorFlow/Keras, librosa, scikit-learn
- **Audio Processing:** pydub, soundfile, FFmpeg
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (Jinja2 Templates)

---

## 🚀 Cài Đặt & Chạy

### Yêu cầu hệ thống
- Python 3.9+
- FFmpeg ([Tải tại đây](https://ffmpeg.org/download.html)) — thêm vào PATH
- Microphone

### 1. Clone dự án
```bash
git clone https://github.com/<your-username>/Du_an_DATN.git
cd Du_an_DATN
```

### 2. Tạo và kích hoạt môi trường ảo
```bash
cd stress_detection_project

# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### 4. Chuẩn bị model
> ⚠️ File model (`.h5`) **không được lưu trong repo** do kích thước lớn.  
> Tải model đã huấn luyện hoặc tự huấn luyện lại:

```bash
# Tự huấn luyện model (cần có dataset RAVDESS)
cd backend
python stress_detection.py
```

Model sẽ được lưu vào `backend/output/stress_detection_cnn.h5`

### 5. Chạy server
```bash
cd backend
uvicorn api:app --reload --port 8000
```

Mở trình duyệt: **http://localhost:8000**

---

## 📁 Cấu Trúc Dự Án

```
Du_an_DATN/
├── .gitignore
├── README.md
└── stress_detection_project/
    ├── backend/
    │   ├── api.py                    # FastAPI server chính
    │   ├── config.py                 # Cấu hình toàn hệ thống
    │   ├── stress_detection.py       # Pipeline huấn luyện CNN-LSTM
    │   ├── metrics.py                # Custom metrics (precision, recall, F1)
    │   ├── train_vietnamese.py       # Huấn luyện với dữ liệu tiếng Việt
    │   ├── prepare_vietnamese_dataset.py  # Chuẩn bị dataset tiếng Việt
    │   ├── augment_vietnamese_data.py    # Data augmentation
    │   ├── record_and_predict.py     # Ghi âm & dự đoán offline
    │   ├── single_actor_emotion.py   # Phân tích từng actor
    │   ├── fix_h5.py                 # Tiện ích sửa file model
    │   ├── requirements.txt          # Danh sách thư viện Python
    │   ├── data/                     # ⚠️ Dataset (không commit)
    │   │   ├── Audio_Speech_Actors_01-24/  # RAVDESS dataset
    │   │   └── Vietnamese_Audio/           # Dữ liệu tiếng Việt tự thu thập
    │   └── output/                   # ⚠️ Model & kết quả (không commit)
    │       └── stress_detection_cnn.h5
    └── frontend/
        ├── templates/
        │   └── index.html            # Giao diện web chính
        └── images/                   # Hình ảnh giao diện
```

---

## 🌐 API Endpoints

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| `GET` | `/` | Trang web giao diện chính |
| `POST` | `/predict` | Phân tích file âm thanh, trả về cảm xúc |
| `GET` | `/health` | Kiểm tra trạng thái server & model |

### Ví dụ request `/predict`
```bash
curl -X POST "http://localhost:8000/predict" \
     -F "file=@recording.wav"
```

### Ví dụ response
```json
{
  "status": "success",
  "data": {
    "label": "male_calm",
    "emotion": "Bình tĩnh",
    "emoji": "😌",
    "stress_level": "Thấp",
    "stress_score": 10,
    "confidence": 87.5,
    "color": "#2ECC71",
    "all_probs": {
      "male_angry": 2.1,
      "male_calm": 87.5,
      "male_fearful": 1.8,
      "male_happy": 5.2,
      "male_sad": 3.4
    },
    "is_uncertain": false
  }
}
```

---

## 🤖 Mô Hình AI

### Kiến trúc CNN-LSTM
```
Input (frames × 13 MFCC)
  → Conv1D(128, kernel=5) + BatchNorm + Dropout(0.2) + MaxPool
  → Conv1D(128, kernel=5) + BatchNorm + Dropout(0.2) + MaxPool
  → LSTM(64, return_sequences=True)
  → LSTM(64) + Dropout(0.3)
  → Dense(64, relu)
  → Dense(5, softmax)
```

### Đặc trưng đầu vào
- **MFCC**: 13 hệ số, trích xuất từ 3 giây âm thanh
- **Sample Rate**: 44,100 Hz
- **Shape**: (259 frames × 13 MFCC)

---

## 📊 Dataset

### RAVDESS (Ryerson Audio-Visual Database)
- 24 diễn viên (12 nam, 12 nữ)
- 8 loại cảm xúc gốc → ánh xạ sang 5 nhóm
- Tải tại: https://zenodo.org/record/1188976

### Dữ liệu tiếng Việt (tự thu thập)
- Ghi âm trực tiếp, augmentation bằng noise & pitch shift
- Dùng script `prepare_vietnamese_dataset.py`

---

## 📈 Kết Quả

| Metric | Giá trị |
|--------|---------|
| Accuracy | **96.25%** |
| Confidence Threshold | 50% |
| Ambiguity Margin | 18% |

---

## 📄 License

MIT License — Xem file [LICENSE](LICENSE) để biết thêm chi tiết.

---

## 👨‍💻 Tác Giả

**Lương Hồng Tuấn** — Đồ án tốt nghiệp, 2026
