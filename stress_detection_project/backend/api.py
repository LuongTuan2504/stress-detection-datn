"""
============================================================
  FASTAPI BACKEND + WEB UI
  HỆ THỐNG DỰ ĐOÁN STress QUA GIỌNG NÓI
============================================================
  Chạy: uvicorn api:app --reload --port 8000
  Mở:   http://localhost:8000
============================================================
"""

import os
import io
import time
import logging
import tempfile
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import backend as K
from sklearn.preprocessing import LabelEncoder
from contextlib import asynccontextmanager, contextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Dict, Any, Optional
import soundfile as sf

import config
import metrics

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "api.log"),
            encoding="utf-8"
        ),
    ],
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# TEMPLATES SETUP
# ─────────────────────────────────────────────
templates = Jinja2Templates(directory=os.path.join(config.BASE_DIR, "..", "frontend", "templates"))

# ─────────────────────────────────────────────
# CUSTOM EXCEPTIONS & SCHEMAS
# ─────────────────────────────────────────────
class AudioSilenceError(Exception):
    def __init__(self, detail="Không phát hiện thấy âm thanh (Silence)."):
        self.detail = detail

class LowConfidenceError(Exception):
    def __init__(self, detail="Độ tin cậy của mô hình quá thấp."):
        self.detail = detail

class InvalidAudioFormatError(Exception):
    def __init__(self, detail="Định dạng âm thanh không hợp lệ hoặc không thể đọc."):
        self.detail = detail

class PredictionData(BaseModel):
    label: str
    emotion: str
    emoji: str
    stress_level: str
    stress_score: int
    confidence: float
    color: str
    all_probs: Dict[str, float]
    is_uncertain: bool = False
    note: Optional[str] = None

class PredictResponse(BaseModel):
    status: str = "success"
    data: PredictionData

class HealthResponse(BaseModel):
    status: str
    model: str
    version: str
    model_loaded: bool
    accuracy: str
    threshold: str

# ─────────────────────────────────────────────
# LIFESPAN — LOAD / UNLOAD MODEL
# ─────────────────────────────────────────────
_model = None
_lb    = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model khi server khởi động, giải phóng khi tắt."""
    global _model, _lb
    logger.info("[STARTUP] Đang load model...")
    import stress_detection
    _model = stress_detection.build_cnn_model(input_shape=(259, config.N_MFCC), num_classes=len(config.LABELS))
    _model.load_weights(config.MODEL_PATH)
    _model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    _lb = LabelEncoder()
    _lb.fit(config.LABELS)
    logger.info(f"[STARTUP] Load model thành công! Input shape: {_model.input_shape}")
    yield
    del _model, _lb
    logger.info("[SHUTDOWN] Đã giải phóng model.")


# ─────────────────────────────────────────────
# HELPER: QUẢN LÝ FILE TẠM AN TOÀN
# ─────────────────────────────────────────────
@contextmanager
def _tmp_audio_files():
    """
    Context manager tạo cặp file tạm (webm + wav) và đảm bảo
    xóa sạch dù xảy ra lỗi ở bất kỳ bước nào.
    """
    tmp_fd, tmp_path = tempfile.mkstemp(suffix='.webm')
    os.close(tmp_fd)
    wav_path = tmp_path.replace('.webm', '.wav')
    try:
        yield tmp_path, wav_path
    finally:
        for p in (tmp_path, wav_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


# ─────────────────────────────────────────────
# XỬ LÝ ÂM THANH
# ─────────────────────────────────────────────
def process_audio(audio_bytes: bytes) -> dict:
    from pydub import AudioSegment

    with _tmp_audio_files() as (tmp_path, wav_path):
        # Ghi bytes vào file tạm
        with open(tmp_path, 'wb') as f:
            f.write(audio_bytes)

        # Convert webm → wav
        try:
            audio_seg = AudioSegment.from_file(tmp_path)
        except Exception as e:
            raise InvalidAudioFormatError(f"Lý do: {e}")

        audio_seg = audio_seg.set_frame_rate(config.SAMPLE_RATE).set_channels(1)
        audio_seg.export(wav_path, format='wav')

        # Load giống pipeline huấn luyện (stress_detection.extract_mfcc):
        # offset + duration + res_type; KHÔNG trim silence (train không dùng trim).
        audio, sr = librosa.load(
            wav_path,
            sr=config.SAMPLE_RATE,
            mono=True,
            res_type=config.LIBROSA_RES_TYPE,
            offset=config.MFCC_OFFSET,
            duration=config.INPUT_DURATION,
        )

    # Kiểm tra âm thanh có tín hiệu không
    if np.max(np.abs(audio)) < 0.01:
        raise AudioSilenceError()

    # Cố định đúng số mẫu như lúc train
    audio_fixed = librosa.util.fix_length(
        audio, size=int(config.INPUT_DURATION * sr)
    )

    # Trích MFCC, giữ nguyên trục thời gian → (frames, n_mfcc)
    mfccs    = librosa.feature.mfcc(y=audio_fixed, sr=config.SAMPLE_RATE, n_mfcc=config.N_MFCC).T
    features = np.expand_dims(mfccs, axis=0)   # (1, frames, 13)

    # Dự đoán
    preds = _model.predict(features, verbose=0)
    probs = preds[0]
    sorted_idx = np.argsort(probs)[::-1]
    pred_idx = int(sorted_idx[0])
    second_idx = int(sorted_idx[1]) if len(sorted_idx) > 1 else pred_idx
    confidence = float(probs[pred_idx]) * 100
    second_confidence = float(probs[second_idx]) * 100
    margin = confidence - second_confidence

    # Kiểm tra ngưỡng tin cậy
    if confidence < config.CONFIDENCE_THRESHOLD:
        raise LowConfidenceError()

    label = _lb.inverse_transform([pred_idx])[0]
    info  = config.LABEL_INFO[label]

    all_probs = {
        _lb.inverse_transform([i])[0]: round(float(preds[0][i]) * 100, 1)
        for i in range(len(config.LABELS))
    }

    # Nếu top-1 và top-2 quá sát nhau thì coi là mơ hồ, tránh kết luận cứng
    if margin < config.TOP2_MARGIN_THRESHOLD:
        top2_label = _lb.inverse_transform([second_idx])[0]
        logger.info(
            "Predict ambiguous: top1=%s(%.1f%%) top2=%s(%.1f%%) margin=%.1f%%",
            label, confidence, top2_label, second_confidence, margin
        )
        return {
            'label': 'uncertain',
            'emotion': 'Chưa chắc chắn (gần trung tính)',
            'emoji': '🤔',
            'stress_level': 'Không xác định',
            'stress_score': 30,
            'confidence': round(confidence, 1),
            'color': '#95A5A6',
            'all_probs': all_probs,
            'is_uncertain': True,
            'note': (
                f"Top-1 ({info['emotion']}) và Top-2 ({config.LABEL_INFO[top2_label]['emotion']}) "
                f"quá gần nhau ({margin:.1f}%). Nên ghi âm rõ hơn để có kết quả tin cậy."
            ),
        }

    logger.info(f"Predict: {label} | confidence={confidence:.1f}% | margin={margin:.1f}%")


    return {
        'label'        : label,
        'emotion'      : info['emotion'],
        'emoji'        : info['emoji'],
        'stress_level' : info['stress_level'],
        'stress_score' : info['stress_score'],
        'confidence'   : round(confidence, 1),
        'color'        : info['color'],
        'all_probs'    : all_probs,
        'is_uncertain' : False,
        'note'         : None,
    }


# ─────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────
app = FastAPI(title="Stress Detection API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# GLOBAL EXCEPTION HANDLERS
# ─────────────────────────────────────────────
@app.exception_handler(AudioSilenceError)
async def audio_silence_handler(request: Request, exc: AudioSilenceError):
    return JSONResponse(status_code=422, content={"detail": exc.detail, "error_code": "SILENCE_DETECTED"})

@app.exception_handler(LowConfidenceError)
async def low_confidence_handler(request: Request, exc: LowConfidenceError):
    return JSONResponse(status_code=422, content={"detail": exc.detail, "error_code": "LOW_CONFIDENCE"})

@app.exception_handler(InvalidAudioFormatError)
async def invalid_audio_format_handler(request: Request, exc: InvalidAudioFormatError):
    return JSONResponse(status_code=400, content={"detail": exc.detail, "error_code": "INVALID_AUDIO_FORMAT"})


# ─────────────────────────────────────────────
# MIDDLEWARE: LOG REQUEST LATENCY
# ─────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    logger.info(f"{request.method} {request.url.path} → {response.status_code} ({elapsed:.1f}ms)")
    return response


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Trang web demo chính."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    """
    Nhận file audio → trả về kết quả dự đoán JSON.
    Hỗ trợ: .wav, .mp3, .ogg, .webm
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model chưa được khởi tạo.")

    # Kiểm tra loại file đơn giản
    allowed_types = {'audio/wav', 'audio/x-wav', 'audio/mpeg', 'audio/ogg', 'audio/webm', 'video/webm', 'application/octet-stream'}
    if file.content_type and file.content_type not in allowed_types:
        logger.warning(f"Content-type không hợp lệ: {file.content_type}")

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="File rỗng.")
        
    result = process_audio(audio_bytes)
    return PredictResponse(status="success", data=PredictionData(**result))


@app.get("/health", response_model=HealthResponse)
async def health():
    model_loaded = _model is not None
    return HealthResponse(
        status="ok" if model_loaded else "not_ready",
        model="stress_detection_cnn",
        version="2.0",
        model_loaded=model_loaded,
        accuracy="96.25%",
        threshold=f"{config.CONFIDENCE_THRESHOLD}%",
    )
