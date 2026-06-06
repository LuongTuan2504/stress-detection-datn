"""
============================================================
  THU ÂM & DỰ ĐOÁN MỨC ĐỘ CĂNG THẲNG QUA GIỌNG NÓI
  Sử dụng Model: stress_detection_cnn.h5 (Accuracy: 94.25%)
============================================================
"""

import os
import sys
import io

# Fix UnicodeError in terminal console when printing Vietnamese characters
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import time
import numpy as np
import sounddevice as sd
import soundfile as sf
import librosa
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import backend as K

# Import Cấu hình & Metrics dùng chung
import config
import metrics

# ─────────────────────────────────────────────
# CẤU HÌNH
# ─────────────────────────────────────────────
TEMP_FILE = os.path.join(config.BASE_DIR, "temp_recording.wav")

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
def load_model():
    print("[INFO] Dang load model...")
    try:
        model = tf.keras.models.load_model(
            config.MODEL_PATH,
            custom_objects=metrics.get_custom_objects(),
            compile=False
        )
        lb = LabelEncoder()
        lb.fit(config.LABELS)
        print("[INFO] Load model thanh cong!")
        print(f"[INFO] Model input shape: {model.input_shape}")
        return model, lb
    except Exception as e:
        print(f"[ERROR] Khong load duoc model: {e}")
        print(f"[ERROR] Kiem tra lai duong dan: {config.MODEL_PATH}")
        exit(1)


# ─────────────────────────────────────────────
# THU ÂM
# ─────────────────────────────────────────────
def record_audio(duration=config.INPUT_DURATION, sample_rate=config.SAMPLE_RATE):
    print(f"\n{'='*50}")
    print(f"  BAT DAU THU AM ({duration} giay)")
    print(f"{'='*50}")

    for i in range(3, 0, -1):
        print(f"  Chuan bi... {i}", end='\r')
        time.sleep(1)

    print("  DANG THU AM... Hay noi ngay!       ")

    recording = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype='float32',
        device=config.DEVICE_ID
    )
    sd.wait()
    print("  KET THUC THU AM                    ")

    recording = recording.flatten()
    
    # Khuếch đại âm lượng (Chuẩn hóa lên mức tối đa để nghe rõ hơn)
    max_amp = np.max(np.abs(recording))
    if max_amp >= 0.03:
        recording = recording / max_amp
        
    sf.write(TEMP_FILE, recording, sample_rate, subtype='PCM_16')
    return recording


# ─────────────────────────────────────────────
# TRÍCH XUẤT ĐẶC TRƯNG
# ─────────────────────────────────────────────
def extract_features(audio, sample_rate=config.SAMPLE_RATE):
    audio_trimmed, _ = librosa.effects.trim(audio, top_db=30)

    # Ensure exactly 3 seconds
    audio_fixed = librosa.util.fix_length(audio_trimmed, size=sample_rate * 3)

    # Trích xuất MFCC gốc và giữ nguyên trục frames
    mfccs = librosa.feature.mfcc(y=audio_fixed, sr=sample_rate, n_mfcc=config.N_MFCC).T
    
    # Expand dims (batch_size, frames, features)
    return np.expand_dims(mfccs, axis=0)


# ─────────────────────────────────────────────
# DỰ ĐOÁN
# ─────────────────────────────────────────────
def predict_stress(model, lb, features):
    predictions = model.predict(features, verbose=0)
    pred_idx    = np.argmax(predictions[0])
    confidence  = np.max(predictions) * 100
    label       = lb.inverse_transform([pred_idx])[0]
    info        = config.LABEL_INFO.get(label, {'vi': label, 'stress': 'Khong xac dinh'})

    all_probs = {
        lb.inverse_transform([i])[0]: float(predictions[0][i]) * 100
        for i in range(len(config.LABELS))
    }
    all_probs_sorted = dict(sorted(all_probs.items(), key=lambda x: x[1], reverse=True))

    return {
        'label'     : label,
        'label_vi'  : info.get('vi', label),
        'stress'    : info.get('stress', 'Khong xac dinh'),
        'confidence': confidence,
        'all_probs' : all_probs_sorted,
    }


# ─────────────────────────────────────────────
# HIỂN THỊ KẾT QUẢ
# ─────────────────────────────────────────────
def display_result(result):
    print(f"\n{'='*50}")
    print(f"  KET QUA DU DOAN")
    print(f"{'='*50}")
    print(f"  Cam xuc    : {result['label_vi']}")
    print(f"  Muc stress : {result['stress']}")
    print(f"  Do tin cay : {result['confidence']:.1f}%")
    print(f"\n  Xac suat tung lop:")
    print(f"  {'-'*42}")
    for label, prob in result['all_probs'].items():
        bar     = '#' * int(prob / 5) + '-' * (20 - int(prob / 5))
        info    = config.LABEL_INFO.get(label, {})
        name_vi = info.get('vi', label)
        print(f"  {name_vi:<15} [{bar}] {prob:5.1f}%")
    print(f"{'='*50}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 50)
    print("  HE THONG DU DOAN STRESS QUA GIONG NOI")
    print("=" * 50)

    model, lb = load_model()

    print("\n[INFO] Kiem tra microphone...")
    try:
        default_input = sd.query_devices(kind='input')
        print(f"[INFO] Microphone: {default_input['name']}")
    except Exception as e:
        print(f"[ERROR] Khong tim thay microphone: {e}")
        exit(1)

    print("\n[INFO] Nhan ENTER de bat dau thu am | Go 'q' + ENTER de thoat")

    session = 0
    while True:
        try:
            user_input = input("\n> Nhan ENTER de thu am: ").strip().lower()

            if user_input == 'q':
                print("\n[INFO] Thoat chuong trinh. Tam biet!")
                break

            session += 1
            print(f"\n[INFO] === Lan thu am #{session} ===")

            audio    = record_audio(config.INPUT_DURATION, config.SAMPLE_RATE)
            
            if np.max(np.abs(audio)) < 0.005:  # Ngưỡng thấp hơn cho mic nhạy thấp
                print("[WARNING] He thong khong nghe thay ban noi gi (Am thanh qua be). Vui long thu lai!")
                continue
                
            print("[INFO] Dang phan tich giong noi...")
            features = extract_features(audio, config.SAMPLE_RATE)
            result   = predict_stress(model, lb, features)
            display_result(result)

            save_path = os.path.join(config.BASE_DIR, "output", f"recording_{session:03d}.wav")
            os.makedirs(os.path.join(config.BASE_DIR, "output"), exist_ok=True)
            sf.write(save_path, audio, config.SAMPLE_RATE, subtype='PCM_16')
            print(f"[INFO] Da luu file am thanh: {save_path}")

        except KeyboardInterrupt:
            print("\n\n[INFO] Da dung. Tam biet!")
            break
        except Exception as e:
            print(f"\n[ERROR] Loi: {e}")
            print("[INFO] Thu lai...")
            continue

    if os.path.exists(TEMP_FILE):
        os.remove(TEMP_FILE)


if __name__ == "__main__":
    main()
