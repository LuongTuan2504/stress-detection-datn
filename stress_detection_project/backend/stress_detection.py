"""
============================================================
  HỆ THỐNG PHÁT HIỆN STRESS QUA GIỌNG NÓI
  Sử dụng MFCC + CNN 1D trên tập dữ liệu RAVDESS
============================================================
  Tác giả : Lương Hồng Tuấn
  Dataset : RAVDESS (Ryerson Audio-Visual Database)
  Mô hình : 1D-CNN + MFCC features
============================================================

Cấu trúc thư mục kỳ vọng:
    project/
    ├── stress_detection.py
    ├── data/
    │   └── Audio_Speech_Actors_01-24/
    │       ├── Actor_01/
    │       ├── Actor_02/
    │       └── ...
    └── output/
        ├── model.h5
        ├── model.json
        └── Predictions.csv
"""

# ─────────────────────────────────────────────
# 1. THƯ VIỆN & IMPORT
# ─────────────────────────────────────────────
import os
import sys
import io

# Fix UnicodeError in terminal console when printing Vietnamese characters
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import random
import json
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import librosa
import librosa.display
import scipy.io.wavfile
from scipy.fftpack import fft
from scipy import signal
from scipy.io import wavfile
from tqdm import tqdm

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import regularizers
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    Dense, LSTM, Input, Flatten, Dropout,
    Activation, BatchNormalization,
    Conv1D, MaxPooling1D, AveragePooling1D
)
from tensorflow.keras.callbacks import (
    ModelCheckpoint, ReduceLROnPlateau,
    EarlyStopping, CSVLogger
)
# pyrefly: ignore [missing-import]
from tensorflow.keras.utils import to_categorical
# pyrefly: ignore [missing-import]
from tensorflow.keras.preprocessing.sequence import pad_sequences

from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedShuffleSplit
from tensorflow.keras import backend as K

# Import Cấu hình & Metrics dùng chung
import config
import metrics

# ─────────────────────────────────────────────
# 2. CẤU HÌNH
# ─────────────────────────────────────────────
os.makedirs(config.OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 3. ĐỌC VÀ XÂY DỰNG DATAFRAME
# ─────────────────────────────────────────────
def build_dataframe(data_dir: str) -> pd.DataFrame:
    """
    Đọc toàn bộ file .wav từ dataset RAVDESS và trích xuất metadata
    từ tên file theo định dạng: XX-XX-XX-XX-XX-XX-XX.wav
    
    Emotion codes: 01=neutral, 02=calm, 03=happy, 04=sad,
                   05=angry,   06=fearful, 07=disgust, 08=surprised
    """
    dir_list = sorted(os.listdir(data_dir))
    print(f"[INFO] Tìm thấy {len(dir_list)} thư mục actor.")

    records = []
    for actor_dir in dir_list:
        actor_path = os.path.join(data_dir, actor_dir)
        if not os.path.isdir(actor_path):
            continue
        for f in os.listdir(actor_path):
            if not f.endswith(".wav"):
                continue
            parts = f.split('.')[0].split('-')
            if len(parts) < 7:
                continue
            actor_id = int(parts[-1])
            records.append({
                'path'      : os.path.join(actor_path, f),
                'source'    : int(parts[1]),
                'actor'     : actor_id,
                'gender'    : "female" if actor_id % 2 == 0 else "male",
                'intensity' : 0 if parts[3] == '01' else 1,
                'statement' : 0 if parts[4] == '01' else 1,
                'repetition': 0 if parts[5] == '01' else 1,
                'emotion'   : int(parts[2]),
            })

    df = pd.DataFrame(records)
    print(f"[INFO] Tổng số file: {len(df)}")
    return df


# ─────────────────────────────────────────────
# 4. GÁN NHÃN CẢM XÚC
# ─────────────────────────────────────────────
def assign_labels(df: pd.DataFrame, mode: str = "5class") -> pd.DataFrame:
    """
    Gán nhãn cảm xúc kết hợp giới tính cho mỗi mẫu.
    """
    emotion_maps = {
        "2class": {2: "_positive", 3: "_positive",
                   4: "_negative", 5: "_negative", 6: "_negative"},
        "3class": {1: "_neutral",  2: "_neutral",  3: "_positive",
                   4: "_negative", 5: "_negative", 6: "_negative"},
        "5class": {2: "_calm",     3: "_happy",    4: "_sad",
                   5: "_angry",    6: "_fearful"},
        "8class": {1: "_neutral",  2: "_calm",     3: "_happy",    4: "_sad",
                   5: "_angry",    6: "_fearful",  7: "_disgust",  8: "_surprised"},
    }
    mapping = emotion_maps.get(mode, emotion_maps["5class"])
    df = df.copy()
    df['label'] = df.apply(
        lambda row: row['gender'] + mapping.get(row['emotion'], "_none"),
        axis=1
    )
    print(f"[INFO] Phân phối nhãn ({mode}):")
    print(df['label'].value_counts())
    return df


# ─────────────────────────────────────────────
# 5. VISUALIZATION
# ─────────────────────────────────────────────
def plot_spectrogram(audio_path: str):
    """Vẽ waveform và spectrogram của một file âm thanh."""
    def _log_specgram(audio, sr, window_size=20, step_size=10, eps=1e-10):
        nperseg  = int(round(window_size * sr / 1e3))
        noverlap = int(round(step_size   * sr / 1e3))
        freqs, times, spec = signal.spectrogram(
            audio, fs=sr, window='hann',
            nperseg=nperseg, noverlap=noverlap, detrend=False
        )
        return freqs, times, np.log(spec.T.astype(np.float32) + eps)

    samples, sr = librosa.load(audio_path)
    freqs, times, specgram = _log_specgram(samples, sr)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    ax1.set_title(f"Waveform: {os.path.basename(audio_path)}")
    ax1.set_ylabel("Amplitude")
    librosa.display.waveshow(samples, sr=sr, ax=ax1)

    ax2.imshow(specgram.T, aspect='auto', origin='lower',
               extent=[times.min(), times.max(), freqs.min(), freqs.max()])
    ax2.set_title("Spectrogram")
    ax2.set_ylabel("Frequency (Hz)")
    ax2.set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "spectrogram.png"), dpi=150)
    print("[INFO] Đã lưu spectrogram.png")


def plot_emotion_distribution(df: pd.DataFrame):
    """Vẽ biểu đồ phân phối nhãn cảm xúc."""
    dist = df['label'].value_counts()
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.barplot(x=dist.index, y=dist.values, color="#2962FF", ax=ax)
    ax.set_title("Emotion Distribution")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "emotion_dist.png"), dpi=150)


# ─────────────────────────────────────────────
# 6. LỌC DỮ LIỆU (chỉ lấy nam / nữ)
# ─────────────────────────────────────────────
def filter_by_gender(df: pd.DataFrame, gender: str = "male") -> tuple:
    """
    Lọc dữ liệu theo giới tính.
    Trả về (train_df, test_df) — test_df dùng actor 21 & 23.
    """
    # Loại nhãn 'none'
    df = df[~df['label'].str.contains("_none")].reset_index(drop=True)

    # Chỉ giữ giới tính cần thiết
    opposite = "female" if gender == "male" else "male"
    for col_val in df['label'].unique():
        if col_val.startswith(opposite):
            df = df[df['label'] != col_val]
    df = df.reset_index(drop=True)

    # Tách actor 21 & 23 làm tập test
    test_actors = [21, 23] if gender == "male" else [22, 24]
    test_df  = df[df['actor'].isin(test_actors)].reset_index(drop=True)
    train_df = df[~df['actor'].isin(test_actors)].reset_index(drop=True)

    print(f"[INFO] Train: {len(train_df)} mẫu | Test: {len(test_df)} mẫu")
    return train_df, test_df


# ─────────────────────────────────────────────
# 7. TRÍCH XUẤT ĐẶC TRƯNG MFCC
# ─────────────────────────────────────────────
def extract_mfcc(file_path: str,
                 duration: float = config.INPUT_DURATION,
                 sr: int = config.SAMPLE_RATE,
                 n_mfcc: int = config.N_MFCC,
                 offset: float = 0.5) -> np.ndarray:
    """
    Load file âm thanh và trích xuất đặc trưng MFCC giữ nguyên trục thời gian.
    Trả về ma trận đặc trưng shape (frames, n_mfcc).
    """
    X, sample_rate = librosa.load(
        file_path, res_type='kaiser_fast',
        duration=duration, sr=sr, offset=offset
    )
    # Cố định độ dài âm thanh để kích thước (frames) đồng nhất
    X_fixed = librosa.util.fix_length(X, size=int(duration * sample_rate))
    
    # MFCC default shape = (n_mfcc, frames), ta chuyển vị -> (frames, n_mfcc)
    mfccs = librosa.feature.mfcc(y=X_fixed, sr=sample_rate, n_mfcc=n_mfcc)
    return mfccs.T


def build_feature_arrays(df: pd.DataFrame, desc: str = "Extracting MFCC") -> tuple:
    """
    Trích xuất MFCC, trả về features và labels ở dạng numpy array.
    """
    features, labels = [], []
    for i in tqdm(range(len(df)), desc=desc):
        feat = extract_mfcc(df.path[i])
        features.append(feat)
        labels.append(df.label[i])

    return np.array(features), np.array(labels)


# ─────────────────────────────────────────────
# 8. DATA AUGMENTATION
# ─────────────────────────────────────────────
def add_noise(data: np.ndarray) -> np.ndarray:
    """Thêm nhiễu trắng (White Noise Augmentation)."""
    noise_amp = 0.005 * np.random.uniform() * np.amax(data)
    return data.astype('float64') + noise_amp * np.random.normal(size=data.shape[0])


def shift(data: np.ndarray) -> np.ndarray:
    """Dịch tín hiệu ngẫu nhiên (Random Shift)."""
    s_range = int(np.random.uniform(low=-5, high=5) * 500)
    return np.roll(data, s_range)


def stretch(data: np.ndarray, rate: float = 0.8) -> np.ndarray:
    """Kéo giãn tốc độ (Time Stretch)."""
    return librosa.effects.time_stretch(data, rate=rate)


def pitch_shift(data: np.ndarray, sample_rate: int) -> np.ndarray:
    """Thay đổi cao độ (Pitch Shift)."""
    bins_per_octave = 12
    pitch_pm = 2
    pitch_change = pitch_pm * 2 * np.random.uniform()
    return librosa.effects.pitch_shift(
        data.astype('float64'), sr=sample_rate,
        n_steps=pitch_change, bins_per_octave=bins_per_octave
    )


def augment_dataset(df: pd.DataFrame,
                    augment_fn,
                    fn_name: str = "augment") -> tuple:
    """
    Tạo dữ liệu tăng cường. Trả về features (numpy array) và labels.
    """
    features, labels = [], []
    for i in tqdm(range(len(df)), desc=f"Augmenting [{fn_name}]"):
        X, sr = librosa.load(
            df.path[i], res_type='kaiser_fast',
            duration=config.INPUT_DURATION, sr=config.SAMPLE_RATE, offset=0.5
        )
        if fn_name == "pitch":
            X = augment_fn(X, sr)
        else:
            X = augment_fn(X)

        X_fixed = librosa.util.fix_length(X, size=int(config.INPUT_DURATION * config.SAMPLE_RATE))
        mfccs = librosa.feature.mfcc(y=X_fixed, sr=sr, n_mfcc=config.N_MFCC).T
        features.append(mfccs)
        labels.append(df.label[i])

    return np.array(features), np.array(labels)


# ─────────────────────────────────────────────
# 9. XÂY DỰNG MÔ HÌNH CNN 1D
# ─────────────────────────────────────────────
def build_cnn_model(input_shape: tuple, num_classes: int) -> Sequential:
    """
    Xây dựng mô hình Convolutional-LSTM 1D / Conv1D.
    input_shape: (frames, n_mfcc)
    """
    model = Sequential([
        # Block 1
        Conv1D(128, 5, padding='same', input_shape=input_shape),
        Activation('relu'),
        BatchNormalization(),
        Dropout(0.2),
        MaxPooling1D(pool_size=2),

        # Block 2
        Conv1D(128, 5, padding='same'),
        Activation('relu'),
        BatchNormalization(),
        Dropout(0.2),
        MaxPooling1D(pool_size=2),
        
        # Block 3: Bắt chuỗi động với LSTM (tuỳ chọn rất hữu dụng cho âm thanh)
        LSTM(64, return_sequences=True),
        LSTM(64),
        Dropout(0.3),

        # Output
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax'),
    ])

    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy', metrics.precision_metric, metrics.recall_metric, metrics.fscore_metric]
    )
    model.summary()
    return model


# ─────────────────────────────────────────────
# 10. ĐÁNH GIÁ & VISUALIZATION KẾT QUẢ
# ─────────────────────────────────────────────
def plot_training_history(history):
    """Vẽ biểu đồ loss và accuracy qua các epoch."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history['loss'],     label='Train Loss')
    ax1.plot(history.history['val_loss'], label='Val Loss')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()

    ax2.plot(history.history['accuracy'],     label='Train Accuracy')
    ax2.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "training_history.png"), dpi=150)


def print_confusion_matrix(cm: np.ndarray,
                            class_names: list,
                            figsize=(12, 8),
                            fontsize=13):
    """Vẽ Confusion Matrix dạng heatmap."""
    df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)
    fig, ax = plt.subplots(figsize=figsize)
    heatmap = sns.heatmap(df_cm, annot=True, fmt="d", ax=ax)
    heatmap.yaxis.set_ticklabels(
        heatmap.yaxis.get_ticklabels(), rotation=0, ha='right', fontsize=fontsize)
    heatmap.xaxis.set_ticklabels(
        heatmap.xaxis.get_ticklabels(), rotation=45, ha='right', fontsize=fontsize)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "confusion_matrix.png"), dpi=150)


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray,
                   lb: LabelEncoder) -> pd.DataFrame:
    """
    Dự đoán và đánh giá mô hình.
    Trả về DataFrame gồm nhãn thực tế và nhãn dự đoán.
    """
    preds      = model.predict(X_test, batch_size=config.BATCH_SIZE, verbose=1)
    pred_idx   = preds.argmax(axis=1).astype(int)
    actual_idx = y_test.argmax(axis=1).astype(int)

    predictions  = lb.inverse_transform(pred_idx)
    actual_vals  = lb.inverse_transform(actual_idx)

    final_df = pd.DataFrame({
        'actualvalues'   : actual_vals,
        'predictedvalues': predictions
    })

    acc = accuracy_score(actual_vals, predictions) * 100
    f1  = f1_score(actual_vals, predictions, average='macro') * 100
    print(f"\n[RESULT] Accuracy : {acc:.2f}%")
    print(f"[RESULT] F1-Score  : {f1:.2f}%")

    return final_df


# ─────────────────────────────────────────────
# 11. PIPELINE CHÍNH
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  HỆ THỐNG PHÁT HIỆN STRESS QUA GIỌNG NÓI")
    print("=" * 60)

    # ── 1. Đọc dữ liệu ──────────────────────────
    df = build_dataframe(config.DATA_DIR)
    df = assign_labels(df, mode="5class")

    # Visualize phân phối (tuỳ chọn)
    plot_emotion_distribution(df)

    # ── 2. Lọc dữ liệu theo giới tính ───────────
    train_df, _ = filter_by_gender(df, gender="male")

    # ── 3. Trích xuất đặc trưng MFCC ────────────
    print("\n[STEP] Trích xuất MFCC gốc ...")
    feat_X, feat_y = build_feature_arrays(train_df, "Extracting MFCC [original]")

    # ── 4. Data Augmentation ─────────────────────
    print("\n[STEP] Augmentation: White Noise ...")
    aug_noise_X, aug_noise_y = augment_dataset(train_df, add_noise,  fn_name="noise")

    print("\n[STEP] Augmentation: Pitch Shift ...")
    aug_pitch_X, aug_pitch_y = augment_dataset(train_df, pitch_shift, fn_name="pitch")

    # ── 5. Kết hợp dữ liệu ──────────────────────
    X = np.concatenate((feat_X, aug_noise_X, aug_pitch_X), axis=0)
    y = np.concatenate((feat_y, aug_noise_y, aug_pitch_y), axis=0)
    print(f"\n[INFO] Tổng số mẫu sau augmentation: {X.shape[0]}")

    # ── 6. Tách Train / Test ─────────────────────
    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    for train_idx, test_idx in sss.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

    print(f"[INFO] Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"[INFO] Phân phối train:\n{pd.Series(y_train).value_counts()}")

    # ── 7. Encode nhãn ───────────────────────────
    lb = LabelEncoder()
    y_train_enc = to_categorical(lb.fit_transform(y_train))
    y_test_enc  = to_categorical(lb.transform(y_test))

    num_classes = y_train_enc.shape[1]
    print(f"[INFO] Số lớp phân loại: {num_classes}")
    print(f"[INFO] Các lớp: {list(lb.classes_)}")

    # ── 8. Reshape cho CNN 1D ────────────────────
    print(f"[INFO] Input shape: {X_train.shape[1:]}")
    X_train_cnn = X_train
    X_test_cnn  = X_test

    # ── 9. Xây dựng & Huấn luyện mô hình ────────
    print("\n[STEP] Xây dựng mô hình Convolutional-LSTM ...")
    model = build_cnn_model(
        input_shape=X_train.shape[1:],
        num_classes=num_classes
    )

    callbacks = [
        ModelCheckpoint(
            config.MODEL_PATH,
            save_best_only=True,
            monitor='val_loss',
            mode='min',
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.9,
            patience=20,
            min_lr=1e-6,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=30,
            restore_best_weights=True,
            verbose=1
        ),
        CSVLogger(os.path.join(config.OUTPUT_DIR, "training_log.csv"))
    ]

    print("\n[STEP] Bắt đầu huấn luyện ...")
    history = model.fit(
        X_train_cnn, y_train_enc,
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS,
        validation_data=(X_test_cnn, y_test_enc),
        callbacks=callbacks
    )

    # ── 10. Lưu model & biểu đồ ─────────────────
    plot_training_history(history)

    model_json_path = os.path.join(config.OUTPUT_DIR, "model.json")
    with open(model_json_path, "w") as f:
        f.write(model.to_json())
    print(f"[INFO] Đã lưu model architecture → {model_json_path}")
    print(f"[INFO] Đã lưu model weights      → {config.MODEL_PATH}")

    # ── 11. Load model tốt nhất & Đánh giá ──────
    print("\n[STEP] Load model tốt nhất để đánh giá ...")
    best_model = tf.keras.models.load_model(
        config.MODEL_PATH,
        custom_objects=metrics.get_custom_objects()
    )

    final_df = evaluate_model(best_model, X_test_cnn, y_test_enc, lb)

    # ── 12. Confusion Matrix ─────────────────────
    cm = confusion_matrix(final_df['actualvalues'], final_df['predictedvalues'])
    class_names = list(lb.classes_)
    print_confusion_matrix(cm, class_names)

    # ── 13. Lưu kết quả dự đoán ─────────────────
    pred_save_path = os.path.join(config.OUTPUT_DIR, "Predictions.csv")
    final_df.to_csv(pred_save_path, index=False)
    print(f"\n[INFO] Đã lưu kết quả dự đoán → {pred_save_path}")

    print("\n[DONE] Hoàn tất! Tất cả kết quả đã được lưu vào:", config.OUTPUT_DIR)
    print("=" * 60)


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    main()
