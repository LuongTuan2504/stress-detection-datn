"""
============================================================
  PHÂN LOẠI CẢM XÚC GIỌNG NÓI - SINGLE ACTOR
  So sánh 3 mô hình: Decision Tree | Random Forest | CNN 1D
============================================================
  Tác giả : Lương Hồng Tuấn
  Dataset : RAVDESS - Single Actor (Actor_01)
  Mô hình : Decision Tree / Random Forest / CNN 1D
  Features: MFCC (40 coefficients)
============================================================

Nhãn cảm xúc RAVDESS:
    0 = neutral  | 1 = calm    | 2 = happy | 3 = sad
    4 = angry    | 5 = fearful | 6 = disgust | 7 = surprised

Cấu trúc thư mục kỳ vọng:
    project/
    ├── single_actor_emotion.py
    ├── data/
    │   └── Actor_01/
    │       ├── 03-01-01-01-01-01-01.wav
    │       └── ...
    └── output/
        ├── model_cnn.h5
        ├── X.joblib
        ├── y.joblib
        ├── training_history.png
        └── confusion_matrix.png
"""

# ─────────────────────────────────────────────
# 1. THƯ VIỆN
# ─────────────────────────────────────────────
import os
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

import librosa
import librosa.display
import scipy.io.wavfile

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Dense, Flatten, Dropout, Activation,
    Conv1D, MaxPooling1D, Input
)
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping,
    ReduceLROnPlateau, CSVLogger
)

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score
)


# ─────────────────────────────────────────────
# 2. CẤU HÌNH (chỉnh tại đây)
# ─────────────────────────────────────────────
ACTOR_DIR  = "./data/Audio_Speech_Actors_01-24/Actor_01"  # Đường dẫn tới thư mục actor
OUTPUT_DIR  = "./output"          # Thư mục lưu kết quả
MODEL_NAME  = "model_cnn.h5"

N_MFCC      = 40          # Số MFCC coefficients
TEST_SIZE   = 0.30        # Tỷ lệ tập test
RANDOM_STATE = 11

# CNN hyperparameters
BATCH_SIZE  = 16
EPOCHS      = 1000
NUM_CLASSES = 8           # 8 cảm xúc RAVDESS

# Nhãn cảm xúc (index → tên)
EMOTION_LABELS = {
    0: "neutral", 1: "calm",    2: "happy",    3: "sad",
    4: "angry",   5: "fearful", 6: "disgust",  7: "surprised"
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 3. VISUALIZATION ÂM THANH
# ─────────────────────────────────────────────
def plot_waveform(audio_path: str):
    """Vẽ waveform của file âm thanh."""
    data, sr = librosa.load(audio_path)
    plt.figure(figsize=(12, 4))
    plt.plot(np.linspace(0, len(data)/sr, len(data)), data, color='steelblue', linewidth=0.5)
    plt.title(f"Waveform: {os.path.basename(audio_path)}")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "waveform.png"), dpi=150)
    plt.show()
    print("[INFO] Đã lưu waveform.png")


def plot_fft_spectrogram(audio_path: str):
    """
    Vẽ spectrogram thủ công bằng FFT với cửa sổ Hamming.
    Window: 30ms | Step: 10ms
    """
    sr, x = scipy.io.wavfile.read(audio_path)

    # Đảm bảo là mono
    if x.ndim > 1:
        x = x[:, 0]

    nstep = int(sr * 0.01)   # 10ms step
    nwin  = int(sr * 0.03)   # 30ms window
    nfft  = nwin
    window = np.hamming(nwin)

    nn = range(nwin, len(x), nstep)
    X  = np.zeros((len(nn), nfft // 2))

    for i, n in enumerate(nn):
        xseg  = x[n - nwin: n].astype(float)
        z     = np.fft.fft(window * xseg, nfft)
        X[i, :] = np.log(np.abs(z[:nfft // 2]) + 1e-10)

    plt.figure(figsize=(12, 5))
    plt.imshow(X.T, interpolation='nearest', origin='lower', aspect='auto')
    plt.colorbar(label='Log Magnitude')
    plt.title(f"FFT Spectrogram: {os.path.basename(audio_path)}")
    plt.xlabel("Frame")
    plt.ylabel("Frequency Bin")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fft_spectrogram.png"), dpi=150)
    plt.show()
    print("[INFO] Đã lưu fft_spectrogram.png")


# ─────────────────────────────────────────────
# 4. TRÍCH XUẤT ĐẶC TRƯNG MFCC
# ─────────────────────────────────────────────
def extract_features_from_actor(actor_dir: str,
                                 n_mfcc: int = N_MFCC) -> tuple:
    """
    Duyệt toàn bộ file .wav trong thư mục actor,
    trích xuất MFCC trung bình (40 coefficients).

    Nhãn emotion được lấy từ ký tự thứ 7 của tên file (index 6),
    chuyển về 0-based (0–7).

    Trả về:
        X : np.ndarray shape (n_samples, n_mfcc)
        y : np.ndarray shape (n_samples,) — int 0-based
    """
    lst = []
    start_time = time.time()

    for subdir, dirs, files in os.walk(actor_dir):
        for file in sorted(files):
            if not file.endswith(".wav"):
                continue
            try:
                file_path = os.path.join(subdir, file)
                X, sample_rate = librosa.load(file_path, res_type='kaiser_fast')

                # Trích MFCC trung bình theo trục thời gian → vector (n_mfcc,)
                mfccs = np.mean(
                    librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=n_mfcc),
                    axis=1
                )

                # Nhãn: ký tự thứ 7 trong tên file (1-based) → 0-based
                parts = file.split('.')[0].split('-')
                emotion_label = int(parts[2]) - 1  
                lst.append((mfccs, emotion_label))

            except (ValueError, Exception) as e:
                print(f"  [SKIP] {file}: {e}")
                continue

    elapsed = time.time() - start_time
    print(f"[INFO] Đã load {len(lst)} file trong {elapsed:.2f} giây.")

    X_arr, y_arr = zip(*lst)
    return np.asarray(X_arr), np.asarray(y_arr)


def save_features(X: np.ndarray, y: np.ndarray, save_dir: str):
    """Lưu X, y ra file .joblib để tái sử dụng."""
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(X, os.path.join(save_dir, "X.joblib"))
    joblib.dump(y, os.path.join(save_dir, "y.joblib"))
    print(f"[INFO] Đã lưu X.joblib và y.joblib → {save_dir}")


def load_features(save_dir: str) -> tuple:
    """Load X, y từ file .joblib đã lưu."""
    X = joblib.load(os.path.join(save_dir, "X.joblib"))
    y = joblib.load(os.path.join(save_dir, "y.joblib"))
    print(f"[INFO] Đã load features: X{X.shape}, y{y.shape}")
    return X, y


# ─────────────────────────────────────────────
# 5. MÔ HÌNH DECISION TREE
# ─────────────────────────────────────────────
def train_decision_tree(X_train: np.ndarray, y_train: np.ndarray,
                         X_test:  np.ndarray, y_test:  np.ndarray) -> dict:
    """
    Huấn luyện và đánh giá Decision Tree Classifier.
    Trả về dict chứa model và kết quả.
    """
    print("\n" + "─" * 50)
    print("  [MODEL 1] DECISION TREE")
    print("─" * 50)

    dtree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    dtree.fit(X_train, y_train)

    predictions = dtree.predict(X_test)
    acc = accuracy_score(y_test, predictions) * 100
    print(f"[RESULT] Accuracy: {acc:.2f}%\n")
    print(classification_report(
        y_test, predictions,
        target_names=[EMOTION_LABELS[i] for i in range(NUM_CLASSES)]
    ))

    return {"model": dtree, "predictions": predictions, "accuracy": acc}


# ─────────────────────────────────────────────
# 6. MÔ HÌNH RANDOM FOREST
# ─────────────────────────────────────────────
def train_random_forest(X_train, y_train, X_test, y_test):
    print('\n' + '-' * 50)
    print('  [MODEL 2] RANDOM FOREST')
    print('-' * 50)

    rforest = RandomForestClassifier(
        criterion        = 'gini',
        max_depth        = 10,
        max_features     = 'log2',
        max_leaf_nodes   = 100,
        min_samples_leaf = 3,
        min_samples_split= 20,
        n_estimators     = 22000,
        random_state     = 5,
        n_jobs           = -1
    )
    print('[INFO] Dang huan luyen Random Forest...')
    rforest.fit(X_train, y_train)

    predictions = rforest.predict(X_test)
    acc = accuracy_score(y_test, predictions) * 100
    print(f'[RESULT] Accuracy: {acc:.2f}%')

    unique_labels = sorted(set(y_test) | set(predictions))
    print(classification_report(
        y_test, predictions,
        labels=unique_labels,
        target_names=[EMOTION_LABELS[i] for i in unique_labels]
    ))

    return {'model': rforest, 'predictions': predictions, 'accuracy': acc}


# ─────────────────────────────────────────────
# 7. MÔ HÌNH CNN 1D
# ─────────────────────────────────────────────
def build_cnn_model(input_length: int = N_MFCC,
                    num_classes: int = NUM_CLASSES) -> Sequential:
    """
    Xây dựng CNN 1D cho phân loại cảm xúc.

    Kiến trúc:
        Conv1D(128, 5) → ReLU → Dropout(0.1) → MaxPool(8)
        Conv1D(128, 5) → ReLU → Dropout(0.1)
        Flatten → Dense(8) → Softmax
    """
    model = Sequential([
        Conv1D(128, 5, padding='same', input_shape=(input_length, 1)),
        Activation('relu'),
        Dropout(0.1),
        MaxPooling1D(pool_size=8),

        Conv1D(128, 5, padding='same'),
        Activation('relu'),
        Dropout(0.1),

        Flatten(),
        Dense(num_classes),
        Activation('softmax'),
    ])

    # Dùng sparse_categorical_crossentropy vì nhãn là int (không one-hot)
    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),
        metrics=['accuracy']
    )
    model.summary()
    return model


def train_cnn(X_train: np.ndarray, y_train: np.ndarray,
              X_test:  np.ndarray, y_test:  np.ndarray) -> dict:
    """
    Huấn luyện CNN 1D, lưu model tốt nhất, vẽ biểu đồ lịch sử.
    Trả về dict chứa model, history và kết quả.
    """
    print("\n" + "─" * 50)
    print("  [MODEL 3] CNN 1D")
    print("─" * 50)

    # Reshape: (n_samples, n_mfcc) → (n_samples, n_mfcc, 1)
    X_train_cnn = np.expand_dims(X_train, axis=2)
    X_test_cnn  = np.expand_dims(X_test,  axis=2)

    model = build_cnn_model(input_length=X_train.shape[1])

    model_path = os.path.join(OUTPUT_DIR, MODEL_NAME)
    callbacks = [
        ModelCheckpoint(
            model_path,
            save_best_only=True,
            monitor='val_loss',
            mode='min',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=50,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=20,
            min_lr=1e-7,
            verbose=1
        ),
        CSVLogger(os.path.join(OUTPUT_DIR, "cnn_training_log.csv"))
    ]

    print(f"\n[INFO] Bắt đầu huấn luyện CNN (max {EPOCHS} epochs)...")
    history = model.fit(
        X_train_cnn, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test_cnn, y_test),
        callbacks=callbacks,
        verbose=1
    )

    # Vẽ biểu đồ training
    _plot_cnn_history(history)

    # Đánh giá
    loss, acc = model.evaluate(X_test_cnn, y_test, verbose=0)
    print(f"\n[RESULT] CNN Test Accuracy: {acc * 100:.2f}%")
    print(f"[RESULT] CNN Test Loss    : {loss:.4f}")

    # Dự đoán
    predictions = np.argmax(model.predict(X_test_cnn), axis=1)
    print("\n" + classification_report(
        y_test.astype(int), predictions,
        target_names=[EMOTION_LABELS[i] for i in range(NUM_CLASSES)]
    ))

    return {
        "model"      : model,
        "history"    : history,
        "predictions": predictions,
        "accuracy"   : acc * 100,
        "X_test_cnn" : X_test_cnn,
    }


def _plot_cnn_history(history):
    """Vẽ Loss và Accuracy qua các epoch."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history['loss'],     label='Train Loss',     color='#1A5276')
    ax1.plot(history.history['val_loss'], label='Val Loss',       color='#E74C3C')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(history.history['accuracy'],     label='Train Accuracy', color='#1A5276')
    ax2.plot(history.history['val_accuracy'], label='Val Accuracy',   color='#E74C3C')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_history.png"), dpi=150)
    plt.show()
    print("[INFO] Đã lưu training_history.png")


# ─────────────────────────────────────────────
# 8. CONFUSION MATRIX
# ─────────────────────────────────────────────
def plot_confusion_matrix(y_true: np.ndarray,
                           y_pred: np.ndarray,
                           model_name: str = "Model"):
    """Vẽ Confusion Matrix dạng heatmap cho một model."""
    cm = confusion_matrix(y_true.astype(int), y_pred.astype(int))
    class_names = [EMOTION_LABELS[i] for i in range(NUM_CLASSES)]

    df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df_cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(f"Confusion Matrix — {model_name}")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

    save_name = f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(os.path.join(OUTPUT_DIR, save_name), dpi=150)
    plt.show()
    print(f"[INFO] Đã lưu {save_name}")


# ─────────────────────────────────────────────
# 9. SO SÁNH KẾT QUẢ 3 MÔ HÌNH
# ─────────────────────────────────────────────
def compare_models(results: dict):
    """Vẽ biểu đồ so sánh accuracy của 3 mô hình."""
    names  = list(results.keys())
    accs   = [results[n]['accuracy'] for n in names]
    colors = ['#2962FF', '#00897B', '#E53935']

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, accs, color=colors, width=0.5)
    ax.set_ylim(0, 110)
    ax.set_title("So sánh Accuracy — 3 Mô hình")
    ax.set_ylabel("Accuracy (%)")

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{acc:.1f}%",
            ha='center', va='bottom', fontweight='bold', fontsize=12
        )

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150)
    plt.show()
    print("[INFO] Đã lưu model_comparison.png")

    # In bảng tổng hợp
    print("\n" + "=" * 40)
    print("  KẾT QUẢ TỔNG HỢP")
    print("=" * 40)
    for name, acc in zip(names, accs):
        print(f"  {name:<20}: {acc:.2f}%")
    best = names[np.argmax(accs)]
    print(f"\n  ✅ Mô hình tốt nhất: {best} ({max(accs):.2f}%)")
    print("=" * 40)


# ─────────────────────────────────────────────
# 10. PIPELINE CHÍNH
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  PHÂN LOẠI CẢM XÚC GIỌNG NÓI — SINGLE ACTOR")
    print("  So sánh: Decision Tree | Random Forest | CNN 1D")
    print("=" * 60)

    # ── 10.1 Visualize mẫu âm thanh ───────────────
    # Tìm file .wav đầu tiên để demo
    sample_file = None
    for f in sorted(os.listdir(ACTOR_DIR)):
        if f.endswith(".wav"):
            sample_file = os.path.join(ACTOR_DIR, f)
            break

    if sample_file:
        print(f"\n[INFO] File mẫu: {sample_file}")
        plot_waveform(sample_file)
        plot_fft_spectrogram(sample_file)

    # ── 10.2 Trích xuất đặc trưng ─────────────────
    print("\n[STEP] Trích xuất đặc trưng MFCC ...")
    X, y = extract_features_from_actor(ACTOR_DIR, n_mfcc=N_MFCC)
    print(f"[INFO] X.shape = {X.shape} | y.shape = {y.shape}")
    print(f"[INFO] Phân phối nhãn: {dict(zip(*np.unique(y, return_counts=True)))}")

    # Lưu features để tái sử dụng
    save_features(X, y, OUTPUT_DIR)

    # ── 10.3 Tách Train / Test ─────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y        # Đảm bảo phân phối đều các lớp
    )
    print(f"\n[INFO] Train: {len(X_train)} | Test: {len(X_test)}")

    # ── 10.4 Huấn luyện 3 mô hình ─────────────────
    results = {}

    # Model 1: Decision Tree
    dt_result = train_decision_tree(X_train, y_train, X_test, y_test)
    results["Decision Tree"] = dt_result
    plot_confusion_matrix(y_test, dt_result["predictions"], "Decision Tree")

    # Model 2: Random Forest
    rf_result = train_random_forest(X_train, y_train, X_test, y_test)
    results["Random Forest"] = rf_result
    plot_confusion_matrix(y_test, rf_result["predictions"], "Random Forest")

    # Model 3: CNN 1D
    cnn_result = train_cnn(X_train, y_train, X_test, y_test)
    results["CNN 1D"] = cnn_result
    plot_confusion_matrix(y_test, cnn_result["predictions"], "CNN 1D")

    # ── 10.5 So sánh kết quả ──────────────────────
    compare_models(results)

    # ── 10.6 Load & verify model CNN tốt nhất ─────
    print("\n[STEP] Verify CNN model đã lưu ...")
    model_path = os.path.join(OUTPUT_DIR, MODEL_NAME)
    best_cnn   = load_model(model_path)
    best_cnn.compile(
        loss='sparse_categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    loss, acc = best_cnn.evaluate(
        cnn_result["X_test_cnn"], y_test, verbose=0
    )
    print(f"[VERIFY] Restored CNN accuracy: {acc * 100:.2f}%")

    print(f"\n[DONE] Hoàn tất! Tất cả kết quả đã lưu vào: {OUTPUT_DIR}")
    print("=" * 60)


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    main()
