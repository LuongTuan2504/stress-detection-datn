"""
============================================================
  TRAINING MÔ HÌNH VỚI DATASET TIẾNG VIỆT
  Dựa trên kiến trúc CNN đã được validate với RAVDESS
============================================================
"""

import os
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, Activation, BatchNormalization,
    Conv1D, MaxPooling1D, Flatten
)
from tensorflow.keras.callbacks import (
    ModelCheckpoint, ReduceLROnPlateau,
    EarlyStopping, CSVLogger
)
# pyrefly: ignore [missing-import]
from tensorflow.keras.utils import to_categorical

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from keras import backend as K

# ─────────────────────────────────────────────
# CẤU HÌNH
# ─────────────────────────────────────────────
VIETNAMESE_DATA_DIR = "./data/Vietnamese_Audio"
OUTPUT_DIR = "./output_vietnamese"
MODEL_NAME = "vietnamese_stress_detection.h5"

INPUT_DURATION = 3
SAMPLE_RATE = 44100
N_MFCC = 13
BATCH_SIZE = 16
EPOCHS = 100
TEST_SIZE = 0.2
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Mapping cảm xúc
EMOTION_MAPPING = {
    'vui': 'happy',
    'buon': 'sad',
    'gian': 'angry',
    'so': 'fearful',
    'binh_tinh': 'calm'
}


# ─────────────────────────────────────────────
# CUSTOM METRICS
# ─────────────────────────────────────────────
def precision_metric(y_true, y_pred):
    tp = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    pp = K.sum(K.round(K.clip(y_pred, 0, 1)))
    return tp / (pp + K.epsilon())


def recall_metric(y_true, y_pred):
    tp = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    ap = K.sum(K.round(K.clip(y_true, 0, 1)))
    return tp / (ap + K.epsilon())


def fscore_metric(y_true, y_pred):
    p = precision_metric(y_true, y_pred)
    r = recall_metric(y_true, y_pred)
    return 2 * (p * r) / (p + r + K.epsilon())


# ─────────────────────────────────────────────
# ĐỌC DATASET
# ─────────────────────────────────────────────
def load_vietnamese_dataset(data_dir):
    """Đọc dataset tiếng Việt"""
    
    print(f"\n[INFO] Đọc dataset từ: {data_dir}")
    
    records = []
    
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if not file.endswith('.wav'):
                continue
            
            try:
                # Parse tên file: emotion_speaker_sentence.wav
                parts = file.replace('.wav', '').split('_')
                if len(parts) >= 3:
                    emotion_vn = parts[0].lower()
                    speaker_id = parts[1]
                    
                    # Map sang tiếng Anh
                    emotion_en = EMOTION_MAPPING.get(emotion_vn, None)
                    
                    if emotion_en:
                        records.append({
                            'path': os.path.join(root, file),
                            'emotion': emotion_en,
                            'speaker': speaker_id,
                            'file': file
                        })
            except Exception as e:
                print(f"[WARNING] Lỗi parse file {file}: {e}")
    
    df = pd.DataFrame(records)
    
    if len(df) == 0:
        raise ValueError("Không tìm thấy file audio hợp lệ!")
    
    print(f"[INFO] Tổng số file: {len(df)}")
    print(f"\n[INFO] Phân phối cảm xúc:")
    print(df['emotion'].value_counts())
    print(f"\n[INFO] Số người nói: {df['speaker'].nunique()}")
    
    return df


# ─────────────────────────────────────────────
# TRÍCH XUẤT MFCC
# ─────────────────────────────────────────────
def extract_mfcc(file_path, duration=INPUT_DURATION, sr=SAMPLE_RATE, n_mfcc=N_MFCC):
    """Trích xuất MFCC từ file audio"""
    try:
        X, sample_rate = librosa.load(
            file_path, res_type='kaiser_fast',
            duration=duration, sr=sr, offset=0.5
        )
        
        # Trim silence
        X, _ = librosa.effects.trim(X, top_db=30)
        
        # Extract MFCC
        mfccs = np.mean(
            librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=n_mfcc),
            axis=0
        )
        
        return mfccs
    
    except Exception as e:
        print(f"[ERROR] Lỗi trích xuất {file_path}: {e}")
        return None


def build_feature_matrix(df, desc="Extracting MFCC"):
    """Trích xuất MFCC cho toàn bộ dataset"""
    
    features = []
    labels = []
    failed = 0
    
    for i in tqdm(range(len(df)), desc=desc):
        feat = extract_mfcc(df.iloc[i]['path'])
        
        if feat is not None:
            features.append(feat)
            labels.append(df.iloc[i]['emotion'])
        else:
            failed += 1
    
    if failed > 0:
        print(f"[WARNING] {failed} files bị lỗi khi trích xuất")
    
    feat_df = pd.DataFrame(features)
    feat_df['label'] = labels
    feat_df = feat_df.fillna(0)
    
    return feat_df


# ─────────────────────────────────────────────
# DATA AUGMENTATION
# ─────────────────────────────────────────────
def add_noise(data):
    """Thêm nhiễu trắng"""
    noise_amp = 0.005 * np.random.uniform() * np.amax(data)
    return data.astype('float64') + noise_amp * np.random.normal(size=data.shape[0])


def pitch_shift(data, sample_rate):
    """Thay đổi cao độ"""
    pitch_change = 2 * 2 * (np.random.uniform() - 0.5)  # -2 to +2 semitones
    return librosa.effects.pitch_shift(
        data.astype('float64'), sr=sample_rate,
        n_steps=pitch_change, bins_per_octave=12
    )


def augment_dataset(df, augment_fn, fn_name="augment"):
    """Tạo dữ liệu augmented"""
    
    features = []
    labels = []
    failed = 0
    
    for i in tqdm(range(len(df)), desc=f"Augmenting [{fn_name}]"):
        try:
            X, sr = librosa.load(
                df.iloc[i]['path'], res_type='kaiser_fast',
                duration=INPUT_DURATION, sr=SAMPLE_RATE, offset=0.5
            )
            
            # Apply augmentation
            if fn_name == "pitch":
                X = augment_fn(X, sr)
            else:
                X = augment_fn(X)
            
            # Extract MFCC
            mfccs = np.mean(
                librosa.feature.mfcc(y=X, sr=sr, n_mfcc=N_MFCC),
                axis=0
            )
            
            features.append(mfccs)
            labels.append(df.iloc[i]['emotion'])
            
        except Exception as e:
            failed += 1
    
    if failed > 0:
        print(f"[WARNING] {failed} files bị lỗi khi augment")
    
    feat_df = pd.DataFrame(features)
    feat_df['label'] = labels
    feat_df = feat_df.fillna(0)
    
    return feat_df


# ─────────────────────────────────────────────
# XÂY DỰNG MÔ HÌNH
# ─────────────────────────────────────────────
def build_cnn_model(input_length, num_classes):
    """Xây dựng mô hình CNN 1D"""
    
    model = Sequential([
        # Block 1
        Conv1D(256, 8, padding='valid', input_shape=(input_length, 1)),
        Activation('relu'),
        Conv1D(256, 8, padding='same'),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.25),
        MaxPooling1D(pool_size=8),

        # Block 2
        Conv1D(128, 8, padding='same'),
        Activation('relu'),
        Conv1D(128, 8, padding='same'),
        Activation('relu'),
        Conv1D(128, 8, padding='same'),
        Activation('relu'),
        Conv1D(128, 8, padding='same'),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.25),
        MaxPooling1D(pool_size=8),

        # Block 3
        Conv1D(64, 8, padding='same'),
        Activation('relu'),
        Conv1D(64, 8, padding='same'),
        Activation('relu'),

        # Output
        Flatten(),
        Dense(num_classes),
        Activation('softmax'),
    ])

    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy', precision_metric, recall_metric, fscore_metric]
    )
    
    return model


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
def train_model(use_augmentation=True):
    """Training pipeline chính"""
    
    print("=" * 70)
    print("  TRAINING MÔ HÌNH TIẾNG VIỆT")
    print("=" * 70)
    
    # ── 1. Đọc dataset ──
    df = load_vietnamese_dataset(VIETNAMESE_DATA_DIR)
    
    # ── 2. Trích xuất MFCC ──
    print("\n[STEP] Trích xuất MFCC gốc...")
    feat_df = build_feature_matrix(df, "Extracting MFCC [original]")
    
    # ── 3. Data Augmentation ──
    if use_augmentation:
        print("\n[STEP] Data Augmentation...")
        
        print("  → White Noise...")
        aug_noise_df = augment_dataset(df, add_noise, fn_name="noise")
        
        print("  → Pitch Shift...")
        aug_pitch_df = augment_dataset(df, pitch_shift, fn_name="pitch")
        
        # Kết hợp
        combined_df = pd.concat(
            [feat_df, aug_noise_df, aug_pitch_df],
            ignore_index=True
        ).fillna(0)
        
        print(f"\n[INFO] Tổng số mẫu sau augmentation: {len(combined_df)}")
    else:
        combined_df = feat_df
    
    # ── 4. Tách Train/Test ──
    X = combined_df.drop('label', axis=1).values
    y = combined_df['label'].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=y
    )
    
    print(f"\n[INFO] Train: {len(X_train)} | Test: {len(X_test)}")
    
    # ── 5. Encode labels ──
    lb = LabelEncoder()
    y_train_enc = to_categorical(lb.fit_transform(y_train))
    y_test_enc = to_categorical(lb.transform(y_test))
    
    num_classes = y_train_enc.shape[1]
    print(f"[INFO] Số lớp: {num_classes}")
    print(f"[INFO] Các lớp: {list(lb.classes_)}")
    
    # Lưu label encoder
    import pickle
    with open(os.path.join(OUTPUT_DIR, 'label_encoder.pkl'), 'wb') as f:
        pickle.dump(lb, f)
    
    # ── 6. Reshape cho CNN ──
    X_train_cnn = np.expand_dims(X_train, axis=2)
    X_test_cnn = np.expand_dims(X_test, axis=2)
    
    # ── 7. Xây dựng mô hình ──
    print("\n[STEP] Xây dựng mô hình CNN...")
    model = build_cnn_model(
        input_length=X_train.shape[1],
        num_classes=num_classes
    )
    model.summary()
    
    # ── 8. Callbacks ──
    model_save_path = os.path.join(OUTPUT_DIR, MODEL_NAME)
    callbacks = [
        ModelCheckpoint(
            model_save_path,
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
        CSVLogger(os.path.join(OUTPUT_DIR, "training_log.csv"))
    ]
    
    # ── 9. Training ──
    print("\n[STEP] Bắt đầu training...")
    history = model.fit(
        X_train_cnn, y_train_enc,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test_cnn, y_test_enc),
        callbacks=callbacks,
        verbose=1
    )
    
    # ── 10. Đánh giá ──
    print("\n[STEP] Đánh giá mô hình...")
    best_model = tf.keras.models.load_model(
        model_save_path,
        custom_objects={
            'precision_metric': precision_metric,
            'recall_metric': recall_metric,
            'fscore_metric': fscore_metric,
        }
    )
    
    loss, acc, prec, rec, f1 = best_model.evaluate(X_test_cnn, y_test_enc, verbose=0)
    
    print("\n" + "=" * 70)
    print("  KẾT QUẢ CUỐI CÙNG")
    print("=" * 70)
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1-Score  : {f1*100:.2f}%")
    print("=" * 70)
    
    # ── 11. Lưu model architecture ──
    model_json_path = os.path.join(OUTPUT_DIR, "model.json")
    with open(model_json_path, "w") as f:
        f.write(model.to_json())
    
    print(f"\n[INFO] Đã lưu model → {model_save_path}")
    print(f"[INFO] Đã lưu architecture → {model_json_path}")
    print(f"[INFO] Đã lưu training log → {OUTPUT_DIR}/training_log.csv")
    
    return history, best_model, lb


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Vietnamese Stress Detection Model')
    parser.add_argument('--no-augmentation', action='store_true',
                        help='Không sử dụng data augmentation')
    
    args = parser.parse_args()
    
    try:
        history, model, lb = train_model(use_augmentation=not args.no_augmentation)
        print("\n✅ Training hoàn tất!")
        
    except Exception as e:
        print(f"\n❌ Lỗi: {e}")
        import traceback
        traceback.print_exc()
