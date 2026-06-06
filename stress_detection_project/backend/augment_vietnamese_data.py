import os
import librosa
import soundfile as sf
import numpy as np

# Thư mục gốc chứa dữ liệu tiếng Việt
DATA_DIR = "./data/Vietnamese_Audio"

def add_noise(data, noise_factor=0.005):
    """Thêm nhiễu trắng vào âm thanh"""
    noise = np.random.randn(len(data))
    augmented_data = data + noise_factor * noise
    return augmented_data

def change_pitch(data, sample_rate, n_steps=2):
    """Thay đổi cao độ (pitch)"""
    return librosa.effects.pitch_shift(y=data, sr=sample_rate, n_steps=n_steps)

def change_speed(data, speed_factor=1.2):
    """Thay đổi tốc độ (không đổi cao độ)"""
    return librosa.effects.time_stretch(y=data, rate=speed_factor)

def augment_dataset(data_dir):
    """Đọc toàn bộ file wav và tạo các phiên bản augmentation"""
    print(f"Bắt đầu quá trình Data Augmentation cho thư mục: {data_dir}")
    
    count = 0
    # Quét tất cả thư mục
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.wav') and not ('_aug' in file):
                file_path = os.path.join(root, file)
                
                # Tránh augment lại những file đã được augment
                try:
                    y, sr = librosa.load(file_path, sr=None)
                    
                    # Tên file gốc
                    base_name = file.replace('.wav', '')
                    
                    # 1. Thêm nhiễu
                    y_noise = add_noise(y)
                    sf.write(os.path.join(root, f"{base_name}_aug_noise.wav"), y_noise, sr)
                    
                    # 2. Đẩy pitch lên cao (giọng trẻ/thanh hơn)
                    y_pitch_high = change_pitch(y, sr, n_steps=2)
                    sf.write(os.path.join(root, f"{base_name}_aug_pitch_high.wav"), y_pitch_high, sr)
                    
                    # 3. Kéo pitch xuống thấp (giọng trầm hơn)
                    y_pitch_low = change_pitch(y, sr, n_steps=-2)
                    sf.write(os.path.join(root, f"{base_name}_aug_pitch_low.wav"), y_pitch_low, sr)
                    
                    # 4. Tăng tốc độ (nói nhanh hơn)
                    y_fast = change_speed(y, speed_factor=1.2)
                    sf.write(os.path.join(root, f"{base_name}_aug_fast.wav"), y_fast, sr)
                    
                    count += 4
                    print(f"Đã tạo 4 phiên bản augment cho: {file}")
                    
                except Exception as e:
                    print(f"Lỗi khi xử lý file {file}: {e}")
                    
    print(f"\nHoàn thành! Đã tạo ra thêm {count} file âm thanh mới để tăng cường độ lớn dataset.")

if __name__ == "__main__":
    if not os.path.exists(DATA_DIR):
        print(f"Thư mục {DATA_DIR} không tồn tại!")
    else:
        augment_dataset(DATA_DIR)
