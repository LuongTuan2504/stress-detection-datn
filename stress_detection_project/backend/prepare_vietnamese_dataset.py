"""
============================================================
  CHUẨN BỊ DATASET TIẾNG VIỆT
  Hướng dẫn tổ chức và kiểm tra dataset
============================================================
"""

import os
import librosa
import pandas as pd
import numpy as np
from pathlib import Path

# ─────────────────────────────────────────────
# CẤU HÌNH
# ─────────────────────────────────────────────
VIETNAMESE_DATA_DIR = "./data/Vietnamese_Audio"
OUTPUT_DIR = "./output_vietnamese"
SAMPLE_RATE = 44100
MIN_DURATION = 1.0  # giây
MAX_DURATION = 10.0  # giây

# Mapping cảm xúc tiếng Việt
EMOTION_MAPPING = {
    'vui': 'happy',
    'buon': 'sad',
    'gian': 'angry',
    'so': 'fearful',
    'binh_tinh': 'calm',
    'happy': 'happy',
    'sad': 'sad',
    'angry': 'angry',
    'fearful': 'fearful',
    'calm': 'calm'
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# HƯỚNG DẪN CẤU TRÚC THỦ MỤC
# ─────────────────────────────────────────────
def print_directory_structure():
    """In hướng dẫn cấu trúc thư mục dataset"""
    structure = """
    ╔════════════════════════════════════════════════════════════╗
    ║  CẤU TRÚC THƯ MỤC DATASET TIẾNG VIỆT                      ║
    ╚════════════════════════════════════════════════════════════╝
    
    data/Vietnamese_Audio/
    ├── Speaker_01/
    │   ├── vui_01_01.wav      # Cảm xúc_Người_Câu
    │   ├── vui_01_02.wav
    │   ├── buon_01_01.wav
    │   ├── buon_01_02.wav
    │   ├── gian_01_01.wav
    │   ├── so_01_01.wav
    │   └── binh_tinh_01_01.wav
    ├── Speaker_02/
    │   ├── vui_02_01.wav
    │   └── ...
    └── Speaker_03/
        └── ...
    
    ╔════════════════════════════════════════════════════════════╗
    ║  QUY TẮC ĐẶT TÊN FILE                                     ║
    ╚════════════════════════════════════════════════════════════╝
    
    Format: {emotion}_{speaker_id}_{sentence_id}.wav
    
    Cảm xúc (emotion):
      - vui          : Vui vẻ, hạnh phúc
      - buon         : Buồn bã, u sầu
      - gian         : Tức giận, bực bội
      - so           : Sợ hãi, lo lắng
      - binh_tinh    : Bình tĩnh, trung tính
    
    Speaker ID: 01, 02, 03, ... (2 chữ số)
    Sentence ID: 01, 02, 03, ... (2 chữ số)
    
    ╔════════════════════════════════════════════════════════════╗
    ║  YÊU CẦU KỸ THUẬT                                         ║
    ╚════════════════════════════════════════════════════════════╝
    
    ✓ Format: WAV (không nén)
    ✓ Sample rate: 44100 Hz hoặc 22050 Hz
    ✓ Channels: Mono (1 channel)
    ✓ Bit depth: 16-bit
    ✓ Độ dài: 1-10 giây
    ✓ Môi trường: Yên tĩnh, ít nhiễu
    
    ╔════════════════════════════════════════════════════════════╗
    ║  CÂU MẪU ĐỀ XUẤT                                          ║
    ╚════════════════════════════════════════════════════════════╝
    
    VUI:
      1. "Hôm nay tôi rất vui vẻ"
      2. "Tôi cảm thấy hạnh phúc lắm"
      3. "Thật tuyệt vời"
      4. "Tôi rất phấn khích"
      5. "Đây là tin tốt lành"
    
    BUỒN:
      1. "Tôi cảm thấy buồn chán"
      2. "Tôi rất thất vọng"
      3. "Điều này làm tôi buồn"
      4. "Tôi không vui chút nào"
      5. "Tôi cảm thấy cô đơn"
    
    GIẬN:
      1. "Điều này làm tôi tức giận"
      2. "Tôi không thể chấp nhận được"
      3. "Thật là bực mình"
      4. "Tôi rất tức giận"
      5. "Đủ rồi, tôi không chịu nổi nữa"
    
    SỢ:
      1. "Tôi đang lo lắng về điều này"
      2. "Tôi cảm thấy sợ hãi"
      3. "Điều này khiến tôi bất an"
      4. "Tôi không dám làm điều đó"
      5. "Tôi rất lo lắng"
    
    BÌNH TĨNH:
      1. "Tôi cảm thấy bình tĩnh"
      2. "Mọi thứ đều ổn"
      3. "Tôi đang nghỉ ngơi"
      4. "Tôi cảm thấy thư giãn"
      5. "Không có gì đáng lo"
    """
    print(structure)


# ─────────────────────────────────────────────
# KIỂM TRA DATASET
# ─────────────────────────────────────────────
def validate_audio_file(file_path):
    """Kiểm tra tính hợp lệ của file audio"""
    try:
        # Load audio
        y, sr = librosa.load(file_path, sr=None)
        duration = librosa.get_duration(y=y, sr=sr)
        
        # Kiểm tra các điều kiện
        issues = []
        
        if duration < MIN_DURATION:
            issues.append(f"Quá ngắn ({duration:.2f}s < {MIN_DURATION}s)")
        
        if duration > MAX_DURATION:
            issues.append(f"Quá dài ({duration:.2f}s > {MAX_DURATION}s)")
        
        if sr not in [22050, 44100, 48000]:
            issues.append(f"Sample rate không chuẩn ({sr} Hz)")
        
        # Kiểm tra năng lượng (phát hiện file im lặng)
        energy = np.sum(y ** 2) / len(y)
        if energy < 1e-6:
            issues.append("File có thể bị im lặng")
        
        return {
            'valid': len(issues) == 0,
            'duration': duration,
            'sample_rate': sr,
            'channels': 1 if y.ndim == 1 else y.shape[0],
            'issues': issues
        }
        
    except Exception as e:
        return {
            'valid': False,
            'issues': [f"Lỗi đọc file: {str(e)}"]
        }


def scan_dataset(data_dir):
    """Quét và kiểm tra toàn bộ dataset"""
    
    if not os.path.exists(data_dir):
        print(f"\n❌ Thư mục không tồn tại: {data_dir}")
        print("\n💡 Hãy tạo thư mục và thêm file audio theo cấu trúc hướng dẫn!")
        return None
    
    print(f"\n🔍 Đang quét dataset tại: {data_dir}\n")
    
    records = []
    total_files = 0
    valid_files = 0
    
    # Quét tất cả file .wav
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if not file.endswith('.wav'):
                continue
            
            total_files += 1
            file_path = os.path.join(root, file)
            
            # Parse tên file
            try:
                parts = file.replace('.wav', '').split('_')
                if len(parts) >= 3:
                    emotion_vn = parts[0]
                    speaker_id = parts[1]
                    sentence_id = parts[2]
                    
                    # Map sang tiếng Anh
                    emotion_en = EMOTION_MAPPING.get(emotion_vn.lower(), 'unknown')
                    
                    # Validate file
                    validation = validate_audio_file(file_path)
                    
                    if validation['valid']:
                        valid_files += 1
                    
                    records.append({
                        'file_path': file_path,
                        'file_name': file,
                        'emotion_vn': emotion_vn,
                        'emotion_en': emotion_en,
                        'speaker_id': speaker_id,
                        'sentence_id': sentence_id,
                        'duration': validation.get('duration', 0),
                        'sample_rate': validation.get('sample_rate', 0),
                        'valid': validation['valid'],
                        'issues': '; '.join(validation.get('issues', []))
                    })
                    
            except Exception as e:
                print(f"⚠️  Lỗi parse file {file}: {e}")
    
    if total_files == 0:
        print("❌ Không tìm thấy file .wav nào!")
        print("\n💡 Hãy thêm file audio vào thư mục theo hướng dẫn.")
        return None
    
    df = pd.DataFrame(records)
    
    # In báo cáo
    print("=" * 70)
    print("📊 BÁO CÁO DATASET TIẾNG VIỆT")
    print("=" * 70)
    print(f"\n✓ Tổng số file: {total_files}")
    print(f"✓ File hợp lệ: {valid_files}")
    print(f"✗ File có vấn đề: {total_files - valid_files}")
    
    if len(df) > 0:
        print(f"\n📈 Phân phối cảm xúc:")
        emotion_counts = df['emotion_en'].value_counts()
        for emotion, count in emotion_counts.items():
            print(f"   {emotion:12s}: {count:3d} files")
        
        print(f"\n👥 Số lượng người nói: {df['speaker_id'].nunique()}")
        
        print(f"\n⏱️  Thống kê thời lượng:")
        print(f"   Trung bình: {df['duration'].mean():.2f}s")
        print(f"   Min: {df['duration'].min():.2f}s")
        print(f"   Max: {df['duration'].max():.2f}s")
        
        # Hiển thị các file có vấn đề
        invalid_df = df[~df['valid']]
        if len(invalid_df) > 0:
            print(f"\n⚠️  CÁC FILE CÓ VẤN ĐỀ:")
            for idx, row in invalid_df.iterrows():
                print(f"   - {row['file_name']}: {row['issues']}")
    
    # Lưu báo cáo
    report_path = os.path.join(OUTPUT_DIR, "dataset_report.csv")
    df.to_csv(report_path, index=False, encoding='utf-8-sig')
    print(f"\n💾 Đã lưu báo cáo chi tiết: {report_path}")
    
    return df


# ─────────────────────────────────────────────
# TẠO DATASET MẪU (DEMO)
# ─────────────────────────────────────────────
def create_sample_structure():
    """Tạo cấu trúc thư mục mẫu"""
    
    sample_dir = "./data/Vietnamese_Audio_Sample"
    
    emotions = ['vui', 'buon', 'gian', 'so', 'binh_tinh']
    speakers = ['01', '02', '03']
    
    print(f"\n📁 Tạo cấu trúc thư mục mẫu tại: {sample_dir}\n")
    
    for speaker in speakers:
        speaker_dir = os.path.join(sample_dir, f"Speaker_{speaker}")
        os.makedirs(speaker_dir, exist_ok=True)
        
        # Tạo file README
        readme_path = os.path.join(speaker_dir, "README.txt")
        with open(readme_path, 'w', encoding='utf-8') as f:
            f.write(f"Thư mục cho người nói {speaker}\n\n")
            f.write("Hãy ghi âm các file với tên:\n")
            for emotion in emotions:
                for i in range(1, 6):
                    f.write(f"  - {emotion}_{speaker}_{i:02d}.wav\n")
        
        print(f"✓ Đã tạo: {speaker_dir}/")
    
    # Tạo file hướng dẫn tổng
    guide_path = os.path.join(sample_dir, "HUONG_DAN.txt")
    with open(guide_path, 'w', encoding='utf-8') as f:
        f.write("""
╔════════════════════════════════════════════════════════════╗
║  HƯỚNG DẪN GHI ÂM DATASET TIẾNG VIỆT                      ║
╚════════════════════════════════════════════════════════════╝

BƯỚC 1: CHUẨN BỊ
  ✓ Microphone chất lượng tốt
  ✓ Môi trường yên tĩnh
  ✓ Phần mềm ghi âm: Audacity, Adobe Audition, hoặc online

BƯỚC 2: CÀI ĐẶT GHI ÂM
  ✓ Format: WAV
  ✓ Sample rate: 44100 Hz
  ✓ Channels: Mono (1 kênh)
  ✓ Bit depth: 16-bit

BƯỚC 3: GHI ÂM
  1. Chọn 1 cảm xúc (vui/buon/gian/so/binh_tinh)
  2. Đọc câu với cảm xúc đó
  3. Độ dài: 3-5 giây
  4. Lưu file với tên đúng format

BƯỚC 4: KIỂM TRA
  ✓ Nghe lại file
  ✓ Đảm bảo không có nhiễu
  ✓ Cảm xúc rõ ràng
  ✓ Âm lượng vừa phải

MỤC TIÊU:
  - Mỗi người: 25 file (5 cảm xúc × 5 câu)
  - Tổng 3 người: 75 files
  - Thời gian: ~2-3 giờ

LIÊN HỆ:
  Nếu có thắc mắc, liên hệ: [email của bạn]
        """)
    
    print(f"\n✓ Đã tạo file hướng dẫn: {guide_path}")
    print(f"\n💡 Bây giờ bạn có thể bắt đầu ghi âm vào các thư mục Speaker_XX/")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n" + "=" * 70)
    print("  CÔNG CỤ CHUẨN BỊ DATASET TIẾNG VIỆT")
    print("  Hệ thống Phát hiện Stress qua Giọng nói")
    print("=" * 70)
    
    while True:
        print("\n📋 MENU:")
        print("  1. Xem hướng dẫn cấu trúc thư mục")
        print("  2. Tạo cấu trúc thư mục mẫu")
        print("  3. Quét và kiểm tra dataset")
        print("  4. Thoát")
        
        choice = input("\n👉 Chọn chức năng (1-4): ").strip()
        
        if choice == '1':
            print_directory_structure()
        
        elif choice == '2':
            create_sample_structure()
        
        elif choice == '3':
            df = scan_dataset(VIETNAMESE_DATA_DIR)
            if df is not None and len(df) > 0:
                print("\n✅ Dataset đã sẵn sàng để training!")
                print("   Chạy: python train_vietnamese.py")
        
        elif choice == '4':
            print("\n👋 Tạm biệt!")
            break
        
        else:
            print("\n❌ Lựa chọn không hợp lệ!")


if __name__ == "__main__":
    main()
