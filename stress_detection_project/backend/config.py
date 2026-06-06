import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "output", "stress_detection_cnn.h5")
DATA_DIR = os.path.join(BASE_DIR, "data", "Audio_Speech_Actors_01-24")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# Audio Configs
INPUT_DURATION = 3
SAMPLE_RATE = 44100
N_MFCC = 13
# Huấn luyện RAVDESS dùng offset=0.5 (file dài, có đoạn đầu thừa). Thu âm web ~3s: nên 0.0.
MFCC_OFFSET = 0.0
LIBROSA_RES_TYPE = "kaiser_fast"

# Thiết bị Mic
DEVICE_ID = 1

# ML Configs
BATCH_SIZE = 16
EPOCHS = 100
TEST_SIZE = 0.2
RANDOM_STATE = 12
CONFIDENCE_THRESHOLD = 50.0
# Nếu top1 - top2 quá nhỏ, coi là dự đoán mơ hồ
TOP2_MARGIN_THRESHOLD = 18.0

LABELS = ['male_angry', 'male_calm', 'male_fearful', 'male_happy', 'male_sad']

LABEL_INFO = {
    'male_angry'  : {'emotion': 'Tức giận',  'stress_level': 'Cao',          'stress_score': 90,  'color': '#E74C3C', 'emoji': '😠', 'vi': 'TUC GIAN', 'stress': 'Stress CAO'},
    'male_calm'   : {'emotion': 'Bình tĩnh', 'stress_level': 'Thấp',         'stress_score': 10,  'color': '#2ECC71', 'emoji': '😌', 'vi': 'BINH TINH', 'stress': 'Stress THAP'},
    'male_fearful': {'emotion': 'Sợ hãi',    'stress_level': 'Cao',          'stress_score': 85,  'color': '#E67E22', 'emoji': '😨', 'vi': 'SO HAI', 'stress': 'Stress CAO'},
    'male_happy'  : {'emotion': 'Vui vẻ',    'stress_level': 'Thấp',         'stress_score': 5,   'color': '#F1C40F', 'emoji': '😊', 'vi': 'VUI VE', 'stress': 'Stress THAP'},
    'male_sad'    : {'emotion': 'Buồn bã',   'stress_level': 'Trung bình',   'stress_score': 50,  'color': '#3498DB', 'emoji': '😢', 'vi': 'BUON BA', 'stress': 'Stress TRUNG BINH'},
}
