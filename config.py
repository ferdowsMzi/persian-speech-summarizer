import os
import torch

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
ASR_OUTPUT_DIR = os.path.join(OUTPUT_DIR, 'models', 'asr')
ASR_PREPARED_DATA_DIR = os.path.join(OUTPUT_DIR, 'asr_prepared_data')
SUMM_OUTPUT_DIR = os.path.join(OUTPUT_DIR, 'models', 'summ')
SUMM_PREPARED_DATA_DIR = os.path.join(OUTPUT_DIR, 'summ_prepared_data')


#the 3 hours Persian dataset
PRIVATE_DATA_DIR = os.path.join(BASE_DIR, '..', 'datasets', 'myaudio_tiny')
AUDIO_DIR = os.path.join(PRIVATE_DATA_DIR, 'myaudio')
EXCEL_DIR = os.path.join(PRIVATE_DATA_DIR, 'myaudio_tiny.xlsx')
ASR_TEST_FILE = os.path.join(BASE_DIR, '..', 'datasets', 'persian-news.mp3')

#ASR config
ASR_MODEL_NAME = 'openai/whisper-small'
ASR_LANGUAGE = 'fa'
ASR_TASK = 'transcribe'
ASR_SAMPLING_RATE = 16000
ASR_MAX_INPUT_LENGTH_S = 30.0
ASR_TRAIN_EPOCHS = 5
ASR_BATCH_SIZE = 2
ASR_GRAD_ACCUM_STEPS = 8
ASR_LEARNING_RATE = 1e-5
ASR_FP16 = True
ASR_MAX_STEPS = -1
ASR_WARMUP_STEPS = 85
ASR_METRIC = 'wer'

#Common voice subset config
CV_DATASET_NAME = "hezarai/common-voice-13-fa"
CV_SUBSET_SIZE = 2000 #number of samples to use
CV_AUDIO_DIR = "path/to/common_voice/clips"

#summarization config
SUMM_MODEL_NAME = 'google/mt5-small'
SUMM_DATASET_NAME = "HooshvareLab/pn_summary"
SUMM_MAX_INPUT_LENGTH = 256
SUMM_MAX_TARGET_LENGTH = 128
SUMM_TRAIN_EPOCHS = 5
SUMM_BATCH_SIZE = 4
SUMM_GRAD_ACCUM_STEPS = 4
SUMM_LEARNING_RATE = 5e-5
SUMM_FP16 = False

TRAIN_TEST_SPLIT = 0.2
SEED = 42
MIN_DURATION = 1.0
MAX_DURATION = 30.0

def ensure_directories():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(ASR_OUTPUT_DIR, exist_ok=True)
    os.makedirs(ASR_PREPARED_DATA_DIR, exist_ok=True)
    os.makedirs(SUMM_OUTPUT_DIR, exist_ok=True)
    os.makedirs(SUMM_PREPARED_DATA_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)