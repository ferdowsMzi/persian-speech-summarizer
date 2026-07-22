import os
import torch

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
ASR_OUTPUT_DIR = os.path.join(OUTPUT_DIR, 'models', 'asr')
SUMM_OUTPUT_DIR = os.path.join(OUTPUT_DIR, 'models', 'summ')

#the 3 hours Persian dataset
DATA_DIR = os.path.join(BASE_DIR, '..', 'datasets' 'myaudio_tiny')
AUDIO_DIR = os.path.join(DATA_DIR, 'myaudio')
EXCEL_DIR = os.path.join(DATA_DIR, 'myaudio_tiny.xlsx')

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(ASR_OUTPUT_DIR, exist_ok=True)
os.makedirs(EXCEL_DIR, exist_ok=True)


#ASR config
ASR_MODEL_NAME = 'openai/whisper-small'
ASR_LANGUAGE = 'persian'
ASR_TASK = 'transcribe'
ASR_SAMPLE_RATING = '16000'
ASR_MAX_INPUT_LENGTH_S = 30.0
ASR_TRAIN_EPOCHS = 5
ASR_BATCH_SIZE = 4
ASR_GRAD_ACCUM_STEPS = 4
ASR_LEARNING_RATE = 1e-5
ASR_FP16 = True
ASR_MAX_STEPS = -1

#Common voice subset config
CV_DATASET_NAME = "mozilla-foundation/common_voice_13_0"
CV_LANGUAGE = "fa"
CV_SUBSET_SIZE = 2000 #number of samples to use

#summarization config
SUMM_MODEL_NAME = 'google/mt5-small'
SUMM_DATASET_NAME = "HooshvareLab/pn_summary"
SUMM_MAX_INPUT_LENGTH = 512
SUMM_MAX_TARGET_LARNGTH = 128
SUMM_TRAIN_EPOCHS = 5
SUMM_BATCH_SIZE = 4
SUMM_GRAD_ACCUM_STEPS = 4
SUMM_LEARNING_RATE = 5e-5
SUMM_FP16 = True

TRAIN_TEST_SPLIT = 0.1
SEED = 42
