import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import librosa
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from config import ASR_OUTPUT_DIR, ASR_SAMPLING_RATE, ASR_TEST_FILE, DEVICE, ASR_LANGUAGE, ASR_TASK

def load_model(model_path: str = ASR_OUTPUT_DIR):
    processor = WhisperProcessor.from_pretrained(model_path)
    model = WhisperForConditionalGeneration.from_pretrained(model_path)
    model.to(DEVICE).eval()
    return processor, model

def transcribe(processor, model ,audio_path: str = ASR_TEST_FILE, device= DEVICE):
    audio, _ = librosa.load(audio_path, sr=ASR_SAMPLING_RATE)

    inputs = processor(
        audio,
        sampling_rate=ASR_SAMPLING_RATE,
        return_tensors="pt"
    )
    input_features = inputs.input_features.to(device)
    
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None

    with torch.no_grad():
        predicted_ids = model.generate(
        input_features,
        language=ASR_LANGUAGE,
        task=ASR_TASK,
        max_new_tokens=225
    )

    transcription = processor.batch_decode(
        predicted_ids, skip_special_tokens=True
    )[0]

    return transcription


if __name__ == "__main__":
    processor, model = load_model(ASR_OUTPUT_DIR)
    text = transcribe(processor, model, audio_path=ASR_TEST_FILE, device=DEVICE)
    
    print("Transcription:", text)