import os, sys, gc
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from config import ASR_TEST_FILE

from asr.infer_asr import load_model as load_asr_model
from asr.infer_asr import transcribe
from summarization.infer_sum import load_model as load_sum_model
from summarization.infer_sum import summarize

def main(audio_path):
    print("="*50)
    print(f"STEP 1: Audio Processing...")
    print(f"    File path: {audio_path}")
    print("="*50)

    print("    Loading ASR model (Whisper)...")
    asr_processor, asr_model = load_asr_model()
    
    print("    Converting Speech to Text...")
    transcription = transcribe(asr_processor, asr_model, audio_path)
    print("\n Done! Transcribed text:")
    print(transcription)
    print("-" * 50)

    print("Free up VRAM space...")
    del asr_model
    del asr_processor
    
    gc.collect()
    torch.cuda.empty_cache()
    
    print("\n STEP 2: Loading Summarization Model (mT5)...")
    sum_tokenizer, sum_model = load_sum_model() 
    
    print("    Summarizing the text...")
    summary = summarize(sum_tokenizer, sum_model, transcription)
    print("\n    Done! Produced Summary:")
    print(summary)
    print("="*50)

if __name__ == "__main__":
    audio_file = ASR_TEST_FILE 
    
    if os.path.exists(audio_file):
        main(audio_file)
    else:
        print(f"[ERROR] Oops! no Audio file found in {audio_file}")
