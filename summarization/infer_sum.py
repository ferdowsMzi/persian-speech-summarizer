import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from config import SUMM_OUTPUT_DIR, DEVICE, SUMM_MAX_INPUT_LENGTH, SUMM_MAX_TARGET_LENGTH, SUMM_MODEL_NAME


def load_model(model_path=SUMM_OUTPUT_DIR):
    tokenizer = AutoTokenizer.from_pretrained(SUMM_MODEL_NAME, use_fast=False, legacy=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(DEVICE).eval()
    return tokenizer, model

def summarize(tokenizer, model, text: str) -> str:
    current_device = next(model.parameters()).device 

    inputs = tokenizer(
        "summarize: " + text, 
        return_tensors="pt",
        max_length=SUMM_MAX_INPUT_LENGTH,
        truncation=True
    ).to(current_device)
     
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=SUMM_MAX_TARGET_LENGTH)
    return tokenizer.decode(output[0], skip_special_tokens=True)

if __name__ == "__main__":
    tokenizer, model = load_model()
    sample = "طبق گزارش خبرگزاری ریانووستی، ناتو در ادامه تاکید کرد: این اقدام با هدف تضمین بازدارندگی متحدان، حفاظت از حریم هوایی ناتو و تقویت جناح شرقی انجام می‌شود. ترکیه برای اولین بار با حدود ۸۰ پرسنل و پنج جنگنده اف-۱۶ به استونی در پایگاه هوایی آماری اعزام می‌شود."
    print("Summary:", summarize(tokenizer, model, sample))
