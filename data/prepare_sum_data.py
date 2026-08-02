import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset, disable_caching
from transformers import AutoTokenizer
from config import (SUMM_DATASET_NAME, SUMM_MAX_INPUT_LENGTH, SUMM_MAX_TARGET_LENGTH, SUMM_MODEL_NAME, SUMM_PREPARED_DATA_DIR)

disable_caching() 
tokenizer = AutoTokenizer.from_pretrained(SUMM_MODEL_NAME)

def preprocess(batch):
    inputs = ["summarize: " + text for text in batch["article"]]
    targets = batch["summary"]

    model_inputs = tokenizer(
        inputs,
        max_length=SUMM_MAX_INPUT_LENGTH,
        truncation=True,
    )

    labels = tokenizer(
        text_target=targets,
        max_length=SUMM_MAX_TARGET_LENGTH,
        truncation=True,
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def get_dataset():
    ds = load_dataset(SUMM_DATASET_NAME)
    tokenized = ds.map(preprocess, batched=True, remove_columns=ds["train"].column_names)
    tokenized.save_to_disk(SUMM_PREPARED_DATA_DIR)
    return tokenized


if __name__ == "__main__":
    ds = get_dataset()
    

