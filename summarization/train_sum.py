import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from datasets import load_from_disk
from transformers import (
    MT5ForConditionalGeneration,
    AutoTokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
)
import evaluate
from config import (SUMM_BATCH_SIZE, SUMM_FP16, SUMM_GRAD_ACCUM_STEPS, SUMM_LEARNING_RATE, SUMM_MAX_TARGET_LENGTH, SUMM_MODEL_NAME, SUMM_OUTPUT_DIR, SUMM_PREPARED_DATA_DIR, SUMM_TRAIN_EPOCHS,SEED, ensure_directories)


ensure_directories()

dataset = load_from_disk(SUMM_PREPARED_DATA_DIR)
medium_train = dataset["train"].shuffle(seed=SEED).select(range(10000))
medium_eval = dataset["validation"].shuffle(seed=SEED).select(range(500))


tokenizer = AutoTokenizer.from_pretrained(SUMM_MODEL_NAME)
model = MT5ForConditionalGeneration.from_pretrained(SUMM_MODEL_NAME)

data_collator = DataCollatorForSeq2Seq(
    tokenizer,
    model=model,
    label_pad_token_id=-100,
    pad_to_multiple_of=8
    )

rouge = evaluate.load("rouge")

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]

    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)

    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    print("\n--- DEBUG PREDICTION ---")
    print("Prediction:", decoded_preds[0])
    print("Target:", decoded_labels[0])
    print("------------------------\n")
    
    result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=False)
    return {k: round(v * 100, 2) for k, v in result.items()}


training_args = Seq2SeqTrainingArguments(
    output_dir=SUMM_OUTPUT_DIR,
    per_device_train_batch_size=SUMM_BATCH_SIZE,
    per_device_eval_batch_size=SUMM_BATCH_SIZE,
    gradient_accumulation_steps=SUMM_GRAD_ACCUM_STEPS,
    fp16=SUMM_FP16,
    gradient_checkpointing=True,
    predict_with_generate=True,
    generation_max_length=SUMM_MAX_TARGET_LENGTH,
    generation_num_beams=1,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=3,
    logging_steps=50,
    num_train_epochs=SUMM_TRAIN_EPOCHS,
    learning_rate=SUMM_LEARNING_RATE,
    report_to="none",
    dataloader_num_workers=0
)

if __name__ == "__main__":
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=medium_train,
        eval_dataset=medium_eval,
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()
