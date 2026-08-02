import os, sys, gc
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from datasets import load_from_disk
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
import evaluate

from config import (ASR_MODEL_NAME, ASR_OUTPUT_DIR, ASR_LANGUAGE, ASR_TASK, ASR_METRIC, ASR_BATCH_SIZE, ASR_GRAD_ACCUM_STEPS, ASR_LEARNING_RATE, ASR_TRAIN_EPOCHS, ASR_WARMUP_STEPS, ASR_FP16, ASR_PREPARED_DATA_DIR, ensure_directories)

ensure_directories()

processor = WhisperProcessor.from_pretrained(ASR_MODEL_NAME, language=ASR_LANGUAGE, task=ASR_TASK)
metric = evaluate.load(ASR_METRIC)

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def preprocess(batch):
    audio = batch["audio"]
    batch["input_features"] = processor.feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    batch["labels"] = processor.tokenizer(batch["text"]).input_ids
    return batch


def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    return {ASR_METRIC: metric.compute(predictions=pred_str, references=label_str)}


def main():
    dataset = load_from_disk(ASR_PREPARED_DATA_DIR)
    dataset = dataset.map(preprocess, remove_columns=dataset["train"].column_names, num_proc=1)

    model = WhisperForConditionalGeneration.from_pretrained(ASR_MODEL_NAME)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.gradient_checkpointing_enable()

    training_args = Seq2SeqTrainingArguments(
        output_dir=ASR_OUTPUT_DIR,
        per_device_train_batch_size=ASR_BATCH_SIZE,
        gradient_accumulation_steps=ASR_GRAD_ACCUM_STEPS,
        learning_rate=ASR_LEARNING_RATE,
        num_train_epochs=ASR_TRAIN_EPOCHS,
        warmup_steps=ASR_WARMUP_STEPS,
        fp16=ASR_FP16,
        predict_with_generate=True,
        generation_max_length=225,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=ASR_METRIC,
        greater_is_better=False,
        logging_steps=25,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor=processor),
        compute_metrics=compute_metrics,
         processing_class=processor.feature_extractor,
    )

    trainer.train(resume_from_checkpoint=True)

    model.save_pretrained(ASR_OUTPUT_DIR)
    processor.save_pretrained(ASR_OUTPUT_DIR)

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()