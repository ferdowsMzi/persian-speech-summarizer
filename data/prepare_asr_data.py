import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from datasets import Dataset, DatasetDict, Audio, load_dataset, disable_caching, concatenate_datasets, Features, Value
from hazm import Normalizer
import librosa
from config import (EXCEL_DIR, PRIVATE_DATA_DIR, CV_SUBSET_SIZE, CV_DATASET_NAME, ASR_SAMPLING_RATE, TRAIN_TEST_SPLIT, MIN_DURATION, MAX_DURATION, ASR_PREPARED_DATA_DIR, CV_AUDIO_DIR, SEED)

disable_caching() 
normalizer = Normalizer()

def normalize_text(example):
    example["text"] = normalizer.normalize(example["text"])
    return example


def get_duration(example):
    audio_path = example["audio"]
    if not os.path.isabs(audio_path) and not os.path.exists(audio_path):
        audio_path = os.path.join(CV_AUDIO_DIR, os.path.basename(audio_path))
    try:
        example["duration"] = librosa.get_duration(path=audio_path)
    except Exception:
        example["duration"] = 0.0
    return example


def load_private_dataset(data_path: str = PRIVATE_DATA_DIR, excel_path: str = EXCEL_DIR) -> Dataset:
    df = pd.read_excel(excel_path)

    required_cols = {'audio', 'text'}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            'Excel file missing the required columns!'
            f"Expected {required_cols}, got {set(df.columns)}"
        )

    df['audio'] = df['audio'].apply(
        lambda fname : os.path.join(data_path, str(fname).strip())
    )

    exist_mask = df['audio'].apply(os.path.isfile)
    missing_count = (~exist_mask).sum()
    if missing_count > 0:
        print(f'[WARN] {missing_count} audio files not found!Dropping them...')
        df = df[exist_mask].reset_index(drop=True)

    df = df.dropna(subset=['text']).reset_index(drop=True)
    df['text'] = df['text'].astype(str).str.strip()

    features = Features({'audio': Value('string'), 'text': Value('string')})
    dataset = Dataset.from_pandas(df[['audio', 'text']], features=features)
    return dataset



def load_common_voice_subset(n_samples: int = CV_SUBSET_SIZE) -> Dataset:
    cv = load_dataset(CV_DATASET_NAME,split='train')

    cv = cv.select(range(min(n_samples, len(cv))))
    cv = cv.rename_column('sentence', 'text')

    cols_to_remove = [c for c in cv.column_names if c not in ('audio', 'text')]
    cv = cv.remove_columns(cols_to_remove)

    return cv


def cast_audio_column(dataset: Dataset) -> Dataset:
    return dataset.cast_column('audio', Audio(sampling_rate=ASR_SAMPLING_RATE))


def build_asr_dataset(
        private_ds_path: str = PRIVATE_DATA_DIR,
        excel_path: str = EXCEL_DIR,
        cv_samples: int = CV_SUBSET_SIZE,
        test_size : float = TRAIN_TEST_SPLIT,
) -> DatasetDict:
    print("[INFO] Loading private dataset...")
    private_ds = load_private_dataset(private_ds_path, excel_path)
    print(f"[INFO] Private dataset size: {len(private_ds)}")

    print("[INFO] Loading Common Voice (fa) subset...")
    cv_ds = load_common_voice_subset(cv_samples)

    cv_ds = cv_ds.map(
    lambda x: {'audio_path': x['audio']['path'], 'raw_text': x['text']},
    remove_columns=cv_ds.column_names)

    cv_ds = cv_ds.rename_columns({'audio_path': 'audio', 'raw_text': 'text'})

    print(f"[INFO] Common Voice subset size: {len(cv_ds)}")

    print("[INFO] Concatenating datasets...")
    combined = concatenate_datasets([private_ds, cv_ds])

    print("[INFO] Normalizing text...")
    combined = combined.map(normalize_text, num_proc=4)

    print("[INFO] Duration Check...")
    combined = combined.map(get_duration, num_proc=4)
    combined = combined.filter(lambda x: MIN_DURATION <= x["duration"] <= MAX_DURATION)
    combined = combined.remove_columns(["duration"])


    print("[INFO] Casting audio column...")
    combined = cast_audio_column(combined)

    print("[INFO] Splitting train/test...")
    split = combined.train_test_split(test_size=test_size, seed=SEED)
    print(f"[INFO] Train size: {len(split['train'])} | Val size: {len(split['test'])}")

    return DatasetDict({"train": split["train"], "validation": split["test"]})



if __name__ == "__main__":
    dataset_dict = build_asr_dataset()
    dataset_dict.save_to_disk(ASR_PREPARED_DATA_DIR)