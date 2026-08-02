import os
import json
import matplotlib.pyplot as plt
from config import ASR_OUTPUT_DIR, SUMM_OUTPUT_DIR, PLOTS_DIR, ensure_directories

ensure_directories()

def load_trainer_state(model_dir: str):
    state_path = os.path.join(model_dir, "trainer_state.json")

    print(f"    Loaded log from: {state_path}")
    with open(state_path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_asr_metrics(log_history: list):
    epochs_loss = [log["epoch"] for log in log_history if "loss" in log]
    train_loss = [log["loss"] for log in log_history if "loss" in log]
    
    epochs_eval = [log["epoch"] for log in log_history if "eval_loss" in log]
    eval_loss = [log["eval_loss"] for log in log_history if "eval_loss" in log]
    eval_wer = [log["eval_wer"] for log in log_history if "eval_wer" in log]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_loss, train_loss, label="Train Loss", color="blue", marker="o")
    if eval_loss:
        plt.plot(epochs_eval, eval_loss, label="Validation Loss", color="orange", marker="s")
    plt.title("ASR Model - Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.savefig(os.path.join(PLOTS_DIR, "asr_loss.png"), bbox_inches="tight")
    plt.close()

    if eval_wer:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs_eval, eval_wer, label="Validation WER", color="red", marker="D")
        plt.title("ASR Model - Word Error Rate (WER) over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("WER")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.savefig(os.path.join(PLOTS_DIR, "asr_wer.png"), bbox_inches="tight")
        plt.close()
        
    print("     ASR plots saved successfully.")


def plot_summ_metrics(log_history: list):
    epochs_loss = [log["epoch"] for log in log_history if "loss" in log]
    train_loss = [log["loss"] for log in log_history if "loss" in log]
    
    epochs_eval = [log["epoch"] for log in log_history if "eval_loss" in log]
    eval_loss = [log["eval_loss"] for log in log_history if "eval_loss" in log]
    
    rouge1 = [log["eval_rouge1"] for log in log_history if "eval_rouge1" in log]
    rouge2 = [log["eval_rouge2"] for log in log_history if "eval_rouge2" in log]
    rougeL = [log["eval_rougeL"] for log in log_history if "eval_rougeL" in log]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_loss, train_loss, label="Train Loss", color="blue", marker="o")
    if eval_loss:
        plt.plot(epochs_eval, eval_loss, label="Validation Loss", color="orange", marker="s")
    plt.title("Summarization Model - Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.savefig(os.path.join(PLOTS_DIR, "summ_loss.png"), bbox_inches="tight")
    plt.close()

    if rouge1:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs_eval, rouge1, label="ROUGE-1", color="purple", marker="o")
        plt.plot(epochs_eval, rouge2, label="ROUGE-2", color="green", marker="s")
        plt.plot(epochs_eval, rougeL, label="ROUGE-L", color="magenta", marker="^")
        plt.title("Summarization Model - ROUGE Metrics over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.savefig(os.path.join(PLOTS_DIR, "summ_rouge.png"), bbox_inches="tight")
        plt.close()
        
    print("Summarization plots saved successfully.")


if __name__ == "__main__":
    print(f"Starting metrics extraction. Plots will be saved in: {PLOTS_DIR}\n")

    print("Processing ASR Metrics...")
    asr_state = load_trainer_state(ASR_OUTPUT_DIR)
    if asr_state and "log_history" in asr_state:
        plot_asr_metrics(asr_state["log_history"])
    print("-" * 30 + "\n")

    print("Processing Summarization Metrics...")
    summ_state = load_trainer_state(SUMM_OUTPUT_DIR)
    if summ_state and "log_history" in summ_state:
        plot_summ_metrics(summ_state["log_history"])
    print("-" * 30 + "\n")
    
    print("All plotting tasks completed!")
