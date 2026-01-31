import os
import sys
import json
import pickle
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import argparse
import random
SEED = 123
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
sys.path.append(os.getcwd())
def load_fasta_data(file_path):
    sequences = []
    labels = []
    with open(file_path, "r") as f:
        current_name = None
        current_seq = []
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_name is not None:
                    sequences.append("".join(current_seq))
                    try:
                        label = int(current_name.split("_")[-1])
                    except:
                        label = 0
                    labels.append(label)
                current_name = line[1:]
                current_seq = []
            else:
                current_seq.append(line)
        if current_name is not None:
            sequences.append("".join(current_seq))
            try:
                label = int(current_name.split("_")[-1])
            except:
                label = 0
            labels.append(label)
    return sequences, labels
def _sigmoid(x):
    return 1 / (1 + np.exp(-x))
def _softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)
def _relu(x):
    return np.maximum(0, x)
class GradientModelWrapper:
    def __init__(self, ensemble_model):
        self.estimators = ensemble_model.estimators_
        self.weights = ensemble_model.weights
        self.logreg_pipe = self.estimators[0]
        self.logreg_scaler = self.logreg_pipe.named_steps['scaler']
        self.logreg_clf = self.logreg_pipe.named_steps['clf']
        self.mlp_pipe = self.estimators[1]
        self.mlp_scaler = self.mlp_pipe.named_steps['scaler']
        self.mlp_clf = self.mlp_pipe.named_steps['clf']
        self._check_shapes()
    def _check_shapes(self):
        self.lr_coef = self.logreg_clf.coef_
        self.lr_intercept = self.logreg_clf.intercept_
        self.lr_scale = self.logreg_scaler.scale_
        self.lr_mean = self.logreg_scaler.mean_
        self.mlp_coefs = self.mlp_clf.coefs_
        self.mlp_intercepts = self.mlp_clf.intercepts_
        self.mlp_scale = self.mlp_scaler.scale_
        self.mlp_mean = self.mlp_scaler.mean_
    def compute_logit_gradient(self, x_input: np.ndarray) -> np.ndarray:
        x = x_input.reshape(1, -1)
        grad_lr = (self.lr_coef) * (1.0 / self.lr_scale)
        z_mlp = (x - self.mlp_mean) / self.mlp_scale
        activations = [z_mlp]
        inputs = [z_mlp]
        for i in range(len(self.mlp_coefs) - 1):
            lin = activations[-1] @ self.mlp_coefs[i] + self.mlp_intercepts[i]
            inputs.append(lin)
            activations.append(_relu(lin))
        final_w = self.mlp_coefs[-1]
        final_b = self.mlp_intercepts[-1]
        last_h = activations[-1]
        final_lin = last_h @ final_w + final_b
        is_binary_logistic = (final_lin.shape[1] == 1)
        if is_binary_logistic:
            delta = np.ones_like(final_lin)
        else:
            delta = np.zeros_like(final_lin)
            delta[:, 1] = 1.0
        d_h_last = delta @ final_w.T
        current_grad = d_h_last
        for i in range(len(self.mlp_coefs) - 2, -1, -1):
            relu_mask = (inputs[i+1] > 0).astype(float)
            d_lin = current_grad * relu_mask
            d_h_prev = d_lin @ self.mlp_coefs[i].T
            current_grad = d_h_prev
        grad_mlp = current_grad * (1.0 / self.mlp_scale)
        w_lr = self.weights[0]
        w_mlp = self.weights[1]
        total_weight = w_lr + w_mlp
        final_grad = (w_lr * grad_lr + w_mlp * grad_mlp) / total_weight
        return final_grad.flatten()
def load_ensemble_model(model_path):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model
def get_token_embeddings_nt(model, tokenizer, sequence, device, max_length=2048):
    if not sequence or len(sequence.strip()) == 0:
        raise ValueError("Sequence is empty")
    effective_max_length = max_length - 10
    if len(sequence) > effective_max_length:
        mid_point = len(sequence) // 2
        start = mid_point - effective_max_length // 2
        end = mid_point + effective_max_length // 2
        sequence = sequence[start:end]
    formatted_sequence = f"<s>{sequence}</s>"
    enc = tokenizer(
        formatted_sequence,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    vocab_size = len(tokenizer)
    if (input_ids >= vocab_size).any():
        raise ValueError(f"Token IDs out of vocabulary range (vocab_size={vocab_size})")
    with torch.no_grad():
        try:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True
            )
        except RuntimeError as e:
            if "CUDA" in str(e) or "cuda" in str(e):
                torch.cuda.empty_cache()
                raise RuntimeError(f"CUDA error, possibly due to sequence length or invalid tokens: {e}")
            raise
    if hasattr(outputs, "last_hidden_state"):
        hidden = outputs.last_hidden_state
    else:
        hidden = outputs.hidden_states[-1]
    batch_size, seq_len, hidden_dim = hidden.shape
    valid_len = int(attention_mask[0].sum().item())
    valid_len = min(valid_len, seq_len)
    start_idx = 1
    end_idx = max(1, min(valid_len - 1, seq_len - 1))
    if start_idx >= end_idx or start_idx >= seq_len:
        return np.array([]), [], []
    token_embeddings = hidden[0, start_idx:end_idx, :].cpu().numpy()
    token_ids = input_ids[0, start_idx:end_idx].cpu().numpy()
    if len(token_ids) > 0 and (token_ids >= vocab_size).any():
        valid_mask = token_ids < vocab_size
        token_ids = token_ids[valid_mask]
        token_embeddings = token_embeddings[valid_mask]
    tokens = tokenizer.convert_ids_to_tokens(token_ids.tolist())
    token_to_seq_pos = map_tokens_to_sequence(sequence, tokens, tokenizer)
    return token_embeddings, tokens, token_to_seq_pos
def map_tokens_to_sequence(original_sequence: str, tokens: List[str], tokenizer) -> List[Tuple[int, int]]:
    positions = []
    current_pos = 0
    formatted_seq = f"<s>{original_sequence}</s>"
    tokenized = tokenizer.tokenize(formatted_seq)
    tokenized = tokenized[1:] if tokenized and tokenized[0] == "<s>" else tokenized
    if tokenized and tokenized[-1] == "</s>":
        tokenized = tokenized[:-1]
    seq_pos = 0
    for token in tokenized:
        clean_token = token.replace("##", "").replace("<", "").replace(">", "")
        if clean_token in ["<s>", "</s>", "<pad>", "<unk>"] or not clean_token:
            continue
        token_len = len(clean_token)
        if seq_pos + token_len <= len(original_sequence):
            seq_slice = original_sequence[seq_pos:seq_pos + token_len]
            if seq_slice == clean_token:
                positions.append((seq_pos, seq_pos + token_len))
                seq_pos += token_len
            else:
                found = False
                search_start = max(0, seq_pos - 5)
                search_end = min(len(original_sequence) - token_len + 1, seq_pos + 10)
                for i in range(search_start, search_end):
                    if original_sequence[i:i+token_len] == clean_token:
                        positions.append((i, i + token_len))
                        seq_pos = i + token_len
                        found = True
                        break
                if not found:
                    if token_len == 6:
                        positions.append((seq_pos, min(seq_pos + 6, len(original_sequence))))
                        seq_pos = min(seq_pos + 6, len(original_sequence))
                    else:
                        positions.append((seq_pos, min(seq_pos + 1, len(original_sequence))))
                        seq_pos = min(seq_pos + 1, len(original_sequence))
        else:
            if seq_pos < len(original_sequence):
                positions.append((seq_pos, len(original_sequence)))
            break
    return positions
def get_token_embeddings(model, tokenizer, sequence, device, max_length=2048):
    embeddings, tokens, _ = get_token_embeddings_nt(model, tokenizer, sequence, device, max_length)
    return embeddings, tokens
def analyze_sequence(sequence, model_nt, tokenizer, grad_wrapper, device):
    embeddings, tokens, token_positions = get_token_embeddings_nt(model_nt, tokenizer, sequence, device)
    feature_vector = embeddings.mean(axis=0)
    feature_grad = grad_wrapper.compute_logit_gradient(feature_vector)
    residue_scores = embeddings @ feature_grad
    return residue_scores, tokens, feature_vector, feature_grad, token_positions
def map_scores_to_sequence(sequence: str, tokens: List[str], scores: np.ndarray, token_positions: List[Tuple[int, int]]) -> np.ndarray:
    sequence_scores = np.zeros(len(sequence))
    position_counts = np.zeros(len(sequence))
    for (start, end), score in zip(token_positions, scores):
        if start < len(sequence) and end <= len(sequence):
            sequence_scores[start:end] += score
            position_counts[start:end] += 1
    position_counts[position_counts == 0] = 1
    sequence_scores = sequence_scores / position_counts
    return sequence_scores
def visualize_heatmap(sequence_idx, sequence, tokens, scores, token_positions, label, pred_prob, save_dir):
    sequence_scores = map_scores_to_sequence(sequence, tokens, scores, token_positions)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8))
    max_abs = np.max(np.abs(scores)) if len(scores) > 0 else 1
    if max_abs == 0: max_abs = 1
    ax1.plot(scores, label='Token Importance Score', color='blue')
    ax1.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax1.set_title(f"Sequence {sequence_idx} - Token Level Importance\n(Label: {label}, Pred: {pred_prob:.3f})")
    ax1.set_xlabel("Token Position")
    ax1.set_ylabel("Contribution to Positive Class")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    max_abs_seq = np.max(np.abs(sequence_scores)) if len(sequence_scores) > 0 else 1
    if max_abs_seq == 0: max_abs_seq = 1
    ax2.plot(sequence_scores, label='Sequence Position Importance', color='red')
    ax2.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax2.set_title(f"Sequence {sequence_idx} - Sequence Level Importance (Mapped from Tokens)")
    ax2.set_xlabel("Sequence Position")
    ax2.set_ylabel("Contribution to Positive Class")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = save_dir / f"seq_{sequence_idx}_importance_plot.png"
    plt.savefig(save_path, dpi=150)
    plt.close()
    data = {
        "sequence_idx": int(sequence_idx),
        "sequence": sequence,
        "label": int(label),
        "pred_prob": float(pred_prob),
        "tokens": tokens,
        "token_scores": scores.tolist(),
        "token_positions": token_positions,
        "sequence_scores": sequence_scores.tolist()
    }
    with open(save_dir / f"seq_{sequence_idx}_importance.json", "w") as f:
        json.dump(data, f, indent=2)
def main():
    MODEL_DIR = Path("EnsembleRSCV_MLPLogReg_ProteinGLM1BMLMModels")
    DATA_PATH = "data/ST-test.fa"
    NT_MODEL_PATH = "NTransformermodels/nucleotide-transformer-500m-human-ref"
    SAVE_DIR = Path("Explain_Sequence_Backtrace_Results_NT")
    SAVE_DIR.mkdir(exist_ok=True)
    print("Loading Classifier...")
    ensemble_model = load_ensemble_model(MODEL_DIR / "st_ensemble_rscv_mlp_logreg_model.pkl")
    grad_wrapper = GradientModelWrapper(ensemble_model)
    print("Loading Nucleotide Transformer...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_nt = AutoModel.from_pretrained(
        NT_MODEL_PATH,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        local_files_only=True
    ).to(device)
    model_nt.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        NT_MODEL_PATH,
        trust_remote_code=True,
        use_fast=True,
        local_files_only=True
    )
    print("Loading Data...")
    sequences, labels = load_fasta_data(DATA_PATH)
    target_indices = []
    pos_cnt = 0
    neg_cnt = 0
    for i, lbl in enumerate(labels):
        if lbl == 1 and pos_cnt < 3:
            target_indices.append(i)
            pos_cnt += 1
        elif lbl == 0 and neg_cnt < 3:
            target_indices.append(i)
            neg_cnt += 1
        if pos_cnt >= 3 and neg_cnt >= 3:
            break
    print(f"Analyzing {len(target_indices)} sequences: {target_indices}")
    for idx in tqdm(target_indices, desc="Analyzing"):
        seq = sequences[idx]
        lbl = labels[idx]
        scores, tokens, feat, grad, token_positions = analyze_sequence(seq, model_nt, tokenizer, grad_wrapper, device)
        prob = ensemble_model.predict_proba(feat.reshape(1, -1))[0, 1]
        visualize_heatmap(idx, seq, tokens, scores, token_positions, lbl, prob, SAVE_DIR)
    print(f"Analysis complete. Results saved to {SAVE_DIR}")
if __name__ == "__main__":
    main()