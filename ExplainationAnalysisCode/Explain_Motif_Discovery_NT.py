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
from collections import defaultdict
import argparse
sys.path.append(os.getcwd())
from Explain_Sequence_Backtrace_NT import (
    GradientModelWrapper,
    load_ensemble_model,
    get_token_embeddings_nt,
    load_fasta_data
)
def find_high_importance_regions(tokens: List[str], scores: np.ndarray, threshold_std: float = 2.0) -> List[Tuple[str, float]]:
    mean_score = np.mean(scores)
    std_score = np.std(scores)
    threshold = mean_score + threshold_std * std_score
    if std_score < 1e-6:
        return []
    high_indices = np.where(scores > threshold)[0]
    if len(high_indices) == 0:
        return []
    motifs = []
    current_motif_indices = []
    for idx in high_indices:
        if not current_motif_indices:
            current_motif_indices.append(idx)
        else:
            if idx == current_motif_indices[-1] + 1:
                current_motif_indices.append(idx)
            else:
                motif_tokens = [tokens[i].replace("##", "").replace("<", "").replace(">", "") for i in current_motif_indices]
                motif_str = "".join(motif_tokens)
                motif_score = np.max(scores[current_motif_indices])
                motifs.append((motif_str, motif_score))
                current_motif_indices = [idx]
    if current_motif_indices:
        motif_tokens = [tokens[i].replace("##", "").replace("<", "").replace(">", "") for i in current_motif_indices]
        motif_str = "".join(motif_tokens)
        motif_score = np.max(scores[current_motif_indices])
        motifs.append((motif_str, motif_score))
    return motifs
def find_high_importance_regions_from_sequence(sequence: str, token_positions: List[Tuple[int, int]],
                                               scores: np.ndarray, threshold_std: float = 2.0) -> List[Tuple[str, float, Tuple[int, int]]]:
    sequence_scores = np.zeros(len(sequence))
    position_counts = np.zeros(len(sequence))
    for (start, end), score in zip(token_positions, scores):
        if start < len(sequence) and end <= len(sequence):
            sequence_scores[start:end] += score
            position_counts[start:end] += 1
    position_counts[position_counts == 0] = 1
    sequence_scores = sequence_scores / position_counts
    mean_score = np.mean(sequence_scores)
    std_score = np.std(sequence_scores)
    threshold = mean_score + threshold_std * std_score
    if std_score < 1e-6:
        return []
    high_indices = np.where(sequence_scores > threshold)[0]
    if len(high_indices) == 0:
        return []
    motifs = []
    current_motif_start = None
    for idx in high_indices:
        if current_motif_start is None:
            current_motif_start = idx
        else:
            if idx > current_motif_start + 20:
                motif_str = sequence[current_motif_start:idx]
                motif_score = np.max(sequence_scores[current_motif_start:idx])
                motifs.append((motif_str, motif_score, (current_motif_start, idx)))
                current_motif_start = idx
    if current_motif_start is not None:
        end_pos = min(len(sequence), high_indices[-1] + 1)
        motif_str = sequence[current_motif_start:end_pos]
        motif_score = np.max(sequence_scores[current_motif_start:end_pos])
        motifs.append((motif_str, motif_score, (current_motif_start, end_pos)))
    return motifs
def analyze_motif_frequencies(all_motifs: List[str], top_k: int = 20):
    k_values = [3, 4, 5, 6]
    combined_counts = defaultdict(int)
    print(f"Extracting k-mers from {len(all_motifs)} high-importance fragments (k={k_values})...")
    for motif in all_motifs:
        if len(motif) <= 8:
            combined_counts[motif] += 1
        for k in k_values:
            if len(motif) >= k:
                for i in range(len(motif) - k + 1):
                    kmer = motif[i : i+k]
                    if all(c in "ATGC" for c in kmer):
                        combined_counts[kmer] += 1
    sorted_counts = sorted(combined_counts.items(), key=lambda x: x[1], reverse=True)
    print("\n" + "="*40)
    print(f"Top {top_k} Most Frequent High-Importance K-mers")
    print("="*40)
    print(f"{'Motif/K-mer':<20} | {'Frequency':<10}")
    print("-" * 32)
    for motif, count in sorted_counts[:top_k]:
        print(f"{motif:<20} | {count:<10}")
    return sorted_counts
def get_token_embeddings_quiet(model, tokenizer, sequence, device, max_length=2048):
    embeddings, tokens, token_positions = get_token_embeddings_nt(model, tokenizer, sequence, device, max_length)
    return embeddings, tokens, token_positions
def main():
    MODEL_DIR = Path("EnsembleRSCV_MLPLogReg_ProteinGLM1BMLMModels")
    DATA_PATH = "data/ST-test.fa"
    NT_MODEL_PATH = "NTransformermodels/nucleotide-transformer-500m-human-ref"
    SAVE_DIR = Path("Explain_Motif_Analysis_Results_NT")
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
    pos_indices = [i for i, lbl in enumerate(labels) if lbl == 1]
    target_indices = pos_indices
    print(f"Analyzing {len(target_indices)} positive sequences for Motif discovery...")
    all_extracted_motifs = []
    for idx in tqdm(target_indices, desc="Scanning sequences"):
        seq = sequences[idx]
        embeddings, tokens, token_positions = get_token_embeddings_quiet(model_nt, tokenizer, seq, device)
        feature_vector = embeddings.mean(axis=0)
        feature_grad = grad_wrapper.compute_logit_gradient(feature_vector)
        scores = embeddings @ feature_grad
        motifs_tokens = find_high_importance_regions(tokens, scores, threshold_std=1.0)
        motifs_seq = find_high_importance_regions_from_sequence(seq, token_positions, scores, threshold_std=1.0)
        for m_str, m_score, (start, end) in motifs_seq:
            if len(m_str) >= 3 and all(c in "ATGC" for c in m_str):
                all_extracted_motifs.append(m_str)
        if not motifs_seq:
            for m_str, m_score in motifs_tokens:
                clean_motif = m_str.replace("##", "").replace("<", "").replace(">", "")
                if len(clean_motif) >= 3 and all(c in "ATGC" for c in clean_motif):
                    all_extracted_motifs.append(clean_motif)
    sorted_counts = analyze_motif_frequencies(all_extracted_motifs)
    output_file = SAVE_DIR / "top_motifs.json"
    with open(output_file, "w") as f:
        json.dump(sorted_counts, f, indent=4)
    print(f"\nMotif analysis results saved to {output_file}")
if __name__ == "__main__":
    main()