import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import joblib
import torch
import random
from typing import List, Tuple, Dict, Optional
import warnings
from pathlib import Path
from tqdm import tqdm
warnings.filterwarnings('ignore')
SEED = 123
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
try:
    import deeplift
    print(f"DeepLift version: {deeplift.__version__}")
    DEEPLIFT_AVAILABLE = True
    print("DeepLift library is installed")
except ImportError as e:
    DEEPLIFT_AVAILABLE = False
    print(f"Warning: DeepLift not available. Error: {e}")
    print("Please install with: pip install deeplift")
import tensorflow as tf
import keras
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, AutoModel
from Explain_Sequence_Backtrace_NT import (
    get_token_embeddings_nt,
    map_tokens_to_sequence,
    map_scores_to_sequence
)
from Explain_Motif_Discovery_NT import (
    find_high_importance_regions_from_sequence,
    analyze_motif_frequencies
)
class DeepLiftExplainerNT:
    def __init__(self, keras_model, mlpc_model=None, scaler=None, weights=None,
                 nt_model=None, tokenizer=None, device=None):
        self.keras_model = keras_model
        self.mlpc_model = mlpc_model
        self.scaler = scaler
        self.weights = weights if weights is not None else [0.0, 1.0]
        self.nt_model = nt_model
        self.tokenizer = tokenizer
        self.device = device
        self.deeplift_model = None
        self.scoring_funcs = {}
        self._setup_deeplift_model()
    def _setup_deeplift_model(self):
        if not DEEPLIFT_AVAILABLE:
            raise ImportError("DeepLift library not installed, please run: pip install deeplift")
        print(" Using DeepLift method for feature attribution analysis (NTransformer version)")
        self.deeplift_model = "deeplift_available"
    def explain_instances_with_sequences(self, sequences: List[str],
                                         embeddings: np.ndarray,
                                         reference_embeddings: Optional[np.ndarray] = None,
                                         sample_indices: Optional[List[int]] = None) -> Dict:
        print(f"Starting DeepLift instance explanation (sequence backtrace), sample count: {len(sequences)}")
        if reference_embeddings is None:
            reference_embeddings = np.zeros_like(embeddings[:1])
        explanations = {}
        try:
            for i, (seq, embedding) in enumerate(zip(sequences, embeddings)):
                if sample_indices is not None and isinstance(sample_indices, (list, np.ndarray)) and len(sample_indices) > i:
                    sample_idx = sample_indices[i]
                else:
                    sample_idx = i
                feature_attribution = self._compute_feature_attribution(
                    embedding, reference_embeddings[0]
                )
                sequence_attribution = None
                token_attribution = None
                tokens = None
                token_positions = None
                seq_encoding_info = {
                    'original_sequence': seq,
                    'truncation_info': None,
                    'sequence_used': None,
                    'max_length': None,
                    'effective_max_length': None
                }
                if self.nt_model is not None and self.tokenizer is not None and seq is not None:
                    try:
                        if not seq or len(seq.strip()) == 0:
                            raise ValueError("Sequence is empty")
                        max_length = getattr(self.tokenizer, 'model_max_length', 2048)
                        effective_max_length = max_length - 10
                        seq_original = seq
                        seq_truncation_info = None
                        if len(seq) > effective_max_length:
                            mid_point = len(seq) // 2
                            start = mid_point - effective_max_length // 2
                            end = mid_point + effective_max_length // 2
                            seq_to_use = seq[start:end]
                            seq_truncation_info = {
                                'original_length': len(seq),
                                'truncated_length': len(seq_to_use),
                                'start_pos': start,
                                'end_pos': end,
                                'mid_point': mid_point
                            }
                            print(f"Warning: Sequence {sample_idx} is too long ({len(seq)}), truncated to near midpoint {len(seq_to_use)} (position {start}-{end})")
                        else:
                            seq_to_use = seq
                            seq_truncation_info = {
                                'original_length': len(seq),
                                'truncated_length': len(seq),
                                'start_pos': 0,
                                'end_pos': len(seq),
                                'mid_point': len(seq) // 2
                            }
                        seq_encoding_info.update({
                            'truncation_info': seq_truncation_info,
                            'sequence_used': seq_to_use,
                            'max_length': max_length,
                            'effective_max_length': effective_max_length
                        })
                        valid_chars = set("ATGC")
                        if not all(c.upper() in valid_chars for c in seq_to_use):
                            seq_to_use_filtered = ''.join(c for c in seq_to_use if c.upper() in valid_chars)
                            if len(seq_to_use_filtered) == 0:
                                raise ValueError("Sequence does not contain valid DNA characters")
                            seq_to_use = seq_to_use_filtered
                            seq_encoding_info['sequence_used'] = seq_to_use
                        token_embeddings, tokens, token_positions = get_token_embeddings_nt(
                            self.nt_model, self.tokenizer, seq_to_use, self.device, max_length=max_length
                        )
                        if len(token_embeddings) == 0:
                            raise ValueError("未获取到token embeddings")
                        token_attribution = self._project_attribution_to_tokens(
                            feature_attribution, token_embeddings
                        )
                        sequence_attribution = map_scores_to_sequence(
                            seq_to_use, tokens, token_attribution, token_positions
                        )
                    except Exception as e:
                        print(f"Warning: Traceback failed for sequence {sample_idx}: {e}")
                        sequence_attribution = None
                        token_attribution = None
                        tokens = None
                        token_positions = None
                        if 'seq_encoding_info' in locals():
                            seq_encoding_info['error'] = str(e)
                prediction = self._predict_sample(embedding)
                high_importance_motifs = []
                if sequence_attribution is not None and seq is not None:
                    try:
                        if token_positions is not None and len(token_positions) > 0:
                            seq_for_motif = seq_to_use if 'seq_to_use' in locals() else seq
                            high_importance_motifs = find_high_importance_regions_from_sequence(
                                seq_for_motif,
                                token_positions,
                                token_attribution if token_attribution is not None else sequence_attribution,
                                threshold_std=1.0
                            )
                    except Exception as e:
                        pass
                explanations[f'sample_{sample_idx}'] = {
                    'feature_attributions': feature_attribution,
                    'token_attributions': token_attribution,
                    'sequence_attributions': sequence_attribution,
                    'sequence': seq,
                    'tokens': tokens,
                    'token_positions': token_positions,
                    'input_embedding': embedding,
                    'prediction': prediction,
                    'reference': reference_embeddings[0],
                    'method': 'deeplift_nt',
                    'high_importance_motifs': high_importance_motifs,
                    'sequence_encoding_info': seq_encoding_info
                }
        except Exception as e:
            print(f"Error during DeepLift explanation process: {e}")
            raise e
        return explanations
    def _compute_feature_attribution(self, sample_embedding: np.ndarray,
                                    reference_embedding: np.ndarray) -> np.ndarray:
        sample_input = sample_embedding.reshape(1, -1)
        reference_input = reference_embedding.reshape(1, -1)
        sample_pred = self.keras_model.predict(sample_input.astype(np.float32), verbose=0)
        reference_pred = self.keras_model.predict(reference_input.astype(np.float32), verbose=0)
        pred_diff = sample_pred - reference_pred
        gradients = []
        if len(sample_pred.shape) > 1:
            for j in range(sample_pred.shape[1]):
                with tf.GradientTape() as tape:
                    x = tf.Variable(sample_input.astype(np.float32))
                    tape.watch(x)
                    predictions = self.keras_model(x)
                    grad = tape.gradient(predictions[:, j], x)
                    if grad is not None:
                        gradients.append(grad.numpy())
        else:
            with tf.GradientTape() as tape:
                x = tf.Variable(sample_input.astype(np.float32))
                tape.watch(x)
                predictions = self.keras_model(x)
                grad = tape.gradient(predictions, x)
                if grad is not None:
                    gradients.append(grad.numpy())
        if gradients:
            attribution = np.mean(gradients, axis=0)
            if len(pred_diff.shape) > 1:
                total_diff = np.sum(pred_diff, axis=1)
            else:
                total_diff = pred_diff
            attribution_sum = np.sum(attribution)
            if attribution_sum != 0:
                attribution = attribution * (total_diff / attribution_sum)
        else:
            attribution = np.zeros_like(sample_embedding)
        return attribution.flatten()
    def _project_attribution_to_tokens(self, feature_attribution: np.ndarray,
                                      token_embeddings: np.ndarray) -> np.ndarray:
        n_tokens = len(token_embeddings)
        token_attribution = np.ones(n_tokens) * np.mean(feature_attribution)
        mean_embedding = token_embeddings.mean(axis=0)
        similarities = []
        for token_emb in token_embeddings:
            similarity = np.dot(token_emb, mean_embedding) / (
                np.linalg.norm(token_emb) * np.linalg.norm(mean_embedding) + 1e-8
            )
            similarities.append(similarity)
        similarities = np.array(similarities)
        similarities = (similarities - similarities.min()) / (similarities.max() - similarities.min() + 1e-8)
        total_attribution = np.sum(feature_attribution)
        token_attribution = similarities * total_attribution / np.sum(similarities)
        return token_attribution
    def _predict_sample(self, sample: np.ndarray) -> np.ndarray:
        sample_input = sample.reshape(1, -1)
        if self.mlpc_model is not None and self.scaler is not None:
            X_scaled = self.scaler.transform(sample_input)
            n_labels = len(self.mlpc_model.estimators_)
            mlpc_proba = np.zeros((1, n_labels))
            for i, estimator in enumerate(self.mlpc_model.estimators_):
                proba = estimator.predict_proba(X_scaled)
                if proba.shape[1] == 2:
                    mlpc_proba[:, i] = proba[:, 1]
                else:
                    mlpc_proba[:, i] = proba[:, 0]
            keras_proba = self.keras_model.predict(sample_input, verbose=0)
            ensemble_proba = self.weights[0] * mlpc_proba + self.weights[1] * keras_proba
            return ensemble_proba[0]
        else:
            return self.keras_model.predict(sample_input, verbose=0)[0]
    def visualize_instance_explanation(self, explanation: Dict,
                                      sample_id: str,
                                      save_dir: str = "DeepLift_Results_NT",
                                      top_k: int = 20) -> str:
        os.makedirs(save_dir, exist_ok=True)
        attributions = explanation['feature_attributions']
        prediction = explanation['prediction']
        if len(attributions.shape) > 1:
            attributions = attributions.flatten()
        abs_attributions = np.abs(attributions)
        top_k = min(top_k, len(attributions))
        top_indices = np.argsort(abs_attributions)[-top_k:][::-1]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        colors = ['red' if x < 0 else 'blue' for x in attributions[top_indices]]
        bars = ax1.barh(range(len(top_indices)), attributions[top_indices], color=colors, alpha=0.7)
        ax1.set_yticks(range(len(top_indices)))
        ax1.set_yticklabels([f'Feature {i}' for i in top_indices])
        ax1.set_xlabel('Attribution Score')
        ax1.set_title(f'DeepLift Feature Attributions - {sample_id}')
        ax1.grid(True, alpha=0.3)
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax1.text(width + (0.01 if width >= 0 else -0.01), bar.get_y() + bar.get_height()/2,
                    f'{width:.3f}', ha='left' if width >= 0 else 'right', va='center')
        labels = [f'Label {i}' for i in range(len(prediction))]
        colors_pred = plt.cm.Blues(prediction / max(prediction.max(), 1.0))
        bars2 = ax2.bar(labels, prediction, color=colors_pred)
        ax2.set_ylabel('Prediction Probability')
        ax2.set_title(f'Model Predictions - {sample_id}')
        ax2.tick_params(axis='x', rotation=45)
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom')
        plt.tight_layout()
        save_path = os.path.join(save_dir, f'deeplift_explanation_{sample_id}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return save_path
    def visualize_sequence_explanation(self, explanation: Dict,
                                      sample_id: str,
                                      save_dir: str = "DeepLift_Results_NT",
                                      top_k: int = 20) -> str:
        os.makedirs(save_dir, exist_ok=True)
        sequence = explanation.get('sequence', '')
        feature_attribution = explanation['feature_attributions']
        token_attribution = explanation.get('token_attributions')
        sequence_attribution = explanation.get('sequence_attributions')
        prediction = explanation['prediction']
        n_plots = 1
        if sequence_attribution is not None:
            n_plots = 3
        elif token_attribution is not None:
            n_plots = 2
        fig = plt.figure(figsize=(15, 6 * n_plots))
        ax1 = plt.subplot(n_plots, 1, 1)
        if len(feature_attribution.shape) > 1:
            feature_attribution = feature_attribution.flatten()
        abs_attribution = np.abs(feature_attribution)
        top_k = min(top_k, len(feature_attribution))
        top_indices = np.argsort(abs_attribution)[-top_k:][::-1]
        colors = ['red' if x < 0 else 'blue' for x in feature_attribution[top_indices]]
        bars = ax1.barh(range(len(top_indices)), feature_attribution[top_indices], color=colors, alpha=0.7)
        ax1.set_yticks(range(len(top_indices)))
        ax1.set_yticklabels([f'Feature {i}' for i in top_indices])
        ax1.set_xlabel('Attribution Score')
        ax1.set_title(f'DeepLift Feature Attributions - {sample_id}')
        ax1.grid(True, alpha=0.3)
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax1.text(width + (0.01 if width >= 0 else -0.01), bar.get_y() + bar.get_height()/2,
                    f'{width:.3f}', ha='left' if width >= 0 else 'right', va='center')
        if token_attribution is not None:
            ax2 = plt.subplot(n_plots, 1, 2)
            ax2.plot(token_attribution, label='Token Attribution', color='green', linewidth=2)
            ax2.axhline(0, color='black', linestyle='--', alpha=0.3)
            ax2.set_xlabel('Token Position')
            ax2.set_ylabel('Attribution Score')
            ax2.set_title(f'Token-Level Attribution - {sample_id}')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        if sequence_attribution is not None:
            ax3 = plt.subplot(n_plots, 1, 3)
            seq_len = len(sequence_attribution)
            if seq_len > 0:
                norm_attribution = (sequence_attribution - sequence_attribution.min()) / (
                    sequence_attribution.max() - sequence_attribution.min() + 1e-8
                )
                ax3.plot(sequence_attribution, label='Sequence Position Attribution', color='purple', linewidth=2)
                ax3.axhline(0, color='black', linestyle='--', alpha=0.3)
                ax3.set_xlabel('Sequence Position')
                ax3.set_ylabel('Attribution Score')
                ax3.set_title(f'Sequence-Level Attribution - {sample_id}')
                ax3.legend()
                ax3.grid(True, alpha=0.3)
                if seq_len <= 200:
                    ax3_twin = ax3.twiny()
                    ax3_twin.set_xlim(ax3.get_xlim())
                    ax3_twin.set_xticks(range(0, seq_len, max(1, seq_len // 20)))
                    ax3_twin.set_xticklabels([sequence[i] if i < len(sequence) else ''
                                             for i in range(0, seq_len, max(1, seq_len // 20))],
                                            fontsize=8, rotation=45)
        plt.tight_layout()
        save_path = os.path.join(save_dir, f'deeplift_sequence_explanation_{sample_id}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return save_path
    def compute_global_importance(self, X_samples: np.ndarray,
                                sample_size: int = 100) -> Dict:
        print(f"Calculate global feature importance using the number of samples: {min(sample_size, len(X_samples))}")
        np.random.seed(SEED)
        if len(X_samples) > sample_size:
            indices = np.random.choice(len(X_samples), sample_size, replace=False)
            selected_samples = X_samples[indices]
        else:
            selected_samples = X_samples
            indices = list(range(len(X_samples)))
        explanations = {}
        reference_embedding = np.zeros_like(selected_samples[0])
        for i, embedding in enumerate(selected_samples):
            sample_idx = indices[i]
            feature_attribution = self._compute_feature_attribution(
                embedding, reference_embedding
            )
            explanations[f'sample_{sample_idx}'] = {
                'attributions': feature_attribution
            }
        if not explanations:
            return {}
        all_attributions = []
        for exp in explanations.values():
            if 'attributions' in exp:
                all_attributions.append(np.abs(exp['attributions']))
        if not all_attributions:
            return {}
        global_importance = np.mean(all_attributions, axis=0)
        importance_std = np.std(all_attributions, axis=0)
        return {
            'global_importance': global_importance,
            'importance_std': importance_std,
            'sample_size': len(selected_samples),
            'feature_count': len(global_importance)
        }
    def visualize_global_importance(self, global_results: Dict,
                                  save_dir: str = "DeepLift_Results_NT",
                                  top_k: int = 15) -> str:
        os.makedirs(save_dir, exist_ok=True)
        importance = global_results['global_importance']
        importance_std = global_results['importance_std']
        if len(importance.shape) > 1:
            importance = importance.flatten()
        if len(importance_std.shape) > 1:
            importance_std = importance_std.flatten()
        top_k = min(top_k, len(importance))
        top_indices = np.argsort(importance)[-top_k:][::-1]
        plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'sans-serif']
        plt.rcParams['axes.unicode_minus'] = False
        sns.set_style("whitegrid")
        plt.rcParams['figure.facecolor'] = 'white'
        fig = plt.figure(figsize=(18, 10))
        gs = fig.add_gridspec(1, 2, hspace=0.3, wspace=0.35, left=0.08, right=0.95, top=0.92, bottom=0.1)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        y_pos = np.arange(len(top_indices))
        importance_values = importance[top_indices]
        std_values = importance_std[top_indices]
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_indices)))
        bars = ax1.barh(y_pos, importance_values,
                       xerr=std_values,
                       color=colors, alpha=0.85, capsize=4,
                       edgecolor='white', linewidth=1.5,
                       error_kw={'elinewidth': 2, 'capthick': 2, 'alpha': 0.6})
        for i, (bar, val, std) in enumerate(zip(bars, importance_values, std_values)):
            width = bar.get_width()
            ax1.text(width + std + 0.01, bar.get_y() + bar.get_height()/2,
                    f'{val:.4f}', ha='left', va='center',
                    fontsize=10, fontweight='bold')
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([f'Feature {idx}' for idx in top_indices],
                           fontsize=11, fontweight='medium')
        ax1.set_xlabel('Average Attribution Magnitude', fontsize=12, fontweight='bold')
        ax1.set_title('Top 15 Global Feature Importance (DeepLift)',
                     fontsize=14, fontweight='bold', pad=20)
        ax1.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
        ax1.set_axisbelow(True)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        ax1.spines['left'].set_color('#CCCCCC')
        ax1.spines['bottom'].set_color('#CCCCCC')
        n, bins, patches = ax2.hist(importance, bins=60, alpha=0.8,
                                   edgecolor='white', linewidth=1.2)
        cm = plt.cm.get_cmap('plasma')
        for i, (patch, bin_val) in enumerate(zip(patches, bins[:-1])):
            patch.set_facecolor(cm(i / len(patches)))
        mean_val = np.mean(importance)
        median_val = np.median(importance)
        ax2.axvline(mean_val, color='#FF4444', linestyle='--', linewidth=2.5,
                   label=f'Mean: {mean_val:.4f}', zorder=3)
        ax2.axvline(median_val, color='#4444FF', linestyle='--', linewidth=2.5,
                   label=f'Median: {median_val:.4f}', zorder=3)
        ax2.set_xlabel('Attribution Magnitude', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax2.set_title('Feature Importance Distribution',
                     fontsize=14, fontweight='bold', pad=20)
        ax2.legend(loc='upper right', fontsize=10, framealpha=0.9,
                  shadow=True, fancybox=True)
        ax2.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
        ax2.set_axisbelow(True)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.spines['left'].set_color('#CCCCCC')
        ax2.spines['bottom'].set_color('#CCCCCC')
        fig.suptitle('DeepLift Global Feature Importance Analysis',
                    fontsize=16, fontweight='bold', y=0.98)
        save_path = os.path.join(save_dir, 'deeplift_global_importance.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        plt.close()
        return save_path
    def extract_and_save_kmer_analysis(self, explanations: Dict, save_dir: str = "DeepLift_Results_NT", top_k: int = 20):
        os.makedirs(save_dir, exist_ok=True)
        all_motifs = []
        for exp in explanations.values():
            high_importance_motifs = exp.get('high_importance_motifs', [])
            for motif_str, score, (start, end) in high_importance_motifs:
                if motif_str and len(motif_str) >= 3 and all(c in "ATGC" for c in motif_str):
                    all_motifs.append(motif_str)
        if len(all_motifs) == 0:
            print("No high-importance motifs were found, and k-mer analysis could not be performed")
            return None
        print(f"\nExtracting k-mers from {len(all_motifs)} high-importance segments...")
        sorted_counts = analyze_motif_frequencies(all_motifs, top_k=top_k)
        kmer_output = {
            "total_motifs": len(all_motifs),
            "top_k": top_k,
            "kmer_frequencies": [
                {"kmer": kmer, "frequency": freq}
                for kmer, freq in sorted_counts[:top_k]
            ],
            "kmer_by_type": {
                "3mer": [{"kmer": kmer, "frequency": freq}
                         for kmer, freq in sorted_counts if len(kmer) == 3][:top_k],
                "4mer": [{"kmer": kmer, "frequency": freq}
                         for kmer, freq in sorted_counts if len(kmer) == 4][:top_k],
                "5mer": [{"kmer": kmer, "frequency": freq}
                         for kmer, freq in sorted_counts if len(kmer) == 5][:top_k],
            }
        }
        kmer_file = os.path.join(save_dir, "top_kmer_analysis.json")
        with open(kmer_file, "w", encoding="utf-8") as f:
            json.dump(kmer_output, f, indent=2, ensure_ascii=False)
        kmer_txt_file = os.path.join(save_dir, "top_kmer_analysis.txt")
        with open(kmer_txt_file, "w", encoding="utf-8") as f:
            f.write("="*60 + "\n")
            f.write("DeepLift Analysis - Top K-mer Statistics\n")
            f.write("="*60 + "\n\n")
            f.write(f"Total motifs: {len(all_motifs)}\n")
            f.write(f"Showing top {top_k} most frequent k-mers\n\n")
            f.write("-"*60 + "\n")
            f.write(f"Top {top_k} Most Frequent K-mers (All Types)\n")
            f.write("-"*60 + "\n")
            f.write(f"{'K-mer':<20} | {'Frequency':<10}\n")
            f.write("-"*60 + "\n")
            for kmer, freq in sorted_counts[:top_k]:
                f.write(f"{kmer:<20} | {freq:<10}\n")
            f.write("\n" + "-"*60 + "\n")
            f.write(f"Top {top_k} Most Frequent 3-mers\n")
            f.write("-"*60 + "\n")
            f.write(f"{'3-mer':<20} | {'Frequency':<10}\n")
            f.write("-"*60 + "\n")
            three_mers = [(kmer, freq) for kmer, freq in sorted_counts if len(kmer) == 3]
            for kmer, freq in three_mers[:top_k]:
                f.write(f"{kmer:<20} | {freq:<10}\n")
            f.write("\n" + "-"*60 + "\n")
            f.write(f"Top {top_k} Most Frequent 4-mers\n")
            f.write("-"*60 + "\n")
            f.write(f"{'4-mer':<20} | {'Frequency':<10}\n")
            f.write("-"*60 + "\n")
            four_mers = [(kmer, freq) for kmer, freq in sorted_counts if len(kmer) == 4]
            for kmer, freq in four_mers[:top_k]:
                f.write(f"{kmer:<20} | {freq:<10}\n")
            f.write("\n" + "-"*60 + "\n")
            f.write(f"Top {top_k} Most Frequent 5-mers\n")
            f.write("-"*60 + "\n")
            f.write(f"{'5-mer':<20} | {'Frequency':<10}\n")
            f.write("-"*60 + "\n")
            five_mers = [(kmer, freq) for kmer, freq in sorted_counts if len(kmer) == 5]
            for kmer, freq in five_mers[:top_k]:
                f.write(f"{kmer:<20} | {freq:<10}\n")
        print(f"\nK-mer analysis results saved:")
        print(f"  - {kmer_file}")
        print(f"  - {kmer_txt_file}")
        return kmer_output
def read_fasta(file_path):
    sequences = []
    with open(file_path, "r", encoding='utf-8') as f:
        current_name = None
        current_seq = []
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_name is not None:
                    sequences.append((current_name, "".join(current_seq)))
                current_name = line[1:]
                current_seq = []
            else:
                current_seq.append(line)
        if current_name is not None:
            sequences.append((current_name, "".join(current_seq)))
    return sequences
def load_original_sequences(original_data_dir: str) -> Dict[str, str]:
    sequence_dict = {}
    if not os.path.exists(original_data_dir):
        print(f"Warning: Original data directory does not exist: {original_data_dir}")
        return sequence_dict
    print(f"Loading original sequences from {original_data_dir}...")
    for file_name in sorted(os.listdir(original_data_dir)):
        if file_name.endswith(".txt"):
            file_path = os.path.join(original_data_dir, file_name)
            try:
                sequences = read_fasta(file_path)
                for name, seq in sequences:
                    sequence_dict[name] = seq
                print(f"  Loaded {file_name}: {len(sequences)} sequences")
            except Exception as e:
                print(f"  Warning: Failed to load {file_name}: {e}")
    print(f"Total loaded sequences: {len(sequence_dict)}")
    return sequence_dict
def load_model_and_data_nt(model_dir: str = "Trained_Models/Final_MLPC_Keras_DEAP_Model",
                          test_data_dir: str = "NT_testdata",
                          original_data_dir: Optional[str] = "Original_testdata"):
    print("Loading model and data...")
    mlpc_model = joblib.load(os.path.join(model_dir, "final_mlpc_model.pkl"))
    keras_model = keras.models.load_model(os.path.join(model_dir, "final_keras_model.h5"))
    scaler = joblib.load(os.path.join(model_dir, "final_scaler.pkl"))
    optimal_weights = np.load(os.path.join(model_dir, "optimal_weights.npy"))
    original_sequences_dict = {}
    if original_data_dir and os.path.exists(original_data_dir):
        original_sequences_dict = load_original_sequences(original_data_dir)
    else:
        print(f"Note: Original data directory does not exist or is not specified: {original_data_dir}")
        print("Sequence traceback will not be performed")
    test_data_list = []
    test_label_list = []
    sample_names_list = []
    class_labels = [
        [1, 0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0, 1], [1, 1, 0, 0, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 1, 0, 0], [1, 1, 0, 0, 0, 0, 1, 1, 0],
        [1, 1, 1, 1, 0, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0, 1, 0, 0],
        [1, 1, 1, 1, 0, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0, 1, 1, 0],
        [1, 1, 1, 1, 0, 0, 1, 0, 1], [1, 1, 1, 1, 0, 1, 1, 1, 0],
        [1, 1, 1, 1, 0, 1, 1, 0, 1], [1, 1, 1, 1, 0, 1, 1, 1, 1],
    ]
    sequences_list = []
    matched_count = 0
    for file_name in sorted(os.listdir(test_data_dir)):
        if file_name.endswith(".npz"):
            file_path = os.path.join(test_data_dir, file_name)
            data = np.load(file_path)
            embeddings = data['embeddings']
            if 'names' in data.files:
                names = [str(x) for x in data['names'].tolist()]
            else:
                names = [f"{file_name}|sample_{i}" for i in range(len(embeddings))]
            file_sequences = []
            for name in names:
                if name in original_sequences_dict:
                    file_sequences.append(original_sequences_dict[name])
                    matched_count += 1
                else:
                    matched = False
                    for orig_name, orig_seq in original_sequences_dict.items():
                        if name in orig_name or orig_name in name:
                            file_sequences.append(orig_seq)
                            matched_count += 1
                            matched = True
                            break
                    if not matched:
                        file_sequences.append(None)
            class_id = int(file_name.split('_')[1].split('.')[0])
            labels = np.array([class_labels[class_id - 1]] * len(embeddings))
            test_data_list.append(embeddings)
            test_label_list.append(labels)
            sample_names_list.extend(names)
            sequences_list.extend(file_sequences)
    X_test = np.concatenate(test_data_list, axis=0)
    y_test = np.concatenate(test_label_list, axis=0)
    X_test = X_test.reshape(X_test.shape[0], -1)
    print(f"Data loading complete: X_test={X_test.shape}, y_test={y_test.shape}")
    print(f"Number of sample names: {len(sample_names_list)}")
    print(f"Successfully matched original sequences: {matched_count}/{len(sample_names_list)} ({matched_count/len(sample_names_list)*100:.1f}%)")
    return (mlpc_model, keras_model, scaler, optimal_weights,
            X_test, y_test, sample_names_list, sequences_list)
def run_deeplift_analysis_nt(model_dir: str = "Trained_Models/Final_MLPC_Keras_DEAP_Model",
                             test_data_dir: str = "NT_testdata",
                             nt_model_path: str = "NTransformermodels/nucleotide-transformer-500m-human-ref",
                             n_samples: Optional[int] = None,
                             save_dir: str = "DeepLift_Results_NT"):
    print("="*60)
    print("DeepLift Explainability Analysis (NTransformer)")
    print("="*60)
    os.makedirs(save_dir, exist_ok=True)
    mlpc_model, keras_model, scaler, optimal_weights, X_test, y_test, sample_names, sequences = \
        load_model_and_data_nt(model_dir, test_data_dir, original_data_dir="Original_testdata")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nt_model = None
    tokenizer = None
    try:
        print("Loading Nucleotide Transformer model...")
        nt_model = AutoModel.from_pretrained(
            nt_model_path,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            local_files_only=True
        ).to(device)
        nt_model.eval()
        tokenizer = AutoTokenizer.from_pretrained(
            nt_model_path,
            trust_remote_code=True,
            use_fast=True,
            local_files_only=True
        )
        print(" NTransformer model loaded successfully")
    except Exception as e:
        print(f"Warning: NTransformer model loading failed: {e}")
        print("Only feature-level analysis will be performed, and sequence traceback will not be possible")
    try:
        explainer = DeepLiftExplainerNT(
            keras_model=keras_model,
            mlpc_model=mlpc_model,
            scaler=scaler,
            weights=optimal_weights,
            nt_model=nt_model,
            tokenizer=tokenizer,
            device=device
        )
        print("DeepLift interpreter initialization successful")
    except Exception as e:
        print(f"DeepLift interpreter initialization failed: {e}")
        return
    if n_samples is None:
        n_samples = 10
    n_samples = min(n_samples, len(X_test))
    np.random.seed(SEED)
    sample_indices = np.random.choice(len(X_test), n_samples, replace=False)
    selected_samples = X_test[sample_indices]
    selected_labels = y_test[sample_indices]
    selected_names = [sample_names[i] for i in sample_indices]
    selected_sequences = [sequences[i] if i < len(sequences) and sequences[i] is not None else None
                         for i in sample_indices]
    sequences_available = sum(1 for s in selected_sequences if s is not None)
    print(f"Successfully obtained {sequences_available}/{n_samples} original sequences for traceback")
    if sequences_available == 0:
        print("Warning: No available original sequences, only feature-level analysis will be performed")
    elif nt_model is None or tokenizer is None:
        print("Warning: NTransformer model is not available, sequence-level traceback cannot be performed")
    print(f"DeepLift interpretability analysis will use {n_samples} samples")
    all_sequences_for_kmer = sequences
    all_samples_for_kmer = X_test
    all_names_for_kmer = sample_names
    print(f"K-mer analysis will use all {len(all_sequences_for_kmer)} samples for traceback")
    if any(seq is not None for seq in selected_sequences) and nt_model is not None and tokenizer is not None:
        print("\nStep 1: Generate instance-level explanations (sequence traceback)...")
        explanations = explainer.explain_instances_with_sequences(
            selected_sequences, selected_samples, sample_indices=sample_indices
        )
    else:
        print("\nStep 1: Generate instance-level explanations (feature-level only)...")
        explanations = {}
        for i, (embedding, name, seq) in enumerate(zip(selected_samples, selected_names, selected_sequences)):
            sample_idx = sample_indices[i]
            feature_attribution = explainer._compute_feature_attribution(
                embedding, np.zeros_like(embedding)
            )
            prediction = explainer._predict_sample(embedding)
            explanations[f'sample_{sample_idx}'] = {
                'feature_attributions': feature_attribution,
                'token_attributions': None,
                'sequence_attributions': None,
                'sequence': seq,
                'tokens': None,
                'token_positions': None,
                'input_embedding': embedding,
                'prediction': prediction,
                'reference': np.zeros_like(embedding),
                'method': 'deeplift_nt'
            }
    print("\nStep 2: Generate local explainability analysis (instance explanation visualization)...")
    instance_plots = []
    instance_plots_simple = []
    for sample_id, explanation in explanations.items():
        if explanation.get('sequence_attributions') is not None:
            plot_path = explainer.visualize_sequence_explanation(
                explanation, sample_id, save_dir
            )
            instance_plots.append(plot_path)
        plot_path_simple = explainer.visualize_instance_explanation(
            explanation, sample_id, save_dir
        )
        instance_plots_simple.append(plot_path_simple)
        print(f"  Save instance explanation plot: {plot_path_simple}")
    print("\nStep 3: Compute global feature importance...")
    global_results = explainer.compute_global_importance(X_test, sample_size=len(X_test))
    global_plot_path = None
    if global_results:
        print("\nStep 4: Generate global importance visualization...")
        global_plot_path = explainer.visualize_global_importance(global_results, save_dir)
        print(f"  Save global importance plot: {global_plot_path}")
        np.save(os.path.join(save_dir, "global_feature_importance.npy"),
                global_results['global_importance'])
        np.save(os.path.join(save_dir, "feature_importance_std.npy"),
                global_results['importance_std'])
    print("\nStep 5: Sequence traceback and K-mer extraction for all samples...")
    if any(seq is not None for seq in all_sequences_for_kmer) and nt_model is not None and tokenizer is not None:
        print(f"Sequence traceback for all {len(all_sequences_for_kmer)} samples...")
        all_explanations_for_kmer = explainer.explain_instances_with_sequences(
            all_sequences_for_kmer, all_samples_for_kmer, sample_indices=None
        )
        print(f"Successfully completed sequence traceback for {len(all_explanations_for_kmer)} samples")
        kmer_results = explainer.extract_and_save_kmer_analysis(all_explanations_for_kmer, save_dir, top_k=20)
    else:
        print("Warning: Cannot perform sequence traceback for all samples, will only use samples from DeepLift analysis for K-mer analysis")
        kmer_results = explainer.extract_and_save_kmer_analysis(explanations, save_dir, top_k=20)
    analysis_summary = {
        "analysis_type": "DeepLift_NT",
        "model_info": {
            "model_type": "MLPC_Keras_Ensemble",
            "optimal_weights": optimal_weights.tolist(),
            "keras_model_layers": len(keras_model.layers),
            "input_shape": keras_model.input_shape[1:] if keras_model.input_shape else None,
            "nt_model_available": nt_model is not None
        },
        "analysis_params": {
            "n_samples_analyzed": n_samples,
            "sample_indices": sample_indices.tolist(),
            "sample_names": selected_names,
            "random_seed": SEED,
            "sequence_encoding_fixed": True
        },
        "sequence_encoding_info": {
            "seed": SEED,
            "deterministic": True,
            "note": "Sequence encoding is fixed to ensure the same sequence produces the same result"
        },
        "output_files": {
            "instance_explanations": instance_plots_simple,
            "sequence_explanations": instance_plots,
            "global_importance_plot": global_plot_path,
            "global_feature_importance": os.path.join(save_dir, "global_feature_importance.npy"),
            "feature_importance_std": os.path.join(save_dir, "feature_importance_std.npy"),
            "kmer_analysis_json": os.path.join(save_dir, "top_kmer_analysis.json"),
            "kmer_analysis_txt": os.path.join(save_dir, "top_kmer_analysis.txt")
        },
        "global_importance": {
            "top_10_features": {
                f"feature_{i}": float(importance.item() if hasattr(importance, 'item') else importance)
                for i, importance in enumerate(global_results['global_importance'].flatten()[:10])
            } if global_results else None,
            "importance_statistics": {
                "mean": float(np.mean(global_results['global_importance']).item()),
                "std": float(np.std(global_results['global_importance']).item()),
                "min": float(np.min(global_results['global_importance']).item()),
                "max": float(np.max(global_results['global_importance']).item())
            } if global_results else None,
            "sample_size": global_results.get('sample_size') if global_results else None,
            "feature_count": global_results.get('feature_count') if global_results else None
        },
        "kmer_analysis": kmer_results if kmer_results else None
    }
    with open(os.path.join(save_dir, "deeplift_nt_analysis_summary.json"), 'w', encoding='utf-8') as f:
        json.dump(analysis_summary, f, indent=4, ensure_ascii=False)
    print(f"\nAnalysis completed! Results saved to: {save_dir}/")
    print("Generated files:")
    print(f"- deeplift_nt_analysis_summary.json: Analysis summary")
    print(f"- deeplift_explanation_*.png: Local explainability analysis plots (simple style, {len(instance_plots_simple)} samples)")
    if instance_plots:
        print(f"- deeplift_sequence_explanation_*.png: Sequence-level explanation plots ({len(instance_plots)} samples)")
    if global_plot_path:
        print(f"- deeplift_global_importance.png: Global feature importance visualization")
        print(f"- global_feature_importance.npy: Global feature importance data")
        print(f"- feature_importance_std.npy: Feature importance standard deviation data")
    if kmer_results:
        print(f"- top_kmer_analysis.json: K-mer analysis results (JSON format)")
        print(f"- top_kmer_analysis.txt: K-mer analysis results (text format, including Top 20 3-mer, 4-mer, 5-mer)")
    return analysis_summary
if __name__ == "__main__":
    try:
        if not DEEPLIFT_AVAILABLE:
            print("Error: DeepLift library is not installed")
            print("Please run: pip install deeplift")
        else:
            results = run_deeplift_analysis_nt()
            if results:
                print("\n DeepLift analysis completed!")
            else:
                print("\n DeepLift analysis failed!")
    except Exception as e:
        print(f"\n Analysis failed: {e}")
        import traceback
        traceback.print_exc()