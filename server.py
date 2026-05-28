# Imports
import os
import json
import torch
import random
import numpy as np
from pathlib import Path
from collections import Counter
from typing import List, Dict, Tuple
from PIL import Image
import io
import base64
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import transformers
import tensorflow as tf
from huggingface_hub import snapshot_download
from utils import create_embeddings, get_embedings_path
from config import ROOT

# ===============================
# ACTIVE LEARNING FUNCTIONS
# ===============================

def calculate_embedding_space_coverage(selected_indices: List[int], 
                                       all_embeddings: np.ndarray) -> float:
    """Calculate coverage as variance explained by selected patches"""
    if len(selected_indices) == 0:
        return 0.0
    
    selected_embeddings = all_embeddings[selected_indices]
    total_var = np.sum(np.var(all_embeddings, axis=0))
    selected_var = np.sum(np.var(selected_embeddings, axis=0))
    coverage = min(100.0, (selected_var / (total_var + 1e-8)) * 100)
    return coverage

def select_medoids_from_clusters(embeddings: np.ndarray, 
                                 cluster_labels: np.ndarray) -> List[int]:
    """Select medoid (closest to centroid) from each cluster"""
    medoid_indices = []
    unique_clusters = np.unique(cluster_labels)
    
    for cluster_id in unique_clusters:
        cluster_mask = cluster_labels == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        cluster_embeddings = embeddings[cluster_indices]
        
        centroid = np.mean(cluster_embeddings, axis=0)
        distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
        local_medoid_idx = np.argmin(distances)
        global_medoid_idx = cluster_indices[local_medoid_idx]
        
        medoid_indices.append(global_medoid_idx)
    
    return medoid_indices

def iterative_active_learning(patch_dir: str, 
                              num_rounds: int = 3,
                              patches_per_round: int = 6,
                              embedding_model: str = "google/path-foundation") -> Dict:
    """
    Iterative active learning: select representative patches across multiple rounds
    """
    
    patch_dir = Path(patch_dir)
    output_dir = Path("/tmp/active_learning_results")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("ACTIVE LEARNING LOOP: Iterative Representative Selection")
    print("="*60 + "\n")
    
    # Create embeddings
    print("Step 1: Creating embeddings...")
    embedding_result = create_embeddings(str(patch_dir), embedding_model)
    
    if embedding_result is None:
        return {"error": "Could not create embeddings"}
    
    # Load embeddings
    embeddings_path = get_embedings_path(str(patch_dir), embedding_model)
    all_embeddings = np.load(embeddings_path / "embeddings.npy")
    
    with open(embeddings_path / "filenames.json") as f:
        all_filenames = json.load(f)
    
    total_patches = len(all_embeddings)
    print(f"Total patches: {total_patches}\n")
    
    # Track selections
    all_selected_indices = []
    coverage_by_round = []
    patches_by_round = []
    round_summaries = []
    
    print("Step 2: Running iterative selection...\n")
    
    for round_num in range(1, num_rounds + 1):
        print(f"--- ROUND {round_num} ---")
        
        # Unlabeled patches
        unlabeled_mask = np.array([i not in all_selected_indices 
                                   for i in range(total_patches)])
        unlabeled_indices = np.where(unlabeled_mask)[0]
        
        if len(unlabeled_indices) == 0:
            print("No unlabeled patches remaining. Stopping.")
            break
        
        unlabeled_embeddings = all_embeddings[unlabeled_indices]
        print(f"Unlabeled patches: {len(unlabeled_indices)}")
        
        # Cluster
        num_clusters = min(patches_per_round, len(unlabeled_indices))
        print(f"Clustering into {num_clusters} clusters...")
        
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(unlabeled_embeddings)
        
        # Select medoids
        local_medoid_indices = select_medoids_from_clusters(
            unlabeled_embeddings, cluster_labels
        )
        
        global_medoid_indices = unlabeled_indices[local_medoid_indices]
        all_selected_indices.extend(global_medoid_indices)
        
        # Coverage
        coverage = calculate_embedding_space_coverage(all_selected_indices, all_embeddings)
        coverage_by_round.append(coverage)
        
        # Names
        selected_names = [all_filenames[i] for i in global_medoid_indices]
        patches_by_round.append(selected_names)
        
        # Summary
        summary = (
            f"Round {round_num}: "
            f"Selected {len(global_medoid_indices)} patches | "
            f"Total selected: {len(all_selected_indices)} | "
            f"Coverage: {coverage:.1f}%"
        )
        round_summaries.append(summary)
        print(summary)
    
    # Create visualization
    print("\nGenerating coverage plot...")
    plt.figure(figsize=(10, 6))
    rounds = list(range(1, len(coverage_by_round) + 1))
    cumulative_patches = [sum(len(patches_by_round[i]) for i in range(r)) 
                          for r in range(len(coverage_by_round))]
    
    plt.plot(rounds, coverage_by_round, marker='o', linewidth=2, markersize=10, 
             label='Embedding Space Coverage (%)', color='steelblue')
    
    ax2 = plt.gca().twinx()
    ax2.plot(rounds, cumulative_patches, marker='s', linewidth=2, markersize=10,
             label='Cumulative Patches Selected', color='coral')
    
    plt.xlabel('Active Learning Round', fontsize=12)
    plt.gca().set_ylabel('Coverage (%)', fontsize=12, color='steelblue')
    ax2.set_ylabel('Cumulative Patches Selected', fontsize=12, color='coral')
    plt.title('Iterative Active Learning: Coverage vs. Patches Selected', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper left')
    plt.tight_layout()
    
    plot_path = output_dir / "active_learning_coverage.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Plot saved to: {plot_path}")
    plt.show()
    
    # Summary
    summary_text = "\n".join(round_summaries)
    summary_text += f"\n\nFinal Statistics:\n"
    summary_text += f"- Total rounds: {len(coverage_by_round)}\n"
    summary_text += f"- Total patches selected: {len(all_selected_indices)}\n"
    summary_text += f"- Final coverage: {coverage_by_round[-1]:.1f}%\n"
    summary_text += f"- Selected patches: {[all_filenames[i] for i in all_selected_indices]}\n"
    
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(summary_text)
    
    return {
        "all_selected_patches": [all_filenames[i] for i in all_selected_indices],
        "selected_indices": all_selected_indices,
        "coverage_by_round": coverage_by_round,
        "patches_by_round": patches_by_round,
        "cumulative_patches": cumulative_patches,
        "summary": summary_text,
        "plot_path": str(plot_path)
    }

