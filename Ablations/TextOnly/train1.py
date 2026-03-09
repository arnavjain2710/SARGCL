import os
import math
import json
import random
import argparse
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)

# Transformers and CLIP
import clip

# spaCy for dependency parsing
import spacy

# Metrics and analysis tools
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
from thop import profile

# ============== Utilities ==============

def set_seed(seed: int = 42):
    """Sets the seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ============== Foundational Feature Extractors (CLIP) ==============

class CLIPEncoders(nn.Module):
    """
    A wrapper for CLIP's encoders, including both global and node-level
    text encoding methods.
    """
    def __init__(self, clip_model_name="ViT-B/32", device="cpu"):
        super().__init__()
        # jit=False is important for model manipulation
        self.clip, self.preprocess = clip.load(clip_model_name, device=device, jit=False)
        self.clip.float() # Use float32 for stability
        self.text_hidden = self.clip.text_projection.shape[-1]
        self.vit_hidden = self.clip.visual.proj.shape[-1]

    @torch.no_grad()
    def encode_image_global(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encodes a batch of images into global feature vectors."""
        img_feats = self.clip.encode_image(pixel_values.to(self.clip.dtype))
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        return img_feats.float()

    @torch.no_grad()
    def encode_text_global(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Encodes a batch of tokenized text into global feature vectors.
        This is the method that was missing.
        """
        txt_feats = self.clip.encode_text(input_ids)
        txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)
        return txt_feats.float()

    @torch.no_grad()
    def encode_text_for_nodes(self, texts: List[str], device) -> torch.Tensor:
        """Encodes a list of strings (nodes) into CLIP embeddings."""
        if not texts:
            return torch.zeros(0, self.text_hidden, device=device)
        tokens = clip.tokenize(texts, truncate=True).to(device)
        text_feats = self.clip.encode_text(tokens)
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        return text_feats.float()

# ============== spaCy-based Textual Node Extraction ==============

class TextNodeExtractor:
    """Extracts nodes and hyperedges from text using spaCy dependency parsing."""
    def __init__(self, model="en_core_web_sm"):
        try:
            self.nlp = spacy.load(model)
        except OSError:
            print(f"spaCy model '{model}' not found. Downloading...")
            spacy.cli.download(model)
            self.nlp = spacy.load(model)

    def extract_nodes_and_hyperedges(self, texts: List[str]) -> Tuple[List[List[str]], List[List[List[int]]]]:
        """Processes a batch of texts to extract nodes and their relationships."""
        all_nodes, all_hyperedges = [], []
        for s in texts:
            doc = self.nlp(s)
            nodes, node_idx = [], {}
            # Identify potential nodes (important words)
            for tok in doc:
                if tok.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"} and not tok.is_stop and tok.text not in node_idx:
                    node_idx[tok.text] = len(nodes)
                    nodes.append(tok.text)

            # Build hyperedges based on verb-centric relationships
            hedges = []
            for tok in doc:
                if tok.pos_ == "VERB":
                    group = set()
                    if tok.text in node_idx:
                        group.add(node_idx[tok.text])
                    for child in tok.children:
                        if child.dep_ in {"nsubj", "nsubjpass", "dobj", "obj", "pobj"} and child.text in node_idx:
                            group.add(node_idx[child.text])
                    if len(group) >= 2:
                        hedges.append(sorted(list(group)))
            
            # Fallback: if no verb groups found, connect all nodes in one hyperedge
            if not hedges and len(nodes) >= 2:
                hedges = [list(range(len(nodes)))]

            all_nodes.append(nodes)
            all_hyperedges.append(hedges)
        return all_nodes, all_hyperedges

# ============== NEW: Dataset with Precomputed Text Features ==============

class TextAblationDataset(Dataset):
    """
    Updated dataset for the text-only ablation study.
    It precomputes text node features, hypergraphs, AND the global text embedding
    to avoid gradient errors and accurately represent the text-only pipeline.
    """
    def __init__(self, df, clip_encoder: CLIPEncoders, text_extractor: TextNodeExtractor, device: str):
        self.df = df.reset_index(drop=True)
        self.precomputed_data = []
        
        print("Precomputing text features for ablation study... (This might take a while)")
        for idx in tqdm(range(len(self.df)), desc="Preprocessing Dataset"):
            row = self.df.iloc[idx]
            text = row["tweet_text"]
            label = int(row["label"])

            # 1. Extract nodes and hyperedges using spaCy
            nodes_list, hyperedges_list = text_extractor.extract_nodes_and_hyperedges([text])
            
            # 2. Encode text nodes into embeddings
            node_features = clip_encoder.encode_text_for_nodes(nodes_list[0], device)
            
            # 3. Encode the entire tweet for the global text feature
            gT_clip = clip_encoder.encode_text_global(clip.tokenize([text], truncate=True).to(device))
            
            # 4. Store all precomputed tensors on CPU
            self.precomputed_data.append({
                "label": torch.tensor(label, dtype=torch.long),
                "node_features": node_features.cpu(),
                "hyperedges": hyperedges_list[0],
                "gT_clip": gT_clip.cpu().squeeze(0) # Store as a 1D tensor
            })

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Return the dictionary of precomputed data
        return self.precomputed_data[idx]

# ============== NEW: Collate Function for Precomputed Data ==============

def collate_fn_text_ablation(batch: List[Dict]) -> Dict:
    """
    Custom collate function to handle batches of precomputed, variable-length data.
    - Stacks labels and global text embeddings.
    - Keeps node features and hyperedges as lists.
    """
    labels = torch.stack([item['label'] for item in batch])
    gT_clips = torch.stack([item['gT_clip'] for item in batch])
    node_features_list = [item['node_features'] for item in batch]
    hyperedges_list = [item['hyperedges'] for item in batch]
    
    return {
        "label": labels,
        "gT_clip": gT_clips,
        "node_features_list": node_features_list,
        "hyperedges_list": hyperedges_list
    }


# ============== Hypergraph Attention Network (HGAT) ==============

class HGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.1, heads=2):
        super().__init__()
        self.in_dim, self.out_dim, self.heads = in_dim, out_dim, heads
        self.lin_node = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.lin_edge = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.attn = nn.Parameter(torch.randn(heads, out_dim))
        self.dropout, self.act = nn.Dropout(dropout), nn.GELU()

    def forward(self, X: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        if X.size(0) != H.size(0):
            return torch.zeros(0, self.out_dim * self.heads, device=X.device) # Handle empty graph
        
        N, E = H.shape
        deg_e = H.sum(dim=0).clamp(min=1.0)
        E_feat = torch.matmul(H.t(), X) / deg_e.unsqueeze(-1)
        X_h = self.lin_node(X).view(N, self.heads, self.out_dim)
        E_h = self.lin_edge(E_feat).view(E, self.heads, self.out_dim)
        HX = torch.einsum("en,nhd->ehd", H.t(), X_h) / deg_e.view(E, 1, 1)
        M = HX + E_h
        alpha = torch.softmax(torch.einsum("ehd,hd->eh", M, self.attn), dim=0)
        alpha = self.dropout(alpha)
        out = torch.einsum("ne,eh,ehd->nhd", H, alpha, M).reshape(N, self.heads * self.out_dim)
        return self.act(out)

class HGATEncoder(nn.Module):
    def __init__(self, in_dim, hid_dim=256, out_dim=256, layers=2):
        super().__init__()
        mods = []
        heads = 2
        
        if layers == 1:
            if out_dim % heads != 0: raise ValueError(f"out_dim ({out_dim}) must be divisible by heads ({heads})")
            mods.append(HGATLayer(in_dim, out_dim // heads, heads=heads))
        else:
            mods.append(HGATLayer(in_dim, hid_dim, heads=heads))
            for _ in range(layers - 2):
                mods.append(HGATLayer(hid_dim * heads, hid_dim, heads=heads))
            if out_dim % heads != 0: raise ValueError(f"out_dim ({out_dim}) must be divisible by heads ({heads})")
            mods.append(HGATLayer(hid_dim * heads, out_dim // heads, heads=heads))
        self.layers = nn.ModuleList(mods)

    def forward(self, X, H):
        for layer in self.layers:
            X = layer(X, H)
        return X

# ============== NEW: SARG-CL Model for Text-Only Ablation ==============

class SARGCL_Text_Ablation(nn.Module):
    """
    A text-only ablation model that accurately mirrors the original's fusion logic.

    1.  Computes local (zT) and global (gT_clip) text features.
    2.  Fuses them into a 'zhybrid' vector using learned weights.
    3.  Concatenates 'zhybrid' and 'gT_clip' to form the final representation
        for the classifier, matching the original architecture's pattern.
    """
    def __init__(self, device, num_classes: int, clip_model_name="ViT-B/32", hgat_layers=2):
        super().__init__()
        self.device = device

        # Get CLIP embedding dimension
        with torch.no_grad():
            # A temporary dummy encoder to get the embedding dimension
            dummy_encoder = CLIPEncoders(clip_model_name, device="cpu")
            self.clip_dim = dummy_encoder.text_hidden
            del dummy_encoder

        # Text hypergraph encoder
        self.hgat_text = HGATEncoder(in_dim=self.clip_dim, hid_dim=self.clip_dim, out_dim=self.clip_dim, layers=hgat_layers)

        # Uncertainty MLP to generate 2 weights for the two text features
        self.uncert_mlp = nn.Sequential(
            nn.Linear(self.clip_dim, self.clip_dim // 2),
            nn.ReLU(),
            nn.Linear(self.clip_dim // 2, 2), # Outputs 2 weights (for zT and gT_clip)
            nn.Softplus()
        )

        # --- CORRECTED: Classifier for the final concatenated representation ---
        # The input is zhybrid (clip_dim) + gT_clip (clip_dim) = clip_dim * 2
        self.classifier = nn.Sequential(
            nn.Linear(self.clip_dim * 2, self.clip_dim), # Input dimension is now 2 * clip_dim
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.clip_dim, num_classes)
        )

    def build_incidence(self, num_nodes: int, hyperedges: List[List[int]]) -> torch.Tensor:
        """Constructs an incidence matrix from hyperedge data."""
        if num_nodes == 0:
            return torch.zeros(0, 0, device=self.device)
        num_edges = len(hyperedges)
        if num_edges == 0:
            return torch.ones(num_nodes, 1, device=self.device)

        H = torch.zeros(num_nodes, num_edges, device=self.device)
        for e_idx, nodes_in_edge in enumerate(hyperedges):
            for n_idx in nodes_in_edge:
                if n_idx < num_nodes:
                    H[n_idx, e_idx] = 1.0
        return H

    def forward(self, batch: Dict, **kwargs):
        """Forward pass using only text-based features with correct fusion logic."""
        labels = batch["label"].to(self.device)
        gT_clip = batch["gT_clip"].to(self.device)
        node_features_list = batch["node_features_list"]
        hyperedges_list = batch["hyperedges_list"]
        B = gT_clip.size(0)

        # --- 1. Process Text Hypergraph to get local summary zT ---
        zT_summaries = []
        for i in range(B):
            T_i = node_features_list[i].to(self.device)
            if T_i.size(0) == 0:
                zT_summ = torch.zeros(self.clip_dim, device=self.device)
            else:
                H_i = self.build_incidence(T_i.size(0), hyperedges_list[i])
                zTi_nodes = self.hgat_text(T_i, H_i)
                zT_summ = zTi_nodes.mean(dim=0)
            zT_summaries.append(zT_summ)
        zT = torch.stack(zT_summaries)

        # --- 2. Generate Weights and create the hybrid text vector ---
        alphas = self.uncert_mlp(zT) + 1e-3
        weights = alphas / alphas.sum(dim=-1, keepdim=True)
        zhybrid = weights[:, 0:1] * zT + weights[:, 1:2] * gT_clip

        # --- 3. CORRECTED: Form the final representation for the classifier ---
        # Concatenate the hybrid vector with the global text vector
        final_representation = torch.cat([zhybrid, gT_clip], dim=-1)

        # --- 4. Get Logits ---
        logits = self.classifier(final_representation)

        # --- 5. Calculate Loss ---
        losses = {}
        loss = F.cross_entropy(logits, labels)
        losses["classification"] = loss
        losses["total"] = loss

        return logits, final_representation, losses, {"weights": weights}

# ============== Evaluation and Training Loops (Unchanged) ==============

def evaluate_loop(model, loader: DataLoader, device, return_preds=False):
    model.eval()
    all_labels, all_preds, all_image_paths = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            logits, _, losses, _ = model(batch)
            total_loss += losses["total"].item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            all_labels.extend(batch["label"].cpu().numpy())
            all_preds.extend(preds)
            if return_preds:
                # For compatibility, just add dummy paths
                all_image_paths.extend([""] * len(batch["label"]))

    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)
    accuracy = accuracy_score(all_labels, all_preds)
    
    metrics = {
        "loss": total_loss / max(1, len(loader)),
        "accuracy": accuracy, "precision": precision,
        "recall": recall, "f1_score": f1
    }
    if return_preds:
        return metrics, all_preds, all_image_paths
    return metrics

def train_loop(model, train_loader: DataLoader, valid_loader: DataLoader, optimizer, device, epochs=5, grad_clip=1.0, model_save_path="best_model.pth"):
    best_valid_f1 = -1.0
    print("Starting training for text-only ablation model...")
    for ep in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs} [Training]")
        
        for i, batch in enumerate(progress_bar):
            optimizer.zero_grad()
            _, _, losses, _ = model(batch)
            loss = losses["total"]
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_train_loss += loss.item()
            progress_bar.set_postfix(loss=f"{total_train_loss / (i + 1):.4f}")

        avg_train_loss = total_train_loss / max(1, len(train_loader))
        valid_metrics = evaluate_loop(model, valid_loader, device)
        
        print(f"Epoch {ep}/{epochs} - Train Loss: {avg_train_loss:.4f} | "
              f"Valid Loss: {valid_metrics['loss']:.4f} | Valid Acc: {valid_metrics['accuracy']:.4f} | "
              f"Valid F1: {valid_metrics['f1_score']:.4f}")

        if valid_metrics['f1_score'] > best_valid_f1:
            best_valid_f1 = valid_metrics['f1_score']
            torch.save(model.state_dict(), model_save_path)
            print(f"-> New best model saved with F1-score: {best_valid_f1:.4f} on validation set.")
    
    print("Training finished.")

# ============== Model Analysis Functions (Adapted) ==============

def calculate_parameters(model):
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {num_params:,}")
    return num_params

def calculate_flops(model, loader, device):
    model.eval()
    sample_batch = next(iter(loader))
    
    try:
        # thop requires inputs to be a tuple or list
        macs, params = profile(model, inputs=(sample_batch,), verbose=False)
        flops = macs * 2
        print(f"FLOPs (G): {flops / 1e9:.2f} GFLOPs per batch")
        return flops
    except Exception as e:
        print(f"Could not calculate FLOPs automatically with `thop`: {e}")
        return -1

def calculate_inference_time(model, loader, device, num_batches=50):
    model.eval()
    total_time = 0
    # Warm-up GPU
    for i, batch in enumerate(loader):
        if i > 2: break
        with torch.no_grad():
           _ = model(batch)
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, total=num_batches, desc="Inference Time Test")):
            if i >= num_batches:
                break
            start_time = time.time()
            _ = model(batch)
            if device == 'cuda':
                torch.cuda.synchronize()
            end_time = time.time()
            total_time += (end_time - start_time)
    
    avg_time_per_batch = total_time / num_batches
    print(f"Average inference time per batch: {avg_time_per_batch * 1000:.2f} ms")
    return avg_time_per_batch

# ============== Demo / CLI ==============

def main():
    parser = argparse.ArgumentParser(description="Text-Only Ablation Study for SARG-CL model.")
    parser.add_argument("--train_csv", type=str, default="/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_train.tsv", help="Path to the training data CSV file.")
    parser.add_argument("--valid_csv", type=str, default="/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_dev.tsv", help="Path to the validation data CSV file.")
    parser.add_argument("--test_csv", type=str, default="/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_test.tsv", help="Path to the test data CSV file.")
    parser.add_argument("--output_dir", type=str, default="Ablations/TextOnly", help="Directory for logs and model.")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--remove_least_frequent", type=int, default=0, help="Number of least frequent classes to remove.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model_save_path = os.path.join(args.output_dir, "model.pth")
    clip_model_name = "ViT-B/32"

    # --- Load Data ---
    print("Loading data...")
    try:
        df_train = pd.read_csv(args.train_csv, sep='\t')
        df_valid = pd.read_csv(args.valid_csv, sep='\t')
        df_test = pd.read_csv(args.test_csv, sep='\t')
    except FileNotFoundError as e:
        print(f"Error: {e}. Make sure the data files are in the same directory or provide full paths.")
        return

    # --- Filter classes as in the original script ---
    class_counts = df_train["label"].value_counts()
    print("Original class distribution:\n", class_counts)
    labels_to_keep = class_counts.head(len(class_counts) - args.remove_least_frequent).index.tolist()
    print(f"\nKeeping classes: {labels_to_keep}")
    
    df_train = df_train[df_train["label"].isin(labels_to_keep)].copy()
    df_valid = df_valid[df_valid["label"].isin(labels_to_keep)].copy()
    df_test = df_test[df_test["label"].isin(labels_to_keep)].copy()

    unique_labels = sorted(df_train["label"].dropna().unique())
    label_map = {label: i for i, label in enumerate(unique_labels)}
    num_classes = len(label_map)

    for df in [df_train, df_valid, df_test]:
        df["label"] = df["label"].map(label_map)
        df.dropna(subset=["label", "tweet_text"], inplace=True)
        df["label"] = df["label"].astype(int)

    # --- Setup models for precomputation ---
    clip_encoder = CLIPEncoders(clip_model_name, device)
    text_extractor = TextNodeExtractor()

    # --- Create Datasets with Precomputed Features ---
    train_dataset = TextAblationDataset(df_train, clip_encoder, text_extractor, device)
    valid_dataset = TextAblationDataset(df_valid, clip_encoder, text_extractor, device)
    test_dataset = TextAblationDataset(df_test, clip_encoder, text_extractor, device)

    # --- Create DataLoaders with the new collate function ---
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn_text_ablation, num_workers=2, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn_text_ablation, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn_text_ablation, num_workers=2, pin_memory=True)

    # --- Initialize and Train the Ablation Model ---
    model = SARGCL_Text_Ablation(device=device, num_classes=num_classes, clip_model_name=clip_model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_loop(
        model, train_loader, valid_loader, optimizer, device,
        epochs=args.epochs,
        model_save_path=model_save_path
    )

    # --- Final Evaluation and Analysis ---
    print("\n" + "="*30)
    print("Loading best model for final evaluation...")
    
    best_model = SARGCL_Text_Ablation(device=device, num_classes=num_classes, clip_model_name=clip_model_name).to(device)
    try:
        best_model.load_state_dict(torch.load(model_save_path))
    except FileNotFoundError:
        print(f"Error: Best model not found at {model_save_path}. Skipping final evaluation.")
        return
        
    print("\n--- Model Analysis ---")
    calculate_parameters(best_model)
    calculate_flops(best_model, test_loader, device)
    calculate_inference_time(best_model, test_loader, device)
    
    print("\n--- Final Test Set Evaluation ---")
    test_metrics = evaluate_loop(best_model, test_loader, device)
    print("Final Test Metrics:")
    for key, value in test_metrics.items():
        print(f"  - Test {key.replace('_', ' ').title()}: {value:.4f}")
    print("="*30 + "\n")

if __name__ == "__main__":
    main()
