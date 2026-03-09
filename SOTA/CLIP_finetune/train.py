import os
import math
import json
import random
import argparse
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.ops import box_convert
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from PIL import Image

# Transformers and CLIP
from transformers import BlipForConditionalGeneration, BlipProcessor
import clip

# spaCy for dependency parsing
# import spacy # This is not used in the provided code, can be commented out

# --- NEW: Added for metrics calculation ---
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
from thop import profile # For FLOPs calculation

from torchvision import transforms
# from torch.cuda.amp import GradScaler, autocast


# ============== Utilities ==============

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def exists(x):
    return x is not None

def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return torch.matmul(a, b.transpose(-1, -2))

# ============== SARGCL Model Implementation ==============

class SARGCL(nn.Module):
    """
    UPDATED SARGCL Implementation with NaN checks and float32 casting.
    """
    def __init__(self, device, num_classes, clip_model_name="ViT-B/32"):
        super().__init__()
        self.device = device
        
        # Load the pretrained CLIP model
        self.clip, _ = clip.load(clip_model_name, device=self.device)
        
        clip_feature_dim = self.clip.text_projection.shape[1]
        fused_dim = clip_feature_dim * 2
        
        self.classification_head = nn.Linear(fused_dim, num_classes)

    def forward(self, batch, lambda_hc_cl=0.1, lambda_ot=0.1):
        image_input = batch["pixel_values"].to(self.device)
        text_input = batch["input_ids"].to(self.device)
        labels = batch["label"].to(self.device)

        # --- FIX & DEBUG STEP 1: Encode and ensure float32 precision ---
        # Explicitly cast to .float() to prevent float16/mixed-precision issues.
        image_features = self.clip.encode_image(image_input).float()
        text_features = self.clip.encode_text(text_input).float()

        # --- DEBUG STEP 2: Check for NaNs after encoding ---
        if torch.isnan(image_features).any() or torch.isinf(image_features).any():
            print("NaN or Inf detected in image features!")
        if torch.isnan(text_features).any() or torch.isinf(text_features).any():
            print("NaN or Inf detected in text features!")
            
        # Concatenate features
        fused_features = torch.cat((image_features, text_features), dim=1)
        
        # Get classification logits
        logits = self.classification_head(fused_features)

        # --- DEBUG STEP 3: Check for NaNs in logits ---
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            print("NaN or Inf detected in logits!")

        # --- Loss Calculation ---
        losses = {}
        
        # Standard Classification Loss
        # Check for valid labels to prevent errors in loss calculation
        if labels.min() < 0 or labels.max() >= logits.shape[1]:
            print(f"Error: Invalid labels detected. Range: [{labels.min()}, {labels.max()}]. Num classes: {logits.shape[1]}")
            classification_loss = torch.tensor(0.0, device=self.device) # Avoid crash
        else:
            classification_loss = F.cross_entropy(logits, labels)

        # --- DEBUG STEP 4: Check for NaN in loss ---
        if torch.isnan(classification_loss).any() or torch.isinf(classification_loss).any():
            print("NaN or Inf detected in classification loss!")
            
        losses["classification"] = classification_loss
        
        # Placeholders for other losses from your framework
        hc_cl_loss = torch.tensor(0.0, device=self.device) 
        ot_loss = torch.tensor(0.0, device=self.device)
        losses["hc_cl_loss"] = hc_cl_loss
        losses["ot"] = ot_loss
        
        total_loss = classification_loss + lambda_hc_cl * hc_cl_loss + lambda_ot * ot_loss
        losses["total"] = total_loss
        
        other_outputs = {}
        
        return logits, fused_features, losses, other_outputs


# ============== Dataset ==============

class DisasterDataset(Dataset):
    def __init__(self, df, clip_preprocess, max_len=77): # CLIP's context length is 77
        self.df = df.reset_index(drop=True)
        self.clip_preprocess = clip_preprocess
        self.max_len = max_len
        # Make sure this path is correct for your environment
        self.image_base_path = "CrisisMMD_v2.0"

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        relative_img_path = row["image"]
        if relative_img_path.startswith('/'):
            relative_img_path = relative_img_path[1:]
        img_path = os.path.join(self.image_base_path, relative_img_path)
        
        text = row["tweet_text"]
        label = int(row["label"])

        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, IOError):
            # Create a black image if the original is not found
            image = Image.new("RGB", (224, 224), (0, 0, 0))

        # Process image and text for CLIP
        image_input = self.clip_preprocess(image)
        text_input = clip.tokenize([text], truncate=True).squeeze(0)

        item = {
            "pixel_values": image_input,
            "input_ids": text_input,
            "raw_image": image,
            "raw_text": text,
            "label": torch.tensor(label, dtype=torch.long),
            "image_path": img_path
        }
        return item

def collate_fn(batch):
    keys = ["pixel_values", "input_ids", "label"]
    out = {k: torch.stack([b[k] for b in batch], dim=0) for k in keys}
    out["raw_images"] = [b["raw_image"] for b in batch]
    out["raw_texts"] = [b["raw_text"] for b in batch]
    out["image_paths"] = [b["image_path"] for b in batch]
    return out

# ============== Training & Evaluation Loops ==============

def evaluate_loop(model: SARGCL, loader: DataLoader, device, return_preds=False):
    model.eval()
    all_labels, all_preds, all_image_paths = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            # --- NO autocast ---
            logits, _, losses, _ = model(batch)

            if "classification" in losses:
                total_loss += losses["classification"].item()
                
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            all_labels.extend(batch["label"].cpu().numpy())
            all_preds.extend(preds)
            if return_preds:
                all_image_paths.extend(batch["image_paths"])

    # ... (rest of the function is the same) ...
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



from torch.cuda.amp import GradScaler
from torch.amp import autocast
def train_loop(model: SARGCL, train_loader: DataLoader, valid_loader: DataLoader, optimizer, device, epochs=5,
               lambda_hc_cl=0.1, lambda_ot=0.1, grad_clip=1.0, model_save_path="best_model.pth"):
    best_valid_f1 = -1.0
    print("Starting training in full float32 precision for stability...")
    
    for ep in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs} [Training]")
        
        for i, batch in enumerate(progress_bar):
            optimizer.zero_grad(set_to_none=True)
            
            # --- NO autocast context manager ---
            _, _, losses, _ = model(batch, lambda_hc_cl=lambda_hc_cl, lambda_ot=lambda_ot)
            loss = losses["total"]

            if torch.isnan(loss):
                print(f"NaN loss detected at batch {i}. Something is still unstable. Consider reducing learning rate further.")
                continue

            # --- NO GradScaler ---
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




# ============== Model Analysis Functions ==============

def save_test_predictions(model, loader, device, output_dir, label_map_inv):
    """Saves test set predictions to a CSV file."""
    print("Generating and saving test predictions...")
    _, preds, image_paths = evaluate_loop(model, loader, device, return_preds=True)
    
    results_df = pd.DataFrame({
        'image_path': image_paths,
        'predicted_label_id': preds
    })
    results_df['predicted_label'] = results_df['predicted_label_id'].map(label_map_inv)
    
    output_path = os.path.join(output_dir, "test_predictions.csv")
    results_df.to_csv(output_path, index=False)
    print(f"Test predictions saved to: {output_path}")

def calculate_parameters(model):
    """Calculates the number of trainable parameters in the model."""
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {num_params:,}")
    return num_params

def calculate_flops(model, loader, device):
    """Calculates the FLOPs of the model for a sample batch."""
    model.eval()
    sample_batch = next(iter(loader))
    
    # Move sample batch to device for profiling
    sample_batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in sample_batch.items()}
    
    try:
        # thop expects a tuple of inputs
        macs, params = profile(model, inputs=(sample_batch,), verbose=False)
        flops = macs * 2
        print(f"FLOPs (G): {flops / 1e9:.2f} GFLOPs")
        return flops
    except Exception as e:
        print(f"Could not calculate FLOPs automatically with `thop`: {e}")
        print("This can happen with complex models. Consider a manual FLOPs estimation if needed.")
        return -1

def calculate_inference_time(model, loader, device, num_batches=50):
    """Measures the average inference time per batch."""
    print(f"Measuring inference time over {num_batches} batches...")
    model.eval()
    total_time = 0
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, total=num_batches, desc="Inference Time Test")):
            if i >= num_batches:
                break
            
            # Move batch to device for inference
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            start_time = time.time()
            _ = model(batch)
            if device == 'cuda':
                torch.cuda.synchronize() # Wait for GPU operations to complete
            end_time = time.time()
            total_time += (end_time - start_time)
    
    avg_time_per_batch = total_time / num_batches
    print(f"Average inference time per batch: {avg_time_per_batch * 1000:.2f} ms")
    return avg_time_per_batch

# ============== Demo / CLI ==============

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the SARG-CL model with CLIP.")
    parser.add_argument("--train_csv", type=str, default="/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_train.tsv", help="Path to the training data CSV file.")
    parser.add_argument("--valid_csv", type=str, default="/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_dev.tsv", help="Path to the validation data CSV file.")
    parser.add_argument("--test_csv", type=str, default="/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_test.tsv", help="Path to the test data CSV file.")
    parser.add_argument("--output_dir", type=str, default="SOTA/CLIP_finetune", help="Directory to save predictions and logs.")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-7)
    parser.add_argument("--lambda_hc_cl", type=float, default=0.1, help="Weight for the Hierarchical Contrastive Loss.")
    parser.add_argument("--lambda_ot", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_save_path", type=str, default="SOTA/CLIP_finetune/model.pth")
    parser.add_argument("--remove_least_frequent", type=int, default=0, help="Number of least frequent classes to remove from the dataset.")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = "cuda:3" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("Loading data...")
    try:
        df_train = pd.read_csv(args.train_csv, sep='\t')
        df_valid = pd.read_csv(args.valid_csv, sep='\t')
        df_test = pd.read_csv(args.test_csv, sep='\t')
    except FileNotFoundError as e:
        print(f"Error loading data: {e}. Please check your CSV paths.")
        return

    print("\n" + "="*30)
    print("--- Class Filtering Step ---")
    class_counts = df_train["label"].value_counts()
    print("Original class distribution in training data:")
    print(class_counts)
    
    labels_to_keep = class_counts.index.tolist()
    if args.remove_least_frequent > 0 and args.remove_least_frequent < len(class_counts):
        labels_to_remove = class_counts.tail(args.remove_least_frequent).index.tolist()
        print(f"\nRemoving the {args.remove_least_frequent} least frequent classes: {labels_to_remove}")
        
        num_to_keep = len(class_counts) - args.remove_least_frequent
        labels_to_keep = class_counts.head(num_to_keep).index.tolist()
    
    print(f"Classes being kept for training and evaluation: {labels_to_keep}")

    df_train = df_train[df_train["label"].isin(labels_to_keep)].copy()
    df_valid = df_valid[df_valid["label"].isin(labels_to_keep)].copy()
    df_test = df_test[df_test["label"].isin(labels_to_keep)].copy()

    print(f"\nTraining samples after filtering: {len(df_train)}")
    print(f"Validation samples after filtering: {len(df_valid)}")
    print(f"Test samples after filtering: {len(df_test)}")
    print("="*30 + "\n")

    unique_labels = sorted(df_train["label"].dropna().unique())
    label_map = {label: i for i, label in enumerate(unique_labels)}
    label_map_inv = {i: label for label, i in label_map.items()}
    num_classes = len(label_map)
    print(f"Proceeding with {num_classes} classes: {list(label_map.keys())}")

    clip_model_name = "ViT-B/32"
    _, clip_preprocess = clip.load(clip_model_name, device='cpu') # Load preprocess on CPU

    for df in [df_train, df_valid, df_test]:
        df["label"] = df["label"].map(label_map)
        df.dropna(subset=["label"], inplace=True)
        df["label"] = pd.to_numeric(df["label"], errors='coerce').astype('Int64')
        df.dropna(subset=["label"], inplace=True)

    train_dataset = DisasterDataset(df_train, clip_preprocess=clip_preprocess)
    valid_dataset = DisasterDataset(df_valid, clip_preprocess=clip_preprocess)
    test_dataset = DisasterDataset(df_test, clip_preprocess=clip_preprocess)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)

    model = SARGCL(device=device, num_classes=num_classes, clip_model_name=clip_model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_loop(
        model, train_loader, valid_loader, optimizer, device,
        epochs=args.epochs,
        lambda_hc_cl=args.lambda_hc_cl,
        lambda_ot=args.lambda_ot,
        model_save_path=args.model_save_path
    )

    print("\n" + "="*30)
    print("Loading best model for final evaluation...")
    
    best_model = SARGCL(device=device, num_classes=num_classes, clip_model_name=clip_model_name).to(device)
    try:
        best_model.load_state_dict(torch.load(args.model_save_path, map_location=device))
    except FileNotFoundError:
        print(f"Error: Best model not found at {args.model_save_path}. Skipping final evaluation.")
        return
    
    print("\n--- Model Analysis ---")
    calculate_parameters(best_model)
    calculate_flops(best_model, test_loader, device)
    calculate_inference_time(best_model, test_loader, device)
    
    print("\n--- Final Test Set Evaluation ---")
    test_metrics = evaluate_loop(best_model, test_loader, device)
    print("Final Test Metrics:")
    print(f"  - Test Loss: {test_metrics['loss']:.4f}")
    print(f"  - Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  - Test Precision: {test_metrics['precision']:.4f}")
    print(f"  - Test Recall: {test_metrics['recall']:.4f}")
    print(f"  - Test F1-Score: {test_metrics['f1_score']:.4f}")

    save_test_predictions(best_model, test_loader, device, args.output_dir, label_map_inv)
    
    print("="*30 + "\n")

if __name__ == "__main__":
    # To run this script, you would use a command like:
    # python your_script_name.py --train_csv path/to/train.tsv --valid_csv path/to/valid.tsv --test_csv path/to/test.tsv
    main()

