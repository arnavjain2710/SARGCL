import os
import math
import json
import random
import argparse
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
import time
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# --- NEW: Imports for Paper-Specific Models ---
import timm
from transformers import BertModel, BertTokenizer

# --- Original imports for metrics and utilities ---
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
from thop import profile  # For FLOPs calculation
from torchvision import transforms

from sklearn.model_selection import train_test_split

# ============== Utilities ==============

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def exists(x):
    return x is not None

# ============== DMCC Model (as per the paper) ==============

class DMCC(nn.Module):
    """
    An accurate implementation of the Deep Multimodal Crisis Categorization (DMCC) 
    framework from the paper "Categorizing Crises From Social Media Feeds via 
    Multimodal Channel Attention".
    
    This implementation uses the specified encoders: EfficientNetV2 for images and 
    BERT for text.
    """
    def __init__(self, device, num_classes, 
                 image_model_name="tf_efficientnetv2_s_in21k", 
                 text_model_name="bert-base-uncased",
                 fusion_dim=1000, fusion_reduction=2): # Using reduction=2 as in SE-Net
        super().__init__()
        self.device = device
        self.num_classes = num_classes
        self.fusion_dim = fusion_dim

        # 1. Load Image Encoder (EfficientNetV2)
        # The paper fine-tunes the encoders, so requires_grad remains True.
        print(f"Loading Image Encoder: {image_model_name}")
        self.image_encoder = timm.create_model(image_model_name, pretrained=True, num_classes=1000)
        image_encoder_output_dim = 1000 # Using the 1000-dim logits as per the paper's description
        
        # 2. Load Text Encoder (BERT)
        print(f"Loading Text Encoder: {text_model_name}")
        self.text_encoder = BertModel.from_pretrained(text_model_name)
        text_encoder_output_dim = self.text_encoder.config.hidden_size # 768 for bert-base-uncased

        # 3. Feature Projection Layers
        # Projects visual and textual features to a common fusion dimension.
        self.visual_projection = nn.Sequential(
            nn.Linear(image_encoder_output_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU()
        )
        self.text_projection = nn.Sequential(
            nn.Linear(text_encoder_output_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU()
        )

        # 4. Multimodal Channel Attention (MCA) Block
        num_modalities = 2
        self.mca_block = nn.Sequential(
            nn.Linear(num_modalities, num_modalities // fusion_reduction),
            nn.ReLU(),
            nn.Linear(num_modalities // fusion_reduction, num_modalities),
            nn.Sigmoid()
        )

        # 5. Classifiers for each pathway
        self.classifier_v = nn.Linear(image_encoder_output_dim, num_classes)
        self.classifier_t = nn.Linear(text_encoder_output_dim, num_classes)
        self.classifier_mca = nn.Linear(fusion_dim * num_modalities, num_classes)

    def forward(self, batch, **kwargs):
        pixel_values = batch["pixel_values"].to(self.device)
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["label"].to(self.device)
        
        # --- Feature Extraction (with fine-tuning enabled) ---
        image_features = self.image_encoder(pixel_values)
        
        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Use the [CLS] token embedding for sentence representation
        text_features = text_outputs.last_hidden_state[:, 0, :]

        # --- Pathway 1: Visual-Only ---
        y_v = self.classifier_v(image_features)

        # --- Pathway 2: Text-Only ---
        y_t = self.classifier_t(text_features)
        
        # --- Pathway 3: MCA Fusion ---
        v_proj = self.visual_projection(image_features)
        t_proj = self.text_projection(text_features)

        fused_features = torch.stack([v_proj, t_proj], dim=1) # Shape: (B, 2, fusion_dim)

        squeezed = fused_features.mean(dim=2) # Shape: (B, 2)
        channel_weights = self.mca_block(squeezed) # Shape: (B, 2)
        fused_attended = fused_features * channel_weights.unsqueeze(2)
        
        batch_size = fused_attended.size(0)
        fused_attended_flat = fused_attended.view(batch_size, -1) # Shape: (B, 2 * fusion_dim)
        
        y_mca = self.classifier_mca(fused_attended_flat)
        
        # --- Score-Level Fusion (as per paper Eq. 9) ---
        final_logits = y_v + y_t + y_mca
        
        # --- Loss Calculation ---
        classification_loss = F.cross_entropy(final_logits, labels)
        
        losses = {
            "classification": classification_loss,
            "total": classification_loss
        }

        embeddings = {
            "visual": image_features,
            "textual": text_features,
            "fused_attended": fused_attended_flat
        }

        return final_logits, embeddings, losses, {}

# ============== Dataset ==============

class DisasterDataset(Dataset):
    def __init__(self, df, tokenizer, transform, max_len=77):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_len = max_len
        self.image_base_path = ""

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        relative_img_path = row["image_path"]
        if relative_img_path.startswith('/'):
            relative_img_path = relative_img_path[1:]
        img_path = os.path.join(self.image_base_path, relative_img_path)
        
        text = row["text"]
        label = int(row["label"])

        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, IOError):
            image = Image.new("RGB", (224, 224), (0, 0, 0))

        # Process image with standard transforms
        image_input = self.transform(image)
        
        # Process text with BERT tokenizer
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_token_type_ids=False,
            return_attention_mask=True,
            return_tensors='pt',
        )

        item = {
            "pixel_values": image_input,
            "input_ids": encoding['input_ids'].flatten(),
            "attention_mask": encoding['attention_mask'].flatten(),
            "raw_image": image,
            "raw_text": text,
            "label": torch.tensor(label, dtype=torch.long),
            "image_path": img_path
        }
        return item

def collate_fn(batch):
    keys = ["pixel_values", "input_ids", "attention_mask", "label"]
    out = {k: torch.stack([b[k] for b in batch], dim=0) for k in keys}
    out["raw_images"] = [b["raw_image"] for b in batch]
    out["raw_texts"] = [b["raw_text"] for b in batch]
    out["image_paths"] = [b["image_path"] for b in batch]
    return out

# ============== Evaluation and Training Loops (Largely Unchanged) ==============

def evaluate_loop(model: DMCC, loader: DataLoader, device, return_preds=False):
    model.eval()
    all_labels, all_preds, all_image_paths = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            labels = batch["label"]
            logits, _, losses, _ = model(batch)
            if "classification" in losses:
                total_loss += losses["classification"].item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds)
            if return_preds:
                all_image_paths.extend(batch["image_paths"])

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

def train_loop(model: DMCC, train_loader: DataLoader, valid_loader: DataLoader, optimizer, device, epochs=5,
               grad_clip=1.0, model_save_path="best_model.pth", **kwargs):
    best_valid_f1 = -1.0
    print("Starting training...")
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

# ============== Model Analysis Functions (Largely Unchanged) ==============

def save_test_predictions(model, loader, device, output_dir, label_map_inv):
    print("Generating and saving test predictions...")
    _, preds, image_paths = evaluate_loop(model, loader, device, return_preds=True)
    
    results_df = pd.DataFrame({
        'image_path': image_paths,
        'predicted_label_id': preds
    })
    results_df['predicted_label'] = results_df['predicted_label_id'].map(label_map_inv)
    
    output_path = os.path.join(output_dir, "tsedq_test_predictions_multi.csv")
    results_df.to_csv(output_path, index=False)
    print(f"Test predictions saved to: {output_path}")

def calculate_parameters(model):
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {num_params:,}")
    return num_params

def calculate_flops(model, loader, device):
    print("Calculating FLOPs...")
    model_copy = copy.deepcopy(model).to('cpu').float()
    model_copy.eval()

    sample_batch = next(iter(loader))
    sample_batch_cpu = {k: v.to('cpu') if isinstance(v, torch.Tensor) else v for k, v in sample_batch.items()}
    sample_batch_cpu["pixel_values"] = sample_batch_cpu["pixel_values"].float()
    
    try:
        macs, params = profile(model_copy, inputs=(sample_batch_cpu,), verbose=False)
        flops = macs * 2
        print(f"FLOPs (G): {flops / 1e9:.2f} GFLOPs")
        return flops
    except Exception as e:
        print(f"Could not calculate FLOPs automatically with `thop`: {e}")
        return -1

def calculate_inference_time(model, loader, device, num_batches=50):
    print(f"Measuring inference time over {num_batches} batches...")
    model.eval()
    total_time = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= 5: break
            _ = model(batch)
            if 'cuda' in str(device): torch.cuda.synchronize()

    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, total=num_batches, desc="Inference Time Test")):
            if i >= num_batches: break
            start_time = time.time()
            _ = model(batch)
            if 'cuda' in str(device): torch.cuda.synchronize()
            end_time = time.time()
            total_time += (end_time - start_time)
    
    avg_time_per_batch = total_time / num_batches
    print(f"Average inference time per batch: {avg_time_per_batch * 1000:.2f} ms")
    return avg_time_per_batch

# ============== Demo / CLI (Updated for new models) ==============

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the DMCC model.")
    parser.add_argument("--data_csv", type=str, default="TSEqD_dataset.csv", help="Path to the single dataset CSV file.")
    parser.add_argument("--image_root_dir", type=str, default="", help="The absolute path to the root directory containing the images.")
    parser.add_argument("--output_dir", type=str, default="SOTA/DMCC")

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_save_path", type=str, default="SOTA/DMCC/tsedq_model_multi.pth")
    parser.add_argument("--remove_least_frequent", type=int, default=3, help="Number of least frequent classes to remove from the dataset.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    set_seed(args.seed)
    device = "cuda:2" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # label_map = {"not_informative": 0, "informative": 1}
    # label_map_inv = {v: k for k, v in label_map.items()}
    # num_classes = len(label_map)

    # --- Setup Tokenizer and Image Transforms ---
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    image_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print(f"Loading data from {args.data_csv}...")
    try:
        df = pd.read_csv(args.data_csv)
    except FileNotFoundError as e:
        print(f"Error loading data: {e}. Please check the path.")
        return

    # --- Step 2: Perform Stratified 80/10/10 Split ---
    print("\n" + "="*30)
    print("--- Performing 80/10/10 Stratified Split ---")
    df['label'] = df['text_info_type']
    df_train, df_temp = train_test_split(df, test_size=0.2, random_state=args.seed, stratify=df['label'])
    df_valid, df_test = train_test_split(df_temp, test_size=0.5, random_state=args.seed, stratify=df_temp['label'])
    
    print(f"Total initial samples: {len(df)}")
    print(f"  - Initial training set size:   {len(df_train)}")
    print(f"  - Initial validation set size: {len(df_valid)}")
    print(f"  - Initial test set size:       {len(df_test)}")
    print("="*30 + "\n")

    # --- Step 3: Analyze and Remove Least Frequent Classes (Imbalance Handling) ---
    print("\n" + "="*30)
    print("--- Class Imbalance Filtering Step ---")
    
    class_counts = df_train["label"].value_counts()
    print("Original class distribution in the new training set:")
    print(class_counts)
    
    labels_to_keep = class_counts.index.tolist()
    if args.remove_least_frequent > 0 and args.remove_least_frequent < len(class_counts):
        labels_to_remove = class_counts.tail(args.remove_least_frequent).index.tolist()
        num_to_keep = len(class_counts) - args.remove_least_frequent
        labels_to_keep = class_counts.head(num_to_keep).index.tolist()
        
        print(f"\nRemoving the {args.remove_least_frequent} least frequent classes: {labels_to_remove}")
        print(f"Classes being kept for training and evaluation: {labels_to_keep}")

        # Filter all three dataframes based on the labels to keep
        df_train = df_train[df_train["label"].isin(labels_to_keep)].copy()
        df_valid = df_valid[df_valid["label"].isin(labels_to_keep)].copy()
        df_test = df_test[df_test["label"].isin(labels_to_keep)].copy()
    
    print(f"\nTraining samples after filtering: {len(df_train)}")
    print(f"Validation samples after filtering: {len(df_valid)}")
    print(f"Test samples after filtering: {len(df_test)}")
    print("="*30 + "\n")

    # --- Step 4: Final Data Preparation ---
    # Clean image paths
    path_to_remove = "/home/crisis1/Crisis_Data/Crisis_final_data/3.TSE_dataset/"
    for d in [df_train, df_valid, df_test]:
        if "image_path" in d.columns:
            d.loc[:, "image_path"] = d["image_path"].str.replace(path_to_remove, "", regex=False)

    # Re-map remaining labels to be contiguous (0, 1, 2, ...)
    unique_labels = sorted(df_train["label"].dropna().unique())
    label_map = {label: i for i, label in enumerate(unique_labels)}
    label_map_inv = {i: label for label, i in label_map.items()}
    num_classes = len(label_map)
    print(f"Proceeding with {num_classes} classes. Original labels kept: {unique_labels}")

    for d in [df_train, df_valid, df_test]:
        d.loc[:, "label"] = d["label"].map(label_map)
        d.dropna(subset=["label"], inplace=True)
        d.loc[:, "label"] = pd.to_numeric(d["label"]).astype('Int64')

    train_dataset = DisasterDataset(df_train, tokenizer=tokenizer, transform=image_transform)
    valid_dataset = DisasterDataset(df_valid, tokenizer=tokenizer, transform=image_transform)
    test_dataset = DisasterDataset(df_test, tokenizer=tokenizer, transform=image_transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)

    model = DMCC(device=device, num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_loop(
        model, train_loader, valid_loader, optimizer, device,
        epochs=args.epochs, model_save_path=args.model_save_path
    )

    print("\n" + "="*30)
    print("Loading best model for final evaluation and analysis...")
    
    best_model = DMCC(device=device, num_classes=num_classes).to(device)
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
    main()
