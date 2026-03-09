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
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
from thop import profile  # For FLOPs calculation

# --- CORRECTED: Use transformers for RoBERTa and ViT ---
from transformers import AutoTokenizer, RobertaModel, ViTModel, ViTImageProcessor

import copy

from sklearn.model_selection import train_test_split


# ============== Utilities ==============

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ============== Paper Implementation: Shetty et al. (2024) Model ==============

# class ShettyEtAlModel(nn.Module):
#     """
#     Corrected implementation of the multimodal fusion architecture from the paper:
#     "Disaster assessment from social media using multimodal deep learning" (Shetty et al., 2024).
#     """
#     def __init__(self, device: str, num_classes: int, text_model_name: str = "roberta-base", vision_model_name: str = "google/vit-base-patch16-224"):
#         super().__init__()
#         self.device = device
#         self.num_classes = num_classes

#         # --- CORRECTED: Load RoBERTa for text and ViT for images as per the paper ---
#         self.text_encoder = RobertaModel.from_pretrained(text_model_name).to(device)
#         self.vision_encoder = ViTModel.from_pretrained(vision_model_name).to(device)

#         # Freeze the feature extractors
#         for param in self.text_encoder.parameters():
#             param.requires_grad = False
#         for param in self.vision_encoder.parameters():
#             param.requires_grad = False
            
#         self.text_encoder.eval()
#         self.vision_encoder.eval()

#         # --- CORRECTED: Feature dimensions from RoBERTa-base and ViT-base are both 768 ---
#         text_dim = self.text_encoder.config.hidden_size  # 768
#         vision_dim = self.vision_encoder.config.hidden_size # 768
        
#         d_model = 128
#         nhead = 8

#         # --- CORRECTED: Projection layers to map features to d_model ---
#         self.text_projection = nn.Linear(text_dim, d_model)
#         self.image_projection = nn.Linear(vision_dim, d_model)

#         # Cross-modal attention layers
#         self.text_cross_attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, batch_first=True)
#         self.image_cross_attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, batch_first=True)

#         # Self-attention Transformer Encoder for fused features
#         self.transformer_encoder = nn.TransformerEncoderLayer(
#             d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, batch_first=True
#         )

#         # Classifier head
#         self.classifier = nn.Sequential(
#             nn.LayerNorm(d_model * 4),
#             nn.Linear(d_model * 4, d_model * 2),
#             nn.GELU(),
#             nn.Linear(d_model * 2, num_classes)
#         )
        
#         self.loss_fn = nn.CrossEntropyLoss()

#     def forward(self, batch: Dict[str, Any], **kwargs):
#         input_ids = batch["input_ids"].to(self.device)
#         attention_mask = batch["attention_mask"].to(self.device)
#         pixel_values = batch["pixel_values"].to(self.device)
#         labels = batch["label"].to(self.device)

#         # --- CORRECTED: Feature extraction using RoBERTa and ViT ---
#         # Set to eval mode for frozen encoders
#         self.text_encoder.eval()
#         self.vision_encoder.eval()

#         with torch.no_grad():
#             text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
#             vision_outputs = self.vision_encoder(pixel_values=pixel_values)
        
#         # ht: text feature sequence, hi: image feature sequence
#         ht = text_outputs.last_hidden_state
#         hi = vision_outputs.last_hidden_state

#         # Project features to common dimension d_model
#         ht_proj = self.text_projection(ht)
#         hi_proj = self.image_projection(hi)

#         # --- Multimodal Fusion as per paper's concept ---
#         # Get pooled features ([CLS] token) for query
#         ht_pooled = ht_proj[:, 0, :]
#         hi_pooled = hi_proj[:, 0, :]

#         # Cross-Attention: Text queries Image
#         q_text = ht_pooled.unsqueeze(1)
#         ht_cross, _ = self.text_cross_attention(query=q_text, key=hi_proj, value=hi_proj)
#         ht_cross_pooled = ht_cross.squeeze(1)

#         # Cross-Attention: Image queries Text
#         q_image = hi_pooled.unsqueeze(1)
#         hi_cross, _ = self.image_cross_attention(query=q_image, key=ht_proj, value=ht_proj)
#         hi_cross_pooled = hi_cross.squeeze(1)
        
#         # --- Multimodal Association ---
#         # Stack the four resulting feature vectors as per the paper's methodology
#         Xm = torch.stack([ht_pooled, hi_pooled, ht_cross_pooled, hi_cross_pooled], dim=1)
#         X_att = self.transformer_encoder(Xm)

#         # Flatten for classification
#         X_classify = X_att.flatten(start_dim=1)
#         logits = self.classifier(X_classify)

#         # Calculate loss
#         classification_loss = self.loss_fn(logits, labels)
        
#         losses = {
#             "classification": classification_loss,
#             "total": classification_loss,
#         }
        
#         return logits, X_classify, losses, None

import torch
import torch.nn as nn
from transformers import RobertaModel, ViTModel
from typing import Dict, Any

class ShettyEtAlModel(nn.Module):
    """
    A corrected implementation of the Shetty et al. (2024) paper, interpreting
    the Es encoder as a multimodal fusion mechanism.
    """
    def __init__(self, device: str, num_classes: int, text_model_name: str = "roberta-base", vision_model_name: str = "google/vit-base-patch16-224"):
        super().__init__()
        self.device = device
        self.num_classes = num_classes

        # --- Base Feature Extractors (Outputs h_t, h_i) ---
        self.text_encoder = RobertaModel.from_pretrained(text_model_name).to(device)
        self.vision_encoder = ViTModel.from_pretrained(vision_model_name).to(device)

        for param in self.text_encoder.parameters():
            param.requires_grad = False
        for param in self.vision_encoder.parameters():
            param.requires_grad = False
        self.text_encoder.eval()
        self.vision_encoder.eval()

        text_dim = self.text_encoder.config.hidden_size  # 768
        vision_dim = self.vision_encoder.config.hidden_size # 768
        d_model = 128
        nhead = 8

        # --- Equation (3) & (5): Encoders Et and Ei ---
        # Projects unimodal features to a common dimension d_model.
        self.Et = nn.Sequential(nn.Linear(text_dim, d_model), nn.Tanh())
        self.Ei = nn.Sequential(nn.Linear(vision_dim, d_model), nn.Tanh())
        
        # --- Equation (7): Encoder Es, implemented as a Fusion Block ---
        # Description: Es(s) = tanh(Linear(s))
        # Here, s is the concatenation of ¯h_t and ¯h_i.
        # Input dim: d_model * 2 (from concatenation)
        # Output dim: d_model * 2 (to be split into two amplified vectors)
        self.Es = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.Tanh()
        )
        
        # --- Equation (11): Self-Attention Layer ---
        # This layer takes the stacked feature set Xm and finds internal correlations.
        self.self_attention_layer = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, batch_first=True)

        # --- Equation (13): Decoder D (Classifier) ---
        # D(x) = Linear(tanh(Linear(x)))
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model * 4),      # Input is flattened X_att
            nn.Linear(d_model * 4, d_model),
            nn.Tanh(),
            nn.Linear(d_model, num_classes)
        )
        
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, batch: Dict[str, Any], **kwargs):
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        pixel_values = batch["pixel_values"].to(self.device)
        labels = batch["label"].to(self.device)

        # 1. Get initial features h_t and h_i
        with torch.no_grad():
            text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
            vision_outputs = self.vision_encoder(pixel_values=pixel_values)
        
        # Pool features from [CLS] token
        ht_pooled = text_outputs.last_hidden_state[:, 0, :]
        hi_pooled = vision_outputs.last_hidden_state[:, 0, :]
        
        # 2. Apply unimodal encoders Et and Ei to get ¯h_t and ¯h_i
        ht_bar = self.Et(ht_pooled)
        hi_bar = self.Ei(hi_pooled)

        # 3. Fuse ht_bar and hi_bar using the Es fusion block
        # This implements your interpretation of Eq. (8): Es({¯h_t, ¯h_i})
        # Concatenate the two vectors along the feature dimension
        fused_input = torch.cat([ht_bar, hi_bar], dim=1) # Shape: (batch, d_model * 2)
        
        # Pass the fused vector through the Es encoder
        amplified_features = self.Es(fused_input) # Shape: (batch, d_model * 2)
        
        # Split the amplified output back into two separate vectors
        ht_bar_fused, hi_bar_fused = torch.chunk(amplified_features, chunks=2, dim=1)

        # 4. Stack the four vectors to form Xm as per Eq. (9)
        # Xm = [original_projected_text, original_projected_image, fused_text, fused_image]
        Xm = torch.stack([ht_bar, hi_bar, ht_bar_fused, hi_bar_fused], dim=1) # Shape: (batch, 4, d_model)

        # 5. Apply the single self-attention layer as per Eq. (11)
        X_att, _ = self.self_attention_layer(query=Xm, key=Xm, value=Xm)

        # 6. Flatten and classify using Decoder D as per Eq. (12) and (13)
        X_classify = X_att.flatten(start_dim=1)
        logits = self.classifier(X_classify)

        # Calculate loss
        classification_loss = self.loss_fn(logits, labels)
        
        losses = {
            "classification": classification_loss,
            "total": classification_loss,
        }
        
        return logits, X_classify, losses, None

# ============== Dataset and Dataloaders ==============

class DisasterDataset(Dataset):
    # --- CORRECTED: Use RoBERTa tokenizer and ViT processor ---
    def __init__(self, df, tokenizer, image_processor, max_len=77):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_len = max_len
        self.image_base_path = "CrisisMMD_v2.0"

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

        # --- CORRECTED: Preprocess inputs for RoBERTa and ViT ---
        image_input = self.image_processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
        
        text_encoding = self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        input_ids = text_encoding["input_ids"].squeeze(0)
        attention_mask = text_encoding["attention_mask"].squeeze(0)

        return {
            "pixel_values": image_input,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": torch.tensor(label, dtype=torch.long),
            "image_path": img_path
        }

def collate_fn(batch):
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    input_ids = torch.stack([b["input_ids"] for b in batch])
    attention_mask = torch.stack([b["attention_mask"] for b in batch])
    labels = torch.stack([b["label"] for b in batch])
    image_paths = [b["image_path"] for b in batch]
    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "label": labels,
        "image_paths": image_paths
    }

# ============== Loops and Analysis Functions (Unchanged) ==============

def evaluate_loop(model, loader, device, return_preds=False):
    model.eval()
    all_labels, all_preds, all_image_paths = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            labels = batch["label"]
            logits, _, losses, _ = model(batch)
            total_loss += losses["classification"].item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds)
            if return_preds:
                all_image_paths.extend(batch["image_paths"])

    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)
    accuracy = accuracy_score(all_labels, all_preds)
    
    metrics = {
        "loss": total_loss / len(loader),
        "accuracy": accuracy, "precision": precision,
        "recall": recall, "f1_score": f1
    }

    if return_preds:
        return metrics, all_preds, all_image_paths
    return metrics

def train_loop(model, train_loader, valid_loader, optimizer, device, epochs, grad_clip, model_save_path):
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

        avg_train_loss = total_train_loss / len(train_loader)
        valid_metrics = evaluate_loop(model, valid_loader, device)
        
        print(f"Epoch {ep}/{epochs} - Train Loss: {avg_train_loss:.4f} | "
              f"Valid Loss: {valid_metrics['loss']:.4f} | Valid Acc: {valid_metrics['accuracy']:.4f} | "
              f"Valid F1: {valid_metrics['f1_score']:.4f}")

        if valid_metrics['f1_score'] > best_valid_f1:
            best_valid_f1 = valid_metrics['f1_score']
            torch.save(model.state_dict(), model_save_path)
            print(f"-> New best model saved with F1-score: {best_valid_f1:.4f} on validation set.")
    
    print("Training finished.")

def save_test_predictions(model, loader, device, output_dir, label_map_inv):
    print("Generating and saving test predictions...")
    _, preds, image_paths = evaluate_loop(model, loader, device, return_preds=True)
    results_df = pd.DataFrame({'image_path': image_paths, 'predicted_label_id': preds})
    results_df['predicted_label'] = results_df['predicted_label_id'].map(label_map_inv)
    output_path = os.path.join(output_dir, "test_predictions_tsedq_multi.csv")
    results_df.to_csv(output_path, index=False)
    print(f"Test predictions saved to: {output_path}")

def calculate_parameters(model):
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {num_params:,}")
    return num_params

def calculate_flops(model, loader, device):
    """
    Calculates FLOPs on a temporary copy of the model to avoid persisting hooks.
    """
    print("Calculating FLOPs...")
    
    # --- FIX: Create a deep copy for profiling to prevent hooks from persisting ---
    model_for_flops = copy.deepcopy(model)
    model_for_flops.to('cpu').eval()

    # Get a sample batch and move it to the CPU
    sample_batch = next(iter(loader))
    sample_batch_cpu = {k: v.to('cpu') if isinstance(v, torch.Tensor) else v for k, v in sample_batch.items()}

    try:
        # Profile the CPU-based copy
        macs, params = profile(model_for_flops, inputs=(sample_batch_cpu,), verbose=False)
        flops = macs * 2 # FLOPs are typically 2 * MACs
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
        for i, batch in enumerate(tqdm(loader, total=num_batches, desc="Inference Time Test")):
            if i >= num_batches:
                break
            # --- FIX: move all tensors to device ---
            if isinstance(batch, dict):
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            elif isinstance(batch, (list, tuple)):
                batch = [b.to(device) if torch.is_tensor(b) else b for b in batch]
            else:
                batch = batch.to(device)
            start_time = time.time()
            _ = model(batch)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            end_time = time.time()
            total_time += end_time - start_time
    avg_time_per_batch = total_time / num_batches
    print(f"Average inference time per batch: {avg_time_per_batch * 1000:.2f} ms")
    return avg_time_per_batch


# ============== Main Execution ==============

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the Shetty et al. (2024) model.")
    parser.add_argument("--data_csv", type=str, default="TSEqD_dataset.csv", help="Path to the single dataset CSV file.")
    parser.add_argument("--image_root_dir", type=str, default="", help="The absolute path to the root directory containing the images.")
    parser.add_argument("--output_dir", type=str, default="SOTA/2024_p2")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_save_path", type=str, default="SOTA/2024_p2/model_tsedq_multi.pth")
    parser.add_argument("--remove_least_frequent", type=int, default=3)
    # --- ADDED: Arguments for model names ---
    parser.add_argument("--text_model", type=str, default="roberta-base")
    parser.add_argument("--vision_model", type=str, default="google/vit-base-patch16-224")
    
    # Use parse_known_args in case of running in environments like Jupyter
    args, unknown = parser.parse_known_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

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


    # --- CORRECTED: Load tokenizer and image processor for the specified models ---
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    image_processor = ViTImageProcessor.from_pretrained(args.vision_model)
        
    train_dataset = DisasterDataset(df_train, tokenizer=tokenizer, image_processor=image_processor)
    valid_dataset = DisasterDataset(df_valid, tokenizer=tokenizer, image_processor=image_processor)
    test_dataset = DisasterDataset(df_test, tokenizer=tokenizer, image_processor=image_processor)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)

    model = ShettyEtAlModel(
        device=device, 
        num_classes=num_classes,
        text_model_name=args.text_model,
        vision_model_name=args.vision_model
    ).to(device)
    
    # Only optimize parameters that require gradients
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    train_loop(model, train_loader, valid_loader, optimizer, device,
               epochs=args.epochs, grad_clip=1.0, model_save_path=args.model_save_path)

    best_model = ShettyEtAlModel(
        device=device, 
        num_classes=num_classes,
        text_model_name=args.text_model,
        vision_model_name=args.vision_model
    ).to(device)
    best_model.load_state_dict(torch.load(args.model_save_path))
    
    calculate_parameters(best_model)
    calculate_flops(best_model, test_loader, device)
    calculate_inference_time(best_model, test_loader, device)
    
    test_metrics = evaluate_loop(best_model, test_loader, device)
    print("Final Test Metrics:", test_metrics)

    save_test_predictions(best_model, test_loader, device, args.output_dir, label_map_inv)

if __name__ == "__main__":
    main()
