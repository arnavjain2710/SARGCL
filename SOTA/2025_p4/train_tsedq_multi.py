import argparse
import os
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from thop import profile
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import ViTModel, RobertaModel, ViTImageProcessor, RobertaTokenizer

from sklearn.model_selection import train_test_split

# ============== Helper Functions ==============


def set_seed(seed: int = 42):
    """Sets the seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def exists(x):
    """Checks if a value is not None."""
    return x is not None


# ============== Model Architecture (ViT + RoBERTa) ==============


class MultimodalViTRoBERTa(nn.Module):
    """
    Implements the Late Feature Fusion strategy using ViT and RoBERTa as
    per the paper's specifications.
    """

    def __init__(
        self,
        num_classes,
        vit_model_name="google/vit-base-patch16-224-in21k",
        roberta_model_name="roberta-base",
        device="cpu",
    ):
        super().__init__()
        self.device = device

        # Load Backbone Models
        self.vit_model = ViTModel.from_pretrained(vit_model_name)
        self.roberta_model = RobertaModel.from_pretrained(roberta_model_name)

        # Freeze backbone parameters
        for param in self.vit_model.parameters():
            param.requires_grad = False
        for param in self.roberta_model.parameters():
            param.requires_grad = False

        # Get feature dimensions
        vit_dim = self.vit_model.config.hidden_size
        roberta_dim = self.roberta_model.config.hidden_size
        fused_dim = vit_dim + roberta_dim

        # Classification Head
        self.classification_head = nn.Sequential(
            nn.Linear(fused_dim, fused_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fused_dim // 2, num_classes),
        )

        # Loss Function
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, batch):
        """
        Forward pass for the late fusion model.
        """
        # Move batch to the correct device
        pixel_values = batch["pixel_values"].to(self.device)
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["label"].to(self.device)

        # Extract features from backbone models
        with torch.no_grad():
            # Image features from ViT ([CLS] token)
            image_outputs = self.vit_model(pixel_values=pixel_values)
            image_features = image_outputs.last_hidden_state[:, 0, :]

            # Text features from RoBERTa ([CLS] token)
            text_outputs = self.roberta_model(
                input_ids=input_ids, attention_mask=attention_mask
            )
            text_features = text_outputs.last_hidden_state[:, 0, :]

        # Late Feature Fusion: Concatenate features
        fused_features = torch.cat([image_features, text_features], dim=1)

        # Get logits from the classification head
        logits = self.classification_head(fused_features.float())

        # Calculate loss
        loss = self.loss_fn(logits, labels)
        losses = {"classification": loss, "total": loss}

        return logits, fused_features, losses


# ============== Dataset ==============


class DisasterDataset(Dataset):
    def __init__(self, df, image_processor, tokenizer, image_base_path="", max_len=77):
        self.df = df.reset_index(drop=True)
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.image_base_path = image_base_path
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        relative_img_path = row["image_path"]
        if relative_img_path.startswith("/"):
            relative_img_path = relative_img_path[1:]
        img_path = os.path.join(self.image_base_path, relative_img_path)

        text = str(row["text"])
        label = int(row["label"])

        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, IOError):
            image = Image.new("RGB", (224, 224), (0, 0, 0))

        # Process image for ViT
        image_input = self.image_processor(
            images=image, return_tensors="pt"
        )['pixel_values'].squeeze(0)
        
        # Process text for RoBERTa
        text_encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )

        item = {
            "pixel_values": image_input,
            "input_ids": text_encoding["input_ids"].squeeze(0),
            "attention_mask": text_encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
            "image_path": img_path,
        }
        return item

def collate_fn(batch):
    keys = ["pixel_values", "input_ids", "attention_mask", "label"]
    out = {k: torch.stack([b[k] for b in batch], dim=0) for k in keys}
    out["image_paths"] = [b["image_path"] for b in batch]
    return out


# ============== Training and Evaluation Loops (Unchanged) ==============


def evaluate_loop(model, loader, device, return_preds=False):
    model.eval()
    all_labels, all_preds, all_image_paths = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            logits, _, losses = model(batch)
            total_loss += losses["classification"].item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()

            all_labels.extend(batch["label"].cpu().numpy())
            all_preds.extend(preds)
            if return_preds:
                all_image_paths.extend(batch["image_paths"])

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    accuracy = accuracy_score(all_labels, all_preds)

    metrics = {
        "loss": total_loss / max(1, len(loader)),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }

    if return_preds:
        return metrics, all_preds, all_image_paths
    return metrics


def train_loop(
    model,
    train_loader,
    valid_loader,
    optimizer,
    device,
    epochs=5,
    grad_clip=1.0,
    model_save_path="best_model.pth",
):
    best_valid_f1 = -1.0
    print("Starting training...")
    for ep in range(1, epochs + 1):
        model.train()
        # Ensure backbones remain frozen
        model.vit_model.eval()
        model.roberta_model.eval()

        total_train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs} [Training]")

        for i, batch in enumerate(progress_bar):
            optimizer.zero_grad()
            _, _, losses = model(batch)
            loss = losses["total"]
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_train_loss += loss.item()
            progress_bar.set_postfix(loss=f"{total_train_loss / (i + 1):.4f}")

        avg_train_loss = total_train_loss / max(1, len(train_loader))
        valid_metrics = evaluate_loop(model, valid_loader, device)

        print(
            f"Epoch {ep}/{epochs} - Train Loss: {avg_train_loss:.4f} | "
            f"Valid Loss: {valid_metrics['loss']:.4f} | Valid Acc: {valid_metrics['accuracy']:.4f} | "
            f"Valid F1: {valid_metrics['f1_score']:.4f}"
        )

        if valid_metrics["f1_score"] > best_valid_f1:
            best_valid_f1 = valid_metrics["f1_score"]
            torch.save(model.state_dict(), model_save_path)
            print(
                f"-> New best model saved with F1-score: {best_valid_f1:.4f} on validation set."
            )

    print("Training finished.")


# ============== Model Analysis Functions (Unchanged) ==============


def save_test_predictions(model, loader, device, output_dir, label_map_inv):
    print("Generating and saving test predictions...")
    _, preds, image_paths = evaluate_loop(model, loader, device, return_preds=True)
    results_df = pd.DataFrame({"image_path": image_paths, "predicted_label_id": preds})
    results_df["predicted_label"] = results_df["predicted_label_id"].map(label_map_inv)
    output_path = os.path.join(output_dir, "test_predictions_tsedq_multi.csv")
    results_df.to_csv(output_path, index=False)
    print(f"Test predictions saved to: {output_path}")


def calculate_parameters(model):
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {num_params:,}")
    return num_params


def calculate_flops(model, loader, device):
    model.eval()
    sample_batch = next(iter(loader))
    try:
        macs, params = profile(model, inputs=(sample_batch,), verbose=False)
        flops = macs * 2
        print(f"FLOPs (G): {flops / 1e9:.2f} GFLOPs (for a batch of size {loader.batch_size})")
        return flops
    except Exception as e:
        print(f"Could not calculate FLOPs automatically: {e}")
        return -1


def calculate_inference_time(model, loader, device, num_batches=50):
    print(f"Measuring inference time over {num_batches} batches...")
    model.eval()
    total_time = 0
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, total=num_batches, desc="Inference Time Test")):
            if i >= num_batches:
                break
            start_time = time.time()
            _ = model(batch)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            end_time = time.time()
            total_time += end_time - start_time
    avg_time_per_batch = total_time / num_batches
    print(f"Average inference time per batch: {avg_time_per_batch * 1000:.2f} ms")
    return avg_time_per_batch


# ============== Main Execution / CLI ==============


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a ViT-RoBERTa Late Fusion model.")
    # --- Paths and Directories ---
    parser.add_argument("--data_csv", type=str, default="TSEqD_dataset.csv", help="Path to the single dataset CSV file.")
    parser.add_argument("--image_base_path", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="SOTA/2025_p4")
    # --- Model and Training Hyperparameters ---
    parser.add_argument("--vit_model_name", type=str, default="google/vit-base-patch16-224-in21k")
    parser.add_argument("--roberta_model_name", type=str, default="roberta-base")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--remove_least_frequent", type=int, default=3)

    args = parser.parse_args()
    model_save_path = os.path.join(args.output_dir, "best_model_multi_tsedq.pth")
    
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = "cuda:1" if torch.cuda.is_available() else "cpu"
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


    # Instantiate processors
    image_processor = ViTImageProcessor.from_pretrained(args.vit_model_name)
    tokenizer = RobertaTokenizer.from_pretrained(args.roberta_model_name)
    
    # Create Datasets and DataLoaders
    train_dataset = DisasterDataset(df_train, image_processor, tokenizer, args.image_base_path)
    valid_dataset = DisasterDataset(df_valid, image_processor, tokenizer, args.image_base_path)
    test_dataset = DisasterDataset(df_test, image_processor, tokenizer, args.image_base_path)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4)
    
    # Initialize Model and Optimizer
    model = MultimodalViTRoBERTa(
        num_classes=num_classes, 
        vit_model_name=args.vit_model_name,
        roberta_model_name=args.roberta_model_name,
        device=device
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Train the model
    train_loop(model, train_loader, valid_loader, optimizer, device, epochs=args.epochs, model_save_path=model_save_path)

    # Load best model for final evaluation
    best_model = MultimodalViTRoBERTa(num_classes=num_classes, device=device).to(device)
    best_model.load_state_dict(torch.load(model_save_path))

    # Final Evaluation and Analysis
    print("\n--- Model Analysis ---")
    calculate_parameters(best_model)
    calculate_flops(best_model, test_loader, device)
    calculate_inference_time(best_model, test_loader, device)

    print("\n--- Final Test Set Evaluation ---")
    test_metrics = evaluate_loop(best_model, test_loader, device)
    for key, value in test_metrics.items():
        print(f"  - Test {key.replace('_', ' ').title()}: {value:.4f}")

    # Save test predictions
    save_test_predictions(best_model, test_loader, device, args.output_dir, label_map_inv)
    print("=" * 30 + "\n")

if __name__ == "__main__":
    main()

