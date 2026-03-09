import os
import random
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
# Sticking to the autocast version from your environment's traceback
from torch.cuda.amp import autocast, GradScaler
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from sklearn.model_selection import train_test_split

# Ensure you have the 'clip' package and 'thop'
try:
    import clip
    from thop import profile
except ImportError:
    print("Please install required packages: pip install git+https://github.com/openai/CLIP.git thop")
    exit()

# ============== Utilities ==============

def set_seed(seed: int = 42):
    """Sets the seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ============== Dataset ==============

class DisasterDataset(Dataset):
    """Dataset for loading crisis image-text pairs."""
    def __init__(self, df, clip_preprocess, image_base_path):
        self.df = df.reset_index(drop=True)
        self.clip_preprocess = clip_preprocess
        self.image_base_path = image_base_path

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

        image_input = self.clip_preprocess(image)
        text_input = clip.tokenize([text], truncate=True).squeeze(0)

        return {
            "pixel_values": image_input,
            "input_ids": text_input,
            "label": torch.tensor(label, dtype=torch.long),
            "image_path": img_path
        }

def collate_fn(batch):
    """Custom collate function."""
    keys = ["pixel_values", "input_ids", "label"]
    out = {k: torch.stack([b[k] for b in batch], dim=0) for k in keys}
    out["image_paths"] = [b["image_path"] for b in batch]
    return out

# ============== Model Definition ==============

class FineTunedCLIP(nn.Module):
    """
    Fine-tuned CLIP model with explicit float32 casting to fix AMP errors.
    """
    def __init__(self, device, num_classes, clip_model_name="ViT-B/32"):
        super().__init__()
        self.device = device
        
        # Load the pre-trained CLIP model
        self.clip_model, _ = clip.load(clip_model_name, device=self.device)
        
        # *** DEFINITIVE FIX ***
        # The persistent "unscale FP16 gradients" error strongly suggests that
        # some model parameters are in fp16. AMP expects master weights to be
        # in fp32. We explicitly cast the entire model to float32 to ensure this.
        self.clip_model = self.clip_model.float()
        
        embedding_dim = self.clip_model.visual.output_dim + self.clip_model.transformer.width
        self.classification_head = nn.Linear(embedding_dim, num_classes)

    def forward(self, batch):
        # The autocast context will handle casting operations to fp16 for performance
        pixel_values = batch["pixel_values"].to(self.device)
        input_ids = batch["input_ids"].to(self.device)
        
        image_features = self.clip_model.encode_image(pixel_values)
        text_features = self.clip_model.encode_text(input_ids)
        
        combined_features = torch.cat([image_features, text_features], dim=1)
        logits = self.classification_head(combined_features)
        
        return logits

# ============== Training & Evaluation Loops ==============

def evaluate_loop(model: FineTunedCLIP, loader: DataLoader, device, return_preds=False):
    model.eval()
    all_labels, all_preds, all_image_paths = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            labels = batch["label"].to(device)
            with autocast(): # For inference
                logits = model(batch)
                loss = F.cross_entropy(logits, labels)
            total_loss += loss.item()
            
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds)
            if return_preds:
                all_image_paths.extend(batch["image_paths"])

    metrics = {
        "loss": total_loss / len(loader),
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)[0],
        "recall": precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)[1],
        "f1_score": precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)[2]
    }
    return (metrics, all_preds, all_image_paths) if return_preds else metrics

def train_loop(model: FineTunedCLIP, train_loader: DataLoader, valid_loader: DataLoader, optimizer, device, epochs=5, grad_clip=1.0, model_save_path="best_model.pth"):
    best_valid_f1 = -1.0
    scaler = GradScaler()
    
    print(f"Starting training on device: {device} with corrected mixed-precision setup.")
    for ep in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs} [Training]")
        
        for i, batch in enumerate(progress_bar):
            labels = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            
            # Autocast context wraps the forward pass AND the loss calculation
            with autocast():
                logits = model(batch)
                loss = F.cross_entropy(logits, labels)
            
            # Standard, correct GradScaler workflow
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer) # Required for gradient clipping
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            
            total_train_loss += loss.item()
            progress_bar.set_postfix(loss=f"{total_train_loss / (i + 1):.4f}")

        avg_train_loss = total_train_loss / len(train_loader)
        valid_metrics = evaluate_loop(model, valid_loader, device)
        
        print(f"Epoch {ep}/{epochs} - Train Loss: {avg_train_loss:.4f} | Valid F1: {valid_metrics['f1_score']:.4f}")
        
        if valid_metrics['f1_score'] > best_valid_f1:
            best_valid_f1 = valid_metrics['f1_score']
            torch.save(model.state_dict(), model_save_path)
            print(f"-> New best model saved with F1-score: {best_valid_f1:.4f}")
    
    print("Training finished.")

# ============== Analysis Functions (Unchanged) ==============

def save_test_predictions(model, loader, device, output_dir, label_map_inv):
    _, preds, image_paths = evaluate_loop(model, loader, device, return_preds=True)
    df = pd.DataFrame({'image_path': image_paths, 'predicted_label_id': preds})
    df['predicted_label'] = df['predicted_label_id'].map(label_map_inv)
    path = os.path.join(output_dir, "test_predictions_tsedq_multi.csv")
    df.to_csv(path, index=False)
    print(f"Test predictions saved to: {path}")

def calculate_parameters(model):
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {params:,}")
    return params

def calculate_flops(model, loader, device):
    model.eval()
    sample_batch = next(iter(loader))
    try:
        macs, _ = profile(model, inputs=(sample_batch,), verbose=False)
        flops = macs * 2
        print(f"FLOPs (G): {flops / 1e9:.2f} GFLOPs")
    except Exception as e:
        print(f"Could not calculate FLOPs: {e}")

def calculate_inference_time(model, loader, device, num_batches=50):
    if len(loader) < num_batches: num_batches = len(loader)
    model.eval()
    total_time = 0
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, total=num_batches, desc="Inference Time")):
            if i >= num_batches: break
            start = time.time()
            with autocast():
                _ = model(batch)
            if "cuda" in str(device): torch.cuda.synchronize(device)
            end = time.time()
            total_time += (end - start)
    avg_time = total_time / num_batches
    print(f"Avg inference time/batch: {avg_time * 1000:.2f} ms")

# ============== CLI ==============

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a fine-tuned CLIP model as per the paper.")
    parser.add_argument("--data_csv", type=str, default="TSEqD_dataset.csv", help="Path to the single dataset CSV file.")
    parser.add_argument("--image_root_dir", type=str, default="", help="The absolute path to the root directory containing the images.")
    parser.add_argument("--output_dir", type=str, default="SOTA/CLIP_finetune", help="Directory to save predictions and logs.")
    parser.add_argument("--image_base_path", type=str, default="", help="Base path for the image folder.")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    # NOTE: The paper mentions a learning rate of 1e-2, which is very high for fine-tuning.
    # A smaller, more conventional learning rate like 2e-5 is used as the default to prevent instability.
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_save_path", type=str, default="SOTA/CLIP_finetune/model_tsedq_multi.pth")
    parser.add_argument("--remove_least_frequent", type=int, default=3, help="Number of least frequent classes to remove.")
    parser.add_argument("--device", type=str, default="cuda:2", help="Device to use for training (e.g., 'cuda:0', 'cpu').")
    args = parser.parse_args()

    # args.model_save_path = os.path.join(args.output_dir, "best_model.pth")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    set_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    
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

    _, clip_preprocess = clip.load("ViT-B/32", device="cpu")

    train_ds = DisasterDataset(df_train, clip_preprocess, args.image_base_path)
    valid_ds = DisasterDataset(df_valid, clip_preprocess, args.image_base_path)
    test_ds = DisasterDataset(df_test, clip_preprocess, args.image_base_path)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, num_workers=4, pin_memory=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, num_workers=4, pin_memory=True, collate_fn=collate_fn)

    model = FineTunedCLIP(device=device, num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_loop(model, train_loader, valid_loader, optimizer, device, args.epochs, model_save_path=args.model_save_path)

    print("\n--- Final Evaluation ---")
    best_model = FineTunedCLIP(device=device, num_classes=num_classes).to(device)
    best_model.load_state_dict(torch.load(args.model_save_path, map_location=device))
    
    calculate_parameters(best_model)
    calculate_flops(best_model, test_loader, device)
    calculate_inference_time(best_model, test_loader, device)
    
    test_metrics = evaluate_loop(best_model, test_loader, device)
    print(f"Final Test Metrics: {test_metrics}")

    save_test_predictions(best_model, test_loader, device, args.output_dir, label_map_inv)

if __name__ == "__main__":
    main()





