import os
import time
import random
import argparse
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.ops import box_convert
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor
import clip
import spacy
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
from torchvision import transforms

# ============== Utilities (Copied from original script) ==============

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return torch.matmul(a, b.transpose(-1, -2))

# ============== Dataset (Copied from original script) ==============
class DisasterDataset(Dataset):
    def __init__(self, df, clip_preprocess, max_len=77):
        self.df = df.reset_index(drop=True)
        self.clip_preprocess = clip_preprocess
        self.max_len = max_len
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
            image = Image.new("RGB", (224, 224), (0, 0, 0))

        image_input = self.clip_preprocess(image)
        text_input = clip.tokenize([text], truncate=True).squeeze(0) # Kept for dataset consistency, but not used by model

        item = {
            "pixel_values": image_input,
            "input_ids": text_input,
            "raw_image": image,
            "label": torch.tensor(label, dtype=torch.long),
        }
        return item

def collate_fn(batch):
    keys = ["pixel_values", "input_ids", "label"]
    out = {k: torch.stack([b[k] for b in batch], dim=0) for k in keys}
    out["raw_images"] = [b["raw_image"] for b in batch]
    return out

# ============== Foundational & Visual Extractors (Copied from original script) ==============

class CLIPEncoders(nn.Module):
    def __init__(self, clip_model_name="ViT-B/32", device="cpu"):
        super().__init__()
        self.clip, self.preprocess = clip.load(clip_model_name, device=device, jit=False)
        self.clip.float()
        self.text_hidden = self.clip.text_projection.shape[-1]

    @torch.no_grad()
    def encode_image_global(self, pixel_values: torch.Tensor) -> torch.Tensor:
        img_feats = self.clip.encode_image(pixel_values.to(self.clip.dtype))
        return (img_feats / img_feats.norm(dim=-1, keepdim=True)).float()

    @torch.no_grad()
    def encode_text_for_nodes(self, texts: List[str], device) -> torch.Tensor:
        if not texts: return torch.zeros(0, self.text_hidden, device=device)
        tokens = clip.tokenize(texts, truncate=True).to(device)
        text_feats = self.clip.encode_text(tokens)
        return (text_feats / text_feats.norm(dim=-1, keepdim=True)).float()

class VisualNodeExtractor(nn.Module):
    def __init__(self, device, blip_model="Salesforce/blip-image-captioning-base", max_nodes=12, min_conf=0.5):
        super().__init__()
        self.device = device
        self.detector = fasterrcnn_resnet50_fpn(weights="DEFAULT").to(device).eval()
        self.captioner = BlipForConditionalGeneration.from_pretrained(blip_model).to(device).eval()
        self.blip_proc = BlipProcessor.from_pretrained(blip_model)
        self.max_nodes = max_nodes
        self.min_conf = min_conf

    @torch.no_grad()
    def forward(self, pil_images: List[Image.Image]) -> List[List[str]]:
        self.detector.eval()
        captions = []
        for img in pil_images:
            img_t = transforms.functional.to_tensor(img).to(self.device)
            pred = self.detector([img_t])[0]
            boxes, scores = pred["boxes"], pred["scores"]
            keep = scores >= self.min_conf
            boxes, scores = boxes[keep], scores[keep]

            if boxes.size(0) > self.max_nodes:
                topk = torch.topk(scores, k=self.max_nodes).indices
                boxes = boxes[topk]

            img_captions = []
            for b in boxes:
                x1, y1, x2, y2 = b.tolist()
                crop = img.crop((x1, y1, x2, y2))
                inputs = self.blip_proc(images=crop, return_tensors="pt").to(self.device)
                out = self.captioner.generate(**inputs, max_new_tokens=30)
                caption = self.blip_proc.decode(out[0], skip_special_tokens=True)
                img_captions.append(caption)
            captions.append(img_captions)
        return captions

# ============== HGAT (Copied from original script for visual processing) ==============
class HGATLayer(nn.Module):
    # ... (Full implementation from original script)
    def __init__(self, in_dim, out_dim, dropout=0.1, heads=2):
        super().__init__()
        self.in_dim, self.out_dim, self.heads = in_dim, out_dim, heads
        self.lin_node = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.lin_edge = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.attn = nn.Parameter(torch.randn(heads, out_dim))
        self.dropout, self.act = nn.Dropout(dropout), nn.GELU()

    def forward(self, X: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        if X.size(0) != H.size(0): raise RuntimeError("Node and incidence matrix sizes mismatch")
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
    # ... (Full implementation from original script)
    def __init__(self, in_dim, hid_dim=256, out_dim=256, layers=2):
        super().__init__()
        mods = []
        heads = 2
        if layers == 1:
            if out_dim % heads != 0: raise ValueError("out_dim must be divisible by heads")
            mods.append(HGATLayer(in_dim, out_dim // heads, heads=heads))
        else:
            mods.append(HGATLayer(in_dim, hid_dim, heads=heads))
            for _ in range(layers - 2):
                mods.append(HGATLayer(hid_dim * heads, hid_dim, heads=heads))
            if out_dim % heads != 0: raise ValueError("out_dim must be divisible by heads")
            mods.append(HGATLayer(hid_dim * heads, out_dim // heads, heads=heads))
        self.layers = nn.ModuleList(mods)

    def forward(self, X, H):
        for layer in self.layers:
            X = layer(X, H)
        return X

# ============== ABLATION MODEL 1: NO TEXT ============================

class SARGCL_NoText(nn.Module):
    def __init__(self, device, num_classes: int, clip_model_name="ViT-B/32", blip_model="Salesforce/blip-image-captioning-base", max_visual_nodes=12, visual_conf=0.5, hgat_layers=2):
        super().__init__()
        self.device = device
        self.enc = CLIPEncoders(clip_model_name=clip_model_name, device=device)
        self.clip_dim = self.enc.text_hidden
        
        # --- MODIFIED: Only visual components are kept ---
        self.visual_nodes = VisualNodeExtractor(device=device, blip_model=blip_model, max_nodes=max_visual_nodes, min_conf=visual_conf)
        self.hgat_visual = HGATEncoder(in_dim=self.clip_dim, hid_dim=self.clip_dim, out_dim=self.clip_dim, layers=hgat_layers)
        
        # --- MODIFIED: Classifier input dimension is changed ---
        # Input: [zV (summarized visual nodes), gV_clip (global image feature)]
        self.classifier = nn.Sequential(
            nn.Linear(self.clip_dim * 2, self.clip_dim), 
            nn.ReLU(), 
            nn.Dropout(0.2), 
            nn.Linear(self.clip_dim, num_classes)
        )
    
    def build_incidence(self, num_nodes: int, hyperedges: List[List[int]]) -> torch.Tensor:
        if num_nodes == 0: return torch.zeros(0, 0, device=self.device)
        E = len(hyperedges)
        H = torch.zeros(num_nodes, max(E,1), device=self.device)
        if not hyperedges:
            if num_nodes > 0: H[:, 0] = 1.0
            return H
        for e_idx, nodes in enumerate(hyperedges):
            for n in nodes:
                if n < num_nodes: H[n, e_idx] = 1.0
        return H

    def forward(self, batch: Dict[str, Any]):
        pixel_values = batch["pixel_values"].to(self.device)
        B = pixel_values.size(0)

        # --- MODIFIED: Only process image modality ---
        gV_clip = self.enc.encode_image_global(pixel_values)
        
        captions_list = self.visual_nodes(batch["raw_images"])
        vis_node_feats = [self.enc.encode_text_for_nodes(caps, self.device) for caps in captions_list]

        zV_summ = []
        for i in range(B):
            V_i = vis_node_feats[i]
            if V_i.size(0) == 0:
                zV_summ.append(torch.zeros(self.clip_dim, device=self.device))
                continue
            
            # Simple hypergraph construction based on visual similarity (no text guidance)
            with torch.no_grad():
                sims = cosine_sim(V_i, V_i)
                knn = 3 if V_i.size(0) > 3 else max(1, V_i.size(0)-1)
                neighbors = torch.topk(sims, k=knn, dim=1).indices
                edges = set(tuple(sorted((j, int(neighbor)))) for j in range(V_i.size(0)) for neighbor in neighbors[j])

            H_i = self.build_incidence(V_i.size(0), list(edges))
            zVi_nodes = self.hgat_visual(V_i, H_i)
            zV_summ.append(zVi_nodes.mean(dim=0) if zVi_nodes.size(0) > 0 else torch.zeros(self.clip_dim, device=self.device))
        
        zV = torch.stack(zV_summ)
        
        # --- MODIFIED: Final representation uses only visual features ---
        final_representation = torch.cat([zV, gV_clip], dim=-1)
        logits = self.classifier(final_representation)

        # --- MODIFIED: Loss calculation is simplified ---
        loss = torch.tensor(0.0, device=self.device)
        if "label" in batch:
            loss = F.cross_entropy(logits, batch["label"].to(self.device))
        
        # Return format consistent with training loop
        return logits, final_representation, {"classification": loss, "total": loss}, {}

# The rest of the script (train/eval loops, main) would need to be adapted
# to instantiate and use SARGCL_NoText instead of the original SARGCL.
# The loss calculation in the training loop should use `losses["total"]`.

# ============== Evaluation and Training Loops ==============


def evaluate_loop(model: SARGCL_NoText, loader: DataLoader, device, return_preds=False):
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


    # --- MODIFIED FOR MULTI-CLASS ---
    # Changed 'average' from 'binary' to 'macro' for multi-class evaluation.
    # 'macro' calculates metrics for each label, and finds their unweighted mean.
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


def train_loop(model: SARGCL_NoText, train_loader: DataLoader, valid_loader: DataLoader, optimizer, device, epochs=5,
               lambda_hc_cl=0.1, lambda_ot=0.1, grad_clip=1.0, model_save_path="best_model.pth"):
    best_valid_f1 = -1.0
    print("Starting training...")
    for ep in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs} [Training]")
        
        for i, batch in enumerate(progress_bar):
            optimizer.zero_grad()
            _, _, losses, _ = model(batch, 
                                    # lambda_hc_cl=lambda_hc_cl, 
                                    # lambda_ot=lambda_ot
                                    )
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


# ============== NEW: Functions for Model Analysis ==============


def save_test_predictions(model, loader, device, output_dir, label_map_inv):
    """Saves test set predictions to a CSV file."""
    print("Generating and saving test predictions...")
    _, preds, image_paths = evaluate_loop(model, loader, device, return_preds=True)
    
    # Create a DataFrame with results
    results_df = pd.DataFrame({
        'image_path': image_paths,
        'predicted_label_id': preds
    })
    results_df['predicted_label'] = results_df['predicted_label_id'].map(label_map_inv)
    
    # Save to CSV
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
    
    # We need to trace the forward pass. `thop.profile` is a good tool for this.
    # We need to provide dummy arguments to the forward pass
    
    # The forward pass of SARGCL takes the whole batch dictionary.
    # We create a wrapper or adapt the profiling call.
    def forward_wrapper(batch):
        return model(batch)


    # Note: `thop` might have trouble with complex data structures like lists of tensors.
    # A simplified FLOPs calculation might be necessary if `thop` fails.
    try:
        macs, params = profile(model, inputs=(sample_batch,), verbose=False)
        # FLOPs is approx 2 * MACs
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
            start_time = time.time()
            _ = model(batch)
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
    parser.add_argument("--output_dir", type=str, default="Ablations/ImageOnly", help="Directory to save predictions and logs.")


    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lambda_hc_cl", type=float, default=0.1, help="Weight for the Hierarchical Contrastive Loss.")
    parser.add_argument("--lambda_ot", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_save_path", type=str, default="Ablations/ImageOnly/model.pth")
    # --- ADDED: Argument to control class removal ---
    parser.add_argument("--remove_least_frequent", type=int, default=0, help="Number of least frequent classes to remove from the dataset.")

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    set_seed(args.seed)
    device = "cuda:6" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # --- Load Data ---
    print("Loading data...")
    try:
        df_train = pd.read_csv(args.train_csv, sep='\t')
        df_valid = pd.read_csv(args.valid_csv, sep='\t')
        df_test = pd.read_csv(args.test_csv, sep='\t')
    except FileNotFoundError as e:
        print(f"Error loading data: {e}. Please check your CSV paths.")
        return

    # --- MODIFIED: Analyze and remove least frequent classes ---
    print("\n" + "="*30)
    print("--- Class Filtering Step ---")
    
    # Get class counts sorted from most to least frequent
    class_counts = df_train["label"].value_counts()
    print("Original class distribution in training data:")
    print(class_counts)
    
    labels_to_keep = class_counts.index.tolist()
    if args.remove_least_frequent > 0 and args.remove_least_frequent < len(class_counts):
        # Identify the labels of the least frequent classes to remove
        labels_to_remove = class_counts.tail(args.remove_least_frequent).index.tolist()
        print(f"\nRemoving the {args.remove_least_frequent} least frequent classes: {labels_to_remove}")
        
        # Determine which labels to keep
        num_to_keep = len(class_counts) - args.remove_least_frequent
        labels_to_keep = class_counts.head(num_to_keep).index.tolist()
    
    print(f"Classes being kept for training and evaluation: {labels_to_keep}")

    # Filter all dataframes to only include the selected classes
    df_train = df_train[df_train["label"].isin(labels_to_keep)].copy()
    df_valid = df_valid[df_valid["label"].isin(labels_to_keep)].copy()
    df_test = df_test[df_test["label"].isin(labels_to_keep)].copy()

    print(f"\nTraining samples after filtering: {len(df_train)}")
    print(f"Validation samples after filtering: {len(df_valid)}")
    print(f"Test samples after filtering: {len(df_test)}")
    print("="*30 + "\n")

    # --- Create label map from the remaining classes ---
    unique_labels = sorted(df_train["label"].dropna().unique())
    label_map = {label: i for i, label in enumerate(unique_labels)}
    label_map_inv = {i: label for label, i in label_map.items()}
    num_classes = len(label_map)
    print(f"Proceeding with {num_classes} classes: {list(label_map.keys())}")

    clip_model_name = "ViT-B/32"
    _, clip_preprocess = clip.load(clip_model_name, device=device)

    # Apply the generated label map
    for df in [df_train, df_valid, df_test]:
        df["label"] = df["label"].map(label_map)
        df.dropna(subset=["label"], inplace=True)
        df["label"] = pd.to_numeric(df["label"], errors='coerce').astype('Int64')
        df.dropna(subset=["label"], inplace=True)

    # --- The rest of your script proceeds as before with the filtered data ---
    train_dataset = DisasterDataset(df_train, clip_preprocess=clip_preprocess)
    valid_dataset = DisasterDataset(df_valid, clip_preprocess=clip_preprocess)
    test_dataset = DisasterDataset(df_test, clip_preprocess=clip_preprocess)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)

    model = SARGCL_NoText(device=device, num_classes=num_classes, clip_model_name=clip_model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_loop(
        model, train_loader, valid_loader, optimizer, device,
        epochs=args.epochs,
        # lambda_hc_cl=args.lambda_hc_cl,
        # lambda_ot=args.lambda_ot,
        model_save_path=args.model_save_path
    )

    print("\n" + "="*30)
    print("Loading best model for final evaluation...")
    
    best_model = SARGCL_NoText(device=device, num_classes=num_classes, clip_model_name=clip_model_name).to(device)
    try:
        best_model.load_state_dict(torch.load(args.model_save_path))
    except FileNotFoundError:
        print(f"Error: Best model not found at {args.model_save_path}. Skipping final evaluation.")
        return
    
    # --- FINAL EVALUATION AND ANALYSIS ---
    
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


    # --- SAVE TEST PREDICTIONS ---
    save_test_predictions(best_model, test_loader, device, args.output_dir, label_map_inv)
    
    print("="*30 + "\n")



if __name__ == "__main__":
    main()