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
from PIL import Image
from tqdm import tqdm

# PyTorch and related libraries
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Transformers and Image Models
from transformers import AutoTokenizer, AutoModel
import timm

# AMR and Graph Processing
import amrlib
from torch_geometric.data import Data, Batch
from torch_geometric.nn import TransformerConv, global_mean_pool

# Metrics
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from thop import profile

from sklearn.model_selection import train_test_split

# ============== Utilities ==============

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ============== Graph Transformer for AMR ==============

class GraphTransformer(nn.Module):
    """
    A Graph Transformer to encode AMR graph structures.
    Uses TransformerConv layers from PyTorch Geometric.
    """
    def __init__(self, node_feature_dim, model_dim, num_heads, output_dim):
        super().__init__()
        self.node_embedding = nn.Linear(node_feature_dim, model_dim)
        self.conv1 = TransformerConv(model_dim, model_dim, heads=num_heads, dropout=0.1)
        self.conv2 = TransformerConv(model_dim * num_heads, output_dim, heads=1, dropout=0.1)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # Initial node projection
        x = F.relu(self.node_embedding(x))
        
        # Graph Transformer layers
        x = F.dropout(x, p=0.1, training=self.training)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.1, training=self.training)
        x = self.conv2(x, edge_index)
        
        # Global pooling to get a graph-level representation
        graph_emb = global_mean_pool(x, batch)
        return graph_emb

# ============== CaMN Model (Rajora et al., 2024) ==============

class CaMN(nn.Module):
    def __init__(self, device, num_classes, graph_encoder, lambda1=0.4, lambda2=0.6, proj_dim=100):
        super().__init__()
        self.device = device
        self.num_classes = num_classes
        self.lambda1 = lambda1
        self.lambda2 = lambda2

        # 1. Feature Extractors
        self.image_encoder = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0).to(self.device)
        image_feature_dim = self.image_encoder.embed_dim # 768

        self.text_encoder = AutoModel.from_pretrained("google/electra-base-discriminator").to(self.device)
        text_feature_dim = self.text_encoder.config.hidden_size # 768
        
        self.graph_encoder = graph_encoder.to(self.device)
        graph_feature_dim = text_feature_dim # Output of graph transformer

        # 2. Modality-wise Guided Cross-Attention Fusion
        self.img_text_cross_attn = nn.MultiheadAttention(image_feature_dim, num_heads=8, batch_first=True)
        self.img_graph_cross_attn = nn.MultiheadAttention(image_feature_dim, num_heads=8, batch_first=True)
        self.text_img_cross_attn = nn.MultiheadAttention(text_feature_dim, num_heads=8, batch_first=True)
        self.text_graph_cross_attn = nn.MultiheadAttention(text_feature_dim, num_heads=8, batch_first=True)
        self.graph_img_cross_attn = nn.MultiheadAttention(graph_feature_dim, num_heads=8, batch_first=True)
        self.graph_text_cross_attn = nn.MultiheadAttention(graph_feature_dim, num_heads=8, batch_first=True)

        # 3. Linear Projections
        self.proj_I = nn.Linear(image_feature_dim, proj_dim)
        self.proj_T = nn.Linear(text_feature_dim, proj_dim)
        self.proj_G = nn.Linear(graph_feature_dim, proj_dim)

        # 4. Attention Mask Calculation Layers
        self.mask_IT = nn.Linear(proj_dim, proj_dim)
        self.mask_IG = nn.Linear(proj_dim, proj_dim)
        self.mask_TI = nn.Linear(proj_dim, proj_dim)
        self.mask_TG = nn.Linear(proj_dim, proj_dim)
        self.mask_GI = nn.Linear(proj_dim, proj_dim)
        self.mask_GT = nn.Linear(proj_dim, proj_dim)

        # 5. Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(proj_dim * 6, proj_dim * 2),
            nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(proj_dim * 2, num_classes)
        )
        self.cos_sim = nn.CosineSimilarity(dim=1)

    def forward(self, batch):
        pixel_values = batch["pixel_values"].to(self.device)
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        graph_data = batch["graph_data"].to(self.device)
        labels = batch["label"].to(self.device)

        # Step 1: Extract features
        zi = self.image_encoder(pixel_values)
        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        zt = text_outputs.last_hidden_state[:, 0, :]
        zg = self.graph_encoder(graph_data)

        # Step 2: Guided Cross-Attention
        zi_from_t, _ = self.img_text_cross_attn(query=zi.unsqueeze(1), key=zt.unsqueeze(1), value=zt.unsqueeze(1))
        zi_from_g, _ = self.img_graph_cross_attn(query=zi.unsqueeze(1), key=zg.unsqueeze(1), value=zg.unsqueeze(1))
        zi_updated = zi_from_t.squeeze(1) + zi_from_g.squeeze(1)

        zt_from_i, _ = self.text_img_cross_attn(query=zt.unsqueeze(1), key=zi.unsqueeze(1), value=zi.unsqueeze(1))
        zt_from_g, _ = self.text_graph_cross_attn(query=zt.unsqueeze(1), key=zg.unsqueeze(1), value=zg.unsqueeze(1))
        zt_updated = zt_from_i.squeeze(1) + zt_from_g.squeeze(1)

        zg_from_i, _ = self.graph_img_cross_attn(query=zg.unsqueeze(1), key=zi.unsqueeze(1), value=zi.unsqueeze(1))
        zg_from_t, _ = self.graph_text_cross_attn(query=zg.unsqueeze(1), key=zt.unsqueeze(1), value=zt.unsqueeze(1))
        zg_updated = zg_from_i.squeeze(1) + zg_from_t.squeeze(1)

        zi_fused, zt_fused, zg_fused = zi + zi_updated, zt + zt_updated, zg + zg_updated

        # Step 3: Linear Projection
        zi_tilde, zt_tilde, zg_tilde = F.relu(self.proj_I(zi_fused)), F.relu(self.proj_T(zt_fused)), F.relu(self.proj_G(zg_fused))

        # Step 4: Attention Mask Calculation
        z_mask_it, z_mask_ig = torch.sigmoid(self.mask_IT(zt_tilde)), torch.sigmoid(self.mask_IG(zg_tilde))
        z_mask_ti, z_mask_tg = torch.sigmoid(self.mask_TI(zi_tilde)), torch.sigmoid(self.mask_TG(zg_tilde))
        z_mask_gi, z_mask_gt = torch.sigmoid(self.mask_GI(zi_tilde)), torch.sigmoid(self.mask_GT(zt_tilde))

        # Step 5: Element-wise Multiplication
        alpha_it, alpha_ig = z_mask_it * zi_tilde, z_mask_ig * zi_tilde
        alpha_ti, alpha_tg = z_mask_ti * zt_tilde, z_mask_tg * zt_tilde
        alpha_gi, alpha_gt = z_mask_gi * zg_tilde, z_mask_gt * zg_tilde

        # Step 6: Concatenation and Classification
        z_final = torch.cat([alpha_it, alpha_ig, alpha_ti, alpha_tg, alpha_gi, alpha_gt], dim=1)
        logits = self.classifier(z_final)

        # Step 7: Loss Calculation
        l_ce = F.cross_entropy(logits, labels)
        loss_it, loss_ig = 1 - self.cos_sim(z_mask_it, zt_tilde), 1 - self.cos_sim(z_mask_ig, zg_tilde)
        loss_ti, loss_tg = 1 - self.cos_sim(z_mask_ti, zi_tilde), 1 - self.cos_sim(z_mask_tg, zg_tilde)
        loss_gi, loss_gt = 1 - self.cos_sim(z_mask_gi, zi_tilde), 1 - self.cos_sim(z_mask_gt, zt_tilde)
        l_cal = (loss_it.mean() + loss_ig.mean() + loss_ti.mean() + loss_tg.mean() + loss_gi.mean() + loss_gt.mean()) / 6
        total_loss = self.lambda2 * l_ce + self.lambda1 * l_cal

        return logits, z_final, {"total": total_loss, "classification": l_ce, "alignment": l_cal}, None

# ============== Dataset and Dataloaders ==============

class DisasterDataset(Dataset):
    def __init__(self, df, tokenizer, image_transform, amr_parser, max_len=77):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.image_transform = image_transform
        self.amr_parser = amr_parser
        self.max_len = max_len
        self.image_base_path = ""
        self.node_vocab = self._build_node_vocab()

    def _build_node_vocab(self):
        # A simple vocab for AMR nodes for demonstration. A more robust solution is needed for production.
        return {node: i for i, node in enumerate(['have-org-role-91', 'person', 'amr-unknown', 'country', 'have-name-91'])}

    def __len__(self):
        return len(self.df)

    def amr_to_graph_tensor(self, penman_graph):
        nodes = list(penman_graph.variables())
        if not nodes:
            return Data(x=torch.zeros((1, 1)), edge_index=torch.empty((2, 0), dtype=torch.long))
            
        node_map = {node: i for i, node in enumerate(nodes)}
        
        # Create one-hot encoded features for nodes
        x = torch.zeros(len(nodes), len(self.node_vocab))
        for i, node_var in enumerate(nodes):
            instance = penman_graph.instances()[i].target
            if instance in self.node_vocab:
                x[i, self.node_vocab[instance]] = 1
            else: # Fallback for out-of-vocab nodes
                 x[i, self.node_vocab.get('amr-unknown', 0)] = 1


        edges = []
        for edge in penman_graph.edges():
            if edge.source in node_map and edge.target in node_map:
                edges.append([node_map[edge.source], node_map[edge.target]])

        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        return Data(x=x.float(), edge_index=edge_index)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.image_base_path, row["image_path"].lstrip('/'))
        text = str(row["text"])
        label = int(row["label"])

        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, IOError):
            image = Image.new("RGB", (224, 224), (0, 0, 0))

        image_input = self.image_transform(image)
        text_encoding = self.tokenizer(text, max_length=self.max_len, padding='max_length', truncation=True, return_tensors="pt")
        
        # AMR Parsing
        try:
            graphs = self.amr_parser.parse_sents([text])
            penman_graph = amrlib.graph.penman_graph.PENMANGraph(graphs[0])
            graph_data = self.amr_to_graph_tensor(penman_graph)
        except Exception as e:
            # Fallback for parsing errors
            graph_data = Data(x=torch.zeros((1, len(self.node_vocab))), edge_index=torch.empty((2, 0), dtype=torch.long))

        return {
            "pixel_values": image_input,
            "input_ids": text_encoding['input_ids'].squeeze(0),
            "attention_mask": text_encoding['attention_mask'].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
            "graph_data": graph_data,
        }

def collate_fn(batch):
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    input_ids = torch.stack([b["input_ids"] for b in batch])
    attention_masks = torch.stack([b["attention_mask"] for b in batch])
    labels = torch.stack([b["label"] for b in batch])
    graph_data = Batch.from_data_list([b["graph_data"] for b in batch])
    return {
        "pixel_values": pixel_values, "input_ids": input_ids,
        "attention_mask": attention_masks, "label": labels, "graph_data": graph_data
    }

# ============== Loops and Analysis Functions (largely unchanged) ==============

def evaluate_loop(model, loader, device):
    # This function remains identical to your original code
    model.eval()
    all_labels, all_preds = [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            labels = batch["label"]
            logits, _, losses, _ = model(batch)
            total_loss += losses["classification"].item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds)

    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)
    accuracy = accuracy_score(all_labels, all_preds)
    
    return {
        "loss": total_loss / len(loader), "accuracy": accuracy, 
        "precision": precision, "recall": recall, "f1_score": f1
    }

def train_loop(model, train_loader, valid_loader, optimizer, device, epochs, model_save_path):
    # This function remains identical to your original code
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_train_loss += loss.item()
            progress_bar.set_postfix(loss=f"{total_train_loss / (i + 1):.4f}")

        avg_train_loss = total_train_loss / len(train_loader)
        valid_metrics = evaluate_loop(model, valid_loader, device)
        
        print(f"Epoch {ep}/{epochs} - Train Loss: {avg_train_loss:.4f} | "
              f"Valid F1: {valid_metrics['f1_score']:.4f}")

        if valid_metrics['f1_score'] > best_valid_f1:
            best_valid_f1 = valid_metrics['f1_score']
            torch.save(model.state_dict(), model_save_path)
            print(f"-> New best model saved with F1-score: {best_valid_f1:.4f}")
    
    print("Training finished.")


# ============== New Helper and Analysis Functions ==============

def get_predictions(model, loader, device):
    """
    Runs the model on the data loader and returns raw predictions and labels.
    """
    model.eval()
    all_labels, all_preds = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Generating Predictions"):
            labels = batch["label"].cpu().numpy()
            
            # Ensure all tensor data is moved to the correct device
            batch_on_device = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch_on_device[k] = v.to(device)
                # Special handling for torch_geometric's Batch object
                elif hasattr(v, 'to'):
                    batch_on_device[k] = v.to(device)
                else:
                    batch_on_device[k] = v
            
            logits, _, _, _ = model(batch_on_device)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_labels.extend(labels)
            all_preds.extend(preds)
    return all_labels, all_preds

def save_test_predictions(model, loader, device, output_path):
    """
    Saves the test set predictions to a CSV file.
    """
    print(f"Saving test predictions to {output_path}...")
    labels, preds = get_predictions(model, loader, device)
    
    df = pd.DataFrame({'label': labels, 'prediction': preds})
    df.to_csv(output_path, index=False)
    print("Predictions saved successfully.")

def calculate_inference_time(model, loader, device):
    """
    Calculates the average inference time per batch.
    """
    model.eval()
    total_time = 0.0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Calculating Inference Time"):
            batch_on_device = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch_on_device[k] = v.to(device)
                elif hasattr(v, 'to'):
                    batch_on_device[k] = v.to(device)
                else:
                    batch_on_device[k] = v

            start_time = time.time()
            _ = model(batch_on_device)
            end_time = time.time()
            total_time += (end_time - start_time)
            
    avg_time = total_time / len(loader)
    print(f"Average inference time per batch: {avg_time:.4f} seconds.")
    return avg_time

def count_parameters(model):
    """
    Calculates the total number of trainable parameters in the model.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def calculate_flops_and_params(model, test_loader, device):
    """
    Calculates FLOPs and parameters using the thop library.
    """
    print("Calculating FLOPs and Parameters...")
    # Get a single batch from the test loader to use as a dummy input
    try:
        dummy_input_batch = next(iter(test_loader))
        
        batch_on_device = {}
        for k, v in dummy_input_batch.items():
            if isinstance(v, torch.Tensor):
                batch_on_device[k] = v.to(device)
            elif hasattr(v, 'to'):
                batch_on_device[k] = v.to(device)
            else:
                batch_on_device[k] = v
                
        flops, params = profile(model, inputs=(batch_on_device,), verbose=False)
        print(f"Total Parameters: {params / 1e6:.2f} M")
        print(f"FLOPs: {flops / 1e9:.2f} GFLOPs")
        return flops, params
    except Exception as e:
        print(f"Could not calculate FLOPs due to an error: {e}")
        print("Falling back to counting parameters only.")
        params = count_parameters(model)
        print(f"Total Parameters: {params / 1e6:.2f} M")
        return None, params

# ============== Main Execution ==============

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", type=str, default="TSEqD_dataset.csv", help="Path to the single dataset CSV file.")
    parser.add_argument("--amr_model_dir", type=str, default="amrlib_models/model_parse_xfm_bart_large-v0_1_0")
    parser.add_argument("--output_dir", type=str, default="SOTA/2025_p1")
    parser.add_argument("--predictions_csv", type=str, default="SOTA/2025_p1/test_predictions_tsedq_multi.csv") # New argument
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--remove_least_frequent", type=int, default=3, help="Number of least frequent classes to remove from the dataset.")
    args = parser.parse_args()

    set_seed(42)
    device = "cuda:3" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    model_save_path = os.path.join(args.output_dir, "tsedq_multi.pth")
    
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
    df_train, df_temp = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    df_valid, df_test = train_test_split(df_temp, test_size=0.5, random_state=42, stratify=df_temp['label'])
    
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

    # --- Tokenizer, Transforms, and AMR Parser (unchanged) ---
    tokenizer = AutoTokenizer.from_pretrained("google/electra-base-discriminator")
    image_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    print("Loading AMR parser model...")
    stog = amrlib.load_stog_model(model_dir=args.amr_model_dir)
    print("AMR model loaded.")

    # --- Datasets and Dataloaders (unchanged) ---
    train_dataset = DisasterDataset(df_train, tokenizer, image_transform, stog)
    valid_dataset = DisasterDataset(df_valid, tokenizer, image_transform, stog)
    test_dataset = DisasterDataset(df_test, tokenizer, image_transform, stog)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4)

    # --- Model and Optimizer (unchanged) ---
    node_feature_dim = len(train_dataset.node_vocab)
    graph_encoder = GraphTransformer(node_feature_dim=node_feature_dim, model_dim=256, num_heads=4, output_dim=768)

    model = CaMN(device=device, num_classes=num_classes, graph_encoder=graph_encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # --- Training Loop (unchanged) ---
    train_loop(model, train_loader, valid_loader, optimizer, device, args.epochs, model_save_path)

    # ============== Final Evaluation and Analysis ==============
    print("\nLoading best model for final analysis...")
    model.load_state_dict(torch.load(model_save_path))
    
    # 1. Run final evaluation on the test set
    test_metrics = evaluate_loop(model, test_loader, device)
    print("\n--- Final Test Metrics ---")
    print(json.dumps(test_metrics, indent=2))

    # 2. Calculate and print Parameters and FLOPs
    print("\n--- Model Complexity ---")
    calculate_flops_and_params(model, test_loader, device)

    # 3. Calculate and print average inference time
    print("\n--- Inference Speed ---")
    calculate_inference_time(model, test_loader, device)

    # 4. Save test set predictions to a CSV file
    print("\n--- Saving Predictions ---")
    save_test_predictions(model, test_loader, device, args.predictions_csv)


if __name__ == "__main__":
    main()

