
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
import pandas as pd
import numpy as np
import random
import os
import time
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

from sklearn.model_selection import train_test_split


try:
    from transformers import BertModel, BertTokenizer
    from torchvision.models import vit_b_16, ViT_B_16_Weights
    from thop import profile
except ImportError as e:
    print(f"Import Error: {e}")
    print("Please install the required packages by running:")
    print("pip install torch torchvision transformers scikit-learn pandas tqdm thop")
    exit()

# Set seed

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DisasterDataset(Dataset):
    def __init__(self, df, label_column):
        self.df = df.reset_index(drop=True)
        self.image_base_path = ""
        self.label_column = label_column

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.image_base_path, row["image_path"].lstrip('/'))
        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, IOError):
            image = Image.new("RGB", (224, 224), (0, 0, 0))

        item = {
            "raw_image": image,
            "raw_text": str(row["text"]),
            "image_path": row["image_path"]
        }
        item["label"] = torch.tensor(int(row[self.label_column]), dtype=torch.long)
        return item


def collate_fn(batch):
    return {
        'raw_images': [b['raw_image'] for b in batch],
        'raw_texts': [b['raw_text'] for b in batch],
        'image_paths': [b['image_path'] for b in batch],
        'label': torch.stack([b['label'] for b in batch])
    }


# Model helpers

class BertTextEncoder(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.model = BertModel.from_pretrained('bert-base-uncased').to(device)

    def forward(self, texts):
        encoded_input = self.tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors='pt').to(self.device)
        return self.model(**encoded_input).last_hidden_state


class ViTImageEncoder(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device
        weights = ViT_B_16_Weights.DEFAULT
        self.model = vit_b_16(weights=weights).to(device)
        self.model.heads = nn.Identity()
        self.transform = weights.transforms()

    def forward(self, images):
        image_tensors = torch.stack([self.transform(img) for img in images]).to(self.device)
        x = self.model._process_input(image_tensors)
        n = x.shape[0]
        batch_class_token = self.model.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = self.model.encoder(x)
        return x[:, 1:, :]


class MultimodalTransformer(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        head_dim = dim // num_heads
        self.num_heads, self.scale = num_heads, head_dim ** -0.5
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, dim * 2, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim))
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text_feat, image_feat):
        q, k, v = self.to_q(text_feat), *self.to_kv(image_feat).chunk(2, dim=-1)
        q = q.view(*q.shape[:-1], self.num_heads, -1).transpose(-2, -3)
        k = k.view(*k.shape[:-1], self.num_heads, -1).transpose(-2, -3)
        v = v.view(*v.shape[:-1], self.num_heads, -1).transpose(-2, -3)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        out = torch.matmul(dots.softmax(dim=-1), v).transpose(-2, -3).reshape(*text_feat.shape)
        text_feat = self.norm(text_feat + self.dropout(self.to_out(out)))
        return text_feat + self.ffn(text_feat)


class MTC_Gate(nn.Module):
    def __init__(self, dim, is_forward):
        super().__init__()
        self.is_forward, self.l1, self.l2 = is_forward, nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)

    def forward(self, V_orig, T_prev, V_prev):
        V_T = torch.maximum(V_orig, V_prev) if self.is_forward else V_orig + V_prev
        M = torch.matmul(self.l1(V_T), self.l2(T_prev).transpose(-1, -2))
        return M.sum(dim=-1).softmax(dim=-1).unsqueeze(-1) * V_T, T_prev



class BiMCF_SingleTask(nn.Module):
    def __init__(self, device, num_classes, embed_dim=768):
        super().__init__()
        self.device = device
        self.task_names = ['task1', 'task2']
        self.text_encoder = BertTextEncoder(device)
        self.image_encoder = ViTImageEncoder(device)
        self.forward_gates = nn.ModuleDict({task: MTC_Gate(embed_dim, True) for task in self.task_names})
        self.forward_transformers = nn.ModuleDict({task: MultimodalTransformer(embed_dim) for task in self.task_names})
        self.backward_gates = nn.ModuleDict({task: MTC_Gate(embed_dim, False) for task in reversed(self.task_names)})
        self.backward_transformers = nn.ModuleDict({task: MultimodalTransformer(embed_dim) for task in reversed(self.task_names)})
        self.classifier = nn.Linear(embed_dim * 2 * len(self.task_names), num_classes)

    def forward(self, batch):
        T_orig = self.text_encoder(batch["raw_texts"])
        V_orig = self.image_encoder(batch["raw_images"])

        forward_outputs, backward_outputs = {}, {}
        V_prev_f, T_prev_f = V_orig, T_orig
        for task in self.task_names:
            V_gated_f, _ = self.forward_gates[task](V_orig, T_prev_f, V_prev_f)
            T_out_f = self.forward_transformers[task](T_orig, V_gated_f)
            forward_outputs[task], V_prev_f, T_prev_f = T_out_f[:, 0, :], V_gated_f, T_out_f

        V_prev_b, T_prev_b = V_orig, T_orig
        for task in reversed(self.task_names):
            V_gated_b, _ = self.backward_gates[task](V_orig, T_prev_b, V_prev_b)
            T_out_b = self.backward_transformers[task](T_orig, V_gated_b)
            backward_outputs[task], V_prev_b, T_prev_b = T_out_b[:, 0, :], V_gated_b, T_out_b

        concat_features = torch.cat([
            forward_outputs[task] for task in self.task_names
        ] + [
            backward_outputs[task] for task in self.task_names
        ], dim=1)

        logits = self.classifier(concat_features)
        labels = batch['label'].to(self.device)
        loss = None
        if -1 not in labels:
            loss = F.cross_entropy(logits, labels)
        return logits, {'loss': loss}


def evaluate_loop(model, loader, device, desc="Evaluating"):
    model.eval()
    all_labels, all_preds = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, leave=False):
            logits, _ = model(batch)
            all_labels.extend(batch["label"].cpu().numpy())
            all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())

    p, r, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)
    metrics = {
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": p,
        "recall": r,
        "f1_score": f1
    }
    return metrics


def train_loop(model, train_loader, valid_loader, optimizer, device, epochs, save_path):
    best_f1 = -1.0
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs}")
        for batch in pbar:
            optimizer.zero_grad()
            loss = model(batch)[1]['loss']
            if loss is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
            pbar.set_postfix(loss=f"{total_loss / len(pbar):.4f}" if len(pbar) > 0 else "NA")

        valid_metrics = evaluate_loop(model, valid_loader, device, desc="Validating")
        avg_f1 = valid_metrics["f1_score"]
        print(f"Epoch {ep} | Valid F1: {avg_f1:.4f} | Train Loss: {total_loss/len(train_loader) if len(train_loader) > 0 else 0:.4f}")
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            torch.save(model.state_dict(), save_path)
            print(f"-> Best model saved with F1: {best_f1:.4f}")


def calculate_parameters(model):
    print(f"Total trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")


def calculate_flops(model, loader):
    try:
        macs, _ = profile(model, inputs=(next(iter(loader)),), verbose=False)
        print(f"FLOPs (G): {macs * 2 / 1e9:.2f} GFLOPs")
    except Exception as e:
        print(f"FLOPs calculation failed: {e}")


def calculate_inference_time(model, loader, device, num_batches=50):
    model.eval()
    total_time = 0
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, total=min(num_batches, len(loader)), desc="Inference Timing", leave=False)):
            if i >= num_batches:
                break
            start = time.time()
            _ = model(batch)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            if i > 0:
                total_time += (time.time() - start)
    avg_time = total_time / max(1, min(num_batches, len(loader)) - 1)
    print(f"Average inference time per batch: {avg_time * 1000:.2f} ms")


def save_test_predictions(model, loader, device, output_dir, label_map_inv):
    model.eval()
    all_preds, all_paths = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Saving Predictions", leave=False):
            all_paths.extend(batch['image_paths'])
            logits, _ = model(batch)
            all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())

    df_results = pd.DataFrame({'image_path': all_paths})
    df_results['predicted_id'] = all_preds
    df_results['predicted_label'] = df_results['predicted_id'].map(label_map_inv)

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "test_predictions_tsedq_multi_solo.csv")
    df_results[['image_path', 'predicted_label']].to_csv(save_path, index=False)
    print(f"Test predictions saved to: {save_path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", type=str, default="TSEqD_dataset.csv", help="Path to the single dataset CSV file.")
    parser.add_argument('--output_dir', type=str, default='SOTA/2025_p2')
    parser.add_argument('--label_column', type=str, default = "label", help='Name of the label column in the dataset')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1.5e-5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument("--remove_least_frequent", type=int, default=3, help="Number of least frequent classes to remove from the dataset.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = 'cuda:1' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    df = pd.read_csv(args.data_csv)
    
    print("\n" + "="*30)
    print("--- Performing 80/10/10 Stratified Split ---")
    df['label'] = df['text_info_type']
    df_train, df_temp = train_test_split(df, test_size=0.2, random_state=args.seed, stratify=df['label'])
    df_valid, df_test = train_test_split(df_temp, test_size=0.5, random_state=args.seed, stratify=df_temp['label'])
    
        

    # --- MODIFIED: Analyze and remove least frequent classes ---
    print("\n" + "="*30)
    print("--- Class Filtering Step ---")
    
    # Get class counts sorted from most to least frequent
    class_counts = df_train[args.label_column].value_counts()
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
    df_train = df_train[df_train[args.label_column].isin(labels_to_keep)].copy()
    df_valid = df_valid[df_valid[args.label_column].isin(labels_to_keep)].copy()
    df_test = df_test[df_test[args.label_column].isin(labels_to_keep)].copy()

    print(f"\nTraining samples after filtering: {len(df_train)}")
    print(f"Validation samples after filtering: {len(df_valid)}")
    print(f"Test samples after filtering: {len(df_test)}")
    print("="*30 + "\n")

    # --- Create label map from the remaining classes ---
    unique_labels = sorted(df_train[args.label_column].dropna().unique())
    label_map = {label: i for i, label in enumerate(unique_labels)}
    label_map_inv = {i: label for label, i in label_map.items()}
    num_classes = len(label_map)
    print(f"Proceeding with {num_classes} classes: {list(label_map.keys())}")

    for df in [df_train, df_valid, df_test]:
        df[args.label_column] = df[args.label_column].map(label_map)
        df.dropna(subset=[args.label_column], inplace=True)

    path_to_remove = "/home/crisis1/Crisis_Data/Crisis_final_data/3.TSE_dataset/"
    for d in [df_train, df_valid, df_test]:
        if "image_path" in d.columns:
            d.loc[:, "image_path"] = d["image_path"].str.replace(path_to_remove, "", regex=False)

    train_loader = DataLoader(DisasterDataset(df_train, args.label_column), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(DisasterDataset(df_valid, args.label_column), batch_size=args.batch_size, collate_fn=collate_fn, num_workers=4)
    test_loader = DataLoader(DisasterDataset(df_test, args.label_column), batch_size=args.batch_size, collate_fn=collate_fn, num_workers=4)

    model = BiMCF_SingleTask(device, num_classes=len(unique_labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    save_path = os.path.join(args.output_dir, 'tsedq_multi_solo.pth')

    train_loop(model, train_loader, valid_loader, optimizer, device, args.epochs, save_path)

    print("Loading best model for final evaluation...")
    model.load_state_dict(torch.load(save_path, map_location=device))

    calculate_parameters(model)
    calculate_flops(model, test_loader)
    calculate_inference_time(model, test_loader, device)

    print("Final evaluation on test set:")
    metrics = evaluate_loop(model, test_loader, device)
    for key, val in metrics.items():
        print(f"{key.title()}: {val:.4f}")

    save_test_predictions(model, test_loader, device, args.output_dir, label_map_inv)

