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
import argparse
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

# Attempt to import necessary libraries, with user-friendly error messages
try:
    from transformers import BertModel, BertTokenizer
    from torchvision.models import vit_b_16, ViT_B_16_Weights
    from thop import profile
except ImportError as e:
    print(f"Import Error: {e}")
    print("Please install the required packages by running:")
    print("pip install torch torchvision transformers scikit-learn pandas tqdm thop")
    exit()

# ============== UTILITY: SET SEED ==============
def set_seed(seed: int = 42):
    """Sets the seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ============== DATASET and DATALOADER ==============
class DisasterDataset(Dataset):
    """
    Custom dataset that reads from the merged dataframe.
    It provides raw text and PIL images to be processed by the model's internal encoders.
    """
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.image_base_path = "CrisisMMD_v2.0" # Make sure this folder is in your working directory
        self.task_names = ['task1', 'task2']

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.image_base_path, row["image"].lstrip('/'))

        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, IOError):
            # If an image is missing, create a black placeholder
            image = Image.new("RGB", (224, 224), (0, 0, 0))

        item = {
            "raw_image": image,
            "raw_text": str(row["tweet_text"]),
            "image_path": row["image"] # Pass image path for saving predictions
        }
        for task in self.task_names:
            item[task] = torch.tensor(int(row[task]), dtype=torch.long)

        return item

def collate_fn(batch):
    """
    Custom collate function to handle batches of raw text and images.
    """
    return {
        'raw_images': [b['raw_image'] for b in batch],
        'raw_texts': [b['raw_text'] for b in batch],
        'image_paths': [b['image_path'] for b in batch],
        'task1': torch.stack([b['task1'] for b in batch]),
        'task2': torch.stack([b['task2'] for b in batch])
    }

# ============== MODEL: ENCODERS and BiMCF Architecture ==============
class BertTextEncoder(nn.Module):
    """Encapsulates BERT model and tokenizer."""
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.model = BertModel.from_pretrained('bert-base-uncased').to(device)

    def forward(self, texts):
        encoded_input = self.tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors='pt').to(self.device)
        return self.model(**encoded_input).last_hidden_state

class ViTImageEncoder(nn.Module):
    """Encapsulates ViT model and its specific preprocessing."""
    def __init__(self, device):
        super().__init__()
        self.device = device
        weights = ViT_B_16_Weights.DEFAULT
        self.model = vit_b_16(weights=weights).to(device)
        self.model.heads = nn.Identity()  # Remove the final classification head
        self.transform = weights.transforms()

    def forward(self, images):
        image_tensors = torch.stack([self.transform(img) for img in images]).to(self.device)
        # Extract patch features from ViT
        x = self.model._process_input(image_tensors)
        n = x.shape[0]
        batch_class_token = self.model.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = self.model.encoder(x)
        return x[:, 1:, :] # Return only patch embeddings, excluding the [CLS] token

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

class BiMCF_BERT_ViT(nn.Module):
    def __init__(self, device, num_classes_task1, num_classes_task2, embed_dim=768):
        super().__init__()
        self.device, self.task_names = device, ['task1', 'task2']
        self.text_encoder, self.image_encoder = BertTextEncoder(device), ViTImageEncoder(device)
        self.forward_gates = nn.ModuleDict({task: MTC_Gate(embed_dim, True) for task in self.task_names})
        self.forward_transformers = nn.ModuleDict({task: MultimodalTransformer(embed_dim) for task in self.task_names})
        self.backward_gates = nn.ModuleDict({task: MTC_Gate(embed_dim, False) for task in reversed(self.task_names)})
        self.backward_transformers = nn.ModuleDict({task: MultimodalTransformer(embed_dim) for task in reversed(self.task_names)})
        self.classifiers = nn.ModuleDict({
            'task1': nn.Linear(embed_dim * 2, num_classes_task1),
            'task2': nn.Linear(embed_dim * 2, num_classes_task2)
        })

    def forward(self, batch, lambda_task1=1.0, lambda_task2=1.0):
        T_orig, V_orig = self.text_encoder(batch["raw_texts"]), self.image_encoder(batch["raw_images"])
        labels = {task: batch[task].to(self.device) for task in self.task_names}
        forward_outputs, backward_outputs, logits, losses = {}, {}, {}, {}
        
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
            
        total_loss = 0.0
        task_lambdas = {'task1': lambda_task1, 'task2': lambda_task2}
        for task in self.task_names:
            logits[task] = self.classifiers[task](torch.cat([forward_outputs[task], backward_outputs[task]], dim=1))
            if -1 not in labels[task]:
                loss = F.cross_entropy(logits[task], labels[task])
                losses[task], total_loss = loss, total_loss + task_lambdas[task] * loss
        
        losses['total'] = total_loss
        return logits, losses

# ============== HELPER FUNCTIONS: Training, Evaluation, Analysis ==============
def merge_and_prepare_data(task1_path, task2_path):
    try:
        df1, df2 = pd.read_csv(task1_path, sep='\t'), pd.read_csv(task2_path, sep='\t')
        merged = pd.merge(df1, df2, on=['image', 'tweet_text'], suffixes=('_t1', '_t2'))
        return merged.rename(columns={'label_t1': 'task1', 'label_t2': 'task2'})
    except FileNotFoundError as e:
        print(f"Error merging files: {e}."); return None

def evaluate_loop(model, loader, device, desc="Evaluating"):
    model.eval()
    all_labels, all_preds = {t: [] for t in model.task_names}, {t: [] for t in model.task_names}
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, leave=False):
            logits, _ = model(batch)
            for task in model.task_names:
                all_labels[task].extend(batch[task].cpu().numpy())
                all_preds[task].extend(torch.argmax(logits[task], dim=1).cpu().numpy())
    metrics = {}
    for task in model.task_names:
        p, r, f1, _ = precision_recall_fscore_support(all_labels[task], all_preds[task], average='macro', zero_division=0)
        metrics[task] = {"accuracy": accuracy_score(all_labels[task], all_preds[task]), "precision": p, "recall": r, "f1_score": f1}
    return metrics

def train_loop(model, train_loader, valid_loader, optimizer, device, epochs, lambdas, save_path):
    best_f1 = -1.0
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs}")
        for batch in pbar:
            optimizer.zero_grad()
            loss = model(batch, **lambdas)[1]["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=f"{total_loss / len(pbar):.4f}")
        
        valid_metrics = evaluate_loop(model, valid_loader, device, desc="Validating")
        avg_f1 = np.mean([valid_metrics[t]['f1_score'] for t in model.task_names])
        print(f"\nEpoch {ep} | Avg Valid F1: {avg_f1:.4f} | Train Loss: {total_loss/len(train_loader):.4f}")
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            torch.save(model.state_dict(), save_path); print(f"-> Best model saved with F1: {best_f1:.4f}")

def calculate_parameters(model):
    print(f"Total trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

def calculate_flops(model, loader):
    try:
        macs, _ = profile(model, inputs=(next(iter(loader)),), verbose=False)
        print(f"FLOPs (G): {macs * 2 / 1e9:.2f} GFLOPs")
    except Exception as e: print(f"FLOPs calculation failed: {e}")

def calculate_inference_time(model, loader, device, num_batches=50):
    model.eval(); total_time = 0
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, total=min(num_batches, len(loader)), desc="Inference Timing", leave=False)):
            if i >= num_batches: break
            start = time.time()
            _ = model(batch)
            if device.startswith("cuda"): torch.cuda.synchronize()
            if i > 0: total_time += (time.time() - start)
    avg_time = total_time / max(1, min(num_batches, len(loader)) - 1)
    print(f"Average inference time per batch: {avg_time * 1000:.2f} ms")

def save_test_predictions(model, loader, device, output_dir, label_maps_inv):
    model.eval(); all_preds, all_paths = {t: [] for t in model.task_names}, []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Saving Predictions", leave=False):
            all_paths.extend(batch['image_paths'])
            logits, _ = model(batch)
            for task in model.task_names:
                all_preds[task].extend(torch.argmax(logits[task], dim=1).cpu().numpy())
    
    df_results = pd.DataFrame({'image_path': all_paths})
    for task in model.task_names:
        df_results[f'predicted_{task}_id'] = all_preds[task]
        df_results[f'predicted_{task}_label'] = df_results[f'predicted_{task}_id'].map(label_maps_inv[task])
    
    save_path = os.path.join(output_dir, "test_predictions.csv")
    df_results[['image_path', 'predicted_task1_label', 'predicted_task2_label']].to_csv(save_path, index=False)
    print(f"Test predictions saved to: {save_path}")

# ============== MAIN EXECUTION BLOCK ==============
def main():
    parser = argparse.ArgumentParser(description="BiMCF using BERT and ViT")
    # File Paths
    parser.add_argument("--train_task1_csv", type=str, default="/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_train.tsv")
    parser.add_argument("--train_task2_csv", type=str, default="/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_humanitarian_text_img_agreed_lab_train.tsv")
    parser.add_argument("--valid_task1_csv", type=str, default="/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_dev.tsv")
    parser.add_argument("--valid_task2_csv", type=str, default="/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_humanitarian_text_img_agreed_lab_dev.tsv")
    parser.add_argument("--test_task1_csv", type=str, default="/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_test.tsv")
    parser.add_argument("--test_task2_csv", type=str, default="/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_humanitarian_text_img_agreed_lab_test.tsv")
    parser.add_argument("--output_dir", type=str, default="SOTA/2025_p2", help="Directory for models and predictions.")
    # Training Hyperparameters
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--lambda_task1", type=float, default=1.0)
    parser.add_argument("--lambda_task2", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # --- Setup ---
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")

    # --- Data Loading ---
    df_train = merge_and_prepare_data(args.train_task1_csv, args.train_task2_csv)
    df_valid = merge_and_prepare_data(args.valid_task1_csv, args.valid_task2_csv)
    df_test = merge_and_prepare_data(args.test_task1_csv, args.test_task2_csv)
    if any(df is None for df in [df_train, df_valid, df_test]): return

    # --- Label Mapping ---
    label_maps, label_maps_inv, num_classes = {}, {}, {}
    for task in ['task1', 'task2']:
        labels = sorted(df_train[task].dropna().unique())
        label_maps[task] = {label: i for i, label in enumerate(labels)}
        label_maps_inv[task] = {i: label for label, i in label_maps[task].items()}
        num_classes[task] = len(labels)
        for df in [df_train, df_valid, df_test]: df[task] = df[task].map(label_maps[task])
    
    # --- Datasets and DataLoaders ---
    train_loader = DataLoader(DisasterDataset(df_train), args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(DisasterDataset(df_valid), args.batch_size, collate_fn=collate_fn, num_workers=4)
    test_loader = DataLoader(DisasterDataset(df_test), args.batch_size, collate_fn=collate_fn, num_workers=4)

    # --- Model Training ---
    model = BiMCF_BERT_ViT(device, num_classes['task1'], num_classes['task2']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model_save_path = os.path.join(args.output_dir, "best_model.pth")
    
    train_loop(model, train_loader, valid_loader, optimizer, device, args.epochs,
               {'lambda_task1': args.lambda_task1, 'lambda_task2': args.lambda_task2}, model_save_path)

    # --- Final Evaluation ---
    print("\n" + "="*30 + "\nLoading best model for final evaluation...")
    best_model = BiMCF_BERT_ViT(device, num_classes['task1'], num_classes['task2']).to(device)
    best_model.load_state_dict(torch.load(model_save_path, map_location=device))
    
    print("\n--- Model Analysis ---")
    calculate_parameters(best_model)
    calculate_flops(best_model, test_loader)
    calculate_inference_time(best_model, test_loader, device)
    
    print("\n--- Final Test Set Evaluation ---")
    test_metrics = evaluate_loop(best_model, test_loader, device, desc="Testing")
    for task, metrics in test_metrics.items():
        print(f"  - Task: {task.title()}")
        for name, val in metrics.items(): print(f"    - Test {name.replace('_', ' ').title()}: {val:.4f}")

    save_test_predictions(best_model, test_loader, device, args.output_dir, label_maps_inv)
    print("\nScript finished." + "\n" + "="*30)

if __name__ == "__main__":
    main()
