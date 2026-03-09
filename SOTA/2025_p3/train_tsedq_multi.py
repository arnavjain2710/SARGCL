import argparse
import os
import random
import time
import numpy as np
import pandas as pd
import spacy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
import timm
from torch_geometric.nn import GCNConv
from torch_geometric.utils import dense_to_sparse

try:
    from thop import profile
    IS_THOP_AVAILABLE = True
except ImportError:
    IS_THOP_AVAILABLE = False
    
from sklearn.model_selection import train_test_split

# ============== Utilities ==============

def set_seed(seed: int = 42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def build_word_graph(texts, nlp, window_size=2):
    word_counts, co_occurrence_counts = {}, {}
    num_windows = 0
    vocab = set()
    for text in texts:
        tokens = [token.text.lower() for token in nlp(text) if not token.is_stop and not token.is_punct]
        vocab.update(tokens)
        if len(tokens) < window_size: continue
        for i in range(len(tokens) - window_size + 1):
            window = tokens[i:i + window_size]
            num_windows += 1
            for word in set(window):
                word_counts[word] = word_counts.get(word, 0) + 1
            for j in range(len(window)):
                for k in range(j + 1, len(window)):
                    w1, w2 = sorted((window[j], window[k]))
                    co_occurrence_counts[(w1, w2)] = co_occurrence_counts.get((w1, w2), 0) + 1
    vocab = sorted(list(vocab))
    word_to_idx = {word: i for i, word in enumerate(vocab)}
    adj = np.zeros((len(vocab), len(vocab)))
    if num_windows > 0:
        for (w1, w2), count in co_occurrence_counts.items():
            if w1 in word_to_idx and w2 in word_to_idx:
                p_w1, p_w2 = word_counts.get(w1, 0) / num_windows, word_counts.get(w2, 0) / num_windows
                p_w1_w2 = count / num_windows
                if p_w1 > 0 and p_w2 > 0 and p_w1_w2 > 0:
                    pmi = np.log(p_w1_w2 / (p_w1 * p_w2))
                    if pmi > 0:
                        adj[word_to_idx[w1], word_to_idx[w2]] = adj[word_to_idx[w2], word_to_idx[w1]] = pmi
    word_vectors = torch.tensor(np.array([nlp(word).vector for word in vocab]), dtype=torch.float)
    return adj, word_vectors, word_to_idx

# ============== Model Components ==============

class GCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.2):
        super().__init__()
        self.convs = nn.ModuleList([GCNConv(in_channels, hidden_channels)])
        for _ in range(num_layers - 2): self.convs.append(GCNConv(hidden_channels, hidden_channels))
        self.convs.append(GCNConv(hidden_channels, out_channels))
        self.dropout = dropout

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class TextFeatureExtractor(nn.Module):
    def __init__(self, embed_dim, hidden_dim, gcn_word_graph_edges, gcn_word_vectors, word_to_idx, nlp, device):
        super().__init__()
        self.nlp, self.word_to_idx, self.device = nlp, word_to_idx, device
        self.gcn_word_graph_edges = gcn_word_graph_edges.to(device)
        self.gcn_word_vectors = gcn_word_vectors.to(device)
        self.bilstm = nn.LSTM(embed_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.attn_sent = nn.Linear(hidden_dim * 2, 1)
        self.word_gcn = GCN(embed_dim, hidden_dim, hidden_dim * 2)
        self.attn_fusion_sent, self.attn_fusion_gram = nn.Linear(hidden_dim * 2, hidden_dim * 2), nn.Linear(hidden_dim * 2, hidden_dim * 2)
        self.attn_fusion_v = nn.Linear(hidden_dim * 2, 1)

    def forward(self, texts):
        sent_features, gram_features = [], []
        gcn_out = self.word_gcn(self.gcn_word_vectors, self.gcn_word_graph_edges)
        for text in texts: # `texts` is now a list of strings
            tokens = [self.nlp(t).vector for t in text.split()] or [np.zeros(self.nlp.vocab.vectors_length)]
            embedded = torch.tensor(tokens, dtype=torch.float).unsqueeze(0).to(self.device)
            lstm_out, _ = self.bilstm(embedded)
            attn_weights = F.softmax(self.attn_sent(lstm_out), dim=1)
            sent_feature = torch.sum(lstm_out * attn_weights, dim=1)
            word_indices = [self.word_to_idx.get(t.lower(), -1) for t in text.split() if t.lower() in self.word_to_idx]
            gram_feature = gcn_out[word_indices].mean(dim=0).unsqueeze(0) if word_indices else torch.zeros_like(sent_feature)
            sent_features.append(sent_feature); gram_features.append(gram_feature)
        c_sent, c_gram = torch.cat(sent_features), torch.cat(gram_features)
        w_sent, w_gram = self.attn_fusion_sent(c_sent), self.attn_fusion_gram(c_gram)
        a_sent, a_gram = self.attn_fusion_v(torch.tanh(w_sent)), self.attn_fusion_v(torch.tanh(w_gram))
        alpha = F.softmax(torch.cat([a_sent, a_gram], dim=1), dim=1)
        return alpha[:, 0].unsqueeze(1) * c_sent + alpha[:, 1].unsqueeze(1) * c_gram

class ImageFeatureExtractor(nn.Module):
    def __init__(self, embed_dim, num_heads=8, num_layers=2):
        super().__init__()
        self.cnn = timm.create_model('resnet50', pretrained=True, features_only=True)
        self.cnn_to_transformer = nn.Linear(self.cnn.feature_info[-1]['num_chs'], embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

    def forward(self, images):
        cnn_features = self.cnn(images)[-1].flatten(2).permute(0, 2, 1)
        transformer_input = self.cnn_to_transformer(cnn_features)
        cls_tokens = self.cls_token.expand(transformer_input.shape[0], -1, -1)
        transformer_output = self.transformer(torch.cat((cls_tokens, transformer_input), dim=1))
        return transformer_output[:, 0, :]

class AutoencoderGCN(nn.Module):
    def __init__(self, input_dim, ae_hidden_dim, gcn_hidden_dim, output_dim, n_layers=1, dropout=0.2):
        super().__init__()
        self.encoders, self.decoders, self.gcns = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in range(n_layers):
            self.encoders.append(nn.Linear(input_dim if i==0 else ae_hidden_dim, ae_hidden_dim))
            self.decoders.append(nn.Linear(ae_hidden_dim, input_dim))
            self.gcns.append(GCN(input_dim if i==0 else output_dim, gcn_hidden_dim, output_dim, num_layers=1, dropout=dropout))

    def forward(self, x, adj, epsilon=0.5):
        z_integrated, h_dec = x, x
        edge_index, _ = dense_to_sparse(adj)
        for encoder, decoder, gcn in zip(self.encoders, self.decoders, self.gcns):
            h_enc = F.relu(encoder(h_dec))
            h_dec = F.relu(decoder(h_enc))
            z_gcn = gcn(z_integrated, edge_index)
            z_integrated = (1 - epsilon) * z_gcn + epsilon * h_dec
        return z_integrated

class MultimodalMultilayerGraphModel(nn.Module):
    def __init__(self, num_classes, text_feat_dim, img_feat_dim, gcn_word_graph_edges, gcn_word_vectors, word_to_idx, nlp, device, **kwargs):
        super().__init__()
        self.device, self.epsilon, self.dropout = device, kwargs.get('epsilon', 0.5), kwargs.get('dropout', 0.2)
        self.text_extractor = TextFeatureExtractor(300, text_feat_dim//2, gcn_word_graph_edges, gcn_word_vectors, word_to_idx, nlp, device)
        self.text_integration = AutoencoderGCN(text_feat_dim, text_feat_dim//2, text_feat_dim//2, text_feat_dim, dropout=self.dropout)
        self.image_extractor = ImageFeatureExtractor(img_feat_dim)
        self.image_integration = AutoencoderGCN(img_feat_dim, img_feat_dim//2, img_feat_dim//2, img_feat_dim, dropout=self.dropout)
        multimodal_dim = text_feat_dim + img_feat_dim
        self.multimodal_gcn = GCN(multimodal_dim, multimodal_dim, multimodal_dim, num_layers=2, dropout=self.dropout)
        self.fusion_attn_w, self.fusion_attn_v = nn.Linear(multimodal_dim, multimodal_dim), nn.Linear(multimodal_dim, 1)
        self.classifier = nn.Linear(multimodal_dim, num_classes)

    def forward(self, item):
        texts, images = item['texts'], item['images'].to(self.device)
        text_features, image_features = self.text_extractor(texts), self.image_extractor(images)
        text_adj, image_adj = self.build_graph(text_features), self.build_graph(image_features)
        text_integrated, image_integrated = self.text_integration(text_features, text_adj, self.epsilon), self.image_integration(image_features, image_adj, self.epsilon)
        text_event_feature = text_integrated.mean(dim=0, keepdim=True)
        image_event_feature = image_integrated.mean(dim=0, keepdim=True)
        multimodal_features = torch.cat([text_event_feature, image_event_feature], dim=1)
        final_adj = torch.ones((1, 1), device=self.device)
        final_edge_index, _ = dense_to_sparse(final_adj)
        gcn_out = self.multimodal_gcn(multimodal_features, final_edge_index)
        return self.classifier(gcn_out)

    def build_graph(self, features):
        features_norm = F.normalize(features, p=2, dim=-1)
        return torch.matmul(features_norm, features_norm.T)

class CrisisGroupDataset(Dataset):
    def __init__(self, df, nlp, num_texts=3, num_images=4, img_base_path=""):
        self.df = df.reset_index(drop=True)
        self.nlp, self.num_texts, self.num_images = nlp, num_texts, num_images
        self.image_base_path = img_base_path
        self.transform = Compose([Resize((224, 224)), ToTensor(), Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
        self.valid_indices = range(len(df) - max(num_texts, num_images) + 1)

    def __len__(self): return len(self.valid_indices)

    def __getitem__(self, idx):
        start_idx = self.valid_indices[idx]
        text_rows, image_rows = self.df.iloc[start_idx:start_idx+self.num_texts], self.df.iloc[start_idx:start_idx+self.num_images]
        texts = [str(row['text']) for _, row in text_rows.iterrows()]
        images, image_paths = [], []
        for _, row in image_rows.iterrows():
            img_path = os.path.join(self.image_base_path, row["image_path"].lstrip('/'))
            image_paths.append(img_path)
            try: img = Image.open(img_path).convert("RGB")
            except (FileNotFoundError, IOError): img = Image.new("RGB", (224, 224))
            images.append(self.transform(img))
        return {"texts": texts, "images": torch.stack(images), "label": torch.tensor(int(self.df.iloc[start_idx]['label']), dtype=torch.long), "image_path": image_paths[0]}

# ============== Analysis & Helper Functions ==============

def calculate_parameters(model):
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {num_params:,}")

def calculate_flops(model, loader, device):
    if not IS_THOP_AVAILABLE:
        print("FLOPs calculation skipped: `thop` package not installed.")
        return
    model.eval()
    sample_item = next(iter(loader))
    # Correctly un-batch the single item before profiling
    item = {
        'texts': sample_item['texts'][0],
        'images': sample_item['images'][0],
        'label': sample_item['label'][0],
        'image_path': sample_item['image_path'][0]
    }
    try:
        macs, _ = profile(model, inputs=(item,), verbose=False)
        flops = macs * 2
        print(f"FLOPs (GFLOPs): {flops / 1e9:.2f}")
    except Exception as e:
        print(f"Could not calculate FLOPs: {e}")

def calculate_inference_time(model, loader, device, num_items=50):
    model.eval()
    total_time = 0
    # Warmup
    for i, batch in enumerate(loader):
        if i >= 5: break
        item = {'texts': batch['texts'][0], 'images': batch['images'][0], 'label': batch['label'][0]}
        with torch.no_grad(): _ = model(item)
        if device.startswith('cuda'): torch.cuda.synchronize()

    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, total=num_items, desc="Inference Time Test")):
            if i >= num_items: break
            item = {'texts': batch['texts'][0], 'images': batch['images'][0], 'label': batch['label'][0]}
            start_time = time.time()
            _ = model(item)
            if device.startswith('cuda'): torch.cuda.synchronize()
            end_time = time.time()
            total_time += (end_time - start_time)

    avg_time = total_time / num_items if num_items > 0 else 0
    print(f"Average inference time per item: {avg_time * 1000:.2f} ms")

def save_predictions(model, loader, device, output_path, label_map_inv):
    model.eval()
    results = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Saving Predictions"):
            item = {'texts': batch['texts'][0], 'images': batch['images'][0], 'label': batch['label'][0], 'image_path': batch['image_path'][0]}
            logits = model(item)
            pred = logits.argmax(dim=1).item()
            true_label = item["label"].item()
            results.append({"image_path": item["image_path"], "predicted_label": label_map_inv.get(pred, pred), "true_label": label_map_inv.get(true_label, true_label)})
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")

# ============== Training & Evaluation ==============

def train_eval_loop(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, all_labels, all_preds = 0, [], []
    
    desc = "Training" if is_train else "Evaluating"
    for batch in tqdm(loader, desc=desc):
        # CORRECTLY UN-BATCH THE SINGLE ITEM
        item = {
            'texts': batch['texts'][0],
            'images': batch['images'][0],
            'label': batch['label'][0],
            'image_path': batch['image_path'][0]
        }
        
        if is_train: optimizer.zero_grad()
        
        with torch.set_grad_enabled(is_train):
            logits = model(item)
            label = item['label'].unsqueeze(0).to(device)
            loss = criterion(logits, label)
            if is_train:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        all_labels.append(label.item())
        all_preds.append(logits.argmax(dim=1).item())

    metrics = {"loss": total_loss / len(loader.dataset)}
    if all_labels:
        accuracy = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)
        metrics.update({"accuracy": accuracy, "precision": precision, "recall": recall, "f1_score": f1})
    return metrics

def main():
    parser = argparse.ArgumentParser(description="Implementation of MMLGM paper.")
    parser.add_argument("--data_csv", type=str, default="TSEqD_dataset.csv", help="Path to the single dataset CSV file.")
    parser.add_argument("--output_dir", default="SOTA/2025_p3")
    parser.add_argument("--epochs", type=int, default=20); parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epsilon", type=float, default=0.5); parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--remove_least_frequent", type=int, default=3, help="Number of least frequent classes to remove from the dataset.")
    args = parser.parse_args()

    set_seed(args.seed); device = "cuda:1" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    model_save_path = os.path.join(args.output_dir, "best_model_tsedq_multi.pth")
    preds_save_path = os.path.join(args.output_dir, "test_predictions_tsedq_multi.csv")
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

    nlp = spacy.load("en_core_web_md")
    gcn_word_adj, gcn_word_vectors, word_to_idx = build_word_graph(df_train['text'].tolist(), nlp)
    gcn_word_graph_edges, _ = dense_to_sparse(torch.from_numpy(gcn_word_adj).float())

    train_ds, valid_ds, test_ds = [CrisisGroupDataset(df, nlp) for df in [df_train, df_valid, df_test]]
    
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=4)
    valid_loader = DataLoader(valid_ds, batch_size=1, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4)
    
    model_args = {'num_classes': len(label_map), 'text_feat_dim': 512, 'img_feat_dim': 512, 'gcn_word_graph_edges': gcn_word_graph_edges, 'gcn_word_vectors': gcn_word_vectors, 'word_to_idx': word_to_idx, 'nlp': nlp, 'device': device, 'epsilon': args.epsilon, 'dropout': args.dropout}
    model = MultimodalMultilayerGraphModel(**model_args).to(device)
    optimizer, criterion = torch.optim.Adam(model.parameters(), lr=args.lr), nn.CrossEntropyLoss()

    best_valid_f1 = -1
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_eval_loop(model, train_loader, criterion, device, optimizer)
        valid_metrics = train_eval_loop(model, valid_loader, criterion, device)
        print(f"Epoch {epoch}/{args.epochs} - Train Loss: {train_metrics['loss']:.4f} | Valid F1: {valid_metrics.get('f1_score', 0):.4f}")
        if valid_metrics.get('f1_score', -1) > best_valid_f1:
            best_valid_f1 = valid_metrics['f1_score']
            torch.save(model.state_dict(), model_save_path)
            print(f"-> New best model saved with F1: {best_valid_f1:.4f}")
    
    print("\n" + "="*30)
    print("Loading best model for final evaluation and analysis...")
    if os.path.exists(model_save_path):
        model.load_state_dict(torch.load(model_save_path))
        
        print("\n--- Final Test Set Evaluation ---")
        test_metrics = train_eval_loop(model, test_loader, criterion, device)
        for k, v in test_metrics.items():
            print(f"  - Test {k.replace('_', ' ').title()}: {v:.4f}")
        
        print("\n--- Model Analysis ---")
        calculate_parameters(model)
        calculate_flops(model, test_loader, device)
        calculate_inference_time(model, test_loader, device)

        print("\n--- Saving Test Predictions ---")
        save_predictions(model, test_loader, device, preds_save_path, label_map_inv)
    else:
        print("No best model was saved. Skipping final evaluation and analysis.")
    
    print("="*30 + "\n")

if __name__ == "__main__":
    main()
