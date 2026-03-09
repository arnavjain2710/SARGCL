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

from sklearn.model_selection import train_test_split


# Transformers and CLIP
from transformers import BlipForConditionalGeneration, BlipProcessor
import clip


# spaCy for dependency parsing
import spacy


# --- NEW: Added for metrics calculation ---
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
from thop import profile # For FLOPs calculation


from torchvision import transforms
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

def collate_fn(batch):
    keys = ["pixel_values", "input_ids", "label"]
    out = {k: torch.stack([b[k] for b in batch], dim=0) for k in keys}
    out["raw_images"] = [b["raw_image"] for b in batch]
    out["raw_texts"] = [b["raw_text"] for b in batch]
    out["image_paths"] = [b["image_path"] for b in batch]
    return out

# ============== Dataset ==============


class DisasterDataset(Dataset):
    """
    Updated Dataset to handle pre-cleaned image paths and a specified root directory.
    """
    def __init__(self, df, clip_preprocess, image_root_dir, max_len=77):
        self.df = df.reset_index(drop=True)
        self.clip_preprocess = clip_preprocess
        self.max_len = max_len
        # The root directory where images are stored (e.g., "/path/to/images")
        self.image_root_dir = image_root_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # This relative path is now pre-cleaned in the main function
        relative_img_path = row["image_path"] 
        # Construct the full, absolute path to the image
        img_path = os.path.join(self.image_root_dir, relative_img_path)
        
        text = row["text"]
        label = int(row["label"])

        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, IOError):
            # Create a black image if the original is not found
            image = Image.new("RGB", (224, 224), (0, 0, 0))
            print(f"Warning: Image not found at {img_path}. Using a placeholder.")

        # Process image and text for CLIP
        image_input = self.clip_preprocess(image)
        text_input = clip.tokenize([text], truncate=True).squeeze(0)

        return {
            "pixel_values": image_input,
            "input_ids": text_input,
            "raw_image": image,
            "raw_text": text,
            "label": torch.tensor(label, dtype=torch.long),
            "image_path": img_path
        }





# ============== Foundational Feature Extractors (CLIP) ==============


class CLIPEncoders(nn.Module):
    def __init__(self, clip_model_name="ViT-B/32", device="cpu"):
        super().__init__()
        self.clip, self.preprocess = clip.load(clip_model_name, device=device, jit=False)
        self.clip.float() # Use float32 for stability
        self.text_hidden = self.clip.text_projection.shape[-1]
        self.vit_hidden = self.clip.visual.proj.shape[-1]


    @torch.no_grad()
    def encode_image_global(self, pixel_values: torch.Tensor) -> torch.Tensor:
        img_feats = self.clip.encode_image(pixel_values.to(self.clip.dtype))
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        return img_feats.float()


    @torch.no_grad()
    def encode_text_global(self, input_ids: torch.Tensor) -> torch.Tensor:
        txt_feats = self.clip.encode_text(input_ids)
        txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)
        return txt_feats.float()
        
    @torch.no_grad()
    def encode_text_for_nodes(self, texts: List[str], device) -> torch.Tensor:
        if not texts:
            return torch.zeros(0, self.text_hidden, device=device)
        tokens = clip.tokenize(texts, truncate=True).to(device)
        text_feats = self.clip.encode_text(tokens)
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        return text_feats.float()


# ============== State-Aware Visual Node Extraction ==============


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
    def forward(self, pil_images: List[Image.Image]) -> Tuple[List[torch.Tensor], List[List[Tuple[int,int,int,int]]], List[List[str]]]:
        self.detector.eval()
        results_boxes = []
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


            img_captions, img_boxes = [], []
            for b in boxes:
                x1, y1, x2, y2 = b.tolist()
                crop = img.crop((x1, y1, x2, y2))
                inputs = self.blip_proc(images=crop, text=None, return_tensors="pt").to(self.device)
                out = self.captioner.generate(**inputs, max_new_tokens=30)
                caption = self.blip_proc.decode(out[0], skip_special_tokens=True)
                img_captions.append(caption)
                img_boxes.append((int(x1), int(y1), int(x2), int(y2)))
            
            results_boxes.append(img_boxes)
            captions.append(img_captions)
        return results_boxes, captions


# ============== spaCy-based Textual Node Extraction ==============


class TextNodeExtractor:
    def __init__(self, model="en_core_web_sm"):
        try:
            self.nlp = spacy.load(model)
        except OSError:
            raise RuntimeError(f"spaCy model '{model}' not found. Please run: python -m spacy download {model}")


    def extract_nodes_and_hyperedges(self, texts: List[str]) -> Tuple[List[List[str]], List[List[List[int]]]]:
        all_nodes, all_hyperedges = [], []
        for s in texts:
            doc = self.nlp(s)
            nodes, node_idx = [], {}
            for tok in doc:
                if tok.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"} and not tok.is_stop and tok.text not in node_idx:
                    node_idx[tok.text] = len(nodes)
                    nodes.append(tok.text)


            hedges = []
            for tok in doc:
                if tok.pos_ == "VERB":
                    group = set()
                    if tok.text in node_idx:
                        group.add(node_idx[tok.text])
                    for child in tok.children:
                        if child.dep_ in {"nsubj", "nsubjpass", "dobj", "obj", "pobj"} and child.text in node_idx:
                            group.add(node_idx[child.text])
                    if len(group) >= 2:
                        hedges.append(sorted(list(group)))
            
            if not hedges and len(nodes) >= 2:
                hedges = [list(range(len(nodes)))]


            all_nodes.append(nodes)
            all_hyperedges.append(hedges)
        return all_nodes, all_hyperedges


# ============== Dynamic Cross-Modal Visual Hypergraph Refinement ==============


class VisualHypergraphRefiner(nn.Module):
    def __init__(self, clip_hidden: int, top_k_edges: int = 8):
        super().__init__()
        self.top_k_edges = top_k_edges
        self.scorer = nn.Sequential(
            nn.Linear(clip_hidden * 2, clip_hidden), nn.ReLU(),
            nn.Linear(clip_hidden, 1), nn.Sigmoid()
        )


    def forward(self, visual_node_feats: List[torch.Tensor], gT: torch.Tensor) -> List[Tuple[torch.Tensor, List[List[int]]]]:
        B = len(visual_node_feats)
        refined = []
        for i in range(B):
            V = visual_node_feats[i]
            n = V.size(0)
            if n <= 1:
                refined.append((V, [list(range(n))]))
                continue


            with torch.no_grad():
                sims = cosine_sim(V, V)
                knn = 3 if n > 3 else max(1, n-1)
                neighbors = torch.topk(sims, k=knn+1, dim=1).indices[:, 1:]


            candidates = set()
            for u in range(n):
                for v in neighbors[u]:
                    candidates.add(tuple(sorted((u, int(v)))))
            
            ees = []
            for tup in candidates:
                idxs = list(tup)
                he = V[idxs].mean(dim=0)
                score = self.scorer(torch.cat([he, gT[i]], dim=-1))
                ees.append((score.item(), idxs))


            ees.sort(key=lambda x: x[0], reverse=True)
            top = [idxs for _, idxs in ees[:self.top_k_edges]]
            if not top: top = [list(range(n))]
            refined.append((V, top))
        return refined


# ============== Hypergraph Attention Network (HGAT) ==============


class HGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.1, heads=2):
        super().__init__()
        self.in_dim, self.out_dim, self.heads = in_dim, out_dim, heads
        self.lin_node = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.lin_edge = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.attn = nn.Parameter(torch.randn(heads, out_dim))
        self.dropout, self.act = nn.Dropout(dropout), nn.GELU()


    def forward(self, X: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        if X.size(0) != H.size(0):
            raise RuntimeError(f"Node feature matrix X and incidence matrix H have inconsistent number of nodes: {X.size(0)} vs {H.size(0)}")
        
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
    def __init__(self, in_dim, hid_dim=256, out_dim=256, layers=2):
        super().__init__()
        mods = []
        heads = 2
        
        if layers == 1:
            if out_dim % heads != 0: raise ValueError(f"out_dim ({out_dim}) must be divisible by heads ({heads})")
            mods.append(HGATLayer(in_dim, out_dim // heads, heads=heads))
        else:
            mods.append(HGATLayer(in_dim, hid_dim, heads=heads))
            for _ in range(layers - 2):
                mods.append(HGATLayer(hid_dim * heads, hid_dim, heads=heads))
            if out_dim % heads != 0: raise ValueError(f"out_dim ({out_dim}) must be divisible by heads ({heads})")
            mods.append(HGATLayer(hid_dim * heads, out_dim // heads, heads=heads))
        self.layers = nn.ModuleList(mods)


    def forward(self, X, H):
        for layer in self.layers:
            X = layer(X, H)
        return X


# ============== Sinkhorn OT Loss ==============


def sinkhorn_knopp(C: torch.Tensor, epsilon: float = 0.07, n_iters: int = 50) -> torch.Tensor:
    K = torch.exp(-C / epsilon)
    n, m = K.shape
    r, c = torch.ones(n, device=K.device)/n, torch.ones(m, device=K.device)/m
    u, v = torch.ones(n, device=K.device)/n, torch.ones(m, device=K.device)/m
    for _ in range(n_iters):
        u = r / (K @ v + 1e-8)
        v = c / (K.t() @ u + 1e-8)
    return torch.diag(u) @ K @ torch.diag(v)


def ot_loss(V_nodes: torch.Tensor, T_nodes: torch.Tensor, epsilon: float = 0.07, n_iters: int = 50) -> torch.Tensor:
    S = cosine_sim(V_nodes, T_nodes)
    C = 1.0 - S.clamp(-1, 1)
    P = sinkhorn_knopp(C, epsilon=epsilon, n_iters=n_iters)
    return (P * C).sum()


# ============== SARG-CL Full Model ==============


class SARGCL(nn.Module):
    def __init__(self, device, num_classes: int, clip_model_name="ViT-B/32", blip_model="Salesforce/blip-image-captioning-base", max_visual_nodes=12, visual_conf=0.5, top_k_visual_edges=8, hgat_layers=2, tau_min=0.05, tau_max=0.1, tau_base=0.07):
        super().__init__()
        self.device = device
        self.enc = CLIPEncoders(clip_model_name=clip_model_name, device=device)
        self.clip_dim = self.enc.text_hidden # 512 for ViT-B/32
        
        self.visual_nodes = VisualNodeExtractor(device=device, blip_model=blip_model, max_nodes=max_visual_nodes, min_conf=visual_conf)
        self.text_nodes = TextNodeExtractor()
        
        self.visual_refiner = VisualHypergraphRefiner(clip_hidden=self.clip_dim, top_k_edges=top_k_visual_edges)
        
        self.hgat_visual = HGATEncoder(in_dim=self.clip_dim, hid_dim=self.clip_dim, out_dim=self.clip_dim, layers=hgat_layers)
        self.hgat_text = HGATEncoder(in_dim=self.clip_dim, hid_dim=self.clip_dim, out_dim=self.clip_dim, layers=hgat_layers)
        
        self.uncert_mlp = nn.Sequential(nn.Linear(self.clip_dim * 2, self.clip_dim), nn.ReLU(), nn.Linear(self.clip_dim, 4), nn.Softplus())
        
        self.classifier = nn.Sequential(
            nn.Linear(self.clip_dim * 3, self.clip_dim), nn.ReLU(), 
            nn.Dropout(0.2), 
            nn.Linear(self.clip_dim, num_classes)
        )
        
        # --- NEW: Parameters for Hierarchical Consistency Contrastive Loss ---
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.tau_base = tau_base
        self.temp_mlp = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())


    def build_incidence(self, num_nodes: int, hyperedges: List[List[int]]) -> torch.Tensor:
        if num_nodes == 0: return torch.zeros(0, 0, device=self.device)
        E = len(hyperedges)
        H = torch.zeros(num_nodes, max(E,1), device=self.device)
        if E == 0:
            H[:, 0] = 1.0; return H
        for e_idx, nodes in enumerate(hyperedges):
            for n in nodes:
                if n < num_nodes: H[n, e_idx] = 1.0
        return H


    # --- NEW: Hierarchical Consistency Contrastive Loss (LHC-CL) ---
    def lhc_cl_loss(self, zV: torch.Tensor, zT: torch.Tensor, ot_costs: torch.Tensor) -> torch.Tensor:
        B = zV.size(0)
        if B == 0:
            return torch.tensor(0.0, device=self.device)
        
        # Calculate dynamic temperature tau_i for each positive pair
        with torch.no_grad(): # Don't backprop through OT cost to temperature
            ot_costs_unsqueezed = ot_costs.unsqueeze(-1)
        
        # Temp MLP processes OT costs to get dynamic temperatures
        temp_factor = self.temp_mlp(ot_costs_unsqueezed)
        tau_i = self.tau_min + (self.tau_max - self.tau_min) * temp_factor.squeeze(-1) # Shape: (B,)


        # Normalize embeddings
        zV_norm = F.normalize(zV, dim=-1)
        zT_norm = F.normalize(zT, dim=-1)


        # Similarities
        sim_matrix = zV_norm @ zT_norm.t() # Shape: (B, B)


        # Positive pair similarities (diagonal)
        sim_positive = torch.diag(sim_matrix) / tau_i


        # Negative pair similarities (off-diagonal)
        # Use tau_base for all negative pairs
        sim_negatives = sim_matrix / self.tau_base
        
        # Create a mask to zero out the diagonal for negative sums
        mask = torch.eye(B, device=self.device, dtype=torch.bool)
        sim_negatives.masked_fill_(mask, -1e9) # Fill diagonal with large negative number
        
        # Denominator: sum of exp(negative similarities)
        log_sum_exp_neg = torch.logsumexp(sim_negatives, dim=1)
        
        # LHC-CL loss for each item in the batch
        # log [ exp(pos/tau_i) / (exp(pos/tau_i) + sum_j!=i exp(neg_ij/tau_base)) ] is unstable
        # A more stable form is: - (pos/tau_i) + log(exp(pos/tau_i) + sum_j!=i exp(neg_ij/tau_base))
        # But based on the formula: L = -log(exp(pos/tau_i) / (exp(pos/tau_i) + sum_j!=i exp(neg/tau_base)))
        # This simplifies to - (sim_positive - log(exp(sim_positive) + exp(log_sum_exp_neg)))
        # The formula given is actually a simplification of InfoNCE where denominator for positive pair is different
        
        # Denominator: exp(sim_positive) + sum_j!=i exp(sim_neg_ij)
        denominator = torch.exp(sim_positive) + torch.sum(torch.exp(sim_negatives), dim=1)


        # Numerator
        numerator = torch.exp(sim_positive)


        loss = -torch.log(numerator / (denominator + 1e-8))


        return loss.mean()


    def forward(self, batch: Dict[str, Any], lambda_hc_cl=0.1, lambda_ot=0.1):
        pixel_values, input_ids = batch["pixel_values"].to(self.device), batch["input_ids"].to(self.device)
        B = pixel_values.size(0)


        gV_clip = self.enc.encode_image_global(pixel_values)
        gT_clip = self.enc.encode_text_global(input_ids)
        
        _, captions_list = self.visual_nodes(batch["raw_images"])
        vis_node_feats = [self.enc.encode_text_for_nodes(caps, self.device) for caps in captions_list]


        text_nodes_list, text_hyperedges = self.text_nodes.extract_nodes_and_hyperedges(batch["raw_texts"])
        txt_node_feats = [self.enc.encode_text_for_nodes(nodes, self.device) for nodes in text_nodes_list]


        refined_visual = self.visual_refiner(vis_node_feats, gT_clip)
        zV_nodes, zT_nodes, zV_summ, zT_summ = [], [], [], []
        
        for i in range(B):
            V_i, edges_i = refined_visual[i]
            zVi_nodes = torch.zeros(0, self.clip_dim, device=self.device) if V_i.size(0) == 0 else self.hgat_visual(V_i, self.build_incidence(V_i.size(0), edges_i))
            zV_nodes.append(zVi_nodes)
            zV_summ.append(zVi_nodes.mean(dim=0) if zVi_nodes.size(0) > 0 else torch.zeros(self.clip_dim, device=self.device))
            
            T_i, HTi = txt_node_feats[i], self.build_incidence(txt_node_feats[i].size(0), text_hyperedges[i])
            zTi_nodes = torch.zeros(0, self.clip_dim, device=self.device) if T_i.size(0) == 0 else self.hgat_text(T_i, HTi)
            zT_nodes.append(zTi_nodes)
            zT_summ.append(zTi_nodes.mean(dim=0) if zTi_nodes.size(0) > 0 else torch.zeros(self.clip_dim, device=self.device))


        zV, zT = torch.stack(zV_summ), torch.stack(zT_summ)
        
        zcontext = torch.cat([zV, zT], dim=-1)
        alphas = self.uncert_mlp(zcontext) + 1e-3
        weights = alphas / alphas.sum(dim=-1, keepdim=True)
        
        zhybrid = weights[:,0:1]*zV + weights[:,1:2]*zT + weights[:,2:3]*gV_clip + weights[:,3:4]*gT_clip
        
        final_representation = torch.cat([zhybrid, gV_clip, gT_clip], dim=-1)
        logits = self.classifier(final_representation)


        losses = {}
        if "label" in batch: losses["classification"] = F.cross_entropy(logits, batch["label"].to(self.device))
        
        ot_vals = [ot_loss(zV_nodes[i], zT_nodes[i]) for i in range(B) if zV_nodes[i].size(0) > 0 and zT_nodes[i].size(0) > 0]
        
        # Handle cases where OT loss cannot be calculated for some items
        ot_costs_tensor = torch.zeros(B, device=self.device)
        valid_ot_indices = [i for i, (v, t) in enumerate(zip(zV_nodes, zT_nodes)) if v.size(0) > 0 and t.size(0) > 0]
        if ot_vals:
            ot_costs_tensor[valid_ot_indices] = torch.stack(ot_vals)
            losses["ot"] = ot_costs_tensor.mean()
        else:
            losses["ot"] = torch.tensor(0.0, device=self.device)
            
        losses["hc_cl"] = self.lhc_cl_loss(zV, zT, ot_costs_tensor.detach())
        
        # --- NEW: Total loss with LHC-CL ---
        losses["total"] = losses.get("classification", 0.0) + lambda_hc_cl * losses["hc_cl"] + lambda_ot * losses["ot"]
        
        return logits, final_representation, losses, {"weights": weights, "alphas": alphas}


# ============== Evaluation and Training Loops ==============


def evaluate_loop(model: SARGCL, loader: DataLoader, device, return_preds=False):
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


def train_loop(model: SARGCL, train_loader: DataLoader, valid_loader: DataLoader, optimizer, device, epochs=5,
               lambda_hc_cl=0.1, lambda_ot=0.1, grad_clip=1.0, model_save_path="best_model.pth"):
    best_valid_f1 = -1.0
    print("Starting training...")
    for ep in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs} [Training]")
        
        for i, batch in enumerate(progress_bar):
            optimizer.zero_grad()
            _, _, losses, _ = model(batch, lambda_hc_cl=lambda_hc_cl, lambda_ot=lambda_ot)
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
    output_path = os.path.join(output_dir, "tsedq_multi/test_predictions_w_imb.csv")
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
    parser = argparse.ArgumentParser(description="Train and evaluate the SARG-CL model from a single data file with class filtering.")
    
    # --- File/Path Arguments ---
    parser.add_argument("--data_csv", type=str, default="TSEqD_dataset.csv", help="Path to the single dataset CSV file.")
    parser.add_argument("--image_root_dir", type=str, default="", help="The absolute path to the root directory containing the images.")
    parser.add_argument("--output_dir", type=str, default="dataset2_multi", help="Directory to save predictions and logs.")
    parser.add_argument("--model_save_path", type=str, default="dataset2_multi/multi.pth")

    # --- Hyperparameters and Control ---
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lambda_hc_cl", type=float, default=0.1)
    parser.add_argument("--lambda_ot", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    
    # --- ADDED: Argument to control class removal ---
    parser.add_argument("--remove_least_frequent", type=int, default=3, help="Number of least frequent classes to remove. Set to 0 to keep all.")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    # set_seed(args.seed) # Uncomment if you have this function
    device = "cuda:7" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # --- Step 1: Load Single Data File ---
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

    # --- Step 5: Create Datasets and DataLoaders ---
    clip_model_name = "ViT-B/32"
    _, clip_preprocess = clip.load(clip_model_name, device=device)
    
    train_dataset = DisasterDataset(df_train, clip_preprocess=clip_preprocess, image_root_dir=args.image_root_dir)
    valid_dataset = DisasterDataset(df_valid, clip_preprocess=clip_preprocess, image_root_dir=args.image_root_dir)
    test_dataset = DisasterDataset(df_test, clip_preprocess=clip_preprocess, image_root_dir=args.image_root_dir)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn)

    # --- Step 6: Model Training and Evaluation ---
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


# python -u 
