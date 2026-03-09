# Use the same to_adj function as in the GCN version and call the GAT layer

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any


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


# ============== Dataset ==============


class DisasterDataset(Dataset):
    def __init__(self, df, clip_preprocess, max_len=77): # CLIP's context length is 77
        self.df = df.reset_index(drop=True)
        self.clip_preprocess = clip_preprocess
        self.max_len = max_len
        # Make sure this path is correct for your environment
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
            # Create a black image if the original is not found
            image = Image.new("RGB", (224, 224), (0, 0, 0))


        # Process image and text for CLIP
        image_input = self.clip_preprocess(image)
        text_input = clip.tokenize([text], truncate=True).squeeze(0)


        item = {
            "pixel_values": image_input,
            "input_ids": text_input,
            "raw_image": image,
            "raw_text": text,
            "label": torch.tensor(label, dtype=torch.long),
            "image_path": img_path
        }
        return item


def collate_fn(batch):
    keys = ["pixel_values", "input_ids", "label"]
    out = {k: torch.stack([b[k] for b in batch], dim=0) for k in keys}
    out["raw_images"] = [b["raw_image"] for b in batch]
    out["raw_texts"] = [b["raw_text"] for b in batch]
    out["image_paths"] = [b["image_path"] for b in batch]
    return out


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


# ============== GAT Layer ==============
# class GATLayer(nn.Module):
#     """A single Graph Attention Network layer with multi-head attention."""
#     def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.1):
#         super().__init__()
#         self.heads = heads
#         self.out_dim = out_dim
        
#         self.W = nn.Linear(in_dim, out_dim * heads)
#         self.a = nn.Parameter(torch.empty(size=(1, heads, 2 * out_dim)))
#         nn.init.xavier_uniform_(self.a.data, gain=1.414)
        
#         self.act = nn.ELU()
#         self.dropout = nn.Dropout(dropout)

#     def forward(self, X: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
#         """
#         Args:
#             X (torch.Tensor): Node features of shape [N, in_dim].
#             adj (torch.Tensor): Adjacency matrix of shape [N, N].
#         """
#         if X.size(0) == 0:
#             return X
        
#         N = X.size(0)
#         h = self.W(X).view(N, self.heads, self.out_dim)  # [N, heads, out_dim]
        
#         # Attention mechanism
#         h_cat = torch.cat([h.repeat(1, N, 1, 1), h.repeat(N, 1, 1, 1).transpose(0, 1)], dim=-1)
#         e = self.act((h_cat * self.a).sum(dim=-1))  # [N, N, heads]
        
#         # Masked attention and softmax
#         attention = e.masked_fill(adj.unsqueeze(-1) == 0, -1e9)
#         attention = F.softmax(attention, dim=1)
#         attention = self.dropout(attention)
        
#         # Apply attention to get new node features
#         h_prime = torch.einsum('ijh,jhd->ihd', attention, h)  # [N, heads, out_dim]
        
#         return self.act(h_prime.reshape(N, -1))

# ============== GAT Layer ==============
class GATLayer(nn.Module):
    """A single Graph Attention Network layer with multi-head attention."""
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        
        self.W = nn.Linear(in_dim, out_dim * heads)
        self.a = nn.Parameter(torch.empty(size=(1, heads, 2 * out_dim)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        
        self.act = nn.ELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, X: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            X (torch.Tensor): Node features of shape [N, in_dim].
            adj (torch.Tensor): Adjacency matrix of shape [N, N].
        """
        if X.size(0) == 0:
            return X
        
        N = X.size(0)
        h = self.W(X).view(N, self.heads, self.out_dim)  # [N, heads, out_dim]
        
        # --- FIX: Correctly prepare node feature pairs for attention ---
        # Create source and target node tensors for pairwise attention calculation.
        # Both h_i_repeated and h_j_repeated will have the shape [N, N, heads, out_dim].
        h_i_repeated = h.unsqueeze(1).expand(-1, N, -1, -1)
        h_j_repeated = h.unsqueeze(0).expand(N, -1, -1, -1)
        
        # Concatenate along the feature dimension to get [N, N, heads, 2 * out_dim]
        h_cat = torch.cat([h_i_repeated, h_j_repeated], dim=-1)
        
        # Calculate attention scores
        e = self.act((h_cat * self.a).sum(dim=-1))  # [N, N, heads]
        
        # Masked attention and softmax
        attention = e.masked_fill(adj.unsqueeze(-1) == 0, -1e9)
        attention = F.softmax(attention, dim=1)
        attention = self.dropout(attention)
        
        # Apply attention to get new node features
        h_prime = torch.einsum('ijh,jhd->ihd', attention, h)  # [N, heads, out_dim]
        
        return self.act(h_prime.reshape(N, -1))



# ============== Main Model Block: SARGCL_GAT ==============
class SARGCL_GAT(nn.Module):
    """SARGCL model adapted to use Graph Attention Networks."""
    def __init__(self, device, num_classes: int, heads: int = 4, clip_model_name="ViT-B/32", blip_model="Salesforce/blip-image-captioning-base", max_visual_nodes=12, visual_conf=0.5, top_k_visual_edges=8, layers=2, tau_min=0.05, tau_max=0.1, tau_base=0.07):
        super().__init__()
        self.device = device
        
        self.enc = CLIPEncoders(clip_model_name=clip_model_name, device=device)
        self.clip_dim = self.enc.text_hidden # 512 for ViT-B/32
        
        self.visual_nodes = VisualNodeExtractor(device=device, blip_model=blip_model, max_nodes=max_visual_nodes, min_conf=visual_conf)
        self.text_nodes = TextNodeExtractor()
        
        self.visual_refiner = VisualHypergraphRefiner(clip_hidden=self.clip_dim, top_k_edges=top_k_visual_edges)
        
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
        
        # --- MODIFICATION: Replace HGAT with GAT layers ---
        if self.clip_dim % heads != 0:
            raise ValueError(f"clip_dim ({self.clip_dim}) must be divisible by heads ({heads})")
        out_dim_per_head = self.clip_dim // heads
        
        self.gat_visual = nn.ModuleList([
            GATLayer(self.clip_dim, out_dim_per_head, heads=heads) for _ in range(layers)
        ])
        self.gat_text = nn.ModuleList([
            GATLayer(self.clip_dim, out_dim_per_head, heads=heads) for _ in range(layers)
        ])

    def to_adj(self, num_nodes: int, hyperedges: List[List[int]]) -> torch.Tensor:
        """Converts a hyperedge list to a standard adjacency matrix."""
        if num_nodes == 0:
            return torch.zeros((0, 0), device=self.device)
        adj = torch.eye(num_nodes, device=self.device)
        if not hyperedges:
            return adj
        for edge_group in hyperedges:
            for i in range(len(edge_group)):
                for j in range(i + 1, len(edge_group)):
                    u, v = edge_group[i], edge_group[j]
                    if u < num_nodes and v < num_nodes:
                        adj[u, v] = 1
                        adj[v, u] = 1
        return adj
    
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
        # --- (Same initial feature extraction as GCN version) ---
        # ...
        pixel_values, input_ids = batch["pixel_values"].to(self.device), batch["input_ids"].to(self.device)
        B = pixel_values.size(0)

        gV_clip = self.enc.encode_image_global(pixel_values)
        gT_clip = self.enc.encode_text_global(input_ids)
        
        _, captions_list = self.visual_nodes(batch["raw_images"])
        vis_node_feats = [self.enc.encode_text_for_nodes(caps, self.device) for caps in captions_list]

        text_nodes_list, text_hyperedges = self.text_nodes.extract_nodes_and_hyperedges(batch["raw_texts"])
        txt_node_feats = [self.enc.encode_text_for_nodes(nodes, self.device) for nodes in text_nodes_list]

        refined_visual = self.visual_refiner(vis_node_feats, gT_clip)

        B = batch["pixel_values"].size(0)
        zV_nodes, zT_nodes, zV_summ, zT_summ = [], [], [], []
        
        for i in range(B):
            # --- Visual Graph Processing with GAT ---
            V_i, vis_edges_i = refined_visual[i]
            if V_i.size(0) > 0:
                adj_v = self.to_adj(V_i.size(0), vis_edges_i)
                zVi_nodes = V_i
                for layer in self.gat_visual:
                    zVi_nodes = layer(zVi_nodes, adj_v)
                zV_nodes.append(zVi_nodes)
                zV_summ.append(zVi_nodes.mean(dim=0))
            else:
                zVi_nodes = torch.zeros(0, self.clip_dim, device=self.device)
                zV_nodes.append(zVi_nodes)
                zV_summ.append(torch.zeros(self.clip_dim, device=self.device))

            # --- Textual Graph Processing with GAT ---
            T_i, txt_edges_i = txt_node_feats[i], text_hyperedges[i]
            if T_i.size(0) > 0:
                adj_t = self.to_adj(T_i.size(0), txt_edges_i)
                zTi_nodes = T_i
                for layer in self.gat_text:
                    zTi_nodes = layer(zTi_nodes, adj_t)
                zT_nodes.append(zTi_nodes)
                zT_summ.append(zTi_nodes.mean(dim=0))
            else:
                zTi_nodes = torch.zeros(0, self.clip_dim, device=self.device)
                zT_nodes.append(zTi_nodes)
                zT_summ.append(torch.zeros(self.clip_dim, device=self.device))
        
        zV = torch.stack(zV_summ)
        zT = torch.stack(zT_summ)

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


def evaluate_loop(model: SARGCL_GAT, loader: DataLoader, device, return_preds=False):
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


def train_loop(model: SARGCL_GAT, train_loader: DataLoader, valid_loader: DataLoader, optimizer, device, epochs=5,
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
                                    lambda_ot=lambda_ot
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
    parser.add_argument("--output_dir", type=str, default="Ablations/GAT", help="Directory to save predictions and logs.")


    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lambda_hc_cl", type=float, default=0.1, help="Weight for the Hierarchical Contrastive Loss.")
    parser.add_argument("--lambda_ot", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_save_path", type=str, default="Ablations/GAT/model.pth")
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

    model = SARGCL_GAT(device=device, num_classes=num_classes, clip_model_name=clip_model_name).to(device)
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
    
    best_model = SARGCL_GAT(device=device, num_classes=num_classes, clip_model_name=clip_model_name).to(device)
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



