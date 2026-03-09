import os
import shutil
import torch
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from tqdm import tqdm
import clip
import json
from collections import OrderedDict

# Assume all the model and utility classes from your script are defined here
# (SARGCL, DisasterDataset, collate_fn, CLIPEncoders, VisualNodeExtractor, etc.)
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
    
    
import torch
from collections import OrderedDict

def inspect_and_load_model(model_path, model_instance):
    """
    Inspects a checkpoint file and loads it into a model, handling key mismatches.
    """
    device = next(model_instance.parameters()).device
    print(f"--- Starting Model Inspection and Loading from: {model_path} ---")

    try:
        # 1. Load the checkpoint to inspect its structure
        checkpoint = torch.load(model_path, map_location=device)

        # 2. Determine where the actual state_dict is located
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print("Checkpoint is a dictionary. Found and using 'state_dict' key.")
        elif isinstance(checkpoint, dict) and 'model' in checkpoint:
            state_dict = checkpoint['model']
            print("Checkpoint is a dictionary. Found and using 'model' key.")
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
            print("Checkpoint is a flat dictionary, using it directly as state_dict.")
        else:
            # This case handles when torch.save(model.state_dict(), PATH) was used
            state_dict = checkpoint
            print("Checkpoint is not a dictionary, assuming it's the state_dict.")

        # 3. Print the first 5 keys to diagnose the prefix issue
        print("\nFirst 5 keys in the loaded state_dict (BEFORE correction):")
        for key in list(state_dict.keys())[:5]:
            print(f"  - {key}")

        # 4. Correct the keys based on the error message
        # Your error shows:
        # Unexpected (in file): "clip_encoders. ..."
        # Missing (in model):   "enc. ..."
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if k.startswith("clip_encoders."):
                # Create the new key by replacing 'clip_encoders.' with 'enc.'
                name = "enc." + k[len("clip_encoders."):]
                new_state_dict[name] = v
            else:
                # If the key doesn't have the problematic prefix, keep it as is
                new_state_dict[k] = v

        print("\nFirst 5 keys (AFTER correction):")
        for key in list(new_state_dict.keys())[:5]:
            print(f"  - {key}")

        # 5. Load the state dict with strict=False to get detailed feedback
        print("\nAttempting to load the corrected state_dict...")
        missing_keys, unexpected_keys = model_instance.load_state_dict(new_state_dict, strict=False)

        # 6. Report the final status
        if not missing_keys and not unexpected_keys:
            print("\n✅ Success! All keys matched perfectly.")
        else:
            print("\n⚠️ Load finished with some mismatches:")
            if missing_keys:
                print("\n--- Missing Keys (Expected by model but not in file after correction) ---")
                for key in missing_keys:
                    print(f"  - {key}")
            if unexpected_keys:
                print("\n--- Unexpected Keys (In file but not needed by model after correction) ---")
                for key in unexpected_keys:
                    print(f"  - {key}")
        
        print("\n--- Model Loading Process Finished ---")
        return model_instance

    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred during loading: {e}")
        return None

def perform_qualitative_analysis(model, loader, device, output_dir, label_map_inv):
    """
    Performs qualitative analysis by saving detailed outputs for each test sample.
    """
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    model.eval()
    sample_idx = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Qualitative Analysis"):
            # Move batch to device
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            labels = batch["label"].to(device)

            # Get model predictions
            logits, _, _, _ = model(batch)
            preds = torch.argmax(logits, dim=1)

            # Extract visual nodes and captions for analysis
            boxes_list, captions_list = model.visual_nodes(batch["raw_images"])

            for i in range(len(batch["raw_images"])):
                is_correct = (preds[i] == labels[i]).item()
                status = "correct" if is_correct else "incorrect"
                
                # Get original labels using the inverse map
                pred_label_str = label_map_inv.get(preds[i].item(), "Unknown")
                true_label_str = label_map_inv.get(labels[i].item(), "Unknown")

                # Create a directory for this sample
                sample_dir = os.path.join(output_dir, f"sample_{sample_idx}_{status}")
                os.makedirs(sample_dir, exist_ok=True)

                # 1. Save analysis text file
                with open(os.path.join(sample_dir, "details.txt"), "w") as f:
                    f.write(f"Tweet Text: {batch['raw_texts'][i]}\n")
                    f.write(f"Ground Truth: {true_label_str}\n")
                    f.write(f"Predicted Label: {pred_label_str}\n")

                # 2. Save original image
                original_img = batch["raw_images"][i]
                original_img.save(os.path.join(sample_dir, "original_image.png"))

                # 3. Save cropped images and their captions
                captions_log = []
                cropped_img_dir = os.path.join(sample_dir, "cropped_images")
                os.makedirs(cropped_img_dir, exist_ok=True)
                
                boxes = boxes_list[i]
                captions = captions_list[i]

                for j, (box, caption) in enumerate(zip(boxes, captions)):
                    # Crop image
                    cropped_img = original_img.crop(box)
                    cropped_img.save(os.path.join(cropped_img_dir, f"crop_{j}.png"))
                    
                    # Log caption
                    captions_log.append(f"crop_{j}.png: {caption}")

                # 4. Save captions log
                with open(os.path.join(sample_dir, "captions.txt"), "w") as f:
                    f.write("\n".join(captions_log))

                sample_idx += 1

    print(f"Qualitative analysis complete. Outputs saved in: {output_dir}")
    
def inspect_and_load_model(model_path, model_instance):
    """
    Inspects a checkpoint file and loads it into a model, handling key mismatches.
    """
    device = next(model_instance.parameters()).device
    print(f"--- Starting Model Inspection and Loading from: {model_path} ---")

    try:
        # 1. Load the checkpoint to inspect its structure
        checkpoint = torch.load(model_path, map_location=device)

        # 2. Determine where the actual state_dict is located
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print("Checkpoint is a dictionary. Found and using 'state_dict' key.")
        elif isinstance(checkpoint, dict) and 'model' in checkpoint:
            state_dict = checkpoint['model']
            print("Checkpoint is a dictionary. Found and using 'model' key.")
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
            print("Checkpoint is a flat dictionary, using it directly as state_dict.")
        else:
            # This case handles when torch.save(model.state_dict(), PATH) was used
            state_dict = checkpoint
            print("Checkpoint is not a dictionary, assuming it's the state_dict.")

        # 3. Print the first 5 keys to diagnose the prefix issue
        print("\nFirst 5 keys in the loaded state_dict (BEFORE correction):")
        for key in list(state_dict.keys())[:5]:
            print(f"  - {key}")

        # 4. Correct the keys based on the error message
        # Your error shows:
        # Unexpected (in file): "clip_encoders. ..."
        # Missing (in model):   "enc. ..."
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if k.startswith("clip_encoders."):
                # Create the new key by replacing 'clip_encoders.' with 'enc.'
                name = "enc." + k[len("clip_encoders."):]
                new_state_dict[name] = v
            else:
                # If the key doesn't have the problematic prefix, keep it as is
                new_state_dict[k] = v

        print("\nFirst 5 keys (AFTER correction):")
        for key in list(new_state_dict.keys())[:5]:
            print(f"  - {key}")

        # 5. Load the state dict with strict=False to get detailed feedback
        print("\nAttempting to load the corrected state_dict...")
        missing_keys, unexpected_keys = model_instance.load_state_dict(new_state_dict, strict=False)

        # 6. Report the final status
        if not missing_keys and not unexpected_keys:
            print("\n✅ Success! All keys matched perfectly.")
        else:
            print("\n⚠️ Load finished with some mismatches:")
            if missing_keys:
                print("\n--- Missing Keys (Expected by model but not in file after correction) ---")
                for key in missing_keys:
                    print(f"  - {key}")
            if unexpected_keys:
                print("\n--- Unexpected Keys (In file but not needed by model after correction) ---")
                for key in unexpected_keys:
                    print(f"  - {key}")
        
        print("\n--- Model Loading Process Finished ---")
        return model_instance

    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred during loading: {e}")
        return None


def main_evaluation():
    # --- Setup ---
    device = "cuda:1" if torch.cuda.is_available() else "cpu"
    output_dir = "v3_multiclass"
    model_path = "/home/nagendra/crisis/v3_multiclass/best_sargcl_clip_model_wo_imb.pth"
    analysis_output_dir = "qualiative_mmd_hum"

    # --- Load Data and Recreate Mappings (crucial for correctness) ---
    train_csv = "/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_humanitarian_text_img_agreed_lab_train.tsv"
    test_csv = "/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_humanitarian_text_img_agreed_lab_test.tsv"
    df_train = pd.read_csv(train_csv, sep='\\t')
    df_test = pd.read_csv(test_csv, sep='\\t')

    # Apply the exact same filtering as during training
    class_counts = df_train["label"].value_counts()
    labels_to_keep = class_counts.head(len(class_counts) - 2).index.tolist()

    df_train = df_train[df_train["label"].isin(labels_to_keep)].copy()
    df_test = df_test[df_test["label"].isin(labels_to_keep)].copy()
    
    unique_labels = sorted(df_train["label"].dropna().unique())
    label_map = {label: i for i, label in enumerate(unique_labels)}
    label_map_inv = {i: label for label, i in label_map.items()}
    num_classes = len(label_map)

    # Map labels for the test set
    df_test["label"] = df_test["label"].map(label_map)
    df_test.dropna(subset=["label"], inplace=True)
    df_test["label"] = pd.to_numeric(df_test["label"], errors='coerce').astype('Int64')

    # --- Dataloader ---
    clip_model_name = "ViT-B/32"
    _, clip_preprocess = clip.load(clip_model_name, device=device)
    test_dataset = DisasterDataset(df_test, clip_preprocess=clip_preprocess)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn, num_workers=4,pin_memory=True)
    
    
# 1. Create your model instance as before
#     best_model = SARGCL(device=device, num_classes=num_classes, clip_model_name=clip_model_name).to(device)

# # 2. Call the new function to handle loading
#     best_model = inspect_and_load_model(
#         model_path=model_path,
#         model_instance=best_model
#     )

    best_model = SARGCL(device=device, num_classes=num_classes, clip_model_name=clip_model_name).to(device)
    try:
        best_model.load_state_dict(torch.load(model_path))
    except FileNotFoundError:
        print(f"Error: Best model not found at . Skipping final evaluation.")
        return
    # try:
    #     # Load the state dictionary from the saved file
    #     state_dict = torch.load(model_path, map_location=device)
        
    #     # Create a new ordered dictionary for the corrected keys
    #     new_state_dict = OrderedDict()
        
    #     # Define the old and new prefixes
    #     old_prefix = "clip_encoders."
    #     new_prefix = "enc."

    #     # Iterate over the keys and rename them
    #     for k, v in state_dict.items():
    #         if k.startswith(old_prefix):
    #             # Create the new key by replacing the old prefix
    #             new_k = new_prefix + k[len(old_prefix):]
    #             new_state_dict[new_k] = v
    #         else:
    #             # If the key doesn't have the prefix, keep it as is
    #             new_state_dict[k] = v
                
    #     # Load the corrected state dictionary into the model
    #     best_model.load_state_dict(new_state_dict)
    #     print("Model loaded successfully after correcting state_dict keys.")

    # except FileNotFoundError:
    #     print(f"Error: Best model not found at {model_path}. Skipping final evaluation.")
    #     return
    # except Exception as e:
    #     print(f"An error occurred during model loading: {e}")
    #     return

    # --- Run Qualitative Analysis ---
    perform_qualitative_analysis(best_model, test_loader, device, analysis_output_dir, label_map_inv)

# This assumes the rest of your script (model classes, etc.) is available.
if __name__ == "__main__":
    main_evaluation()
