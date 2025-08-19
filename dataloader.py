import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import os


# -----------------------------
# Custom Dataset with error handling
# -----------------------------
class CrisisDataset(Dataset):
    def __init__(self, tsv_file, processor, model, device, root_prefix="CrisisMMD_v2.0"):
        self.df = pd.read_csv(tsv_file, sep="\t")
        self.processor = processor
        self.model = model
        self.device = device
        self.root_prefix = root_prefix

        # Drop missing rows
        self.df = self.df.dropna(subset=["image", "tweet_text", "label"])

        # Map labels: informative -> 1, not_informative -> 0
        self.label_map = {"informative": 1, "not_informative": 0}
        self.df["label"] = self.df["label"].map(self.label_map)

        # Drop rows with unmapped labels (if any)
        self.df = self.df.dropna(subset=["label"])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        for _ in range(len(self.df)):
            row = self.df.iloc[idx]

            try:
                # Construct full image path
                image_path = os.path.join(self.root_prefix, str(row["image"]))
                if not os.path.exists(image_path):
                    raise FileNotFoundError(f"Image not found: {image_path}")

                image = Image.open(image_path).convert("RGB")

                text = row["tweet_text"]
                label = int(row["label"])  # now 0 or 1

                # Preprocess with CLIP
                inputs = self.processor(
                    text=[text], images=image, return_tensors="pt", padding=True
                ).to(self.device)

                with torch.no_grad():
                    outputs = self.model(**inputs)

                img_vec = outputs.image_embeds[0]
                txt_vec = outputs.text_embeds[0]

                # Outer product -> [512, 512]
                cross_modal_matrix = torch.outer(img_vec, txt_vec)

                # Shape: [1, 1, 512, 512]
                cross_modal_matrix = cross_modal_matrix.unsqueeze(0)

                return cross_modal_matrix, label

            except Exception as e:
                # print(f"⚠️ Skipping index {idx} due to error: {e}")
                idx = (idx + 1) % len(self.df)

        raise RuntimeError("No valid samples found in dataset.")
        
# -----------------------------
# Load CLIP model + processor
# -----------------------------
def create_dataset(device):
    # -----------------------------
    # Create DataLoaders
    # -----------------------------
    
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    train_file = "/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_train.tsv"
    dev_file   = "/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_dev.tsv"
    test_file  = "/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_test.tsv"

    train_dataset = CrisisDataset(train_file, clip_processor, clip_model, device)
    dev_dataset   = CrisisDataset(dev_file, clip_processor, clip_model, device)
    test_dataset  = CrisisDataset(test_file, clip_processor, clip_model, device)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    dev_loader   = DataLoader(dev_dataset, batch_size=8, shuffle=False)
    test_loader  = DataLoader(test_dataset, batch_size=8, shuffle=False)
    return train_loader, dev_loader, test_loader

