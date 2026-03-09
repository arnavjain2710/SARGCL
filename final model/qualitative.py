import os
import shutil
import torch
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from tqdm import tqdm
import clip
import json

# Assume all the model and utility classes from your script are defined here
# (SARGCL, DisasterDataset, collate_fn, CLIPEncoders, VisualNodeExtractor, etc.)
from train import SARGCL, DisasterDataset, collate_fn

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

def main_evaluation():
    # --- Setup ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = "v3_multiclass"
    model_path = "final model/model_new.pth"
    analysis_output_dir = "test_set_analysis"

    # --- Load Data and Recreate Mappings (crucial for correctness) ---
    train_csv = "/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_train.tsv"
    test_csv = "/home/nagendra/crisis/crisismmd_datasplit_agreed_label/task_informative_text_img_agreed_lab_test.tsv"
    df_train = pd.read_csv(train_csv, sep='\\t')
    df_test = pd.read_csv(test_csv, sep='\\t')

    # Apply the exact same filtering as during training
    class_counts = df_train["label"].value_counts()
    labels_to_keep = class_counts.head(len(class_counts)).index.tolist()

    df_train = df_train[df_train["label"].isin(labels_to_keep)].copy()
    df_test = df_test[df_test["label"].isin(labels_to_keep)].copy()
    
    unique_labels = sorted(df_train["label"].dropna().unique())
    # label_map = {label: i for i, label in enumerate(unique_labels)}
    # label_map_inv = {i: label for label, i in label_map.items()}
    label_map = {"not_informative": 0, "informative": 1}
    label_map_inv = {v: k for k, v in label_map.items()}
    num_classes = len(label_map)

    # Map labels for the test set
    df_test["label"] = df_test["label"].map(label_map)
    df_test.dropna(subset=["label"], inplace=True)
    df_test["label"] = pd.to_numeric(df_test["label"], errors='coerce').astype('Int64')

    # --- Dataloader ---
    clip_model_name = "ViT-B/32"
    _, clip_preprocess = clip.load(clip_model_name, device=device)
    test_dataset = DisasterDataset(df_test, clip_preprocess=clip_preprocess)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn, num_workers=4)

    # --- Load Model ---
    print(f"Loading best model from {model_path} for qualitative analysis...")
    best_model = SARGCL(device=device, num_classes=num_classes, clip_model_name=clip_model_name).to(device)
    
    try:
        best_model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model not found at {model_path}.")
        return
    except Exception as e:
        print(f"An error occurred while loading the model: {e}")
        return

    # --- Run Qualitative Analysis ---
    perform_qualitative_analysis(best_model, test_loader, device, analysis_output_dir, label_map_inv)

# This assumes the rest of your script (model classes, etc.) is available.
if __name__ == "__main__":
    main_evaluation()
