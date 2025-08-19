import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm

from model import YoloCrisisClassification
from dataloader import create_dataset 

# -------------------------
# Init model, loss, optimizer
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cls_model = YoloCrisisClassification(device=device).to(device)

# For binary classification with single logit
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(cls_model.parameters(), lr=1e-4)

train_loader, dev_loader, test_loader = create_dataset(device=device)

# -------------------------
# Training with checkpointing
# -------------------------
best_f1 = 0.0
best_model_path = "best_model.pth"

for epoch in range(20):  # epochs
    cls_model.train()
    train_loss = 0.0

    # tqdm progress bar for training
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        # BCEWithLogitsLoss expects float labels of shape [B, 1]
        labels = labels.float().unsqueeze(1)

        optimizer.zero_grad()
        outputs = cls_model(images)           # shape [B, 1]
        loss = criterion(outputs, labels)     # compute loss
        loss.backward()                       # backprop
        optimizer.step()

        train_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_train_loss = train_loss / len(train_loader)
    print(f"Epoch {epoch+1} - Training Loss: {avg_train_loss:.4f}")

    # -------------------------
    # Evaluation on dev_loader
    # -------------------------
    cls_model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in dev_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = cls_model(images)               # [B, 1]
            preds = torch.sigmoid(outputs)            # [B, 1], probs
            preds = (preds > 0.5).long().squeeze(1)   # threshold -> {0,1}

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average="binary", zero_division=0)
    rec = recall_score(all_labels, all_preds, average="binary", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="binary", zero_division=0)

    print(f"Epoch {epoch+1} - Dev Metrics | "
          f"Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, F1: {f1:.4f}")

    # Save best model
    if f1 > best_f1:
        best_f1 = f1
        torch.save(cls_model.state_dict(), best_model_path)
        print(f"✅ Saved new best model at epoch {epoch+1} with F1: {f1:.4f}")

# -------------------------
# Load best model at the end
# -------------------------
cls_model.load_state_dict(torch.load(best_model_path))
print(f"🔄 Loaded best model with F1: {best_f1:.4f}")

# -------------------------
# Final Evaluation on Test Set
# -------------------------
cls_model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = cls_model(images)
        preds = torch.sigmoid(outputs)
        preds = (preds > 0.5).long().squeeze(1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

acc = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average="binary", zero_division=0)
recall = recall_score(all_labels, all_preds, average="binary", zero_division=0)
f1 = f1_score(all_labels, all_preds, average="binary", zero_division=0)

print(f"Test Accuracy: {acc:.4f}")
print(f"Test Precision: {precision:.4f}")
print(f"Test Recall: {recall:.4f}")
print(f"Test F1 Score: {f1:.4f}")

# python -u "train.py" > "train.log" 2>&1