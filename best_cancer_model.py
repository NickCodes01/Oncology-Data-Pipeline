# Author: Nicholas Chludzinski

import os
from pathlib import Path
import zipfile
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, mean_squared_error, f1_score
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
from tqdm import tqdm
from IPython.display import FileLink, display

import cv2
from PIL import Image
import torch.nn.functional as F


# -----------------------------
# Config
# -----------------------------
DATA_DIR = Path("your_path_here")
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"

BATCH_SIZE = 16
NUM_EPOCHS = 20
LR = 5e-5
DROPOUT_P = 0.3
FREEZE_BACKBONE = False
IMG_SIZE = 384
MODEL_PATH = "best_cancer_model.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)


# -----------------------------
# Model definition
# -----------------------------
class CancerClassifier(nn.Module):
    def __init__(self, num_classes: int, dropout_p: float = 0.3, freeze_backbone: bool = True):
        super().__init__()

        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1
        self.backbone = efficientnet_v2_s(weights=weights)

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        feats = self.backbone(x)
        logits = self.classifier(feats)
        return logits


# -----------------------------
# Data transforms
# -----------------------------
def get_transforms(img_size: int):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    return train_tf, val_tf


# -----------------------------
# Train / eval loops
# -----------------------------
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for imgs, labels in tqdm(loader, desc="Train", leave=False):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def eval_one_epoch(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_probs = []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Val", leave=False):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            logits = model(imgs)
            loss = criterion(logits, labels)

            running_loss += loss.item() * imgs.size(0)
            probs = torch.softmax(logits, dim=1)[:, 1]

            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    return running_loss / total, correct / total, np.array(all_labels), np.array(all_probs)


# -----------------------------
# Grad-CAM utilities
# -----------------------------
def generate_gradcam(model, img_tensor, target_layer):
    model.eval()

    activations = {}
    gradients = {}

    def forward_hook(module, inp, out):
        activations['value'] = out

    def backward_hook(module, grad_in, grad_out):
        gradients['value'] = grad_out[0]

    h1 = target_layer.register_forward_hook(forward_hook)
    h2 = target_layer.register_backward_hook(backward_hook)

    logits = model(img_tensor)
    pred_class = logits.argmax(dim=1).item()

    model.zero_grad()
    logits[0, pred_class].backward()

    acts = activations['value'][0]
    grads = gradients['value']

    weights = grads.mean(dim=(1, 2))

    cam = torch.zeros(acts.shape[1:], dtype=torch.float32, device=acts.device)
    for i, w in enumerate(weights):
        cam += w * acts[i]

    cam = F.relu(cam)
    cam -= cam.min()
    cam /= cam.max()

    h1.remove()
    h2.remove()

    return cam.detach().cpu().numpy(), pred_class


def overlay_heatmap(raw_img, cam):
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = cv2.resize(heatmap, (raw_img.shape[1], raw_img.shape[0]))
    overlay = (0.4 * heatmap + 0.6 * raw_img).astype(np.uint8)
    return overlay

# -----------------------------
# Main
# -----------------------------
def main():
    if not TRAIN_DIR.exists() or not VAL_DIR.exists():
        raise FileNotFoundError(f"Missing train/val folders under {DATA_DIR}")

    train_tf, val_tf = get_transforms(IMG_SIZE)

    train_ds = datasets.ImageFolder(root=str(TRAIN_DIR), transform=train_tf)
    val_ds = datasets.ImageFolder(root=str(VAL_DIR), transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    num_classes = len(train_ds.classes)
    print(f"Detected classes: {train_ds.classes}")

    model = CancerClassifier(
        num_classes=num_classes,
        dropout_p=DROPOUT_P,
        freeze_backbone=FREEZE_BACKBONE
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    best_val_acc = 0.0
    best_labels = None
    best_probs = None

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, labels, probs = eval_one_epoch(model, val_loader, criterion)

        print(f"Train loss: {train_loss:.4f} | acc: {train_acc:.4f}")
        print(f"Val   loss: {val_loss:.4f} | acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_labels = labels
            best_probs = probs

            torch.save({
                "model_state_dict": model.state_dict(),
                "class_to_idx": train_ds.class_to_idx,
            }, MODEL_PATH)

            print(f"Saved new best model to {MODEL_PATH} (val_acc={val_acc:.4f})")

        scheduler.step()

    print(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")

    # -----------------------------
    # Find best threshold
    # -----------------------------
    best_thr = 0.5
    best_f1 = 0

    for thr in np.linspace(0.1, 0.9, 81):
        preds_thr = (best_probs >= thr).astype(int)
        f1 = f1_score(best_labels, preds_thr)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    print("Optimal threshold:", best_thr)

    preds = (best_probs >= best_thr).astype(int)

    # -----------------------------
    # Metrics
    # -----------------------------
    cm = confusion_matrix(best_labels, preds)
    fpr, tpr, _ = roc_curve(best_labels, best_probs)
    roc_auc = auc(fpr, tpr)
    mse = mean_squared_error(best_labels, best_probs)

    print("\nAUC:", roc_auc)
    print("MSE:", mse)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.show()

    # -----------------------------
    # Grad-CAM on sample images
    # -----------------------------
    print("\nGenerating Grad-CAM for sample validation images...")

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    target_layer = model.backbone.features[-1]

    sample_idxs = np.random.choice(len(val_ds), size=5, replace=False)

    for idx in sample_idxs:
        img_path, label = val_ds.samples[idx]

        raw = np.array(Image.open(img_path).convert("RGB"))
        raw = cv2.resize(raw, (IMG_SIZE, IMG_SIZE))

        img_tensor = val_tf(Image.open(img_path)).unsqueeze(0).to(DEVICE)

        cam, pred_class = generate_gradcam(model, img_tensor, target_layer)
        overlay = overlay_heatmap(raw, cam)

        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.title(f"Original (label={label})")
        plt.imshow(raw)
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.title(f"Grad-CAM (pred={pred_class})")
        plt.imshow(overlay)
        plt.axis("off")

        plt.show()

    display(FileLink(MODEL_PATH))


if __name__ == "__main__":
    main()