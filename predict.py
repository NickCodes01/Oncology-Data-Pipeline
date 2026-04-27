# Author: Nicholas Chludzinski

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
from PIL import Image
import numpy as np

MODEL_PATH = r"your_path_here"
IMG_SIZE = 384
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Model definition (same as training)
# -----------------------------
class CancerClassifier(nn.Module):
    def __init__(self, num_classes: int, dropout_p: float = 0.3):
        super().__init__()
        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1
        self.backbone = efficientnet_v2_s(weights=weights)

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        feats = self.backbone(x)
        logits = self.classifier(feats)
        return logits


# -----------------------------
# Load model
# -----------------------------
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

model = CancerClassifier(num_classes=2)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

class_to_idx = checkpoint["class_to_idx"]
idx_to_class = {v: k for k, v in class_to_idx.items()}

# Human-readable names
pretty_names = {
    "class0": "benign",
    "class1": "malignant"
}

# -----------------------------
# Transforms
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# -----------------------------
# Predict function
# -----------------------------
def predict(image_path):
    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]

    pred_idx = torch.argmax(probs).item()
    pred_class = idx_to_class[pred_idx]
    pred_prob = probs[pred_idx].item()

    pretty_label = pretty_names[pred_class]

    return pretty_label, pred_prob


# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    image_path = input("Enter image path: ")
    predict(image_path)