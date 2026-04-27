# Author: Nicholas Chludzinski

import os
import shutil
import random
import re
from pathlib import Path

# -----------------------------
# CONFIG — UPDATE THIS PATH
# -----------------------------
RAW_DIR = Path("your_path_here")
OUT_DIR = Path("data")

TRAIN_RATIO = 0.8

# Subtype mapping
BENIGN = ["adenosis", "fibroadenoma", "phyllodes_tumor", "tubular_adenoma"]
MALIGNANT = ["ductal_carcinoma", "lobular_carcinoma", "mucinous_carcinoma", "papillary_carcinoma"]

# Output folders
TRAIN_BENIGN = OUT_DIR / "train" / "class0"
TRAIN_MALIGNANT = OUT_DIR / "train" / "class1"
VAL_BENIGN = OUT_DIR / "val" / "class0"
VAL_MALIGNANT = OUT_DIR / "val" / "class1"

for folder in [TRAIN_BENIGN, TRAIN_MALIGNANT, VAL_BENIGN, VAL_MALIGNANT]:
    folder.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Extract patient ID safely
# -----------------------------
def extract_patient_id(filename):
    """
    Extract patient ID from ANY BreakHis filename.
    Patient ID is always the FIRST occurrence of NN-NNN to NN-NNNNN.
    """
    matches = re.findall(r"\d{2}-\d{3,5}", filename)
    if not matches:
        raise ValueError(f"Could not extract patient ID from filename: {filename}")

    # Return the FIRST match (the true patient ID)
    return matches[0]

# -----------------------------
# Collect images grouped by patient
# -----------------------------
patients = {}

for root, dirs, files in os.walk(RAW_DIR):
    for f in files:
        if not f.lower().endswith(".png"):
            continue

        full_path = Path(root) / f
        patient_id = extract_patient_id(f)

        if patient_id not in patients:
            patients[patient_id] = []

        patients[patient_id].append(full_path)

print(f"Found {len(patients)} unique patients.")

# -----------------------------
# Patient-level split
# -----------------------------
patient_ids = list(patients.keys())
random.shuffle(patient_ids)

train_cutoff = int(len(patient_ids) * TRAIN_RATIO)
train_patients = set(patient_ids[:train_cutoff])
val_patients = set(patient_ids[train_cutoff:])

print(f"Train patients: {len(train_patients)}")
print(f"Val patients:   {len(val_patients)}")

# -----------------------------
# Copy images
# -----------------------------
for pid, images in patients.items():
    split = "train" if pid in train_patients else "val"

    for img_path in images:
        # Determine subtype from folder name
        subtype = None
        for name in img_path.parts:
            if name in BENIGN:
                subtype = "benign"
                break
            if name in MALIGNANT:
                subtype = "malignant"
                break

        if subtype is None:
            print(f"Skipping unknown subtype: {img_path}")
            continue

        if split == "train":
            out_folder = TRAIN_BENIGN if subtype == "benign" else TRAIN_MALIGNANT
        else:
            out_folder = VAL_BENIGN if subtype == "benign" else VAL_MALIGNANT

        shutil.copy(img_path, out_folder / img_path.name)

print("Done! Patient-level BreakHis dataset prepared successfully.")