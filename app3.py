# Author: Nicholas Chludzinski

import gradio as gr
import torch
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

# Your prediction function
from predict import predict

# Your model + Grad-CAM utilities
from best_cancer_model import CancerClassifier, generate_gradcam, overlay_heatmap

# -----------------------------
# Load model
# -----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint = torch.load("best_cancer_model.pt", map_location=DEVICE)

model = CancerClassifier(
    num_classes=2,
    dropout_p=0.3,
    freeze_backbone=False
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Grad-CAM target layer
target_layer = model.backbone.features[-1]

# Preprocessing for inference
val_tf = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# -----------------------------
# Classification + Grad-CAM
# -----------------------------
def classify(image_path):
    # 1. Run prediction
    label, prob = predict(image_path)
    prob = round(prob, 4)

    # 2. Borderline warning
    warning = ""
    if 0.45 <= prob <= 0.55:
        warning = "Borderline case: The model is uncertain. Additional review recommended."

    # 3. Probability bar width
    bar_width = int(prob * 100)

    # 4. Load raw image
    raw = np.array(Image.open(image_path).convert("RGB"))
    raw_resized = cv2.resize(raw, (384, 384))

    # 5. Preprocess for model
    img_tensor = val_tf(Image.open(image_path)).unsqueeze(0).to(DEVICE)

    # 6. Generate Grad-CAM
    cam, _ = generate_gradcam(model, img_tensor, target_layer)

    # 7. Overlay heatmap
    overlay = overlay_heatmap(raw_resized, cam)

    return label, prob, bar_width, warning, overlay


# -----------------------------
# UI
# -----------------------------
with gr.Blocks(css="""
    body {background-color: #ffffff;}
    .gradio-container {max-width: 1000px; margin: auto;}
    .title {color: #1E88E5; font-size: 36px; font-weight: 700; margin-bottom: 5px;}
    .subtitle {color: #555; font-size: 16px; margin-bottom: 25px;}
    .prediction-card {
        border: 2px solid #1E88E5;
        padding: 15px;
        border-radius: 10px;
        background: #F5F9FF;
        font-size: 18px;
        color: #1A1A1A;
        margin-top: 10px;
    }
    .prob-container {
        width: 100%;
        background: #E0E0E0;
        border-radius: 5px;
        height: 20px;
        margin-top: 5px;
    }
    .prob-bar {
        height: 20px;
        background: #1E88E5;
        border-radius: 5px;
    }
    .footer {
        margin-top: 40px;
        padding-top: 15px;
        border-top: 1px solid #E0E0E0;
        color: #777;
        font-size: 14px;
        text-align: center;
    }
    .gradio-container {
               background-color: #ffffff !important;
    }   
    .gr-button-primary {
                background-color: #1E88E5 !important;
                color: white !important;
                border: none !important;
    }

    .gr-button-primary:hover {
                background-color: #1565C0 !important;
    }                   

""") as demo:

    # Header
    gr.Markdown("<div class='title'>Cancer Classifier</div>")
    gr.Markdown("<div class='subtitle'>Deep learning model (EfficientNet‑V2‑S) trained on histopathology images. Upload a slide to classify it as benign or malignant.</div>")

    with gr.Row():
        # Left column: image + buttons
        with gr.Column():
            image_input = gr.Image(type='filepath', label="Upload histopathology image")
            submit_btn = gr.Button("Submit", variant="primary")
            clear_btn = gr.Button("Clear")

        # Right column: prediction + probability bar + warning + Grad-CAM
        with gr.Column():
            pred_label = gr.Textbox(label="Prediction", interactive=False)
            pred_prob = gr.Textbox(label="Confidence", interactive=False)

            # Probability bar
            bar_html = gr.HTML("<div class='prob-container'><div class='prob-bar' style='width:0%'></div></div>")

            # Borderline warning
            warning_box = gr.Markdown("")

            # Grad-CAM output
            gradcam_output = gr.Image(label="Grad-CAM Heatmap", visible=True)

            gr.Markdown("""
            <div class='prediction-card'>
            <b>How to interpret results:</b><br>
            • Confidence reflects how strongly the model supports its decision.<br>
            • Borderline cases (0.45–0.55) may require additional review.<br>
            • Grad‑CAM highlights regions most influential to the model.<br>
            • This tool is for research and educational purposes only.
            </div>
            """)

    # Button logic
    def update_bar(label, prob, bar_width, warning, gradcam):
        bar_html = f"<div class='prob-container'><div class='prob-bar' style='width:{bar_width}%'></div></div>"
        return bar_html

    submit_btn.click(
        fn=classify,
        inputs=image_input,
        outputs=[pred_label, pred_prob, bar_html, warning_box, gradcam_output]
    )

    clear_btn.click(
        fn=lambda: (None, "", "", "<div class='prob-container'><div class='prob-bar' style='width:0%'></div></div>", "", None),
        outputs=[image_input, pred_label, pred_prob, bar_html, warning_box, gradcam_output]
    )

    # Footer with model metrics
    gr.Markdown("""
    <div class='footer'>
    <b>Model performance:</b><br>
    Accuracy: 99.49% • AUC: 0.99986 • MSE: 0.0042<br>
    EfficientNet‑V2‑S trained on 1,575 histopathology images.<br>
    </div>
    """)

demo.launch()