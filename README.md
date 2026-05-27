# Melanoma XAI Grad-CAM Demo

A short, simple implementation of **Explainable AI (XAI)** for skin lesion analysis using **Grad-CAM** visualization on a CNN — developed as a proof-of-concept related to a literature review on melanoma detection.

---

## Research Context

This code addresses the identified research gap:

> **"No/limited research on explainable AI diagnosis using sequential dermoscopic images"**

Existing works (e.g., DAME framework, Swish-activated DCNN) use Grad-CAM for explainability on single images. This demo implements that XAI component as a foundation toward combining it with **sequential/temporal dermoscopic image analysis**.

---

## What It Does

Runs a 4-stage pipeline on a skin lesion image:

| Stage | Description |
|-------|-------------|
| 1. Original Image | Load & resize to 224×224 |
| 2. Preprocessing | Grayscale conversion + Gaussian blur (noise reduction) |
| 3. Grad-CAM Heatmap | Highlights regions the CNN focuses on for its prediction |
| 4. Overlay | Heatmap superimposed on the original image for clinical interpretability |

![Pipeline Output](gradcam_output.png)

---

## Concepts Demonstrated

- **CNN feature extraction** — using MobileNetV2 architecture
- **Image preprocessing** — Gaussian blur, resizing, normalization (as used in cited literature)
- **Grad-CAM (Gradient-weighted Class Activation Mapping)** — XAI technique that shows *where* the model looks
- **Heatmap overlay** — visual explanation for clinical interpretability

---

## Related Literature

| Paper | Key Concept Used |
|-------|-----------------|
| Detection and Classification of Melanoma Using Image Processing | CNN (AlexNet, VGG-16) for classification |
| Early Melanoma Diagnosis With Sequential Dermoscopic Images | Temporal/sequential image analysis |
| Explainable Deep Learning for Skin Cancer (Swish-DCNN) | Grad-CAM, LIME, SHAP for XAI |
| DAME Framework | CNN-ViT + Grad-CAM, data augmentation |

---

## Requirements

```bash
pip install torch torchvision opencv-python matplotlib numpy pillow
```

## Usage

```bash
python gradcam_demo.py
```

The script will:
1. Generate a synthetic skin lesion image (for demo purposes)
2. Run it through the pipeline
3. Save `gradcam_output.png` with all 4 stages visualized

To use your own image, replace `sample_path` in the `__main__` block with your image file path.

---

## Notes

- The model used is **MobileNetV2** (architecture only, no pretrained weights in this demo).
- For real melanoma classification, fine-tune on the **ISIC / HAM10000 dataset**.
- This is a **demo/concept implementation** — not intended for clinical use.

---

## Future Work (Full Research Direction)

- Extend to **sequential dermoscopic images** (multiple time points per lesion)
- Apply XAI across time steps to track lesion evolution
- Fine-tune on ISIC dataset for actual melanoma vs. benign classification
- Integrate patient metadata (age, lesion history) as additional features
