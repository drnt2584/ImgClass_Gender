<p align="center">
  <img src="docs/banner.svg" alt="Gender Image Classifier — cross-platform ML" width="100%">
</p>

# Gender Image Classifier — Cross-Platform (macOS + Windows)

A binary (male / female) image classifier trained on Apple Silicon, shipped two ways:

1. **macOS app** — native SwiftUI + Core ML + Vision, using a Create ML–trained `.mlmodel`.
2. **Windows / cross-platform** — fine-tuned MobileNetV3-Large in PyTorch, exported to **ONNX** for use anywhere ONNX Runtime runs (Windows, Linux, web).

The same problem solved twice on purpose — to demonstrate fluency across Apple's native ML stack *and* the open PyTorch → ONNX pipeline used in production elsewhere.

---

## Repository Layout

```
ImgClass_Gender/
├── imageclassification_gender.mlproj/   Create ML project (Apple)
├── genderclass4.mlmodel                 Trained Core ML model (compiled)
├── GenderClassifier/                    SwiftUI macOS app (Xcode project)
│   └── GenderClassifier/
│       ├── GenderClassifierApp.swift
│       ├── ContentView.swift            UI: pick images, show results
│       ├── GenderClassifier.swift       Vision + Core ML wrapper
│       ├── Exporters.swift              Export results to PDF / CSV
│       └── genderclass4.mlmodel
└── imggen_win/                          Cross-platform training pipeline
    ├── train_gender.py                  PyTorch fine-tune → ONNX export
    ├── test_onnx.py                     ONNX Runtime sanity check
    ├── export_only.py                   Re-export existing checkpoint
    ├── requirements.txt
    ├── genderclass4.onnx (+ .data)      Exported model (~33 MB)
    ├── best.pt                          PyTorch checkpoint
    └── dataset/                         male/ + female/ (1,558 images)
```

---

## Stack

| Layer | macOS path | Cross-platform path |
|---|---|---|
| Training | Create ML | PyTorch 2.3+ on MPS (Apple Silicon GPU) |
| Model | MobileNet feature-print | MobileNetV3-Large (fine-tuned) |
| Format | `.mlmodel` | `.onnx` (dynamic batch axis) |
| Runtime | Core ML + Vision | ONNX Runtime |
| App | SwiftUI (macOS 26 SDK, `@Observable`) | Designed to load in a Windows app |

---

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="Two-pipeline architecture" width="100%">
</p>

## macOS App

<p align="center">
  <img src="docs/app-mockup.svg" alt="GenderClassifier macOS app — upload, classify, export PDF/CSV" width="100%">
</p>

## How It Works

**Training (`imggen_win/train_gender.py`)**

Fine-tunes MobileNetV3-Large with strong augmentation — random resized crop, horizontal flip, rotation, Gaussian blur, ColorJitter (brightness / contrast / saturation / hue), Gaussian noise, perspective, grayscale, random erasing, label smoothing. 80/20 train/val split, fixed seed (42) for reproducibility, best validation checkpoint saved. Exports to ONNX with classes stamped into the model metadata so downstream apps auto-read them.

**macOS app (`GenderClassifier/`)**

SwiftUI front-end. User picks one or many images via `NSOpenPanel`; Vision resizes/normalises automatically and runs the `.mlmodel`. Results render as image + label + confidence, exportable as **PDF** or **CSV**. Uses the modern `@Observable` macro for state — required because `ObservableObject` trips on Swift's new MainActor-default isolation in macOS 26.

**Inference (`imggen_win/test_onnx.py`)**

Loads the ONNX file with ONNX Runtime, applies the same preprocessing as training (resize → centre-crop 224 → ImageNet mean/std normalise), prints predicted class + per-class probability.

---

## Quick Start

**Train (macOS, Apple Silicon)**

```bash
cd imggen_win
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train_gender.py --data dataset --epochs 15
```

**Test the ONNX**

```bash
python test_onnx.py --image some_face.jpg
```

**Run the macOS app**

Open `GenderClassifier/GenderClassifier.xcodeproj` in Xcode → ⌘R.

---

## Notes

- The dataset shipped here is small (~1.5k images) — replace `imggen_win/dataset/` with your own to retrain.
- Preprocessing must stay byte-identical between `train_gender.py`, `test_onnx.py`, and any downstream app, or predictions silently drift.
- The ONNX export uses a dynamic batch axis (`{0: "batch"}`) so a future Windows app can classify singles or batches.

See [`PORTFOLIO.md`](./PORTFOLIO.md) for the short case-study version.
# ImgClass_Gender
# ImgClass_Gender
