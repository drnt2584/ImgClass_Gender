# Portfolio Case Study — Cross-Platform Gender Image Classifier

**Author:** Dr Nick  •  **Stack:** Swift / SwiftUI · Core ML · Vision · PyTorch · ONNX Runtime  •  **Hardware:** Apple Silicon (MPS)

---

## Problem

Build a working image classifier and prove it can ship to two very different target platforms — Apple's native ML stack and the open PyTorch/ONNX ecosystem used on Windows, Linux, and the web — without rewriting the model twice.

## Approach

Two parallel pipelines around the same task (male / female binary classification):

1. **Apple-native path** — trained an image classifier in **Create ML** (`imageclassification_gender.mlproj`), exported `genderclass4.mlmodel`, and wrapped it in a SwiftUI desktop app that uses **Vision** for preprocessing and **Core ML** for inference.
2. **Cross-platform path** — fine-tuned **MobileNetV3-Large** in PyTorch on the Apple Silicon GPU (MPS backend), applied strong data augmentation (RandomResizedCrop, flip, rotation, GaussianBlur, ColorJitter, Gaussian noise, perspective, grayscale, random erasing, label smoothing), and exported to **ONNX** with a dynamic batch axis and class labels embedded in the model metadata.

## Deliverables

- **`genderclass4.mlmodel`** — production-ready Core ML model.
- **`GenderClassifier.app`** — SwiftUI macOS app (modern `@Observable` state, MainActor-isolation safe for macOS 26 SDK). Lets the user pick any number of images, classifies them via Vision (auto-resize, auto-colorspace), and exports results as **PDF** or **CSV**.
- **`genderclass4.onnx`** (~33 MB) — the same task re-solved in PyTorch, exported to ONNX. Runs in ONNX Runtime on Windows / Linux / web.
- **Training & verification scripts** — `train_gender.py`, `test_onnx.py`, `export_only.py`, reproducible with fixed seed.
- **Documentation** — full training README at `imggen_win/TRAINING_README.md`.

## Engineering Highlights

- **Two runtimes, one task.** Demonstrates fluency in both the closed Apple ML stack and the open PyTorch → ONNX pipeline — the two paths that cover ~all production ML deployment targets.
- **Preprocessing parity.** Identical resize / centre-crop / ImageNet normalisation between training and inference so predictions don't silently drift between platforms.
- **Reproducible training.** Fixed seed (42), deterministic 80/20 split, best-checkpoint policy.
- **Modern Swift concurrency.** Uses the Observation framework's `@Observable` macro instead of `ObservableObject` to stay compatible with Swift's new MainActor-default isolation.
- **Production-shaped ONNX.** Dynamic batch dimension and embedded class metadata so downstream apps don't have to hard-code anything.

## Skills Demonstrated

Apple ML stack (Create ML, Core ML, Vision) · SwiftUI app development · PyTorch fine-tuning on Apple Silicon (MPS) · Transfer learning with MobileNetV3 · Data augmentation strategy · ONNX export & runtime · Cross-platform ML deployment · Reproducible ML workflows · Technical documentation.

## Why It Matters for MDEC

The project showcases end-to-end ownership of a small ML product — dataset → training → model export → native desktop app → cross-platform deployment artifact — using the modern toolchain that Malaysian digital-economy companies actually ship on (Apple ecosystem for consumer apps, ONNX for everything else). It is a self-contained piece of evidence that I can take an ML idea from notebook to a shippable, documented deliverable.

---

*Source code, model files, and dataset structure are all in this repository.*
