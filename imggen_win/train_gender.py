"""
train_gender.py
---------------
Fine-tune MobileNetV3-Large for male/female image classification, then export
the trained network to ONNX so it can be used cross-platform (Windows app,
Linux, web, etc.).

Trains on Apple Silicon GPU via PyTorch's MPS backend when available.

This version uses **strong data augmentation** equivalent to (and stronger than)
Create ML's "all checkboxes ticked" option:

    Crop      → RandomResizedCrop
    Flip      → RandomHorizontalFlip
    Rotate    → RandomRotation
    Blur      → GaussianBlur (randomly applied)
    Expose    → ColorJitter (brightness/contrast/saturation/hue)
    Noise     → Custom Gaussian noise injection
  + Perspective, Grayscale, Erasing, label smoothing — modern regularizers.

Expected dataset structure:
    dataset/
        male/
            img1.jpg
            ...
        female/
            img1.jpg
            ...

Usage:
    python train_gender.py --data path/to/dataset
    python train_gender.py --data path/to/dataset --epochs 25 --aug strong
    python train_gender.py --data path/to/dataset --aug randaugment  # alternative
"""

import argparse
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
IMG_SIZE   = 224
BATCH_SIZE = 32
EPOCHS     = 20      # bumped up — strong aug needs more passes to converge
LR         = 1e-4
SEED       = 42
VAL_SPLIT  = 0.20

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD  = [0.229, 0.224, 0.225]


# -----------------------------------------------------------------------------
# Custom augmentations
# -----------------------------------------------------------------------------
class RandomGaussianNoise:
    """Add Gaussian noise to a tensor in [0,1] range. Mirrors Create ML's
    'Noise' augmentation. Applied *before* normalization."""
    def __init__(self, p: float = 0.3, std: float = 0.04):
        self.p, self.std = p, std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < self.p:
            noise = torch.randn_like(tensor) * self.std
            return torch.clamp(tensor + noise, 0.0, 1.0)
        return tensor


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_transforms(aug: str = "strong"):
    """Returns (train_transform, val_transform).

    aug = "strong"      → all Create ML aug equivalents + extras (default)
    aug = "randaugment" → use torchvision's RandAugment (single-line strong aug)
    aug = "light"       → the original mild pipeline (for comparison)
    """
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])

    if aug == "light":
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
        ])

    elif aug == "randaugment":
        # RandAugment picks N random augmentations of magnitude M each call.
        # Very strong, very effective, very little code.
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=3, magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ])

    else:  # "strong" — the explicit Create ML-equivalent list
        train_tf = transforms.Compose([
            # --- Geometric ---
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),     # Crop
            transforms.RandomHorizontalFlip(p=0.5),                       # Flip
            transforms.RandomRotation(degrees=20),                        # Rotate
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),    # extra

            # --- Photometric ---
            transforms.ColorJitter(brightness=0.3, contrast=0.3,          # Expose
                                   saturation=0.3, hue=0.05),
            transforms.RandomApply(                                       # Blur
                [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))],
                p=0.3,
            ),
            transforms.RandomGrayscale(p=0.1),                            # extra

            # --- Tensor stage ---
            transforms.ToTensor(),
            RandomGaussianNoise(p=0.3, std=0.04),                         # Noise
            transforms.Normalize(NORM_MEAN, NORM_STD),

            # --- Cutout-style occlusion (after normalize) ---
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15),          # extra
                                     ratio=(0.3, 3.3)),
        ])

    return train_tf, val_tf


def build_model(num_classes: int = 2) -> nn.Module:
    """MobileNetV3-Large with a swapped classifier head."""
    weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
    model = models.mobilenet_v3_large(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out = model(imgs)
        loss = criterion(out, labels)
        running_loss += loss.item() * imgs.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


def export_onnx(model: nn.Module, output_path: str, classes: list[str]):
    model.eval().to("cpu")
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    try:
        import onnx
        m = onnx.load(output_path)
        meta = m.metadata_props.add()
        meta.key = "classes"
        meta.value = ",".join(classes)
        onnx.save(m, output_path)
    except Exception as e:
        print(f"(Could not write class metadata into ONNX: {e})")
    print(f"\nExported ONNX model → {output_path}")
    print(f"Classes (order matters for inference): {classes}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train a gender classifier with strong augmentation, export to ONNX.")
    parser.add_argument("--data", required=True,
                        help="Path to dataset root (one folder per class)")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--aug", choices=["light", "strong", "randaugment"],
                        default="strong",
                        help="Augmentation strength (default: strong)")
    parser.add_argument("--label-smoothing", type=float, default=0.1,
                        help="Cross-entropy label smoothing (0 = off, 0.1 = recommended)")
    parser.add_argument("--weight-decay", type=float, default=5e-4,
                        help="AdamW weight decay (regularizer)")
    parser.add_argument("--output", default="genderclass4.onnx",
                        help="Output ONNX file path")
    parser.add_argument("--checkpoint", default="best.pt",
                        help="Best-weights checkpoint path")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=8,
                        help="Early stopping patience (epochs without val improvement)")
    args = parser.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)

    device = get_device()
    print(f"Using device: {device}")
    if device.type == "mps":
        print("(Apple Silicon GPU acceleration enabled)")
    print(f"Augmentation: {args.aug}  |  label-smoothing: {args.label_smoothing}  |  weight-decay: {args.weight_decay}")

    train_tf, val_tf = make_transforms(args.aug)
    full_train = datasets.ImageFolder(args.data, transform=train_tf)
    full_val   = datasets.ImageFolder(args.data, transform=val_tf)
    assert full_train.classes == full_val.classes, "Class order mismatch"

    n = len(full_train)
    if n == 0:
        raise SystemExit(f"No images found under {args.data}.")
    indices = list(range(n))
    random.Random(SEED).shuffle(indices)
    n_val = max(1, int(n * VAL_SPLIT))
    val_idx, train_idx = indices[:n_val], indices[n_val:]

    train_ds = Subset(full_train, train_idx)
    val_ds   = Subset(full_val,   val_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers)

    print(f"Classes : {full_train.classes}")
    print(f"Train   : {len(train_ds)} images")
    print(f"Val     : {len(val_ds)} images\n")

    model = build_model(num_classes=len(full_train.classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc, epochs_no_improve = 0.0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader,   criterion, device)
        scheduler.step()
        dt = time.time() - t0
        marker = ""
        if va_acc > best_acc:
            best_acc = va_acc
            epochs_no_improve = 0
            torch.save({"model_state": model.state_dict(),
                        "classes": full_train.classes}, args.checkpoint)
            marker = "  ★ best, saved"
        else:
            epochs_no_improve += 1
        print(f"Epoch {epoch:2d}/{args.epochs}  "
              f"train loss {tr_loss:.4f} acc {tr_acc:.3f}  |  "
              f"val loss {va_loss:.4f} acc {va_acc:.3f}  "
              f"({dt:.1f}s){marker}")
        if epochs_no_improve >= args.patience:
            print(f"\nEarly stopping — no val improvement for {args.patience} epochs.")
            break

    print(f"\nBest validation accuracy: {best_acc:.3f}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    export_onnx(model, args.output, ckpt["classes"])


if __name__ == "__main__":
    main()
