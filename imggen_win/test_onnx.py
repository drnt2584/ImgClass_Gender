"""
test_onnx.py
------------
Quick sanity check: load the exported ONNX model and classify a single image.

Use this after training finishes to verify that the .onnx file works *before*
building the Windows app. If this prints a sensible label and confidence,
the model is good to ship.

Usage:
    python test_onnx.py --image path/to/face.jpg
    python test_onnx.py --model genderclass4.onnx --image path/to/face.jpg
"""

import argparse
import numpy as np
import onnxruntime as ort
from PIL import Image


IMG_SIZE  = 224
NORM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
NORM_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Fallback if the ONNX file doesn't carry class metadata. ImageFolder sorts
# class folders alphabetically, so ["female", "male"] is the usual order.
DEFAULT_CLASSES = ["female", "male"]


def read_classes(session: ort.InferenceSession) -> list[str]:
    """Pull the class list out of the model's metadata, falling back to the
    standard ImageFolder alphabetical order."""
    meta = session.get_modelmeta().custom_metadata_map
    if "classes" in meta:
        return [c.strip() for c in meta["classes"].split(",") if c.strip()]
    print("(no class metadata found in model; using default order)")
    return DEFAULT_CLASSES


def preprocess(path: str) -> np.ndarray:
    """Must mirror the val_tf pipeline used during training:
    resize shorter side to 256, center-crop 224, normalize ImageNet stats."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = 256 / min(w, h)
    img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.BILINEAR)
    w, h = img.size
    left = (w - IMG_SIZE) // 2
    top  = (h - IMG_SIZE) // 2
    img = img.crop((left, top, left + IMG_SIZE, top + IMG_SIZE))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - NORM_MEAN) / NORM_STD
    arr = arr.transpose(2, 0, 1)              # HWC → CHW
    arr = np.expand_dims(arr, axis=0)         # add batch dim
    return arr.astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="genderclass4.onnx",
                        help="Path to the exported ONNX model")
    parser.add_argument("--image", required=True,
                        help="Path to an image to classify")
    args = parser.parse_args()

    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    classes = read_classes(session)

    inp = preprocess(args.image)
    logits = session.run(None, {"input": inp})[0]
    probs = softmax(logits)[0]
    idx = int(np.argmax(probs))

    print(f"\nImage : {args.image}")
    print(f"Label : {classes[idx]}  ({probs[idx] * 100:.1f}% confidence)\n")
    for c, p in zip(classes, probs):
        print(f"  {c:8s} {p * 100:5.1f}%")


if __name__ == "__main__":
    main()
