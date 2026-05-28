"""
export_only.py
--------------
Load the trained `best.pt` checkpoint and export to ONNX. Use this when
training already finished successfully but the ONNX export step failed
(e.g. missing `onnxscript`) — no need to retrain.

Usage:
    pip install onnxscript      # if you don't already have it
    python export_only.py        # reads best.pt → writes genderclass4.onnx
"""

import argparse
import torch
import torch.nn as nn
from torchvision import models


IMG_SIZE = 224


def build_model(num_classes: int = 2) -> nn.Module:
    """Must match the architecture in train_gender.py exactly."""
    weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
    model = models.mobilenet_v3_large(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="best.pt",
                        help="Path to the .pt checkpoint produced by training")
    parser.add_argument("--output", default="genderclass4.onnx",
                        help="Where to write the ONNX file")
    args = parser.parse_args()

    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    classes = ckpt["classes"]
    print(f"Classes: {classes}")

    model = build_model(num_classes=len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    print(f"Exporting to {args.output} ...")
    torch.onnx.export(
        model,
        dummy,
        args.output,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )

    # Stamp the class names into the ONNX file as metadata so inference code
    # (test_onnx.py, the Windows app) never has to guess the label order.
    try:
        import onnx
        m = onnx.load(args.output)
        meta = m.metadata_props.add()
        meta.key = "classes"
        meta.value = ",".join(classes)
        onnx.save(m, args.output)
    except Exception as e:
        print(f"(Could not write class metadata: {e})")

    print(f"\nDone. → {args.output}")
    print(f"Classes (order matters for inference): {classes}")


if __name__ == "__main__":
    main()
