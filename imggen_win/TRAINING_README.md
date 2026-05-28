# Retraining the Gender Classifier on macOS, exporting to ONNX

This produces a `genderclass4.onnx` file that runs anywhere — Windows, Linux, web — and is what the upcoming Windows app will load.

## Files

| File | What it does |
|------|--------------|
| `train_gender.py` | Fine-tunes MobileNetV3-Large on your dataset using the Apple Silicon GPU (MPS), saves the best checkpoint, exports to ONNX. |
| `test_onnx.py` | Loads the exported `.onnx` and classifies a single image so you can sanity-check it before building the Windows app. |
| `requirements.txt` | Python dependencies. |

## 1. Organize your dataset

Use the same folder structure Create ML expects — one folder per class:

```
dataset/
    male/
        img_001.jpg
        img_002.jpg
        ...
    female/
        img_001.jpg
        img_002.jpg
        ...
```

Anything PIL can read works (`.jpg`, `.jpeg`, `.png`, `.heic` with `pillow-heif`, etc.). The script automatically holds out 20% for validation.

## 2. Set up the Python environment (on your M5 Pro, not in the VM)

```bash
# In the folder containing train_gender.py
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Verify Apple Silicon GPU is available:

```bash
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

Should print `MPS available: True`.

## 3. Train

```bash
python train_gender.py --data path/to/dataset
```

Useful flags:

- `--epochs 15` — more passes if accuracy is still climbing at the end.
- `--batch-size 64` — bump up if your dataset is large and the M5 has memory to spare.
- `--lr 5e-5` — lower learning rate if loss is jumpy.
- `--output my_model.onnx` — change the output filename.

You'll see per-epoch output like:

```
Using device: mps
(Apple Silicon GPU acceleration enabled)
Classes : ['female', 'male']
Train   : 8000 images
Val     : 2000 images

Epoch  1/10  train loss 0.3214 acc 0.864  |  val loss 0.2103 acc 0.921  (47.3s)  ★ best, saved
Epoch  2/10  train loss 0.1487 acc 0.946  |  val loss 0.1654 acc 0.942  (44.1s)  ★ best, saved
...
```

When it finishes:

```
Best validation accuracy: 0.961
Exported ONNX model → genderclass4.onnx
Classes (order matters for inference): ['female', 'male']
```

> **Write that class order down.** PyTorch's `ImageFolder` sorts classes alphabetically, so it'll almost certainly be `['female', 'male']`. The Windows app will need to know this order to label predictions correctly. The training script also stamps it into the ONNX file as metadata, so `test_onnx.py` and the Windows app can read it automatically.

## 4. Sanity-check the ONNX file

```bash
python test_onnx.py --image some_face.jpg
```

You should see something like:

```
Image : some_face.jpg
Label : female  (97.3% confidence)

  female  97.3%
  male     2.7%
```

If that looks reasonable on a few sample images, the model is ready.

## 5. What to move to the Windows VM

Just one file: `genderclass4.onnx`. That's it. The Windows app loads it via ONNX Runtime — no Python, no PyTorch needed on the user's machine.

## Notes & gotchas

- **MPS is much faster than CPU but not as fast as a discrete NVIDIA GPU.** Expect a few minutes per epoch for ~10K images on the M5 Pro. If training feels slow, drop `--num-workers` to 0 — Python multiprocessing on macOS can sometimes hurt more than it helps.
- **Don't train inside the UTM VM.** Windows-on-ARM in a VM has no GPU acceleration, so PyTorch falls back to CPU and you also pay a virtualization tax. You'd be looking at hours instead of minutes.
- **Preprocessing must match between training and inference.** If you change the resize/crop logic in `train_gender.py`, change it in `test_onnx.py` and the Windows app's preprocessing identically — otherwise predictions will silently shift.
- **The output ONNX has a dynamic batch axis** (`{0: "batch"}`), so the Windows app can classify one image at a time or batch many together for speed.
- **Reproducibility**: seeds are fixed (`SEED = 42`) so a re-run with the same data gives the same train/val split.
