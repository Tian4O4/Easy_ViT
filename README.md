# Lightweight ViT on Imagenette (10 Classes)

This project trains a **Vision Transformer (ViT)** for ImageNet-style 10-class classification on a laptop GPU.
The architecture follows the original ViT idea from Google's paper:

- Patch embedding from image patches
- Learnable `CLS` token
- Learnable positional embedding
- Transformer encoder blocks
- Classification head

To fit laptop compute, the default setup uses a smaller ViT and the public **Imagenette2-160** dataset.

## 1) Environment

Install dependencies:

```bash
pip install -r requirements.txt
```

If your PyTorch is not CUDA-enabled, install the CUDA build of PyTorch first from the official guide:

- [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

## 2) Project Layout

- `configs/default.yaml`: default training config
- `src/model_vit.py`: ViT model (from-scratch implementation)
- `src/data.py`: Imagenette downloader + dataloaders
- `src/train.py`: training entrypoint
- `src/eval.py`: validation helper
- `src/utils.py`: utility helpers

## 3) Quick Start

Run from the project root (`d:/Cursor/ViT`):

```bash
python src/train.py --config configs/default.yaml --fast-run
```

`--fast-run` uses a smaller sample cap and fewer epochs for a quick smoke test.

## 4) Recommended Commands

### 10-20 minute laptop-friendly run

```bash
python src/train.py --config configs/default.yaml --device cuda --epochs 6 --batch-size 32 --max-train-samples 6000 --max-val-samples 1000 --num-workers 2 --amp 1
```

### Balanced run (slower, usually better accuracy)

```bash
python src/train.py --config configs/default.yaml --device cuda --epochs 10 --batch-size 64 --max-train-samples 12000 --max-val-samples 2000 --num-workers 4 --amp 1
```

## 5) CPU/GPU Load Control

Main flags:

- `--device auto|cuda|cpu`
- `--batch-size`
- `--grad-accum`
- `--amp 0|1`
- `--num-workers`
- `--prefetch-factor`
- `--persistent-workers 0|1`
- `--pin-memory 0|1`
- `--max-train-samples`
- `--max-val-samples`

Tips:

- Reduce GPU load: lower `--batch-size`, set `--amp 1`
- Reduce CPU load: lower `--num-workers`, set `--persistent-workers 0`
- Shorten training time: lower `--epochs` and `--max-train-samples`

## 6) Outputs

Checkpoints are saved to:

- `checkpoints/vit_imagenette10/best.pt`
- `checkpoints/vit_imagenette10/last.pt`
- `checkpoints/vit_imagenette10/train_log.json`
- `checkpoints/vit_imagenette10/effective_config.json`

## 7) Notes

- Dataset is automatically downloaded when missing.
- This setup prioritizes training speed and controllable hardware load over peak accuracy.
