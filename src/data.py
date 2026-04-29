import os
import shutil
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

## URLs for imagenette dataset
IMAGENETTE_URLS = {
    "imagenette2-160": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
    "imagenette2-320": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz",
}

## build subset of dataset
def _build_subset(dataset, max_samples: Optional[int], seed: int):
    if max_samples is None or max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(dataset), generator=g).tolist()
    idx = perm[:max_samples]
    return Subset(dataset, idx)

## get root directory for imagenette dataset
def _get_imagenette_root(data_root: str, variant: str) -> Path:
    return Path(data_root) / variant

## prepare imagenette dataset
def prepare_imagenette(data_root: str, variant: str = "imagenette2-160", download: bool = True) -> Path:
    if variant not in IMAGENETTE_URLS:
        raise ValueError(f"Unsupported dataset variant: {variant}")
    root = _get_imagenette_root(data_root, variant)
    train_dir = root / "train"
    val_dir = root / "val"
    if train_dir.exists() and val_dir.exists():
        return root
    if not download:
        raise FileNotFoundError(
            f"{root} does not contain train/val directories. Set download=True or prepare data manually."
        )
    os.makedirs(root, exist_ok=True)
    archive = root / f"{variant}.tgz"
    datasets.utils.download_url(IMAGENETTE_URLS[variant], root=str(root), filename=archive.name)
    datasets.utils.extract_archive(str(archive), to_path=str(root))
    extracted = root / variant
    if extracted.exists():
        for split in ("train", "val"):
            src = extracted / split
            dst = root / split
            if src.exists() and not dst.exists():
                shutil.move(str(src), str(dst))
        if extracted.exists():
            try:
                extracted.rmdir()
            except OSError:
                pass
    if not train_dir.exists() or not val_dir.exists():
        raise RuntimeError("Imagenette extraction failed. train/val folders were not found.")
    return root

## build dataloaders for training and validation sets
def build_dataloaders(cfg: dict) -> Tuple[DataLoader, DataLoader]:
    root = prepare_imagenette(
        data_root=cfg["data_root"],
        variant=cfg["dataset_variant"],
        download=cfg["download"],
    )
    image_size = cfg["image_size"]

    ## data augmentation for training set
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(image_size + 16),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    train_ds = datasets.ImageFolder(str(root / "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(str(root / "val"), transform=val_tf)

    train_ds = _build_subset(train_ds, cfg.get("max_train_samples"), cfg["seed"])
    val_ds = _build_subset(val_ds, cfg.get("max_val_samples"), cfg["seed"] + 1)

    workers = int(cfg["num_workers"])
    loader_kwargs = {
        "batch_size": cfg["batch_size"],
        "num_workers": workers,
        "pin_memory": bool(cfg["pin_memory"]),
        "persistent_workers": bool(cfg["persistent_workers"]) if workers > 0 else False,
    }
    if workers > 0:
        loader_kwargs["prefetch_factor"] = int(cfg["prefetch_factor"])

    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **loader_kwargs)
    return train_loader, val_loader
