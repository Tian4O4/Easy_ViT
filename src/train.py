import argparse
import copy
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
try:
    import yaml  # pyright: ignore[reportMissingModuleSource]
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "PyYAML is required. Install dependencies with: pip install -r requirements.txt"
    ) from exc
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm  # pyright: ignore[reportMissingModuleSource]

from data import build_dataloaders
from eval import evaluate
from model_vit import build_vit
from utils import AverageMeter, accuracy, ensure_dir, now_seconds, resolve_device, set_seed, setup_cuda

## read the arguments from the command line
def parse_args():
    parser = argparse.ArgumentParser(description="Train a lightweight ViT on Imagenette (10 classes).")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--prefetch-factor", type=int, default=None)
    parser.add_argument("--persistent-workers", type=int, default=None, choices=[0, 1])
    parser.add_argument("--pin-memory", type=int, default=None, choices=[0, 1])
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--amp", type=int, default=None, choices=[0, 1])
    parser.add_argument("--fast-run", action="store_true", help="Low-load setup for quick smoke training.")
    return parser.parse_args()

## read the configuration file
def load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

## apply the overrides to the configuration
def apply_overrides(cfg: dict, args) -> dict:
    cfg = copy.deepcopy(cfg)
    if args.device is not None:
        cfg["device"] = args.device
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.num_workers is not None:
        cfg["num_workers"] = args.num_workers
    if args.prefetch_factor is not None:
        cfg["prefetch_factor"] = args.prefetch_factor
    if args.persistent_workers is not None:
        cfg["persistent_workers"] = bool(args.persistent_workers)
    if args.pin_memory is not None:
        cfg["pin_memory"] = bool(args.pin_memory)
    if args.max_train_samples is not None:
        cfg["max_train_samples"] = args.max_train_samples
    if args.max_val_samples is not None:
        cfg["max_val_samples"] = args.max_val_samples
    if args.grad_accum is not None:
        cfg["grad_accum"] = max(1, args.grad_accum)
    if args.amp is not None:
        cfg["amp"] = bool(args.amp)

    if args.fast_run:
        cfg["epochs"] = min(cfg["epochs"], 4)
        cfg["max_train_samples"] = min(cfg.get("max_train_samples", 2000), 2000)
        cfg["max_val_samples"] = min(cfg.get("max_val_samples", 500), 500)
        cfg["batch_size"] = min(cfg["batch_size"], 32)
        cfg["num_workers"] = min(cfg["num_workers"], 2)
    return cfg

## build the learning rate scheduler
def build_scheduler(optimizer, cfg, steps_per_epoch: int):
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = cfg["warmup_epochs"] * steps_per_epoch
    if warmup_steps <= 0:
        return CosineAnnealingLR(optimizer, T_max=total_steps)
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=max(total_steps - warmup_steps, 1))
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


def main():
    args = parse_args()
    cfg = apply_overrides(load_cfg(args.config), args)
    set_seed(cfg["seed"])

    device = resolve_device(cfg["device"])
    setup_cuda(device)
    train_loader, val_loader = build_dataloaders(cfg)
    model, n_params = build_vit(cfg)
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    optimizer = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=max(len(train_loader) // cfg["grad_accum"], 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg["amp"] and device.type == "cuda"))

    save_dir = os.path.join(cfg["save_dir"], cfg["run_name"])
    ensure_dir(save_dir)
    with open(os.path.join(save_dir, "effective_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"Device: {device}")
    print(f"Model params: {n_params / 1e6:.2f}M")
    print(f"Train samples: {len(train_loader.dataset)} | Val samples: {len(val_loader.dataset)}")
    print(f"Batch size: {cfg['batch_size']} | Grad accum: {cfg['grad_accum']} | AMP: {cfg['amp']}")

    best_acc = -1.0
    logs = []
    global_step = 0

    ## train the model for the number of epochs specified in the configuration
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        epoch_start = now_seconds()
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg['epochs']}", leave=False)
        for step, (images, targets) in enumerate(pbar, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, enabled=(cfg["amp"] and device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, targets) / cfg["grad_accum"]

            scaler.scale(loss).backward()

            if step % cfg["grad_accum"] == 0:
                if cfg["grad_clip"] is not None and cfg["grad_clip"] > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            batch_acc = accuracy(logits.detach(), targets)
            batch_loss = loss.item() * cfg["grad_accum"]
            loss_meter.update(batch_loss, images.size(0))
            acc_meter.update(batch_acc, images.size(0))

            if step % cfg["print_freq"] == 0:
                pbar.set_postfix(
                    train_loss=f"{loss_meter.avg:.4f}",
                    train_acc=f"{acc_meter.avg:.2f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                )

        ## evaluate the model on the validation set
        val_loss, val_acc = evaluate(model, val_loader, device, criterion)
        minutes = (now_seconds() - epoch_start) / 60.0
        
        ## save the training logs
        logs.append(
            {
                "epoch": epoch,
                "train_loss": loss_meter.avg,
                "train_acc": acc_meter.avg,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "minutes": minutes,
            }
        )
        print(
            f"Epoch {epoch:02d} | train_loss={loss_meter.avg:.4f} train_acc={acc_meter.avg:.2f} "
            f"| val_loss={val_loss:.4f} val_acc={val_acc:.2f} | {minutes:.2f} min"
        )

        latest_path = os.path.join(save_dir, "last.pt")
        torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "val_acc": val_acc}, latest_path)
        
        ## save the best model
        if val_acc > best_acc:
            best_acc = val_acc
            best_path = os.path.join(save_dir, "best.pt")
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "val_acc": val_acc}, best_path)

    with open(os.path.join(save_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2)
    print(f"Training done. Best val acc: {best_acc:.2f}")


if __name__ == "__main__":
    main()
