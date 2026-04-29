from typing import Dict, Tuple

import torch
import torch.nn as nn

from utils import AverageMeter, accuracy

## calculate the average loss and accuracy of the model on the validation set
@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device, criterion: nn.Module) -> Tuple[float, float]:
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)
        acc = accuracy(logits, targets)
        n = images.size(0)
        loss_meter.update(loss.item(), n)
        acc_meter.update(acc, n)
    return loss_meter.avg, acc_meter.avg

## receive the results of training and validation and return a dictionary of metrics
def build_eval_metrics(epoch: int, train_loss: float, train_acc: float, val_loss: float, val_acc: float) -> Dict[str, float]:
    return {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc,
    }
