

import copy
import json
import argparse
import time
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, roc_auc_score

from model import HistoCNN, build_model
from dataset import get_dataloaders




DEFAULT_CONFIG = {
    # Paths
    'data_dir'    : './data',
    'output_dir'  : './outputs',

    # Image
    'img_size'    : 112,
    'batch_size'  : 16,

    # Training phases
    'epochs_p1'   : 12,      # Feature extraction
    'epochs_p2'   : 15,      # Fine-tuning
    'lr_head_p1'  : 1e-3,
    'lr_layer3_p2': 5e-5,
    'lr_head_p2'  : 1e-4,
    'weight_decay': 1e-4,

    # Data
    'val_split'   : 0.20,
    'num_workers' : 4,
    'seed'        : 42,

    # Hardware
    'device'      : 'auto',   # 'auto' | 'cpu' | 'cuda' | 'mps'
}




def get_device(preference: str = 'auto') -> torch.device:
    if preference == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(preference)


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    """Stop training when val accuracy has not improved for `patience` epochs."""
    def __init__(self, patience: int = 8, min_delta: float = 1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best       = -float('inf')
        self.counter    = 0
        self.should_stop = False

    def step(self, metric: float) -> bool:
        if metric > self.best + self.min_delta:
            self.best = metric; self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


# ─── Core Training / Evaluation ───────────────────────────────────────────────

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    ce_idx: int,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> Tuple[float, float]:
    """Run one training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    loss_sum = correct = total = 0

    for imgs, labels in loader:
        imgs   = imgs.to(device, non_blocking=True)
        labels = (labels == ce_idx).float().to(device)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(imgs).squeeze(1)
                loss   = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs).squeeze(1)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            preds    = (torch.sigmoid(logits) > 0.5).long()
            correct += (preds == labels.long()).sum().item()
            total   += imgs.size(0)
            loss_sum += loss.item() * imgs.size(0)

    return loss_sum / total, correct / total


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    ce_idx: int,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Run one evaluation epoch. Returns (avg_loss, accuracy, probs, labels)."""
    model.eval()
    loss_sum = correct = total = 0
    all_probs, all_labels = [], []

    for imgs, labels in loader:
        imgs      = imgs.to(device, non_blocking=True)
        labels_ce = (labels == ce_idx).float().to(device)
        logits    = model(imgs).squeeze(1)
        loss      = criterion(logits, labels_ce)
        probs     = torch.sigmoid(logits).cpu().numpy()

        preds    = (torch.tensor(probs) > 0.5).long()
        correct += (preds == labels_ce.long().cpu()).sum().item()
        total   += imgs.size(0)
        loss_sum += loss.item() * imgs.size(0)
        all_probs.extend(probs)
        all_labels.extend(labels_ce.cpu().numpy())

    return loss_sum / total, correct / total, np.array(all_probs), np.array(all_labels)


# ─── Main Training Loop ───────────────────────────────────────────────────────

def train(config: dict = None) -> Tuple[HistoCNN, dict]:
    """
    Full two-phase training pipeline.

    Returns:
        model:   Best model (highest val accuracy).
        history: Training curves + final metrics dict.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    set_seed(cfg['seed'])

    device = get_device(cfg['device'])
    print(f"\n{'═'*55}")
    print(f"  CE Diagnostic Tool — Transfer Learning Training")
    print(f"{'═'*55}")
    print(f"  Device  : {device}")
    print(f"  Data    : {cfg['data_dir']}")

    out_dir = Path(cfg['output_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, ce_idx, class_info = get_dataloaders(
        data_dir    = Path(cfg['data_dir']),
        img_size    = cfg['img_size'],
        batch_size  = cfg['batch_size'],
        val_split   = cfg['val_split'],
        num_workers = cfg['num_workers'],
        seed        = cfg['seed'],
    )

    pos_weight = torch.tensor([class_info['pos_weight']]).to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    use_amp    = device.type == 'cuda'
    scaler     = torch.cuda.amp.GradScaler() if use_amp else None

    history = {k: [] for k in ['train_loss', 'val_loss', 'train_acc', 'val_acc']}
    best_val_acc   = 0.0
    best_weights   = None
    best_probs     = None
    best_labels    = None

    # ── Phase 1: Feature Extraction ───────────────────────────────────────────
    print(f"\n{'─'*55}")
    print(f"  Phase 1 — Feature Extraction ({cfg['epochs_p1']} epochs)")
    print(f"  Backbone: FROZEN  |  Head + Layer3: TRAINABLE")
    print(f"{'─'*55}")

    model = build_model(phase=1).to(device)
    print(f"\n{model.param_summary()}\n")

    optimizer_p1 = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg['lr_head_p1'], weight_decay=cfg['weight_decay'],
    )
    scheduler_p1 = optim.lr_scheduler.CosineAnnealingLR(
        optimizer_p1, T_max=cfg['epochs_p1'],
    )
    stopper_p1 = EarlyStopping(patience=6)

    t0 = time.time()
    for ep in range(1, cfg['epochs_p1'] + 1):
        tl, ta = train_epoch(model, train_loader, optimizer_p1, criterion, device, ce_idx, scaler)
        vl, va, vprobs, vlabels = eval_epoch(model, val_loader, criterion, device, ce_idx)
        scheduler_p1.step()

        for k, v in zip(['train_loss','val_loss','train_acc','val_acc'], [tl,vl,ta,va]):
            history[k].append(float(v))

        lr_now = scheduler_p1.get_last_lr()[0]
        print(f"  Ep {ep:02d}/{cfg['epochs_p1']} | "
              f"TL={tl:.4f} TA={ta:.3f} | VL={vl:.4f} VA={va:.3f} | LR={lr_now:.2e}")

        if va > best_val_acc:
            best_val_acc = va; best_weights = copy.deepcopy(model.state_dict())
            best_probs = vprobs; best_labels = vlabels

        if stopper_p1.step(va):
            print(f"  Early stopping at epoch {ep}")
            break

    # ── Phase 2: Fine-Tuning ──────────────────────────────────────────────────
    print(f"\n{'─'*55}")
    print(f"  Phase 2 — Discriminative Fine-Tuning ({cfg['epochs_p2']} epochs)")
    print(f"  Layer3 UNFROZEN  |  LR: layer3={cfg['lr_layer3_p2']:.1e}, head={cfg['lr_head_p2']:.1e}")
    print(f"{'─'*55}")

    model.unfreeze_layer3()
    print(f"\n{model.param_summary()}\n")

    optimizer_p2 = optim.AdamW([
        {'params': model.layer3.parameters(), 'lr': cfg['lr_layer3_p2']},
        {'params': model.head.parameters(),   'lr': cfg['lr_head_p2']},
    ], weight_decay=cfg['weight_decay'])
    scheduler_p2 = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer_p2, T_0=8, T_mult=2,
    )
    stopper_p2 = EarlyStopping(patience=8)

    for ep in range(1, cfg['epochs_p2'] + 1):
        tl, ta = train_epoch(model, train_loader, optimizer_p2, criterion, device, ce_idx, scaler)
        vl, va, vprobs, vlabels = eval_epoch(model, val_loader, criterion, device, ce_idx)
        scheduler_p2.step()

        for k, v in zip(['train_loss','val_loss','train_acc','val_acc'], [tl,vl,ta,va]):
            history[k].append(float(v))

        print(f"  Ep {ep:02d}/{cfg['epochs_p2']} | "
              f"TL={tl:.4f} TA={ta:.3f} | VL={vl:.4f} VA={va:.3f}")

        if va > best_val_acc:
            best_val_acc = va; best_weights = copy.deepcopy(model.state_dict())
            best_probs = vprobs; best_labels = vlabels
            torch.save({
                'model_state'  : best_weights,
                'class_to_idx' : class_info['class_to_idx'],
                'ce_idx'       : ce_idx,
                'val_acc'      : best_val_acc,
                'config'       : cfg,
            }, out_dir / 'best_model.pth')

        if stopper_p2.step(va):
            print(f"  Early stopping at epoch {ep}")
            break

    elapsed = time.time() - t0
    print(f"\n  Training time: {elapsed:.0f}s  |  Best Val Acc: {best_val_acc:.4f}")

    # ── Final Evaluation ──────────────────────────────────────────────────────
    model.load_state_dict(best_weights)
    preds = (best_probs > 0.5).astype(int)

    print("\n" + "─" * 55)
    print("  Final Classification Report (best checkpoint)")
    print("─" * 55)
    print(classification_report(best_labels, preds, target_names=['non_CE', 'CE']))

    try:
        roc_auc = roc_auc_score(best_labels, best_probs)
    except Exception:
        roc_auc = 0.0
    print(f"  ROC AUC: {roc_auc:.4f}")

    metrics = {
        'best_val_acc'  : float(best_val_acc),
        'roc_auc'       : float(roc_auc),
        'class_info'    : class_info,
        'history'       : history,
        'probs'         : best_probs.tolist(),
        'labels'        : best_labels.tolist(),
        'elapsed_sec'   : elapsed,
    }

    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\n  Saved: {out_dir}/best_model.pth")
    print(f"  Saved: {out_dir}/metrics.json")
    print("═" * 55 + "\n")

    return model, metrics


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='Train CE Diagnostic Classifier')
    p.add_argument('--data_dir',   default='./data')
    p.add_argument('--output_dir', default='./outputs')
    p.add_argument('--img_size',   type=int, default=112)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--epochs_p1',  type=int, default=12)
    p.add_argument('--epochs_p2',  type=int, default=15)
    p.add_argument('--lr_head',    type=float, default=1e-3)
    p.add_argument('--device',     default='auto')
    p.add_argument('--seed',       type=int, default=42)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    cfg = {
        'data_dir'    : args.data_dir,
        'output_dir'  : args.output_dir,
        'img_size'    : args.img_size,
        'batch_size'  : args.batch_size,
        'epochs_p1'   : args.epochs_p1,
        'epochs_p2'   : args.epochs_p2,
        'lr_head_p1'  : args.lr_head,
        'device'      : args.device,
        'seed'        : args.seed,
    }
    model, metrics = train(cfg)
