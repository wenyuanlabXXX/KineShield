"""
Phase 2A Training Engine (rev_02_train_5seed_baselines.py)
Trains missing 5-seed baselines and Focal Loss ablation strictly using Sorties 001-080 (stride=2) train
and Sorties 081-100 validation macro-F1 checkpoint selection (identical recipe to train_multiseed_and_baselines.py):
  1. 2-Layer Unidirectional GRU + APL (seeds 43..46; reuses models/baseline_gru_16ch_weights.pth for seed 42)
  2. Dilated Causal TCN + APL (seeds 43..46; reuses models/baseline_tcn_16ch_weights.pth for seed 42)
  3. Class-Weighted Focal Loss (gamma=2.0) 1D-CNN + GMP (seeds 42..46)
All new checkpoints are saved under models/revision_audit/, and training logs under results/revision_audit/training_log.json.
"""

import os
import sys
import glob
import json
import time
import argparse
import importlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from model import SingleStreamGMPDetector, SingleStreamGRUDetector, SingleStreamTCNDetector

tr_mod = importlib.import_module("02_train")
set_seed = tr_mod.set_seed
parse_chunk_id = tr_mod.parse_chunk_id
AsymmetricPhysicsLoss = tr_mod.AsymmetricPhysicsLoss


class ClassWeightedFocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight, reduction="none")
        self.gamma = gamma

    def forward(self, logits, targets):
        log_pt = -F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(log_pt)
        ce_w = self.ce(logits, targets)
        return torch.mean(((1.0 - pt) ** self.gamma) * ce_w)


def train_one(arch_cls, loss_mode, name, X_train, X_train_raw, y_train, X_val, y_val,
              class_weights, out_path, device, seed=42, epochs=25, patience=7):
    t0 = time.perf_counter()
    if os.path.exists(out_path):
        print(f"[Skip] Existing checkpoint: {os.path.basename(out_path)}")
        return {"variant": name, "seed": seed, "path": out_path, "skipped": True}

    set_seed(seed)
    raw_s_tr = torch.tensor(X_train_raw[:, 0, -1], dtype=torch.float32)
    raw_k_tr = torch.tensor(X_train_raw[:, 15, -1], dtype=torch.float32)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        raw_s_tr,
        raw_k_tr,
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    )

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True, generator=g, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)

    model = arch_cls(in_channels=16, seq_len=60, num_classes=3, dropout_rate=0.15).to(device)
    if loss_mode == "apl":
        criterion = AsymmetricPhysicsLoss(weight=class_weights, penalty_weight=1.0)
    elif loss_mode == "focal":
        criterion = ClassWeightedFocalLoss(weight=class_weights, gamma=2.0)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_f1 = 0.0
    best_ep = 0
    patience_cnt = 0
    ep_run = 0

    for ep in range(1, epochs + 1):
        ep_run = ep
        model.train()
        for bx, by, bs_raw, bk_raw in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            if loss_mode == "apl":
                loss = criterion(logits, by, bs_raw.to(device), bk_raw.to(device))
            else:
                loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for vx, vy in val_loader:
                vx = vx.to(device)
                vp.append(torch.argmax(model(vx), dim=-1).cpu().numpy())
                vt.append(vy.numpy())
        val_f1 = float(f1_score(np.concatenate(vt), np.concatenate(vp), average="macro"))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_ep = ep
            patience_cnt = 0
            torch.save(model.state_dict(), out_path)
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break

    dt = time.perf_counter() - t0
    print(f"[OK] {name:<34} | seed={seed} | best_ep={best_ep:02d}/{ep_run:02d} | val_F1={best_val_f1:.4f} | {dt:.1f}s -> {os.path.basename(out_path)}", flush=True)

    del model, train_ds, val_ds, train_loader, val_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "variant": name,
        "seed": seed,
        "loss_mode": loss_mode,
        "best_val_macro_f1": best_val_f1,
        "best_epoch": best_ep,
        "epochs_run": ep_run,
        "wall_time_s": dt,
        "path": out_path,
        "skipped": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["all", "gru_tcn", "focal"], default="all")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = os.path.join(BASE_DIR, "models", "revision_audit")
    out_dir = os.path.join(BASE_DIR, "results", "revision_audit")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    dataset_dir = os.path.join(BASE_DIR, "datasets_60frame")
    all_files = sorted(glob.glob(os.path.join(dataset_dir, "dataset_chunk_*.npz")))
    train_files = [f for f in all_files if 1 <= parse_chunk_id(f) <= 80]
    val_files = [f for f in all_files if 81 <= parse_chunk_id(f) <= 100]

    def load_split(files, stride=1):
        xs, ys = [], []
        for f in files:
            with np.load(f) as d:
                x, y = d["X"][::stride], d["y"][::stride]
                m = (y >= 0)
                xs.append(x[m])
                ys.append(y[m])
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    print(f"[*] Loading Sorties 001-080 (stride=2) and 081-100 on {device} (group={args.group})...", flush=True)
    X_train_raw, y_train = load_split(train_files, stride=2)
    X_val_raw, y_val = load_split(val_files, stride=1)

    sc = np.load(os.path.join(BASE_DIR, "scaler_params_60frame.npz"))
    mean = sc["mean"].reshape(1, -1, 1)
    std = sc["std"].reshape(1, -1, 1)
    X_train = (X_train_raw - mean) / std
    X_val = (X_val_raw - mean) / std

    counts = np.bincount(y_train, minlength=3)
    weights = len(y_train) / (3.0 * counts + 1e-6)
    weights[1] *= 1.15
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

    log_path = os.path.join(out_dir, "training_log.json")
    logs = []
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                logs = json.load(f)
        except Exception:
            logs = []

    def append_log(entry):
        logs.append(entry)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(logs, f, indent=2)

    if args.group in ("all", "gru_tcn"):
        for sd in [43, 44, 45, 46]:
            append_log(train_one(
                SingleStreamGRUDetector, "apl", "2-Layer GRU + APL",
                X_train, X_train_raw, y_train, X_val, y_val,
                class_weights, os.path.join(ckpt_dir, f"gru_seed{sd}.pth"), device, seed=sd
            ))
            append_log(train_one(
                SingleStreamTCNDetector, "apl", "Dilated Causal TCN + APL",
                X_train, X_train_raw, y_train, X_val, y_val,
                class_weights, os.path.join(ckpt_dir, f"tcn_seed{sd}.pth"), device, seed=sd
            ))

    if args.group in ("all", "focal"):
        for sd in [42, 43, 44, 45, 46]:
            append_log(train_one(
                SingleStreamGMPDetector, "focal", "1D-CNN + Focal Loss (gamma=2.0)",
                X_train, X_train_raw, y_train, X_val, y_val,
                class_weights, os.path.join(ckpt_dir, f"focal_seed{sd}.pth"), device, seed=sd
            ))

    print(f"[*] Done. Training log saved to: {log_path}", flush=True)


if __name__ == "__main__":
    main()
