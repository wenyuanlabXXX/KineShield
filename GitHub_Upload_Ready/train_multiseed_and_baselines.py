"""
Multi-Seed Statistical Training & Temporal Architecture Baseline Trainer
  1. Trains Full KineShield, Without-APL, and 15-ch Without-KCR across 5 seeds (42..46; reuses existing seed=42 weights).
  2. Trains capacity-matched 2-layer Unidirectional GRU (102,659 params) and Dilated Causal TCN (104,643 params)
     on the identical 16 x 60 training/validation splits (Sorties 001-080 / 081-100) for fair Table III & Table VII benchmarking.
"""

import os
import glob
import importlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score
from model import SingleStreamGMPDetector, SingleStreamGRUDetector, SingleStreamTCNDetector

tr_mod = importlib.import_module("02_train")
set_seed = tr_mod.set_seed
parse_chunk_id = tr_mod.parse_chunk_id
AsymmetricPhysicsLoss = tr_mod.AsymmetricPhysicsLoss


def train_arch(arch_cls, variant_name, X_train, X_train_raw, y_train, X_val, y_val,
               class_weights, out_path, device, in_channels=16, use_apl=True, seed=42, epochs=25):
    if os.path.exists(out_path):
        print(f"[Skip] Existing checkpoint found: {os.path.basename(out_path)}")
        return

    set_seed(seed)
    X_tr_in = X_train[:, :in_channels, :] if in_channels == 15 else X_train
    X_va_in = X_val[:, :in_channels, :] if in_channels == 15 else X_val

    raw_s_tr = torch.tensor(X_train_raw[:, 0, -1], dtype=torch.float32)
    raw_k_tr = torch.tensor(X_train_raw[:, 15, -1], dtype=torch.float32)

    train_ds = TensorDataset(
        torch.tensor(X_tr_in, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        raw_s_tr,
        raw_k_tr,
    )
    val_ds = TensorDataset(
        torch.tensor(X_va_in, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    )

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    model = arch_cls(in_channels=in_channels, seq_len=60, num_classes=3, dropout_rate=0.15).to(device)
    criterion = AsymmetricPhysicsLoss(weight=class_weights, penalty_weight=1.0) if use_apl else nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_f1 = 0.0
    patience, patience_cnt = 7, 0

    for ep in range(1, epochs + 1):
        model.train()
        for bx, by, bs_raw, bk_raw in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by, bs_raw.to(device), bk_raw.to(device)) if use_apl else criterion(logits, by)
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
        val_f1 = f1_score(np.concatenate(vt), np.concatenate(vp), average='macro')
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_cnt = 0
            torch.save(model.state_dict(), out_path)
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break

    print(f"[✓] {variant_name:<34} | seed={seed} | Best Val Macro-F1={best_val_f1:.4f} -> {os.path.basename(out_path)}")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "models")
    ms_dir = os.path.join(model_dir, "multiseed")
    os.makedirs(ms_dir, exist_ok=True)

    dataset_dir = os.path.join(base_dir, "datasets_60frame")
    all_files = sorted(glob.glob(os.path.join(dataset_dir, "dataset_chunk_*.npz")))
    train_files = [f for f in all_files if 1 <= parse_chunk_id(f) <= 80]
    val_files   = [f for f in all_files if 81 <= parse_chunk_id(f) <= 100]

    def load_split(files, stride=1):
        xs, ys = [], []
        for f in files:
            with np.load(f) as d:
                x, y = d['X'][::stride], d['y'][::stride]
                m = (y >= 0)
                xs.append(x[m]); ys.append(y[m])
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    print(f"[*] Loading training & validation splits on {device}...")
    X_train_raw, y_train = load_split(train_files, stride=2)
    X_val_raw, y_val     = load_split(val_files, stride=1)

    sc = np.load(os.path.join(base_dir, "scaler_params_60frame.npz"))
    mean = sc['mean'].reshape(1, -1, 1)
    std  = sc['std'].reshape(1, -1, 1)
    X_train = (X_train_raw - mean) / std
    X_val   = (X_val_raw - mean) / std

    counts = np.bincount(y_train, minlength=3)
    weights = len(y_train) / (3.0 * counts + 1e-6)
    weights[1] *= 1.15
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

    # 1. Multi-seed ablation models (seeds 43..46; seed 42 already in models/)
    for sd in [43, 44, 45, 46]:
        train_arch(SingleStreamGMPDetector, "Full KineShield (16ch+APL)", X_train, X_train_raw, y_train, X_val, y_val,
                   class_weights, os.path.join(ms_dir, f"full_seed{sd}.pth"), device, in_channels=16, use_apl=True, seed=sd)
        train_arch(SingleStreamGMPDetector, "Without APL (16ch+CE)", X_train, X_train_raw, y_train, X_val, y_val,
                   class_weights, os.path.join(ms_dir, f"noapl_seed{sd}.pth"), device, in_channels=16, use_apl=False, seed=sd)
        train_arch(SingleStreamGMPDetector, "Without KCR (15ch+CE)", X_train, X_train_raw, y_train, X_val, y_val,
                   class_weights, os.path.join(ms_dir, f"15ch_seed{sd}.pth"), device, in_channels=15, use_apl=False, seed=sd)

    # 2. Temporal Neural Baselines (GRU & Dilated Causal TCN, seed=42)
    train_arch(SingleStreamGRUDetector, "2-Layer Unidirectional GRU (16ch)", X_train, X_train_raw, y_train, X_val, y_val,
               class_weights, os.path.join(model_dir, "baseline_gru_16ch_weights.pth"), device, in_channels=16, use_apl=True, seed=42)
    train_arch(SingleStreamTCNDetector, "Dilated Causal TCN (16ch)", X_train, X_train_raw, y_train, X_val, y_val,
               class_weights, os.path.join(model_dir, "baseline_tcn_16ch_weights.pth"), device, in_channels=16, use_apl=True, seed=42)


if __name__ == '__main__':
    main()
