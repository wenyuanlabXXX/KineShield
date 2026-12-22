"""
Pipeline Step 2: Reproducible Asymmetric Physics-Informed Training Engine (seed=42)
Trains:
  1. Main Full KineShield (16-ch + Asymmetric Physics-Informed Loss) -> models/spoofing_detector_60frame_weights.pth
  2. Ablation Variant: w/o Physics-Informed Loss (16-ch + CrossEntropy) -> models/ablation_no_apl_weights.pth
  3. Ablation Variant: w/o Kinematic Residual (15-ch + CrossEntropy/APL) -> models/ablation_15ch_no_kcr_weights.pth
Outputs:
  scaler_params_60frame.npz
"""

import os
import re
import glob
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score
from model import SingleStreamGMPDetector


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_chunk_id(filepath):
    m = re.search(r"chunk_(\d+)", os.path.basename(filepath))
    return int(m.group(1)) if m else -1


class AsymmetricPhysicsLoss(nn.Module):
    def __init__(self, weight=None, penalty_weight=1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight, reduction='none')
        self.penalty_weight = penalty_weight

    def forward(self, logits, targets, raw_innov, raw_kcr):
        base_loss = self.ce(logits, targets)
        probs = torch.softmax(logits, dim=-1)
        p_attack = probs[:, 1] + probs[:, 2]

        # Penalize false attack probability leaks whenever physical kinematics confirm authentic flight (c15 <= 0.45)
        normal_maneuver_mask = (targets == 0) & (raw_kcr <= 0.45)
        penalty = torch.where(
            normal_maneuver_mask,
            1.0 + self.penalty_weight * p_attack,
            torch.ones_like(base_loss)
        )
        return torch.mean(base_loss * penalty)


def train_variant(variant_name, X_train, X_train_raw, y_train, X_val, y_val,
                  class_weights, out_weights_path, device, in_channels=16, use_apl=True, seed=42):
    set_seed(seed)

    if in_channels == 15:
        X_tr_in = X_train[:, :15, :]
        X_va_in = X_val[:, :15, :]
    else:
        X_tr_in = X_train
        X_va_in = X_val

    raw_s_tr = torch.tensor(X_train_raw[:, 0, -1], dtype=torch.float32)
    raw_k_tr = torch.tensor(X_train_raw[:, 15, -1], dtype=torch.float32)

    train_ds = TensorDataset(
        torch.tensor(X_tr_in, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        raw_s_tr,
        raw_k_tr
    )
    val_ds = TensorDataset(
        torch.tensor(X_va_in, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    model = SingleStreamGMPDetector(in_channels=in_channels, seq_len=60, num_classes=3, dropout_rate=0.15).to(device)
    if use_apl:
        criterion = AsymmetricPhysicsLoss(weight=class_weights, penalty_weight=1.0)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-4, weight_decay=1e-3)
    epochs = 30
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_f1 = 0.0
    patience = 8
    patience_counter = 0

    print("\n" + "=" * 85)
    print(f"[*] 训练模型变体: {variant_name} (in_channels={in_channels}, APL={use_apl}, seed={seed})")
    print("=" * 85)

    for ep in range(1, epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for bx, by, bs_raw, bk_raw in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            if use_apl:
                loss = criterion(logits, by, bs_raw.to(device), bk_raw.to(device))
            else:
                loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(by)
            train_correct += (torch.argmax(logits, dim=-1) == by).sum().item()
            train_total += len(by)

        scheduler.step()
        train_loss /= train_total
        train_acc = train_correct / train_total * 100.0

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for vx, vy in val_loader:
                vx = vx.to(device)
                v_logits = model(vx)
                val_preds.extend(torch.argmax(v_logits, dim=-1).cpu().numpy())
                val_targets.extend(vy.numpy())

        val_acc = np.mean(np.array(val_preds) == np.array(val_targets)) * 100.0
        val_f1 = f1_score(val_targets, val_preds, average='macro')

        is_best = ""
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), out_weights_path)
            is_best = f" [★ Best F1 = {val_f1:.4f}]"
            patience_counter = 0
        else:
            patience_counter += 1

        print(f"Epoch [{ep:02d}/{epochs:02d}] Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% Val F1: {val_f1:.4f} (Patience: {patience_counter}/{patience}){is_best}")

        if patience_counter >= patience:
            print(f"[!] 连续 {patience} 轮未提升，早停收敛 (Best Val F1 = {best_val_f1:.4f})。")
            break

    return best_val_f1


def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 85)
    print(f"[*] 启动物理约束训练引擎 (设备: {device} | 随机种子: 42)")
    print("=" * 85)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "models")
    os.makedirs(model_dir, exist_ok=True)

    dataset_dir = os.path.join(base_dir, "datasets_60frame")
    all_chunk_files = sorted(glob.glob(os.path.join(dataset_dir, "dataset_chunk_*.npz")))

    train_files = [f for f in all_chunk_files if 1 <= parse_chunk_id(f) <= 80]
    val_files   = [f for f in all_chunk_files if 81 <= parse_chunk_id(f) <= 100]
    test_files  = [f for f in all_chunk_files if 101 <= parse_chunk_id(f) <= 129]

    def load_data(files, stride=1):
        xs, ys = [], []
        tot_windows = 0
        for f in files:
            with np.load(f) as d:
                x_data = d['X']
                y_data = d['y']
                tot_windows += len(y_data)
                if stride > 1:
                    x_data = x_data[::stride]
                    y_data = y_data[::stride]
                xs.append(x_data)
                ys.append(y_data)
        X_all = np.concatenate(xs, axis=0)
        y_all = np.concatenate(ys, axis=0)
        valid = (y_all >= 0)
        return X_all[valid], y_all[valid], tot_windows

    print("[*] 载入多速率因果对齐数据...")
    X_train_raw, y_train, tot_tr_win = load_data(train_files, stride=2)
    X_val_raw, y_val, tot_va_win     = load_data(val_files, stride=1)
    _, y_te_valid, tot_te_win        = load_data(test_files, stride=1)

    print(f"[✓] 架次统计: 训练 {len(train_files)} 架次 | 验证 {len(val_files)} 架次 | 盲测 {len(test_files)} 架次 (合计 {len(all_chunk_files)} 架次)")
    print(f"[✓] 总滑窗数: 训练 {tot_tr_win:,} (stride=2 有效训练窗: {len(y_train):,}) | 验证 {tot_va_win:,} (有效验证窗: {len(y_val):,}) | 盲测 {tot_te_win:,}")

    scaler_path = os.path.join(base_dir, "scaler_params_60frame.npz")
    mean = np.mean(X_train_raw, axis=(0, 2), keepdims=True)
    std = np.maximum(np.std(X_train_raw, axis=(0, 2), keepdims=True), 1e-3)
    np.savez(scaler_path, mean=mean.squeeze(), std=std.squeeze())

    X_train = (X_train_raw - mean) / std
    X_val   = (X_val_raw - mean) / std

    class_counts = np.bincount(y_train, minlength=3)
    weights = len(y_train) / (3.0 * class_counts + 1e-6)
    weights[1] *= 1.15
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

    # 1. Full KineShield (16ch + APL)
    train_variant(
        "Full KineShield (16-ch + APL)",
        X_train, X_train_raw, y_train, X_val, y_val,
        class_weights, os.path.join(model_dir, "spoofing_detector_60frame_weights.pth"),
        device, in_channels=16, use_apl=True, seed=42
    )

    # 2. Ablation: Without Physics-Informed Loss (16ch + Standard CE)
    train_variant(
        "Ablation: w/o Physics-Informed Loss (16-ch + CE)",
        X_train, X_train_raw, y_train, X_val, y_val,
        class_weights, os.path.join(model_dir, "ablation_no_apl_weights.pth"),
        device, in_channels=16, use_apl=False, seed=42
    )

    # 3. Ablation: Without Kinematic Residual (15ch + CE)
    train_variant(
        "Ablation: CNN without KCR (15-ch)",
        X_train, X_train_raw, y_train, X_val, y_val,
        class_weights, os.path.join(model_dir, "ablation_15ch_no_kcr_weights.pth"),
        device, in_channels=15, use_apl=False, seed=42
    )

    print("\n" + "=" * 85)
    print("[✓] 主模型与受控消融模型全部训练完毕！")
    print("=" * 85)


if __name__ == '__main__':
    main()
