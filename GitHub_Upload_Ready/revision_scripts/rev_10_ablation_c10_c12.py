"""
Phase 3B Ablation: w/o Temporal Window Statistics (c10, c11, c12 removed -> 13 channels)
Trains and evaluates a 13-channel 1D-CNN + GMP detector across 5 seeds {42..46}
with identical architecture, APL loss (using raw c15), 1-Branch MAD gate,
Sorties 001-080 (stride=2) train, and Sorties 081-100 Val Macro-F1 early stopping.
Checkpoints saved strictly under models/revision_audit/wo_c10_c12/.
Outputs:
  results/revision_audit/ablation_wo_c10_c12.json
  (also updates results/revision_audit/training_audit.json with 5-seed epoch metadata)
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
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from model import SingleStreamGMPDetector

tr_mod = importlib.import_module("02_train")
ev_main = importlib.import_module("03_eval_main")
hw_eval = importlib.import_module("06_real_hardware_eval")

set_seed = tr_mod.set_seed
parse_chunk_id = tr_mod.parse_chunk_id
AsymmetricPhysicsLoss = tr_mod.AsymmetricPhysicsLoss

KEEP_CH = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14, 15]
SEEDS = [42, 43, 44, 45, 46]
OUT_DIR = os.path.join(BASE_DIR, "results", "revision_audit")
CKPT_DIR = os.path.join(BASE_DIR, "models", "revision_audit", "wo_c10_c12")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)


def train_seed(seed, X_tr_13, raw_k_tr, y_train, X_va_13, y_val, class_weights, device, force=False):
    out_path = os.path.join(CKPT_DIR, f"wo_c10_c12_seed{seed}.pth")
    t0 = time.perf_counter()
    if os.path.exists(out_path) and not force:
        mdl = SingleStreamGMPDetector(in_channels=13, seq_len=60, num_classes=3, dropout_rate=0.15).to(device)
        mdl.load_state_dict(torch.load(out_path, map_location=device, weights_only=True))
        mdl.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(X_va_13), 1024):
                bx = torch.tensor(X_va_13[i:i+1024], dtype=torch.float32, device=device)
                preds.append(torch.argmax(mdl(bx), dim=-1).cpu().numpy())
        val_f1 = float(f1_score(y_val, np.concatenate(preds), average="macro"))
        n_params = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
        print(f"[Skip] Existing {os.path.basename(out_path)} | val_F1={val_f1:.4f}", flush=True)
        return out_path, {
            "seed": seed,
            "checkpoint_path": os.path.relpath(out_path, BASE_DIR).replace("\\", "/"),
            "in_channels": 13,
            "param_count": n_params,
            "val_macro_f1": val_f1,
            "training_script": "revision_scripts/rev_10_ablation_c10_c12.py",
            "configured_max_epochs": 25,
            "configured_patience": 7,
            "best_epoch": "existing_checkpoint",
            "epochs_run": "existing_checkpoint",
            "skipped": True,
        }

    set_seed(seed)
    train_ds = TensorDataset(
        torch.tensor(X_tr_13, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(raw_k_tr, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(X_va_13, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    )
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True, generator=g, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)

    model = SingleStreamGMPDetector(in_channels=13, seq_len=60, num_classes=3, dropout_rate=0.15).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = AsymmetricPhysicsLoss(weight=class_weights, penalty_weight=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-4, weight_decay=1e-3)
    epochs, patience = 25, 7
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_f1 = 0.0
    best_ep = 0
    patience_cnt = 0
    ep_run = 0

    for ep in range(1, epochs + 1):
        ep_run = ep
        model.train()
        for bx, by, bk_raw in train_loader:
            bx, by, bk_raw = bx.to(device), by.to(device), bk_raw.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by, None, bk_raw)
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
    print(f"[OK] w/o c10-c12 (13-ch+APL) | seed={seed} | best_ep={best_ep:02d}/{ep_run:02d} | val_F1={best_val_f1:.4f} | {dt:.1f}s", flush=True)

    del model, train_ds, val_ds, train_loader, val_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return out_path, {
        "seed": seed,
        "checkpoint_path": os.path.relpath(out_path, BASE_DIR).replace("\\", "/"),
        "in_channels": 13,
        "param_count": n_params,
        "val_macro_f1": best_val_f1,
        "training_script": "revision_scripts/rev_10_ablation_c10_c12.py",
        "configured_max_epochs": epochs,
        "configured_patience": patience,
        "best_epoch": best_ep,
        "epochs_run": ep_run,
        "early_stopped_before_max": ep_run < epochs,
        "wall_time_s": dt,
        "skipped": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Retrain even if checkpoints exist")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_dir = os.path.join(BASE_DIR, "datasets_60frame")
    raw_dir = os.path.join(BASE_DIR, "raw_datasets")
    all_files = sorted(glob.glob(os.path.join(dataset_dir, "dataset_chunk_*.npz")))
    train_files = [f for f in all_files if 1 <= parse_chunk_id(f) <= 80]
    val_files = [f for f in all_files if 81 <= parse_chunk_id(f) <= 100]
    test_files = [f for f in all_files if parse_chunk_id(f) >= 101]
    raw_map = {parse_chunk_id(rf): rf for rf in glob.glob(os.path.join(raw_dir, "raw_flight_chunk_*.npz")) if parse_chunk_id(rf) >= 101}

    def load_split(files, stride=1):
        xs, ys = [], []
        for f in files:
            with np.load(f) as d:
                x, y = d["X"][::stride], d["y"][::stride]
                m = (y >= 0)
                xs.append(x[m])
                ys.append(y[m])
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    print(f"[*] Loading Sorties 001-080 (stride=2) & 081-100 on {device} for w/o c10-c12 (13-ch)...", flush=True)
    X_train_raw, y_train = load_split(train_files, stride=2)
    X_val_raw, y_val = load_split(val_files, stride=1)

    sc = np.load(os.path.join(BASE_DIR, "scaler_params_60frame.npz"))
    mean_full, std_full = sc["mean"], sc["std"]
    m13 = mean_full[KEEP_CH].reshape(1, -1, 1)
    s13 = std_full[KEEP_CH].reshape(1, -1, 1)

    X_tr_13 = ((X_train_raw[:, KEEP_CH, :] - m13) / s13).astype(np.float32)
    X_va_13 = ((X_val_raw[:, KEEP_CH, :] - m13) / s13).astype(np.float32)
    raw_k_tr = X_train_raw[:, 15, -1].astype(np.float32)

    counts = np.bincount(y_train, minlength=3)
    weights = len(y_train) / (3.0 * counts + 1e-6)
    weights[1] *= 1.15
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

    ckpt_paths = []
    train_rows = []
    for sd in SEEDS:
        cp, row = train_seed(sd, X_tr_13, raw_k_tr, y_train, X_va_13, y_val, class_weights, device, force=args.force)
        ckpt_paths.append(cp)
        train_rows.append(row)

    # Free training tensors before blind-test + physical evaluation
    del X_train_raw, X_val_raw, X_tr_13, X_va_13, raw_k_tr

    # Update training_audit.json
    ta_path = os.path.join(OUT_DIR, "training_audit.json")
    if os.path.exists(ta_path):
        ta = json.load(open(ta_path, "r", encoding="utf-8"))
        ta.setdefault("models", {})["w/o c10-c12 (13-ch + APL)"] = train_rows
        with open(ta_path, "w", encoding="utf-8") as jf:
            json.dump(ta, jf, indent=2)

    # Precompute raw_ctx for per-schedule classification
    raw_ctx_cache = {}
    for tf in test_files:
        cid = parse_chunk_id(tf)
        if cid in raw_map:
            raw_ctx_cache[cid] = ev_main.precompute_observer_bias_trace(np.load(raw_map[cid])["raw_data"])

    live_root = os.path.join(BASE_DIR, "IEEEDataport", "UAVAttackData", "Live GPS Spoofing and Jamming")
    X_sp, yf_sp, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "GPS Spoofing"))
    X_bn, yf_bn, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "Benign Flight"), spoof_onset_sec=999999.0)

    mean2, std2 = mean_full[:, None], std_full[:, None]
    mean3, std3 = mean_full.reshape(1, -1, 1), std_full.reshape(1, -1, 1)
    regimes = ["Aggressive ramp", "Medium ramp", "Long-slow ramp", "Two-stage hybrid", "Step spoofing"]

    runs = []
    for sd, cp in zip(SEEDS, ckpt_paths):
        mdl = SingleStreamGMPDetector(in_channels=13, seq_len=60, num_classes=3, dropout_rate=0.15).to(device)
        mdl.load_state_dict(torch.load(cp, map_location=device, weights_only=True))
        mdl.eval()

        fa_s, cl_s, ep_s, all_ev, per_sortie_fp = 0, 0, 0, [], {}
        for tf in test_files:
            cid = parse_chunk_id(tf)
            r = ev_main.evaluate_flight(
                mdl, tf, mean2, std2, device=device, in_channels=13, use_mad=True,
                raw_ctx=raw_ctx_cache.get(cid), ramp_mode="branch3_only", channel_indices=KEEP_CH
            )
            fa_s += r["fa_frames"]
            cl_s += r["clean_frames"]
            ep_s += r["fa_episodes"]
            per_sortie_fp[str(cid)] = int(r["fa_frames"])
            all_ev.extend(r["events"])

        ic_s = sum(1 for e in all_ev if e["intercepted"])
        at_s = len(all_ev)
        ttds = [e["ttd"] for e in all_ev if e["ttd"] is not None]

        per_schedule = {}
        for reg in regimes:
            sub = [e for e in all_ev if e["regime"] == reg]
            sub_ic = sum(1 for e in sub if e["intercepted"])
            sub_ttds = [e["ttd"] for e in sub if e["ttd"] is not None]
            sub_pd = [e["pos_drift"] for e in sub if e["pos_drift"] is not None]
            sub_vd = [e["vel_drift"] for e in sub if e["vel_drift"] is not None]
            per_schedule[reg] = {
                "events": len(sub),
                "detected": sub_ic,
                "recall_pct": sub_ic / len(sub) * 100.0 if sub else 0.0,
                "mean_ttd_s": float(np.mean(sub_ttds)) if sub_ttds else None,
                "med_ttd_s": float(np.median(sub_ttds)) if sub_ttds else None,
                "med_dp_m": float(np.median(sub_pd)) if sub_pd else None,
                "med_dv_ms": float(np.median(sub_vd)) if sub_vd else None,
            }

        rsp = hw_eval.evaluate_physical_flight(
            mdl, X_sp, yf_sp, mean3, std3, device=device, in_channels=13, use_mad=True,
            ramp_mode="branch3_only", channel_indices=KEEP_CH
        )
        rbn = hw_eval.evaluate_physical_flight(
            mdl, X_bn, yf_bn, mean3, std3, device=device, in_channels=13, use_mad=True,
            ramp_mode="branch3_only", channel_indices=KEEP_CH
        )
        sp_clean = (yf_sp == 0) & (np.arange(len(yf_sp)) >= 140)
        bn_clean = (np.arange(len(yf_bn)) >= 140)
        sp_ep = int(np.sum(np.diff((rsp["alarm_states"] & sp_clean).astype(int), prepend=0) == 1))
        bn_ep = int(np.sum(np.diff((rbn["alarm_states"] & bn_clean).astype(int), prepend=0) == 1))

        phys = {
            "pre_attack_far_pct": rsp["fa_frames"] / rsp["clean_frames"] * 100.0,
            "pre_attack_fp_win": int(rsp["fa_frames"]),
            "pre_attack_ep": sp_ep,
            "benign_far_pct": rbn["fa_frames"] / rbn["clean_frames"] * 100.0,
            "benign_fp_win": int(rbn["fa_frames"]),
            "benign_ep": bn_ep,
            "combined_far_pct": (rsp["fa_frames"] + rbn["fa_frames"]) / (rsp["clean_frames"] + rbn["clean_frames"]) * 100.0,
            "combined_fp_win": int(rsp["fa_frames"] + rbn["fa_frames"]),
            "total_clean_win": int(rsp["clean_frames"] + rbn["clean_frames"]),
            "total_ep": sp_ep + bn_ep,
            "live_detected": bool(rsp["intercepted"]),
            "live_ttd_s": float(rsp["ttd"]) if rsp["ttd"] is not None else None,
        }

        runs.append({
            "seed": sd,
            "sim": {
                "recall_pct": ic_s / at_s * 100.0,
                "detected": int(ic_s),
                "total_attacks": int(at_s),
                "far_pct": fa_s / cl_s * 100.0,
                "fp_windows": int(fa_s),
                "clean_windows": int(cl_s),
                "fa_episodes": int(ep_s),
                "mean_ttd_s": float(np.mean(ttds)) if ttds else None,
                "med_ttd_s": float(np.median(ttds)) if ttds else None,
                "per_sortie_fp": per_sortie_fp,
                "per_schedule": per_schedule,
            },
            "phys": phys,
        })

    def agg(sec, k):
        vals = [r[sec][k] for r in runs if r[sec][k] is not None]
        return [float(np.mean(vals)), float(np.std(vals))] if vals else None

    per_sched_summary = {}
    for reg in regimes:
        det_vals = [r["sim"]["per_schedule"][reg]["detected"] for r in runs]
        per_sched_summary[reg] = {
            "events": runs[0]["sim"]["per_schedule"][reg]["events"],
            "detected_per_seed": det_vals,
            "detected": [float(np.mean(det_vals)), float(np.std(det_vals))],
            "recall_pct": [float(np.mean([r["sim"]["per_schedule"][reg]["recall_pct"] for r in runs])),
                           float(np.std([r["sim"]["per_schedule"][reg]["recall_pct"] for r in runs]))],
            "mean_ttd_s": [float(np.mean([r["sim"]["per_schedule"][reg]["mean_ttd_s"] for r in runs])),
                           float(np.std([r["sim"]["per_schedule"][reg]["mean_ttd_s"] for r in runs]))],
        }

    payload = {
        "variant": "wo_c10_c12",
        "keep_channels": KEEP_CH,
        "removed_channels": [10, 11, 12],
        "ramp_mode": "branch3_only",
        "training": train_rows,
        "runs": runs,
        "summary": {
            "sim": {k: agg("sim", k) for k in ["recall_pct", "detected", "far_pct", "fp_windows", "fa_episodes", "mean_ttd_s", "med_ttd_s"]},
            "phys": {k: agg("phys", k) for k in ["pre_attack_far_pct", "pre_attack_fp_win", "benign_far_pct", "benign_fp_win", "benign_ep", "combined_far_pct", "combined_fp_win", "total_ep", "live_ttd_s"]},
            "phys_detected_count": sum(1 for r in runs if r["phys"]["live_detected"]),
            "per_schedule": per_sched_summary,
        },
    }

    out_json = os.path.join(OUT_DIR, "ablation_wo_c10_c12.json")
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(payload, jf, indent=2)

    s, p = payload["summary"]["sim"], payload["summary"]["phys"]
    ls = payload["summary"]["per_schedule"]["Long-slow ramp"]
    print("=" * 105)
    print(f"[w/o c10-c12 5-seed] Sim Rec={s['recall_pct'][0]:.2f}+/-{s['recall_pct'][1]:.2f}% "
          f"FAR={s['far_pct'][0]:.4f}+/-{s['far_pct'][1]:.4f}% TTD={s['mean_ttd_s'][0]:.3f}+/-{s['mean_ttd_s'][1]:.3f}s | "
          f"Long-slow Rec={ls['recall_pct'][0]:.2f}+/-{ls['recall_pct'][1]:.2f}% TTD={ls['mean_ttd_s'][0]:.3f}+/-{ls['mean_ttd_s'][1]:.3f}s | "
          f"Phys CombFAR={p['combined_far_pct'][0]:.2f}+/-{p['combined_far_pct'][1]:.2f}%", flush=True)
    print(f"[*] Saved: {out_json}", flush=True)


if __name__ == "__main__":
    main()
