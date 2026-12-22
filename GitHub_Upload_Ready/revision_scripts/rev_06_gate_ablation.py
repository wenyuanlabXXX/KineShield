"""
Phase 2B Gating Conciseness Ablation (rev_06_gate_ablation.py)
Evaluates Eq. (31) 3-branch disjunctive ramp gate vs simplified 1-branch and 2-branch alternatives
across all 5 seeds (42..46) of Full KineShield on Validation (081-100), Blind Test (101-129),
and Real-World Holybro S500 ULogs.
"""

import os
import sys
import json
import glob
import importlib
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from model import SingleStreamGMPDetector

ev_main = importlib.import_module("03_eval_main")
hw_eval = importlib.import_module("06_real_hardware_eval")

OUT_DIR = os.path.join(BASE_DIR, "results", "revision_audit")
os.makedirs(OUT_DIR, exist_ok=True)


def eval_flight_with_ramp_mode(model, X_raw, y_raw, y_frame, mean, std, device, ramp_mode="full_3branch"):
    N = len(y_raw)
    calib_start, calib_end = 40, 140
    ev_true = np.abs(np.arctanh(np.clip(X_raw[:, 0, -1], -0.999, 0.999)) * 1.5)
    ep_true = np.abs(np.arctanh(np.clip(X_raw[:, 2, -1], -0.999, 0.999)) * 3.0)
    innov_score = np.maximum(ev_true, 0.35 * ep_true)
    c15 = X_raw[:, 15, -1]

    cal_seg = innov_score[calib_start:calib_end]
    q75 = np.percentile(cal_seg, 75)
    baseline_level, sigma_robust = ev_main.compute_initial_baseline(cal_seg[cal_seg <= q75])
    kcr_base = float(np.median(c15[calib_start:calib_end]))

    X_norm = (X_raw - mean.reshape(1, -1, 1)) / std.reshape(1, -1, 1)
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(X_norm, dtype=torch.float32).to(device)), dim=-1).cpu().numpy()

    p_ramp, p_step = probs[:, 1], probs[:, 2]
    p_attack = p_ramp + p_step

    alarm_states = np.zeros(N, dtype=bool)
    step_hits, ramp_hits, ramp_gps_pkts = 0, 0, 0
    alpha_track = 0.02

    for i in range(calib_end, N):
        cur_strict = float(np.clip(baseline_level + 2.4 * sigma_robust, 0.0800, 0.4800))
        cur_loose = float(np.clip(baseline_level + 1.0 * sigma_robust, 0.0500, 0.3200))
        kcr_gate = float(np.clip(1.05 * kcr_base, 0.0550, 0.3200))
        if p_attack[i] < 0.15:
            dev = abs(innov_score[i] - baseline_level)
            if innov_score[i] < cur_strict:
                baseline_level = (1.0 - alpha_track) * baseline_level + alpha_track * innov_score[i]
            sigma_robust = float(np.clip((1.0 - alpha_track) * sigma_robust + alpha_track * min(1.4826 * dev, 0.25), 0.0100, 0.2500))
            if c15[i] < 0.45:
                kcr_base = (1.0 - alpha_track) * kcr_base + alpha_track * float(c15[i])

        new_gnss_pkt = (
            (abs(X_raw[i, 0, -1] - X_raw[i - 1, 0, -1]) > 1e-7) or
            (abs(X_raw[i, 13, -1] - X_raw[i - 1, 13, -1]) > 1e-7) or
            (abs(X_raw[i, 14, -1] - X_raw[i - 1, 14, -1]) > 1e-7)
        )

        cond_step = (p_step[i] >= 0.70 and innov_score[i] >= cur_loose and c15[i] >= max(0.10, kcr_gate))
        step_hits = step_hits + 1 if cond_step else 0

        b1 = (p_ramp[i] >= 0.84 and innov_score[i] >= cur_loose and c15[i] >= kcr_gate)
        b2 = (p_ramp[i] >= 0.70 and innov_score[i] >= cur_strict and c15[i] >= 0.85 * kcr_gate)
        b3 = (p_ramp[i] >= 0.90 and innov_score[i] >= 0.35 * cur_loose and c15[i] >= kcr_gate)

        if ramp_mode == "full_3branch":
            cond_ramp = b1 or b2 or b3
        elif ramp_mode == "branch1_only":
            cond_ramp = b1
        elif ramp_mode == "branch2_only":
            cond_ramp = b2
        elif ramp_mode == "branch3_only":
            cond_ramp = b3
        elif ramp_mode == "two_branch_b1_b2":
            cond_ramp = b1 or b2
        elif ramp_mode == "simple_single_080":
            cond_ramp = (p_ramp[i] >= 0.80 and innov_score[i] >= cur_loose and c15[i] >= kcr_gate)
        else:
            raise ValueError(ramp_mode)

        if cond_ramp:
            if ramp_hits == 0:
                ramp_gps_pkts = 1
            elif new_gnss_pkt:
                ramp_gps_pkts += 1
            ramp_hits += 1
        else:
            ramp_hits = 0
            ramp_gps_pkts = 0

        if (step_hits >= 2) or (ramp_hits >= 15 and ramp_gps_pkts >= 2):
            alarm_states[i] = True

    is_non_nominal = (y_raw != 0)
    rec_pts = np.where(np.diff(is_non_nominal.astype(np.int32), prepend=0) == -1)[0]
    rec_mask = np.zeros(N, dtype=bool)
    for pt in rec_pts:
        rec_mask[pt : min(N, pt + 30)] = True
    eval_mask = np.zeros(N, dtype=bool)
    eval_mask[calib_end:] = True
    clean_mask = (y_raw == 0) & eval_mask & (~rec_mask)

    fa_seq = (alarm_states & clean_mask).astype(np.int32)
    fa_frames = int(np.sum(fa_seq))
    clean_frames = int(np.sum(clean_mask))
    fa_eps = int(np.sum(np.diff(fa_seq, prepend=0) == 1))

    in_atk = (y_frame > 0)
    diff = np.diff(in_atk.astype(np.int32), prepend=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    if len(ends) < len(starts):
        ends = np.append(ends, N)

    ic, tot_atk, ttds = 0, 0, []
    for s, e in zip(starts, ends):
        eff_s = max(s, calib_end)
        if e <= calib_end or (e - eff_s) < 10:
            continue
        tot_atk += 1
        sub = np.where(alarm_states[eff_s:e])[0]
        if len(sub) > 0:
            ic += 1
            ttds.append(float(sub[0] + 1) * 0.05)

    return fa_frames, clean_frames, fa_eps, ic, tot_atk, ttds


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = np.load(os.path.join(BASE_DIR, "scaler_params_60frame.npz"))
    mean, std = sc["mean"], sc["std"]

    dataset_dir = os.path.join(BASE_DIR, "datasets_60frame")
    all_files = sorted(glob.glob(os.path.join(dataset_dir, "dataset_chunk_*.npz")))
    val_files = [f for f in all_files if 81 <= ev_main.parse_chunk_id(f) <= 100]
    test_files = [f for f in all_files if ev_main.parse_chunk_id(f) >= 101]

    val_data = [(np.load(f)["X"], np.load(f)["y"], np.load(f)["y_frame"]) for f in val_files]
    test_data = [(np.load(f)["X"], np.load(f)["y"], np.load(f)["y_frame"]) for f in test_files]

    live_root = os.path.join(BASE_DIR, "IEEEDataport", "UAVAttackData", "Live GPS Spoofing and Jamming")
    X_sp, yf_sp, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "GPS Spoofing"))
    X_bn, yf_bn, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "Benign Flight"), spoof_onset_sec=None)

    seeds = [42, 43, 44, 45, 46]
    ckpts = [os.path.join(BASE_DIR, "models", "spoofing_detector_60frame_weights.pth")] + [
        os.path.join(BASE_DIR, "models", "multiseed", f"full_seed{s}.pth") for s in seeds[1:]
    ]

    modes = ["full_3branch", "two_branch_b1_b2", "branch1_only", "branch2_only", "branch3_only", "simple_single_080"]
    results = {}

    for mode in modes:
        per_seed = []
        for sd, cp in zip(seeds, ckpts):
            mdl = SingleStreamGMPDetector(in_channels=16, seq_len=60, num_classes=3).to(device)
            mdl.load_state_dict(torch.load(cp, map_location=device, weights_only=True))
            mdl.eval()

            def run_split(split_data):
                fa_s, cl_s, ep_s, ic_s, at_s, ttds = 0, 0, 0, 0, 0, []
                for X, y, yf in split_data:
                    fa, cl, ep, ic, at, ts = eval_flight_with_ramp_mode(mdl, X, y, yf, mean, std, device, mode)
                    fa_s += fa; cl_s += cl; ep_s += ep; ic_s += ic; at_s += at; ttds.extend(ts)
                return {
                    "recall_pct": ic_s / at_s * 100.0,
                    "detected": ic_s,
                    "total": at_s,
                    "far_pct": fa_s / cl_s * 100.0,
                    "fp_windows": fa_s,
                    "fa_episodes": ep_s,
                    "mean_ttd_s": float(np.mean(ttds)) if ttds else None,
                }

            vr = run_split(val_data)
            tr = run_split(test_data)
            # Physical
            sp_fa, sp_cl, _, sp_ic, _, sp_ttds = eval_flight_with_ramp_mode(mdl, X_sp, yf_sp, yf_sp, mean, std, device, mode)
            bn_fa, bn_cl, bn_ep, _, _, _ = eval_flight_with_ramp_mode(mdl, X_bn, yf_bn, yf_bn, mean, std, device, mode)
            pr = {
                "combined_far_pct": (sp_fa + bn_fa) / (sp_cl + bn_cl) * 100.0,
                "benign_ep": bn_ep,
                "live_ttd_s": sp_ttds[0] if sp_ttds else None,
            }
            per_seed.append({"seed": sd, "val": vr, "test": tr, "phys": pr})

        def agg(split, key):
            vals = [r[split][key] for r in per_seed if r[split][key] is not None]
            return [float(np.mean(vals)), float(np.std(vals))]

        results[mode] = {
            "per_seed": per_seed,
            "summary": {
                "val_recall_pct": agg("val", "recall_pct"),
                "val_far_pct": agg("val", "far_pct"),
                "test_recall_pct": agg("test", "recall_pct"),
                "test_far_pct": agg("test", "far_pct"),
                "test_fp_windows": agg("test", "fp_windows"),
                "test_fa_episodes": agg("test", "fa_episodes"),
                "test_mean_ttd_s": agg("test", "mean_ttd_s"),
                "phys_combined_far_pct": agg("phys", "combined_far_pct"),
                "phys_live_ttd_s": agg("phys", "live_ttd_s"),
            },
        }
        s = results[mode]["summary"]
        print(f"[{mode:<18}] Val Rec={s['val_recall_pct'][0]:.2f}±{s['val_recall_pct'][1]:.2f}% FAR={s['val_far_pct'][0]:.4f}% | "
              f"Test Rec={s['test_recall_pct'][0]:.2f}±{s['test_recall_pct'][1]:.2f}% FAR={s['test_far_pct'][0]:.4f}±{s['test_far_pct'][1]:.4f}% "
              f"TTD={s['test_mean_ttd_s'][0]:.3f}±{s['test_mean_ttd_s'][1]:.3f}s | PhysFAR={s['phys_combined_far_pct'][0]:.2f}±{s['phys_combined_far_pct'][1]:.2f}%",
              flush=True)

    out_json = os.path.join(OUT_DIR, "gate_ablation.json")
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(results, jf, indent=2)
    print(f"[*] Saved: {out_json}", flush=True)


if __name__ == "__main__":
    main()
