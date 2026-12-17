"""
Atomic Control-Variable Ablation & SSOT Table VI Generator (rev_09_ablation_v3.py)
Default ramp gate promoted to 1-Branch (Branch 3 only):
  p_1 >= 0.90 and v_innov >= 0.35 * tau_l and c_15_raw >= k_gate (15 frames, >= 2 GNSS pkts)
with 2-frame Step fast-path unchanged and Full 3-Branch kept as an explicit comparison row.
Evaluates Physical Holybro S500 FAR across EVERY row of Table VI:
  - KCR only, KCR + MAD (deterministic)
  - CNN w/o KCR (15-ch, fair 1-Branch with ONLY c15 removed)
  - w/o c10-c12 (13-ch + APL + 1-Branch MAD)
  - Without APL (16-ch + CE + 1-Branch MAD)
  - Focal Loss (gamma=2.0, 16-ch + 1-Branch MAD)
  - Without MAD (16-ch + APL + Val-tuned fixed thresholds + 1-Branch)
  - Gate: Branches 1 v 2 (16-ch + APL + MAD)
  - Gate: Full 3-Branch Ref (16-ch + APL + MAD)
  - Full KineShield (16-ch + APL + MAD + 1-Branch default)
Outputs:
  results/revision_audit/ablation_v3.json
  results/revision_audit/table_ablation_v3.tex
"""

import os
import sys
import json
import glob
import importlib
import numpy as np
import torch
from scipy import stats

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from model import SingleStreamGMPDetector

ev_main = importlib.import_module("03_eval_main")
bs_eval = importlib.import_module("05_baseline_eval")
hw_eval = importlib.import_module("06_real_hardware_eval")

OUT_DIR = os.path.join(BASE_DIR, "results", "revision_audit")
os.makedirs(OUT_DIR, exist_ok=True)

KEEP_CH_WO_C10_C12 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14, 15]


def build_config_table():
    """Explicit control-variable config diff against Full KineShield (1-Branch default)."""
    ft_s, ft_l, ft_k = ev_main.FAIR_FIXED_THRESHOLDS
    full_cfg = {
        "in_channels": 16,
        "input_features": "c0..c15 (with KCR)",
        "loss": "APL (CE * (1 + p_atk) on y=0 & c15<=0.45)",
        "use_mad": True,
        "step_gate": "p2>=0.70 & v_innov>=tau_l & c15>=max(0.10, k_gate)",
        "ramp_branches": "1-Branch B3(p1>=0.90, 0.35*tau_l, k_gate)",
        "N_step": 2,
        "N_ramp": 15,
        "min_gnss_pkts": 2,
        "seeds": [42, 43, 44, 45, 46],
    }
    configs = {
        "KCR only": {
            "in_channels": 1, "input_features": "c15 only", "loss": "None (det.)", "use_mad": False,
            "step_gate": "c15>=0.25", "ramp_branches": "None (2f static c15>=0.25)",
            "N_step": 2, "N_ramp": 2, "min_gnss_pkts": 1, "seeds": ["det"],
        },
        "KCR + MAD": {
            "in_channels": 1, "input_features": "c15 only", "loss": "None (det.)", "use_mad": True,
            "step_gate": "None", "ramp_branches": "c15>=clip(base+2.2*sig,0.20,0.45) (10f)",
            "N_step": 10, "N_ramp": 10, "min_gnss_pkts": 1, "seeds": ["det"],
        },
        "CNN w/o KCR": {
            "in_channels": 15, "input_features": "c0..c14 (KCR removed)",
            "loss": "Weighted CE (c15 penalty removed)", "use_mad": True,
            "step_gate": "p2>=0.70 & v_innov>=tau_l (ONLY c15 removed)",
            "ramp_branches": "1-Branch B3(p1>=0.90, 0.35*tau_l) (ONLY c15 removed)",
            "N_step": 2, "N_ramp": 15, "min_gnss_pkts": 2, "seeds": [42, 43, 44, 45, 46],
        },
        "w/o c10-c12": {
            **full_cfg,
            "in_channels": 13,
            "input_features": "c0..c9, c13..c15 (c10-c12 removed)",
        },
        "Without APL": {**full_cfg, "loss": "Weighted CE (no APL)"},
        "Focal Loss (gamma=2)": {**full_cfg, "loss": "Class-weighted Focal (gamma=2.0)"},
        "Without MAD": {
            **full_cfg,
            "use_mad": False,
            "step_gate": f"fixed Val-tuned (tau_s={ft_s:.3f}, tau_l={ft_l:.3f}, k_gate={ft_k:.3f})",
        },
        "Gate: Branches 1 v 2": {**full_cfg, "ramp_branches": "B1(p1>=0.84,tau_l,k_gate) | B2(p1>=0.70,tau_s,0.85*k_gate)"},
        "Gate: Full 3-Branch Ref": {**full_cfg, "ramp_branches": "B1 | B2 | B3 (3-Branch reference)"},
        "Full KineShield": full_cfg,
    }
    return configs


def eval_unified(model, X_raw, y_raw, y_frame, mean, std, device,
                 in_channels=16, use_mad=True, ramp_mode="branch3_only",
                 is_sim=True, channel_indices=None):
    """Unified strictly causal evaluator for BOTH Simulation sorties and Physical Holybro S500 logs."""
    N = len(y_raw)
    calib_start, calib_end = 40, 140
    if channel_indices is not None:
        ch_idx = list(channel_indices)
        has_kcr = (15 in ch_idx)
    else:
        ch_idx = list(range(in_channels))
        has_kcr = (in_channels == 16)

    ev_true = np.abs(np.arctanh(np.clip(X_raw[:, 0, -1], -0.999, 0.999)) * 1.5)
    ep_true = np.abs(np.arctanh(np.clip(X_raw[:, 2, -1], -0.999, 0.999)) * 3.0)
    innov_score = np.maximum(ev_true, 0.35 * ep_true)
    kin_inconsistency = X_raw[:, 15, -1] if has_kcr else np.zeros(N, dtype=np.float32)

    cal_seg = innov_score[calib_start:calib_end]
    q75 = np.percentile(cal_seg, 75)
    baseline_level, sigma_robust = ev_main.compute_initial_baseline(cal_seg[cal_seg <= q75])
    kcr_base = float(np.median(kin_inconsistency[calib_start:calib_end])) if has_kcr else 0.06

    X_in = X_raw[:, ch_idx, :]
    m_arr = mean.reshape(1, -1, 1)[:, ch_idx, :]
    s_arr = std.reshape(1, -1, 1)[:, ch_idx, :]
    X_norm = (X_in - m_arr) / s_arr
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(X_norm, dtype=torch.float32).to(device)), dim=-1).cpu().numpy()

    p_ramp, p_step = probs[:, 1], probs[:, 2]
    p_attack = p_ramp + p_step

    alarm_states = np.zeros(N, dtype=bool)
    step_hits, ramp_hits, ramp_gps_pkts = 0, 0, 0
    alpha_track = 0.02
    ft_s, ft_l, ft_k = ev_main.FAIR_FIXED_THRESHOLDS

    for i in range(calib_end, N):
        if use_mad:
            cur_strict = float(np.clip(baseline_level + 2.4 * sigma_robust, 0.0800, 0.4800))
            cur_loose = float(np.clip(baseline_level + 1.0 * sigma_robust, 0.0500, 0.3200))
            kcr_gate = float(np.clip(1.05 * kcr_base, 0.0550, 0.3200))
            if p_attack[i] < 0.15:
                dev = abs(innov_score[i] - baseline_level)
                if innov_score[i] < cur_strict:
                    baseline_level = (1.0 - alpha_track) * baseline_level + alpha_track * innov_score[i]
                sigma_robust = float(np.clip((1.0 - alpha_track) * sigma_robust + alpha_track * min(1.4826 * dev, 0.25), 0.0100, 0.2500))
                if has_kcr and kin_inconsistency[i] < 0.45:
                    kcr_base = (1.0 - alpha_track) * kcr_base + alpha_track * float(kin_inconsistency[i])
        else:
            cur_strict, cur_loose, kcr_gate = ft_s, ft_l, ft_k

        new_gnss_pkt = (
            (abs(X_raw[i, 0, -1] - X_raw[i - 1, 0, -1]) > 1e-7) or
            (abs(X_raw[i, 13, -1] - X_raw[i - 1, 13, -1]) > 1e-7) or
            (abs(X_raw[i, 14, -1] - X_raw[i - 1, 14, -1]) > 1e-7)
        )

        if has_kcr:
            cond_step = (p_step[i] >= 0.70 and innov_score[i] >= cur_loose and kin_inconsistency[i] >= max(0.10, kcr_gate))
            b1 = (p_ramp[i] >= 0.84 and innov_score[i] >= cur_loose and kin_inconsistency[i] >= kcr_gate)
            b2 = (p_ramp[i] >= 0.70 and innov_score[i] >= cur_strict and kin_inconsistency[i] >= 0.85 * kcr_gate)
            b3 = (p_ramp[i] >= 0.90 and innov_score[i] >= 0.35 * cur_loose and kin_inconsistency[i] >= kcr_gate)
        else:
            cond_step = (p_step[i] >= 0.70 and innov_score[i] >= cur_loose)
            b1 = (p_ramp[i] >= 0.84 and innov_score[i] >= cur_loose)
            b2 = (p_ramp[i] >= 0.70 and innov_score[i] >= cur_strict)
            b3 = (p_ramp[i] >= 0.90 and innov_score[i] >= 0.35 * cur_loose)

        step_hits = step_hits + 1 if cond_step else 0

        if ramp_mode == "branch3_only":
            cond_ramp = b3
        elif ramp_mode == "full_3branch":
            cond_ramp = b1 or b2 or b3
        elif ramp_mode == "two_branch_b1_b2":
            cond_ramp = b1 or b2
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

    if is_sim:
        return bs_eval.eval_alarm_trace(alarm_states, y_raw, y_frame, calib_end=calib_end)
    return alarm_states


def eval_physics_only_trace(X_raw, mode="kcr_only"):
    N = len(X_raw)
    calib_start, calib_end = 40, 140
    c15 = X_raw[:, 15, -1]
    alarm_states = np.zeros(N, dtype=bool)
    if mode == "kcr_only":
        hits = 0
        for i in range(calib_end, N):
            hits = hits + 1 if c15[i] >= 0.25 else 0
            if hits >= 2:
                alarm_states[i] = True
    elif mode == "kcr_mad":
        base_kcr, sig_kcr = ev_main.compute_initial_baseline(c15[calib_start:calib_end])
        hits = 0
        for i in range(calib_end, N):
            dyn_gate = float(np.clip(base_kcr + 2.2 * sig_kcr, 0.20, 0.45))
            if c15[i] < 0.20:
                base_kcr = 0.97 * base_kcr + 0.03 * c15[i]
            hits = hits + 1 if c15[i] >= dyn_gate else 0
            if hits >= 10:
                alarm_states[i] = True
    return alarm_states


def summarize_phys_traces(al_sp, yf_sp, al_bn, yf_bn):
    calib = 140
    cl_sp = (yf_sp == 0); cl_sp[:calib] = False
    cl_bn = np.ones(len(yf_bn), dtype=bool); cl_bn[:calib] = False
    fa_sp = int(np.sum(al_sp & cl_sp)); n_sp = int(np.sum(cl_sp))
    fa_bn = int(np.sum(al_bn & cl_bn)); n_bn = int(np.sum(cl_bn))
    ep_bn = int(np.sum(np.diff((al_bn & cl_bn).astype(int), prepend=0) == 1))
    ep_sp = int(np.sum(np.diff((al_sp & cl_sp).astype(int), prepend=0) == 1))
    s0 = int(np.where(yf_sp > 0)[0][0])
    sub = np.where(al_sp[s0:])[0]
    ttd = float((sub[0] + 1) * 0.05) if len(sub) > 0 else None
    return {
        "pre_attack_far_pct": fa_sp / n_sp * 100.0,
        "pre_attack_fp_win": fa_sp,
        "pre_attack_ep": ep_sp,
        "benign_far_pct": fa_bn / n_bn * 100.0,
        "benign_fp_win": fa_bn,
        "benign_ep": ep_bn,
        "combined_far_pct": (fa_sp + fa_bn) / (n_sp + n_bn) * 100.0,
        "combined_fp_win": fa_sp + fa_bn,
        "total_clean_win": n_sp + n_bn,
        "total_ep": ep_sp + ep_bn,
        "live_detected": ttd is not None,
        "live_ttd_s": ttd,
    }


def eval_variant_multiseed(name, ckpt_paths, sim_data, X_sp, yf_sp, X_bn, yf_bn,
                           mean, std, device, in_channels=16, use_mad=True,
                           ramp_mode="branch3_only", channel_indices=None):
    runs = []
    for sd, cp in zip([42, 43, 44, 45, 46], ckpt_paths):
        mdl = SingleStreamGMPDetector(in_channels=in_channels, seq_len=60, num_classes=3).to(device)
        mdl.load_state_dict(torch.load(cp, map_location=device, weights_only=True))
        mdl.eval()

        fa_s, cl_s, ep_s, ic_s, at_s, ttds = 0, 0, 0, 0, 0, []
        per_sortie_fp = {}
        for cid, X, y, yf in sim_data:
            fa, cl, ep, ic, at, ts_l = eval_unified(
                mdl, X, y, yf, mean, std, device, in_channels=in_channels,
                use_mad=use_mad, ramp_mode=ramp_mode, is_sim=True, channel_indices=channel_indices
            )
            fa_s += fa; cl_s += cl; ep_s += ep; ic_s += ic; at_s += at; ttds.extend(ts_l)
            per_sortie_fp[str(cid)] = int(fa)

        al_sp = eval_unified(mdl, X_sp, yf_sp, yf_sp, mean, std, device, in_channels=in_channels,
                             use_mad=use_mad, ramp_mode=ramp_mode, is_sim=False, channel_indices=channel_indices)
        al_bn = eval_unified(mdl, X_bn, yf_bn, yf_bn, mean, std, device, in_channels=in_channels,
                             use_mad=use_mad, ramp_mode=ramp_mode, is_sim=False, channel_indices=channel_indices)
        phys = summarize_phys_traces(al_sp, yf_sp, al_bn, yf_bn)

        runs.append({
            "seed": sd,
            "sim": {
                "recall_pct": ic_s / at_s * 100.0,
                "detected": ic_s,
                "total_attacks": at_s,
                "far_pct": fa_s / cl_s * 100.0,
                "fp_windows": fa_s,
                "clean_windows": cl_s,
                "fa_episodes": ep_s,
                "mean_ttd_s": float(np.mean(ttds)),
                "med_ttd_s": float(np.median(ttds)),
                "per_sortie_fp": per_sortie_fp,
            },
            "phys": phys,
        })

    def agg(sec, k):
        vals = [r[sec][k] for r in runs if r[sec][k] is not None]
        return [float(np.mean(vals)), float(np.std(vals))] if vals else None

    return {
        "name": name,
        "runs": runs,
        "summary": {
            "sim": {k: agg("sim", k) for k in ["recall_pct", "detected", "far_pct", "fp_windows", "fa_episodes", "mean_ttd_s", "med_ttd_s"]},
            "phys": {k: agg("phys", k) for k in ["pre_attack_far_pct", "pre_attack_fp_win", "benign_far_pct", "benign_fp_win", "benign_ep", "combined_far_pct", "combined_fp_win", "total_ep", "live_ttd_s"]},
            "phys_detected_count": sum(1 for r in runs if r["phys"]["live_detected"]),
        },
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = np.load(os.path.join(BASE_DIR, "scaler_params_60frame.npz"))
    mean, std = sc["mean"], sc["std"]

    configs = build_config_table()
    print("=" * 110)
    print("[CONTROL-VARIABLE CHECK] Full KineShield (1-Branch) vs CNN w/o KCR (1-Branch):")
    for k in configs["Full KineShield"]:
        v_full = configs["Full KineShield"][k]
        v_nokcr = configs["CNN w/o KCR"][k]
        tag = "DIFF (KCR)" if v_full != v_nokcr else "IDENTICAL "
        print(f"  [{tag}] {k:<15} | Full={v_full} | NoKCR={v_nokcr}")
    print("=" * 110, flush=True)

    dataset_dir = os.path.join(BASE_DIR, "datasets_60frame")
    test_files = [f for f in sorted(glob.glob(os.path.join(dataset_dir, "dataset_chunk_*.npz"))) if ev_main.parse_chunk_id(f) >= 101]
    sim_data = []
    for f in test_files:
        d = np.load(f)
        sim_data.append((ev_main.parse_chunk_id(f), d["X"], d["y"], d["y_frame"]))

    live_root = os.path.join(BASE_DIR, "IEEEDataport", "UAVAttackData", "Live GPS Spoofing and Jamming")
    X_sp, yf_sp, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "GPS Spoofing"))
    X_bn, yf_bn, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "Benign Flight"), spoof_onset_sec=None)

    seeds = [42, 43, 44, 45, 46]
    m_dir = os.path.join(BASE_DIR, "models")
    ms_dir = os.path.join(m_dir, "multiseed")
    rev_dir = os.path.join(m_dir, "revision_audit")

    full_paths = [os.path.join(m_dir, "spoofing_detector_60frame_weights.pth")] + [os.path.join(ms_dir, f"full_seed{s}.pth") for s in seeds[1:]]
    noapl_paths = [os.path.join(m_dir, "ablation_no_apl_weights.pth")] + [os.path.join(ms_dir, f"noapl_seed{s}.pth") for s in seeds[1:]]
    ch15_paths = [os.path.join(m_dir, "ablation_15ch_no_kcr_weights.pth")] + [os.path.join(ms_dir, f"15ch_seed{s}.pth") for s in seeds[1:]]
    focal_paths = [os.path.join(rev_dir, f"focal_seed{s}.pth") for s in seeds]
    wo_c10_paths = [os.path.join(rev_dir, "wo_c10_c12", f"wo_c10_c12_seed{s}.pth") for s in seeds]

    # Deterministic physics-only rows
    det_rows = {}
    for key, mode in [("kcr_only", "kcr_only"), ("kcr_mad", "kcr_mad")]:
        fa_s, cl_s, ep_s, ic_s, at_s, ttds = 0, 0, 0, 0, 0, []
        for _, X, y, yf in sim_data:
            al = eval_physics_only_trace(X, mode)
            fa, cl, ep, ic, at, ts_l = bs_eval.eval_alarm_trace(al, y, yf)
            fa_s += fa; cl_s += cl; ep_s += ep; ic_s += ic; at_s += at; ttds.extend(ts_l)
        al_sp = eval_physics_only_trace(X_sp, mode)
        al_bn = eval_physics_only_trace(X_bn, mode)
        phys = summarize_phys_traces(al_sp, yf_sp, al_bn, yf_bn)
        det_rows[key] = {
            "sim": {
                "recall_pct": ic_s / at_s * 100.0, "detected": ic_s, "total_attacks": at_s,
                "far_pct": fa_s / cl_s * 100.0, "fp_windows": fa_s, "clean_windows": cl_s,
                "fa_episodes": ep_s, "mean_ttd_s": float(np.mean(ttds)), "med_ttd_s": float(np.median(ttds)),
            },
            "phys": phys,
        }
        print(f"[{key:<26}] Sim Rec={det_rows[key]['sim']['recall_pct']:.2f}% FAR={det_rows[key]['sim']['far_pct']:.4f}% TTD={det_rows[key]['sim']['mean_ttd_s']:.3f}s | "
              f"Phys CombFAR={phys['combined_far_pct']:.2f}% (det={phys['live_detected']}, TTD={phys['live_ttd_s']}s)", flush=True)

    # All 5-seed learned variants under 1-Branch default + Full 3-Branch reference row
    ms_variants = [
        ("cnn_no_kcr",           ch15_paths,   15, True,  "branch3_only", None),
        ("wo_c10_c12",           wo_c10_paths, 13, True,  "branch3_only", KEEP_CH_WO_C10_C12),
        ("without_apl",          noapl_paths,  16, True,  "branch3_only", None),
        ("focal_loss",           focal_paths,  16, True,  "branch3_only", None),
        ("without_mad",          full_paths,   16, False, "branch3_only", None),
        ("gate_branches_1_2",    full_paths,   16, True,  "two_branch_b1_b2", None),
        ("full_3branch_ref",     full_paths,   16, True,  "full_3branch", None),
        ("full_kineshield",      full_paths,   16, True,  "branch3_only", None),
    ]
    ms_results = {}
    for vkey, paths, ch, umad, rmode, ch_idx in ms_variants:
        res = eval_variant_multiseed(vkey, paths, sim_data, X_sp, yf_sp, X_bn, yf_bn,
                                     mean, std, device, ch, umad, rmode, channel_indices=ch_idx)
        ms_results[vkey] = res
        s = res["summary"]["sim"]; p = res["summary"]["phys"]
        print(f"[{vkey:<24}] Sim Rec={s['recall_pct'][0]:.2f}+/-{s['recall_pct'][1]:.2f}% "
              f"FAR={s['far_pct'][0]:.4f}+/-{s['far_pct'][1]:.4f}% TTD={s['mean_ttd_s'][0]:.3f}+/-{s['mean_ttd_s'][1]:.3f}s "
              f"FP={s['fp_windows'][0]:.1f}/{s['fa_episodes'][0]:.1f} | "
              f"Phys CombFAR={p['combined_far_pct'][0]:.2f}+/-{p['combined_far_pct'][1]:.2f}% (det={res['summary']['phys_detected_count']}/5, TTD={p['live_ttd_s'][0]:.2f}s)", flush=True)

    # Merge per-schedule summary from ablation_wo_c10_c12.json if available
    wo_c10_path = os.path.join(OUT_DIR, "ablation_wo_c10_c12.json")
    wo_c10_extra = None
    if os.path.exists(wo_c10_path):
        wo_c10_data = json.load(open(wo_c10_path, "r", encoding="utf-8"))
        wo_c10_extra = wo_c10_data.get("summary", {}).get("per_schedule")
        ms_results["wo_c10_c12"]["summary"]["per_schedule"] = wo_c10_extra

    # Paired stats: Full KineShield (1-Branch) vs all major ablation rows (n=5 seeds & n=29 sorties)
    r_full = ms_results["full_kineshield"]["runs"]
    sids = sorted(r_full[0]["sim"]["per_sortie_fp"].keys(), key=int)

    def pt_dict(a, b, desc):
        a_arr, b_arr = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
        d = a_arr - b_arr
        if np.all(d == 0):
            return {"desc": desc, "n": len(a), "mean_diff": 0.0, "w2_p": 1.0, "t2_p": 1.0}
        _, w2 = stats.wilcoxon(a_arr, b_arr, alternative="two-sided", zero_method="wilcox")
        _, t2 = stats.ttest_rel(a_arr, b_arr)
        return {"desc": desc, "n": len(a), "mean_diff": float(np.mean(d)), "w2_p": float(w2), "t2_p": float(t2)}

    paired_comparisons = {}
    for cmp_key in ["cnn_no_kcr", "wo_c10_c12", "without_apl", "focal_loss", "without_mad", "full_3branch_ref"]:
        r_cmp = ms_results[cmp_key]["runs"]
        paired_comparisons[cmp_key] = [
            pt_dict([r["sim"]["recall_pct"] for r in r_full], [r["sim"]["recall_pct"] for r in r_cmp], "Sim Recall (%) [n=5]"),
            pt_dict([r["sim"]["far_pct"] for r in r_full], [r["sim"]["far_pct"] for r in r_cmp], "Sim FAR (%) [n=5]"),
            pt_dict([r["sim"]["mean_ttd_s"] for r in r_full], [r["sim"]["mean_ttd_s"] for r in r_cmp], "Sim Mean TTD (s) [n=5]"),
            pt_dict([r["phys"]["combined_far_pct"] for r in r_full], [r["phys"]["combined_far_pct"] for r in r_cmp], "Phys Combined FAR (%) [n=5]"),
            pt_dict(
                [float(np.mean([r["sim"]["per_sortie_fp"][s] for r in r_full])) for s in sids],
                [float(np.mean([r["sim"]["per_sortie_fp"][s] for r in r_cmp])) for s in sids],
                "Sortie Mean FP Windows [n=29]"
            ),
        ]

    # Without MAD validation tuning provenance
    mad_tuning_info = {
        "locked_fixed_thresholds": {
            "tau_s": ev_main.FAIR_FIXED_THRESHOLDS[0],
            "tau_l": ev_main.FAIR_FIXED_THRESHOLDS[1],
            "k_gate": ev_main.FAIR_FIXED_THRESHOLDS[2],
        },
        "legal_mad_bounds": {"tau_s": [0.08, 0.48], "tau_l": [0.05, 0.32], "k_gate": [0.055, 0.32]},
        "val_selection_criterion": "Maximize 5-seed mean Val Event-F1 on Sorties 081-100 under 1-Branch gate (val_event_f1=0.9519, val_recall=99.40%, val_far=0.0971%)",
    }

    payload = {
        "default_ramp_mode": "branch3_only",
        "without_mad_val_tuning": mad_tuning_info,
        "control_configs": configs,
        "deterministic": det_rows,
        "multiseed": ms_results,
        "wo_c10_c12": ms_results["wo_c10_c12"],
        "paired_full_vs_fair_nokcr": paired_comparisons["cnn_no_kcr"],
        "paired_comparisons": paired_comparisons,
    }
    json_path = os.path.join(OUT_DIR, "ablation_v3.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(payload, jf, indent=2)

    # Render Table VI LaTeX snippet strictly from SSOT JSON
    d_ko = det_rows["kcr_only"]
    d_km = det_rows["kcr_mad"]

    def fmt_ms_row(variant_lbl, mech_lbl, vkey, bold=False):
        s = ms_results[vkey]["summary"]["sim"]
        p = ms_results[vkey]["summary"]["phys"]
        rec = f"${s['recall_pct'][0]:.2f} \\pm {s['recall_pct'][1]:.2f}$"
        far = f"${s['far_pct'][0]:.4f} \\pm {s['far_pct'][1]:.4f}$"
        ttd = f"${s['mean_ttd_s'][0]:.3f} \\pm {s['mean_ttd_s'][1]:.3f}$"
        fp = f"${s['fp_windows'][0]:.1f} \\pm {s['fp_windows'][1]:.1f}$ / ${s['fa_episodes'][0]:.1f}$"
        pfar = f"${p['combined_far_pct'][0]:.2f} \\pm {p['combined_far_pct'][1]:.2f}$"
        if bold:
            return f"\\textbf{{{variant_lbl}}} & \\textbf{{{mech_lbl}}} & {rec} & {far} & {ttd} & {fp} & {pfar} \\\\"
        return f"{variant_lbl} & {mech_lbl} & {rec} & {far} & {ttd} & {fp} & {pfar} \\\\"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Controlled 5-Seed Ablation (Seeds 42--46, 1-Branch Default) on Simulation Sorties 101--129 and Cross-Domain Holybro S500 Replay}",
        r"\label{tab:ablation}",
        r"\fittextwidth{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Variant & Mechanism / Gate Configuration & Sim Recall (\%) & Sim FAR (\%) & Sim TTD (s) & Sim FP Win / Ep & Phys.\ FAR (\%) \\",
        r"\midrule",
        (f"KCR only / KCR + MAD & Static ($c_{{15}} {{\\ge}} 0.25$) / adaptive physics (det.) & "
         f"{d_ko['sim']['recall_pct']:.2f} / {d_km['sim']['recall_pct']:.2f} & "
         f"{d_ko['sim']['far_pct']:.4f} / {d_km['sim']['far_pct']:.4f} & "
         f"{d_ko['sim']['mean_ttd_s']:.3f} / {d_km['sim']['mean_ttd_s']:.3f} & "
         f"{d_ko['sim']['fp_windows']:,} / {d_km['sim']['fp_windows']:,} w & "
         f"{d_ko['phys']['combined_far_pct']:.2f} / {d_km['phys']['combined_far_pct']:.2f} \\\\"),
        fmt_ms_row("CNN w/o KCR (5 seeds)", "15-ch + CE + MAD ($c_{15}$ removed in/loss/gate$^{\\dagger}$)", "cnn_no_kcr"),
        fmt_ms_row("w/o $c_{10}$--$c_{12}$ (5 seeds)", "13-ch + APL + MAD ($c_{10}$--$c_{12}$ removed)", "wo_c10_c12"),
        fmt_ms_row("Without APL (5 seeds)", "16-ch + standard weighted CE + MAD", "without_apl"),
        fmt_ms_row("Focal Loss ($\\gamma{=}2$, 5 seeds)", "16-ch + class-weighted Focal~\\cite{lin2017focal} + MAD", "focal_loss"),
        fmt_ms_row("Without MAD (5 seeds)", "16-ch + APL + Val-tuned fixed gates", "without_mad"),
        fmt_ms_row("Gate: Branches $1 \\vee 2$", "Branches $1 \\vee 2$ without Branch~3 (5 seeds)", "gate_branches_1_2"),
        fmt_ms_row("Gate: Full 3-Branch Ref", "Redundant 3-branch ramp gate (5 seeds)", "full_3branch_ref"),
        fmt_ms_row("Full KineShield (5 seeds)", "16-ch + APL + MAD + 1-branch gate", "full_kineshield", bold=True),
        r"\bottomrule",
        r"\multicolumn{7}{l}{\scriptsize $^{\dagger}$\texttt{CNN w/o KCR} uses the identical 1-branch ramp gate and 2-frame step gate with only $c_{15} \ge k_{\text{gate}}$ removed.}",
        r"\end{tabular}}",
        r"\end{table*}",
    ]
    tex_table_path = os.path.join(OUT_DIR, "table_ablation_v3.tex")
    with open(tex_table_path, "w", encoding="utf-8") as tf:
        tf.write("\n".join(lines) + "\n")

    print("\n[PAIRED STATS: Full (1-Branch) vs Fair CNN w/o KCR (1-Branch)]")
    print(json.dumps(paired_comparisons["cnn_no_kcr"], indent=2))
    print(f"[*] Saved: {json_path} and {tex_table_path}", flush=True)


if __name__ == "__main__":
    main()
