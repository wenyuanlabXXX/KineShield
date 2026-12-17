"""
Phase 1 Root-Cause Audit Script (rev_01_phase1_audit.py)
Audits under the default 1-Branch (Branch 3 only) ramp gate + 2-frame Step fast-path:
  1. Table III observable metrics (||e_v(t_det)||_2, ||e_p(t_det)||_2) and transparent
     duration/jump strata across 95 blind-test attacks (Canonical Seed 42 & 5-seed summary),
     removing polluted long-horizon open-loop INS drift (retaining Step-only ~0.2 s reference).
  2. Exact timestamps and adaptive k_gate trace for Sortie 125 (Fig. 3), Sortie 120 (Fig. 4),
     and Holybro S500 (Fig. 5).
  3. Operational FAR denominator (clean cruise exposure 1.4605 h vs total flight 2.45 h) for Seed 42,
     5-seed Full KineShield, and physical Benign Flight log.
  4. Multi-event sortie residual state leakage (||b_res^n||_2 and EWMA baselines before Event 1 vs subsequent events).
  5. Preserves existing Task-1 audit keys verbatim when updating phase1_audit.json.
Outputs:
  results/revision_audit/phase1_audit.json
  results/revision_audit/table3_events.csv
"""

import os
import sys
import csv
import json
import glob
import importlib
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

proc = importlib.import_module("01_process_data")
ev_main = importlib.import_module("03_eval_main")
hw_eval = importlib.import_module("06_real_hardware_eval")
from model import SingleStreamGMPDetector

OUT_DIR = os.path.join(BASE_DIR, "results", "revision_audit")
os.makedirs(OUT_DIR, exist_ok=True)


def run_detailed_sortie_eval(model, fpath, raw_path, mean, std, device, neutralize_c13_c14=False):
    """Instrumented copy of 03_eval_main.evaluate_flight (1-Branch default) preserving event windows, k_gate trace, and observer bias."""
    rd = np.load(raw_path)["raw_data"]
    raw_ctx = ev_main.precompute_observer_bias_trace(rd)
    ts, a_n, a_e, gps_vn, gps_ve, pn_g, pe_g, cos_lat, ba_hist, ev_norm, ep_norm = raw_ctx

    data = np.load(fpath)
    X_raw = data["X"]
    y_raw = data["y"]
    y_frame = data["y_frame"] if "y_frame" in data else y_raw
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
    if neutralize_c13_c14:
        X_norm[:, 13:15, :] = 0.0
    with torch.no_grad():
        bx = torch.tensor(X_norm, dtype=torch.float32).to(device)
        probs = torch.softmax(model(bx), dim=-1).cpu().numpy()

    p_ramp, p_step = probs[:, 1], probs[:, 2]
    p_attack = p_ramp + p_step

    alarm_states = np.zeros(N, dtype=bool)
    tau_l_trace = np.zeros(N, dtype=np.float64)
    tau_s_trace = np.zeros(N, dtype=np.float64)
    k_gate_trace = np.zeros(N, dtype=np.float64)

    tau_l_trace[:calib_end] = np.clip(baseline_level + 1.0 * sigma_robust, 0.0500, 0.3200)
    tau_s_trace[:calib_end] = np.clip(baseline_level + 2.4 * sigma_robust, 0.0800, 0.4800)
    k_gate_trace[:calib_end] = np.clip(1.05 * kcr_base, 0.0550, 0.3200)

    step_hits, ramp_hits, ramp_gps_pkts = 0, 0, 0
    alpha_track = 0.02

    for i in range(calib_end, N):
        cur_strict_gate = float(np.clip(baseline_level + 2.4 * sigma_robust, 0.0800, 0.4800))
        cur_loose_gate = float(np.clip(baseline_level + 1.0 * sigma_robust, 0.0500, 0.3200))
        kcr_gate = float(np.clip(1.05 * kcr_base, 0.0550, 0.3200))

        tau_l_trace[i] = cur_loose_gate
        tau_s_trace[i] = cur_strict_gate
        k_gate_trace[i] = kcr_gate

        if p_attack[i] < 0.15:
            dev = abs(innov_score[i] - baseline_level)
            if innov_score[i] < cur_strict_gate:
                baseline_level = (1.0 - alpha_track) * baseline_level + alpha_track * innov_score[i]
            sigma_robust = float(np.clip((1.0 - alpha_track) * sigma_robust + alpha_track * min(1.4826 * dev, 0.25), 0.0100, 0.2500))
            if c15[i] < 0.45:
                kcr_base = (1.0 - alpha_track) * kcr_base + alpha_track * float(c15[i])

        new_gnss_pkt = (
            (abs(X_raw[i, 0, -1] - X_raw[i - 1, 0, -1]) > 1e-7) or
            (abs(X_raw[i, 13, -1] - X_raw[i - 1, 13, -1]) > 1e-7) or
            (abs(X_raw[i, 14, -1] - X_raw[i - 1, 14, -1]) > 1e-7)
        )

        cond_step = (p_step[i] >= 0.70 and innov_score[i] >= cur_loose_gate and c15[i] >= max(0.10, kcr_gate))
        step_hits = step_hits + 1 if cond_step else 0

        # Default 1-Branch (Branch 3 only) ramp gate
        cond_ramp = (p_ramp[i] >= 0.90 and innov_score[i] >= 0.35 * cur_loose_gate and c15[i] >= kcr_gate)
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
    diff_nominal = np.diff(is_non_nominal.astype(np.int32), prepend=0)
    nominal_recovery_points = np.where(diff_nominal == -1)[0]
    recovery_tail_mask = np.zeros(N, dtype=bool)
    for pt in nominal_recovery_points:
        recovery_tail_mask[pt : min(N, pt + 30)] = True

    eval_mask = np.zeros(N, dtype=bool)
    eval_mask[calib_end:] = True
    clean_normal_mask = (y_raw == 0) & eval_mask & (~recovery_tail_mask)

    in_attack = (y_frame > 0)
    diff = np.diff(in_attack.astype(np.int32), prepend=0)
    attack_starts = np.where(diff == 1)[0]
    attack_ends = np.where(diff == -1)[0]
    if len(attack_ends) < len(attack_starts):
        attack_ends = np.append(attack_ends, N)

    cid = ev_main.parse_chunk_id(fpath)
    detailed_events = []
    ev_idx = 0
    for start, end in zip(attack_starts, attack_ends):
        eff_start = max(start, calib_end)
        if end <= calib_end or (end - eff_start) < 10:
            continue
        ev_idx += 1
        target_label = int(np.median(y_frame[eff_start:end]))
        atk_type = "Step" if target_label == 2 else "Ramp"
        sub_alarms = np.where(alarm_states[eff_start:end])[0]
        if len(sub_alarms) > 0:
            ttd = float(sub_alarms[0] + 1) * 0.05
            det_w = int(eff_start + sub_alarms[0])
            intercepted = True
        else:
            ttd = None
            det_w = None
            intercepted = False

        regime, max_jump, ev_det, ep_det, step_dv, step_dp = ev_main.classify_and_measure_observables(
            raw_ctx, eff_start, end, atk_type, ttd, ev_fallback=ev_true
        )

        # Turn-masked check over 20-frame (1.0 s) pre-onset lookback
        w0_turn = max(0, eff_start - 20)
        pre_roll_deg = float(np.max(np.abs(np.degrees(X_raw[w0_turn:eff_start + 1, 7, -1]))))
        pre_wz = float(np.max(np.abs(np.arctanh(np.clip(X_raw[w0_turn:eff_start + 1, 5, -1], -0.9999, 0.9999)))))
        is_turn_masked = bool((pre_roll_deg >= 10.0) or (pre_wz >= 0.15))

        raw_pre_idx = max(0, min(len(ba_hist) - 1, eff_start + 59 - 1))
        b_norm_pre = float(np.hypot(ba_hist[raw_pre_idx, 0], ba_hist[raw_pre_idx, 1]))
        tau_l_pre = float(tau_l_trace[max(0, eff_start - 1)])
        k_gate_pre = float(k_gate_trace[max(0, eff_start - 1)])

        detailed_events.append({
            "sortie_id": cid,
            "event_index_in_sortie": ev_idx,
            "raw_start_w": int(start),
            "start_w": int(eff_start),
            "end_w": int(end),
            "duration_s": float((end - eff_start) * 0.05),
            "max_gnss_jump_m": max_jump,
            "base_type": atk_type,
            "regime": regime,
            "turn_masked": is_turn_masked,
            "pre_onset_max_roll_deg": pre_roll_deg,
            "pre_onset_max_wz_rads": pre_wz,
            "intercepted": intercepted,
            "ttd_s": ttd,
            "det_w": det_w,
            "ev_det_ms": ev_det,
            "ep_det_m": ep_det,
            "step_ol_dv_ms": step_dv,
            "step_ol_dp_m": step_dp,
            "b_res_norm_pre_ms2": b_norm_pre,
            "tau_l_pre_ms": tau_l_pre,
            "k_gate_pre": k_gate_pre,
        })

    fa_seq = (alarm_states & clean_normal_mask).astype(np.int32)
    fa_eps = int(np.sum(np.diff(fa_seq, prepend=0) == 1))

    return {
        "sortie_id": cid,
        "events": detailed_events,
        "k_gate_trace": k_gate_trace,
        "tau_l_trace": tau_l_trace,
        "ev_true": ev_true,
        "c15": c15,
        "alarm_states": alarm_states,
        "clean_frames": int(np.sum(clean_normal_mask)),
        "fa_frames": int(np.sum(fa_seq)),
        "fa_episodes": fa_eps,
        "y_frame": y_frame,
        "y_raw": y_raw,
        "ba_hist": ba_hist,
    }


def compute_nominal_roll_audit(raw_dir):
    all_raw = sorted(glob.glob(os.path.join(raw_dir, "raw_flight_chunk_*.npz")))
    max_all_roll, max_all_sortie = 0.0, None
    max_nom_roll, max_nom_sortie = 0.0, None
    max_nom_pitch, max_nom_pitch_sortie = 0.0, None
    split_max_nom = {"train_001_080": 0.0, "val_081_100": 0.0, "test_101_129": 0.0}

    for rf in all_raw:
        cid = ev_main.parse_chunk_id(rf)
        raw = np.load(rf)["raw_data"]
        roll, pitch = proc.quaternion_to_euler(raw[:, 6:10])
        lbl = np.round(raw[:, 21]).astype(int)
        r_deg = np.abs(np.degrees(roll))
        p_deg = np.abs(np.degrees(pitch))
        mr_all = float(np.max(r_deg))
        if mr_all > max_all_roll:
            max_all_roll = mr_all
            max_all_sortie = os.path.basename(rf)
        if np.any(lbl == 0):
            mr_nom = float(np.max(r_deg[lbl == 0]))
            mp_nom = float(np.max(p_deg[lbl == 0]))
            if mr_nom > max_nom_roll:
                max_nom_roll = mr_nom
                max_nom_sortie = os.path.basename(rf)
            if mp_nom > max_nom_pitch:
                max_nom_pitch = mp_nom
                max_nom_pitch_sortie = os.path.basename(rf)
            if 1 <= cid <= 80:
                split_max_nom["train_001_080"] = max(split_max_nom["train_001_080"], mr_nom)
            elif 81 <= cid <= 100:
                split_max_nom["val_081_100"] = max(split_max_nom["val_081_100"], mr_nom)
            elif cid >= 101:
                split_max_nom["test_101_129"] = max(split_max_nom["test_101_129"], mr_nom)

    return {
        "total_raw_sorties": len(all_raw),
        "max_nominal_roll_deg": max_nom_roll,
        "max_nominal_roll_sortie": max_nom_sortie,
        "max_nominal_pitch_deg": max_nom_pitch,
        "max_nominal_pitch_sortie": max_nom_pitch_sortie,
        "max_roll_all_frames_deg": max_all_roll,
        "max_roll_all_frames_sortie": max_all_sortie,
        "per_split_max_nominal_roll_deg": split_max_nom,
    }


def summarize_event_subset(ev_list):
    n_t = len(ev_list)
    n_i = sum(1 for e in ev_list if e["intercepted"])
    ttds = [e["ttd_s"] for e in ev_list if e["ttd_s"] is not None]
    return {
        "events": int(n_t),
        "detected": int(n_i),
        "recall_pct": n_i / n_t * 100.0 if n_t else 0.0,
        "mean_ttd_s": float(np.mean(ttds)) if ttds else None,
        "med_ttd_s": float(np.median(ttds)) if ttds else None,
    }


def summarize_table3_events(ev_list):
    """Computes Table III summary metrics from observable causal innovations at detection."""
    summary = {}
    for key in ev_main.TABLE3_STRATA + ["Overall"]:
        sub = ev_list if key == "Overall" else [e for e in ev_list if e["regime"] == key]
        n_t = len(sub)
        n_i = sum(1 for e in sub if e["intercepted"])
        ts_v = [e["ttd_s"] for e in sub if e["ttd_s"] is not None]
        ev_v = [e["ev_det_ms"] for e in sub if e["ev_det_ms"] is not None]
        ep_v = [e["ep_det_m"] for e in sub if e["ep_det_m"] is not None]
        entry = {
            "events": int(n_t),
            "detected": int(n_i),
            "recall_pct": n_i / n_t * 100.0 if n_t else 0.0,
            "mean_ttd_s": float(np.mean(ts_v)) if ts_v else None,
            "med_ttd_s": float(np.median(ts_v)) if ts_v else None,
            "std_ttd_s": float(np.std(ts_v)) if ts_v else None,
            "p95_ttd_s": float(np.percentile(ts_v, 95)) if ts_v else None,
            "max_ttd_s": float(np.max(ts_v)) if ts_v else None,
            "med_ev_det_ms": float(np.median(ev_v)) if ev_v else None,
            "p95_ev_det_ms": float(np.percentile(ev_v, 95)) if ev_v else None,
            "max_ev_det_ms": float(np.max(ev_v)) if ev_v else None,
            "med_ep_det_m": float(np.median(ep_v)) if ep_v else None,
            "p95_ep_det_m": float(np.percentile(ep_v, 95)) if ep_v else None,
            "max_ep_det_m": float(np.max(ep_v)) if ep_v else None,
        }
        if key == "Step spoofing":
            ol_dv = [e["step_ol_dv_ms"] for e in sub if e["step_ol_dv_ms"] is not None]
            ol_dp = [e["step_ol_dp_m"] for e in sub if e["step_ol_dp_m"] is not None]
            entry["step_open_loop_ref"] = {
                "horizon_note": "Short (~0.2 s) horizon where open-loop INS drift is < 0.01 m",
                "med_dv_ms": float(np.median(ol_dv)) if ol_dv else None,
                "p95_dv_ms": float(np.percentile(ol_dv, 95)) if ol_dv else None,
                "max_dv_ms": float(np.max(ol_dv)) if ol_dv else None,
                "med_dp_m": float(np.median(ol_dp)) if ol_dp else None,
                "p95_dp_m": float(np.percentile(ol_dp, 95)) if ol_dp else None,
                "max_dp_m": float(np.max(ol_dp)) if ol_dp else None,
            }
        summary[key] = entry
    assert sum(summary[s]["events"] for s in ev_main.TABLE3_STRATA) == len(ev_list)
    return summary


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = np.load(os.path.join(BASE_DIR, "scaler_params_60frame.npz"))
    mean, std = sc["mean"][:, None], sc["std"][:, None]
    mean3, std3 = sc["mean"].reshape(1, -1, 1), sc["std"].reshape(1, -1, 1)

    dataset_dir = os.path.join(BASE_DIR, "datasets_60frame")
    raw_dir = os.path.join(BASE_DIR, "raw_datasets")
    test_files = [f for f in sorted(glob.glob(os.path.join(dataset_dir, "dataset_chunk_*.npz"))) if ev_main.parse_chunk_id(f) >= 101]
    raw_map = {ev_main.parse_chunk_id(rf): rf for rf in glob.glob(os.path.join(raw_dir, "raw_flight_chunk_*.npz")) if ev_main.parse_chunk_id(rf) >= 101}

    tot_raw_frames = sum(len(np.load(raw_map[ev_main.parse_chunk_id(f)])["raw_data"]) for f in test_files)

    # 1. Canonical Seed 42 detailed audit (1-Branch default)
    w42 = os.path.join(BASE_DIR, "models", "spoofing_detector_60frame_weights.pth")
    m42 = SingleStreamGMPDetector(in_channels=16, seq_len=60, num_classes=3).to(device)
    m42.load_state_dict(torch.load(w42, map_location=device, weights_only=True))
    m42.eval()

    json_path = os.path.join(OUT_DIR, "phase1_audit.json")
    existing_audit = {}
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as jf:
            existing_audit = json.load(jf)
    preserved_task1_keys = ["nominal_roll_audit", "sortie121_sensitivity", "c13_c14_neutralized", "turn_masked_attacks"]
    has_all_preserved = all(k in existing_audit for k in preserved_task1_keys)

    all_events = []
    tot_clean = 0
    tot_fa_42 = 0
    sortie125_info = {}
    sortie120_info = {}
    for f in test_files:
        cid = ev_main.parse_chunk_id(f)
        out = run_detailed_sortie_eval(m42, f, raw_map[cid], mean, std, device)
        all_events.extend(out["events"])
        tot_clean += out["clean_frames"]
        tot_fa_42 += out["fa_frames"]

        if cid == 125:
            w_atk = 3054
            w0, w1 = w_atk - 100, w_atk + 400
            ev_sub = out["ev_true"][w0:w1]
            kg_sub = out["k_gate_trace"][w0:w1]
            yf_sub = out["y_frame"][w0:w1]
            al_sub = out["alarm_states"][w0:w1]

            sub_al_idx = np.where(al_sub[100:] > 0)[0]
            t_latch = float(5.0 + (sub_al_idx[0] + 1) * 0.05) if len(sub_al_idx) > 0 else None
            obs_cross_idx = np.where(ev_sub[100:] >= 0.45)[0]
            t_obs_cross = float(5.0 + obs_cross_idx[0] * 0.05) if len(obs_cross_idx) > 0 else None
            yf_drop = np.where((yf_sub[1:] == 0) & (yf_sub[:-1] > 0))[0]
            t_atk_end = float((yf_drop[0] + 1) * 0.05) if len(yf_drop) > 0 else None
            sortie125_info = {
                "w_atk": w_atk,
                "t_atk_rel_s": 5.0,
                "t_latch_rel_s": t_latch,
                "ttd_s": float(t_latch - 5.0) if t_latch else None,
                "t_atk_end_rel_s": t_atk_end,
                "t_observer_cross_045_rel_s": t_obs_cross,
                "ev_max_before_latch": float(np.max(ev_sub[100:100 + sub_al_idx[0] + 1])) if len(sub_al_idx) > 0 else None,
                "ev_max_overall_window": float(np.max(ev_sub)),
                "k_gate_min": float(np.min(kg_sub)),
                "k_gate_median": float(np.median(kg_sub)),
                "k_gate_mean": float(np.mean(kg_sub)),
                "k_gate_max": float(np.max(kg_sub)),
                "k_gate_at_latch": float(kg_sub[100 + sub_al_idx[0]]) if len(sub_al_idx) > 0 else None,
            }

        if cid == 120:
            w_atk = 4633
            w0, w1 = w_atk - 240, w_atk + 120
            kg_sub = out["k_gate_trace"][w0:w1]
            step_gate_sub = np.maximum(0.10, kg_sub)
            al_sub = out["alarm_states"][w0:w1]
            sub_al_idx = np.where(al_sub[240:] > 0)[0]
            t_latch = float(12.0 + (sub_al_idx[0] + 1) * 0.05) if len(sub_al_idx) > 0 else None
            sortie120_info = {
                "w_atk": w_atk,
                "t_atk_rel_s": 12.0,
                "t_latch_rel_s": t_latch,
                "ttd_s": float(t_latch - 12.0) if t_latch else None,
                "turn_phase_fp_windows": int(np.sum(al_sub[:240])),
                "step_gate_min": float(np.min(step_gate_sub)),
                "step_gate_max": float(np.max(step_gate_sub)),
                "step_gate_at_latch": float(step_gate_sub[240 + sub_al_idx[0]]) if len(sub_al_idx) > 0 else None,
            }

    csv_path = os.path.join(OUT_DIR, "table3_events.csv")
    fieldnames = list(all_events[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_events)

    table3_summary = summarize_table3_events(all_events)
    assert sum(table3_summary[s]["events"] for s in ev_main.TABLE3_STRATA) == 95

    ev1 = [e for e in all_events if e["event_index_in_sortie"] == 1]
    ev_subseq = [e for e in all_events if e["event_index_in_sortie"] >= 2]
    multi_event_state = {
        "n_event1": len(ev1),
        "n_subsequent": len(ev_subseq),
        "b_res_pre_event1_mean_max": [float(np.mean([e["b_res_norm_pre_ms2"] for e in ev1])), float(np.max([e["b_res_norm_pre_ms2"] for e in ev1]))],
        "b_res_pre_subseq_mean_max": [float(np.mean([e["b_res_norm_pre_ms2"] for e in ev_subseq])), float(np.max([e["b_res_norm_pre_ms2"] for e in ev_subseq]))],
        "tau_l_pre_event1_mean": float(np.mean([e["tau_l_pre_ms"] for e in ev1])),
        "tau_l_pre_subseq_mean": float(np.mean([e["tau_l_pre_ms"] for e in ev_subseq])),
        "k_gate_pre_event1_mean": float(np.mean([e["k_gate_pre"] for e in ev1])),
        "k_gate_pre_subseq_mean": float(np.mean([e["k_gate_pre"] for e in ev_subseq])),
    }

    # 2. Operational FAR Denominator + 5-seed Sortie 121, Turn-Masked, and c13/c14 Neutralization
    total_flight_hours = tot_raw_frames * 0.05 / 3600.0
    clean_cruise_hours = tot_clean * 0.05 / 3600.0

    seeds = [42, 43, 44, 45, 46]
    full_ckpts = [os.path.join(BASE_DIR, "models", "spoofing_detector_60frame_weights.pth")] + [
        os.path.join(BASE_DIR, "models", "multiseed", f"full_seed{s}.pth") for s in seeds[1:]
    ]

    live_root = os.path.join(BASE_DIR, "IEEEDataport", "UAVAttackData", "Live GPS Spoofing and Jamming")
    X_sp, yf_sp, t_sp, onset_sec = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "GPS Spoofing"))
    X_bn, yf_bn, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "Benign Flight"), spoof_onset_sec=None)

    phys_bn_clean_frames = int(len(yf_bn) - 140)
    phys_bn_clean_hours = phys_bn_clean_frames * 0.05 / 3600.0
    phys_comb_clean_frames = int((len(yf_sp) - 140 - int(np.sum(yf_sp > 0))) + phys_bn_clean_frames)
    phys_comb_clean_hours = phys_comb_clean_frames * 0.05 / 3600.0

    seed_far_rows = []
    table3_per_seed = []
    holybro_s500_fig5_verification = {}
    s121_per_seed = []
    turn_per_seed = []
    c13_c14_per_seed = []

    for sd, cp in zip(seeds, full_ckpts):
        m = SingleStreamGMPDetector(in_channels=16, seq_len=60, num_classes=3).to(device)
        m.load_state_dict(torch.load(cp, map_location=device, weights_only=True))
        m.eval()

        sim_fa, sim_cl, sim_ep, sim_durs, sd_events = 0, 0, 0, [], []
        for f in test_files:
            cid = ev_main.parse_chunk_id(f)
            r = run_detailed_sortie_eval(m, f, raw_map[cid], mean, std, device, neutralize_c13_c14=False)
            sim_fa += r["fa_frames"]
            sim_cl += r["clean_frames"]
            sim_ep += r["fa_episodes"]
            sd_events.extend(r["events"])
            # extract episode durations from alarm_states cleanly
            r_std = ev_main.evaluate_flight(m, f, mean, std, device=device, ramp_mode="branch3_only")
            sim_durs.extend(r_std["fa_ep_durations"])

        table3_per_seed.append({"seed": sd, "summary": summarize_table3_events(sd_events)})

        rsp = hw_eval.evaluate_physical_flight(m, X_sp, yf_sp, mean3, std3, device=device, ramp_mode="branch3_only")
        rbn = hw_eval.evaluate_physical_flight(m, X_bn, yf_bn, mean3, std3, device=device, ramp_mode="branch3_only")
        bn_ep = int(np.sum(np.diff((rbn["alarm_states"] & (np.arange(len(yf_bn)) >= 140)).astype(int), prepend=0) == 1))
        sp_clean = (yf_sp == 0) & (np.arange(len(yf_sp)) >= 140)
        sp_ep = int(np.sum(np.diff((rsp["alarm_states"] & sp_clean).astype(int), prepend=0) == 1))

        if sd == 42:
            al_indices = np.where(rsp["alarm_states"])[0]
            first_al = int(al_indices[0]) if len(al_indices) > 0 else None
            holybro_s500_fig5_verification = {
                "seed": 42,
                "ramp_mode": "branch3_only",
                "onset_sec": float(onset_sec),
                "t_latch_s": float(t_sp[first_al]) if first_al is not None else None,
                "ttd_s": float(rsp["ttd"]) if rsp["ttd"] is not None else None,
                "pre_attack_fp_win": int(rsp["fa_frames"]),
                "pre_attack_clean_win": int(rsp["clean_frames"]),
            }

        seed_far_rows.append({
            "seed": sd,
            "sim_fa_windows": sim_fa,
            "sim_clean_windows": sim_cl,
            "sim_far_pct": sim_fa / sim_cl * 100.0,
            "sim_fa_episodes": sim_ep,
            "sim_ep_per_total_flight_h": sim_ep / total_flight_hours,
            "sim_ep_per_clean_cruise_h": sim_ep / clean_cruise_hours,
            "sim_ep_med_dur_s": float(np.median(sim_durs)) if sim_durs else 0.0,
            "sim_ep_mean_dur_s": float(np.mean(sim_durs)) if sim_durs else 0.0,
            "phys_sp_pre_fa_win": rsp["fa_frames"],
            "phys_sp_pre_ep": sp_ep,
            "phys_bn_fa_win": rbn["fa_frames"],
            "phys_bn_ep": bn_ep,
            "phys_bn_ep_per_clean_h": bn_ep / phys_bn_clean_hours,
            "phys_comb_far_pct": (rsp["fa_frames"] + rbn["fa_frames"]) / (rsp["clean_frames"] + rbn["clean_frames"]) * 100.0,
            "phys_comb_ep_per_clean_h": (sp_ep + bn_ep) / phys_comb_clean_hours,
            "phys_ttd_s": rsp["ttd"],
        })

        if not has_all_preserved:
            # Sortie 121 sensitivity for this seed
            ev_all_95 = summarize_event_subset(sd_events)
            ev_no_121_1 = summarize_event_subset([e for e in sd_events if not (e["sortie_id"] == 121 and e["event_index_in_sortie"] == 1)])
            s121_per_seed.append({"seed": sd, "all_95": ev_all_95, "excl_s121_e1": ev_no_121_1})

            # Turn-masked vs level-cruise for this seed
            tm_ev = summarize_event_subset([e for e in sd_events if e["turn_masked"]])
            lc_ev = summarize_event_subset([e for e in sd_events if not e["turn_masked"]])
            turn_per_seed.append({"seed": sd, "turn_masked": tm_ev, "level_cruise": lc_ev})

            # c13, c14 neutralization for this seed
            n_fa, n_cl, n_ep, n_ic, n_at, n_ttds = 0, 0, 0, 0, 0, []
            for f in test_files:
                rn = ev_main.evaluate_flight(m, f, mean, std, device=device, ramp_mode="branch3_only", neutralize_c13_c14=True)
                n_fa += rn["fa_frames"]; n_cl += rn["clean_frames"]; n_ep += rn["fa_episodes"]
                n_at += len(rn["events"])
                for e in rn["events"]:
                    if e["intercepted"]:
                        n_ic += 1
                        n_ttds.append(e["ttd"])
            rsp_n = hw_eval.evaluate_physical_flight(m, X_sp, yf_sp, mean3, std3, device=device, ramp_mode="branch3_only", neutralize_c13_c14=True)
            rbn_n = hw_eval.evaluate_physical_flight(m, X_bn, yf_bn, mean3, std3, device=device, ramp_mode="branch3_only", neutralize_c13_c14=True)
            bn_ep_n = int(np.sum(np.diff((rbn_n["alarm_states"] & (np.arange(len(yf_bn)) >= 140)).astype(int), prepend=0) == 1))
            sp_ep_n = int(np.sum(np.diff((rsp_n["alarm_states"] & sp_clean).astype(int), prepend=0) == 1))
            c13_c14_per_seed.append({
                "seed": sd,
                "sim": {
                    "detected": int(n_ic), "total_attacks": int(n_at), "recall_pct": n_ic / n_at * 100.0,
                    "fp_windows": int(n_fa), "clean_windows": int(n_cl), "far_pct": n_fa / n_cl * 100.0,
                    "fa_episodes": int(n_ep), "mean_ttd_s": float(np.mean(n_ttds)), "med_ttd_s": float(np.median(n_ttds)),
                },
                "phys": {
                    "pre_attack_fp_win": int(rsp_n["fa_frames"]),
                    "benign_fp_win": int(rbn_n["fa_frames"]),
                    "combined_fp_win": int(rsp_n["fa_frames"] + rbn_n["fa_frames"]),
                    "combined_far_pct": (rsp_n["fa_frames"] + rbn_n["fa_frames"]) / (rsp_n["clean_frames"] + rbn_n["clean_frames"]) * 100.0,
                    "total_ep": sp_ep_n + bn_ep_n,
                    "live_detected": bool(rsp_n["intercepted"]),
                    "live_ttd_s": float(rsp_n["ttd"]) if rsp_n["ttd"] is not None else None,
                },
            })

    far_summary = {
        "ramp_mode": "branch3_only",
        "sim_total_raw_frames": int(tot_raw_frames),
        "sim_total_flight_hours": total_flight_hours,
        "sim_clean_cruise_windows": int(tot_clean),
        "sim_clean_cruise_hours": clean_cruise_hours,
        "phys_sp_pre_clean_windows": int(np.sum((yf_sp == 0) & (np.arange(len(yf_sp)) >= 140))),
        "phys_bn_clean_windows": phys_bn_clean_frames,
        "phys_bn_clean_seconds": phys_bn_clean_frames * 0.05,
        "phys_bn_clean_hours": phys_bn_clean_hours,
        "phys_comb_clean_windows": phys_comb_clean_frames,
        "phys_comb_clean_hours": phys_comb_clean_hours,
        "per_seed": seed_far_rows,
        "five_seed_mean_std": {
            "sim_fa_windows": [float(np.mean([r["sim_fa_windows"] for r in seed_far_rows])), float(np.std([r["sim_fa_windows"] for r in seed_far_rows]))],
            "sim_far_pct": [float(np.mean([r["sim_far_pct"] for r in seed_far_rows])), float(np.std([r["sim_far_pct"] for r in seed_far_rows]))],
            "sim_fa_episodes": [float(np.mean([r["sim_fa_episodes"] for r in seed_far_rows])), float(np.std([r["sim_fa_episodes"] for r in seed_far_rows]))],
            "sim_ep_per_clean_cruise_h": [float(np.mean([r["sim_ep_per_clean_cruise_h"] for r in seed_far_rows])), float(np.std([r["sim_ep_per_clean_cruise_h"] for r in seed_far_rows]))],
            "phys_bn_ep": [float(np.mean([r["phys_bn_ep"] for r in seed_far_rows])), float(np.std([r["phys_bn_ep"] for r in seed_far_rows]))],
            "phys_bn_ep_per_clean_h": [float(np.mean([r["phys_bn_ep_per_clean_h"] for r in seed_far_rows])), float(np.std([r["phys_bn_ep_per_clean_h"] for r in seed_far_rows]))],
            "phys_comb_far_pct": [float(np.mean([r["phys_comb_far_pct"] for r in seed_far_rows])), float(np.std([r["phys_comb_far_pct"] for r in seed_far_rows]))],
        },
    }

    def ms_agg(rows, path_keys):
        vals = []
        for r in rows:
            cur = r
            for k in path_keys:
                cur = cur[k]
            vals.append(cur)
        return [float(np.mean(vals)), float(np.std(vals))]

    table3_five_seed_agg = {}
    agg_fields = [
        "events", "detected", "recall_pct",
        "mean_ttd_s", "med_ttd_s", "std_ttd_s", "p95_ttd_s", "max_ttd_s",
        "med_ev_det_ms", "p95_ev_det_ms", "med_ep_det_m", "p95_ep_det_m",
    ]
    for key in ev_main.TABLE3_STRATA + ["Overall"]:
        table3_five_seed_agg[key] = {
            fld: ms_agg(table3_per_seed, ["summary", key, fld])
            for fld in agg_fields
        }
    table3_five_seed_summary = {
        "n_seeds": len(seeds),
        "seeds": seeds,
        "ramp_mode": "branch3_only",
        "five_seed_mean_std": table3_five_seed_agg,
        "per_seed": table3_per_seed,
    }

    ls_med_ttd = table3_summary["Long-slow ramp (>25-60 s)"]["med_ttd_s"]
    ls_p95_ttd = table3_summary["Long-slow ramp (>25-60 s)"]["p95_ttd_s"]
    table3_methodology_notes = {
        "open_loop_drift_removed": True,
        "reason": "Long-horizon (15-35 s) open-loop double-integrated INS drift accumulates ~60 m error even on benign flight; replaced by causal observer innovations ||e_v(t_det)||_2 and ||e_p(t_det)||_2 at alarm confirmation.",
        "stratification_rules": {
            "Short ramp (12-18 s)": "Non-step events with post-calibration effective duration <= 18.0 s (raw injector durations 12.35-18.00 s; Sortie 121 Event 1 truncated to 10.60 s after 7 s calibration).",
            "Medium ramp (>18-25 s)": "Non-step events with 18.0 < duration_s <= 25.0 s.",
            "Long-slow ramp (>25-60 s)": "Non-step events with duration_s > 25.0 s excluding two-stage hybrids (includes Sortie 108 Event 3 with 30.0 s duration and max_gnss_jump_m = 4.89 m <= 5.5 m).",
            "Two-stage hybrid (jump > 5.5 m)": "Non-step events with 29.0 <= duration_s <= 31.0 s and max inter-sample GNSS position jump > 5.5 m.",
            "Step spoofing": "Step-labeled attacks (base_type == Step).",
        },
        "step_open_loop_reference_note": "Retained ONLY for Step spoofing (~0.2 s horizon where open-loop INS drift is < 0.01 m).",
        "long_slow_ramp_analytical_upper_bound": {
            "formula": "||Delta p_inj(t_det)||_2 <= 0.5 * alpha_eff * TTD^2",
            "alpha_eff_max_ms2": 0.02,
            "seed42_med_ttd_bound_m": float(0.5 * 0.02 * (ls_med_ttd ** 2)),
            "seed42_p95_ttd_bound_m": float(0.5 * 0.02 * (ls_p95_ttd ** 2)),
        },
    }

    if has_all_preserved:
        nominal_roll_audit = existing_audit["nominal_roll_audit"]
        sortie121_sensitivity = existing_audit["sortie121_sensitivity"]
        c13_c14_neutralized = existing_audit["c13_c14_neutralized"]
        turn_masked_attacks = existing_audit["turn_masked_attacks"]
    else:
        d121 = np.load(os.path.join(dataset_dir, "dataset_chunk_121.npz"))
        s121_e1 = [e for e in all_events if e["sortie_id"] == 121 and e["event_index_in_sortie"] == 1][0]
        sortie121_sensitivity = {
            "event1_metadata": {
                "sortie_id": 121,
                "raw_start_w": s121_e1["raw_start_w"],
                "eff_start_w": s121_e1["start_w"],
                "end_w": s121_e1["end_w"],
                "calib_window_indices": [40, 140],
                "calib_overlap_positive_frames": int(np.sum(d121["y_frame"][40:140] > 0)),
                "regime": s121_e1["regime"],
            },
            "seed42_all_95": s121_per_seed[0]["all_95"],
            "seed42_excl_s121_e1_94": s121_per_seed[0]["excl_s121_e1"],
            "five_seed_all_95": {
                "detected": ms_agg(s121_per_seed, ["all_95", "detected"]),
                "recall_pct": ms_agg(s121_per_seed, ["all_95", "recall_pct"]),
                "mean_ttd_s": ms_agg(s121_per_seed, ["all_95", "mean_ttd_s"]),
                "med_ttd_s": ms_agg(s121_per_seed, ["all_95", "med_ttd_s"]),
            },
            "five_seed_excl_s121_e1_94": {
                "detected": ms_agg(s121_per_seed, ["excl_s121_e1", "detected"]),
                "recall_pct": ms_agg(s121_per_seed, ["excl_s121_e1", "recall_pct"]),
                "mean_ttd_s": ms_agg(s121_per_seed, ["excl_s121_e1", "mean_ttd_s"]),
                "med_ttd_s": ms_agg(s121_per_seed, ["excl_s121_e1", "med_ttd_s"]),
            },
            "per_seed": s121_per_seed,
        }

        c13_c14_neutralized = {
            "description": "Zeroed standardized c13, c14 (North/East GNSS velocity) at inference while preserving packet arrival trigger",
            "ramp_mode": "branch3_only",
            "seed42": c13_c14_per_seed[0],
            "five_seed_summary": {
                "sim_detected": ms_agg(c13_c14_per_seed, ["sim", "detected"]),
                "sim_recall_pct": ms_agg(c13_c14_per_seed, ["sim", "recall_pct"]),
                "sim_fp_windows": ms_agg(c13_c14_per_seed, ["sim", "fp_windows"]),
                "sim_far_pct": ms_agg(c13_c14_per_seed, ["sim", "far_pct"]),
                "sim_fa_episodes": ms_agg(c13_c14_per_seed, ["sim", "fa_episodes"]),
                "sim_mean_ttd_s": ms_agg(c13_c14_per_seed, ["sim", "mean_ttd_s"]),
                "phys_combined_fp_win": ms_agg(c13_c14_per_seed, ["phys", "combined_fp_win"]),
                "phys_combined_far_pct": ms_agg(c13_c14_per_seed, ["phys", "combined_far_pct"]),
                "phys_live_ttd_s": ms_agg(c13_c14_per_seed, ["phys", "live_ttd_s"]),
            },
            "per_seed": c13_c14_per_seed,
        }

        tm_s42_events = [e for e in all_events if e["turn_masked"]]
        turn_masked_attacks = {
            "definition": "max(|roll_deg|) >= 10.0 deg OR max(|omega_z^b|) >= 0.15 rad/s within 20-frame (1.0 s) pre-onset lookback",
            "ramp_mode": "branch3_only",
            "seed42_turn_masked": summarize_event_subset(tm_s42_events),
            "seed42_level_cruise": summarize_event_subset([e for e in all_events if not e["turn_masked"]]),
            "seed42_turn_masked_events": [
                {
                    "sortie_id": e["sortie_id"], "event_index": e["event_index_in_sortie"],
                    "regime": e["regime"], "intercepted": e["intercepted"], "ttd_s": e["ttd_s"],
                    "pre_onset_max_roll_deg": e["pre_onset_max_roll_deg"], "pre_onset_max_wz_rads": e["pre_onset_max_wz_rads"],
                }
                for e in tm_s42_events
            ],
            "five_seed_summary": {
                "turn_masked_detected": ms_agg(turn_per_seed, ["turn_masked", "detected"]),
                "turn_masked_recall_pct": ms_agg(turn_per_seed, ["turn_masked", "recall_pct"]),
                "turn_masked_mean_ttd_s": ms_agg(turn_per_seed, ["turn_masked", "mean_ttd_s"]),
                "level_cruise_detected": ms_agg(turn_per_seed, ["level_cruise", "detected"]),
                "level_cruise_recall_pct": ms_agg(turn_per_seed, ["level_cruise", "recall_pct"]),
                "level_cruise_mean_ttd_s": ms_agg(turn_per_seed, ["level_cruise", "mean_ttd_s"]),
            },
            "per_seed": turn_per_seed,
        }

        nominal_roll_audit = compute_nominal_roll_audit(raw_dir)

    audit = {
        "default_ramp_mode": "branch3_only",
        "table3_summary": table3_summary,
        "table3_five_seed_summary": table3_five_seed_summary,
        "table3_methodology_notes": table3_methodology_notes,
        "sortie125_fig3_verification": sortie125_info,
        "sortie120_fig4_verification": sortie120_info,
        "holybro_s500_fig5_verification": holybro_s500_fig5_verification,
        "multi_event_state_diagnostic": multi_event_state,
        "operational_far_audit": far_summary,
        "nominal_roll_audit": nominal_roll_audit,
        "sortie121_sensitivity": sortie121_sensitivity,
        "c13_c14_neutralized": c13_c14_neutralized,
        "turn_masked_attacks": turn_masked_attacks,
    }
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(audit, jf, indent=2)

    print("=== TABLE III SUMMARY (Seed 42, 1-Branch Default) ===")
    for k, v in table3_summary.items():
        print(f"{k:<32} | ev={v['events']:2d} det={v['detected']:2d} | TTD mean={v['mean_ttd_s']:.3f} med={v['med_ttd_s']:.3f} p95={v['p95_ttd_s']:.2f} max={v['max_ttd_s']:.2f} | "
              f"ev_det med/p95={v['med_ev_det_ms']:.2f}/{v['p95_ev_det_ms']:.2f} | ep_det med/p95={v['med_ep_det_m']:.2f}/{v['p95_ep_det_m']:.2f}")
    print(f"\n=== NOMINAL ROLL AUDIT === max_nom_roll={nominal_roll_audit['max_nominal_roll_deg']:.4f} deg ({nominal_roll_audit['max_nominal_roll_sortie']})")
    print(f"=== SORTIE 121 SENSITIVITY === Seed42 all95={sortie121_sensitivity['seed42_all_95']['detected']}/95 ({sortie121_sensitivity['seed42_all_95']['recall_pct']:.2f}%), excl={sortie121_sensitivity['seed42_excl_s121_e1_94']['detected']}/94 ({sortie121_sensitivity['seed42_excl_s121_e1_94']['recall_pct']:.2f}%)")
    print(f"=== c13/c14 NEUTRALIZED === Seed42 Rec={c13_c14_per_seed[0]['sim']['detected']}/95 FAR={c13_c14_per_seed[0]['sim']['far_pct']:.4f}% | 5-seed FAR={c13_c14_neutralized['five_seed_summary']['sim_far_pct'][0]:.4f}%" if c13_c14_per_seed else f"=== c13/c14 NEUTRALIZED (preserved) === Seed42 Rec={c13_c14_neutralized['seed42']['sim']['detected']}/95 FAR={c13_c14_neutralized['seed42']['sim']['far_pct']:.4f}% | 5-seed FAR={c13_c14_neutralized['five_seed_summary']['sim_far_pct'][0]:.4f}%")
    print(f"=== TURN-MASKED ATTACKS === Seed42 {turn_masked_attacks['seed42_turn_masked']['detected']}/{turn_masked_attacks['seed42_turn_masked']['events']} (mean TTD={turn_masked_attacks['seed42_turn_masked']['mean_ttd_s']:.3f}s)")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
