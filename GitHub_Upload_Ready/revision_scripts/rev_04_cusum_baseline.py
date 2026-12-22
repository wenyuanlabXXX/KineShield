"""
Phase 2B Analytical Sequential Baseline: Strictly Causal One-Sided Page's CUSUM (rev_04_cusum_baseline.py)
Evaluates causal MAD-standardized packet-rate Page's CUSUM strictly at GNSS packet update epochs
(eliminating 20 Hz ZOH repeated accumulation) on:
  (a) Causal observer velocity innovation ||e_v||_2
  (b) Kinematic consistency residual r_kin (and bounded c15 = tanh(r_kin / 0.8))
Compares untrimmed MAD vs Q75-trimmed MAD on calibration window t in [4.95, 9.90] s (indices 40..139),
and searches an expanded (k_ref, h) grid strictly on Validation Sorties 081-100 so low_far_op
genuinely satisfies Val FAR <= 0.50% at a strictly interior (non-boundary) point.
"""

import os
import sys
import json
import glob
import importlib
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

ev_main = importlib.import_module("03_eval_main")
bs_eval = importlib.import_module("05_baseline_eval")
hw_eval = importlib.import_module("06_real_hardware_eval")

OUT_DIR = os.path.join(BASE_DIR, "results", "revision_audit")
os.makedirs(OUT_DIR, exist_ok=True)


def extract_new_pkt_mask(X_raw):
    N = len(X_raw)
    new_pkt = np.zeros(N, dtype=bool)
    new_pkt[0] = True
    if N > 1:
        new_pkt[1:] = (
            (np.abs(X_raw[1:, 0, -1] - X_raw[:-1, 0, -1]) > 1e-7) |
            (np.abs(X_raw[1:, 13, -1] - X_raw[:-1, 13, -1]) > 1e-7) |
            (np.abs(X_raw[1:, 14, -1] - X_raw[:-1, 14, -1]) > 1e-7)
        )
    return new_pkt


def compute_calib_stats(signal, new_pkt, calib_mode="untrimmed_mad", calib_start=40, calib_end=140):
    cal_seg = signal[calib_start:calib_end]
    pkt_cal = signal[calib_start:calib_end][new_pkt[calib_start:calib_end]]
    src = pkt_cal if len(pkt_cal) >= 5 else cal_seg
    if calib_mode == "q75_mad":
        q75 = np.percentile(cal_seg, 75)
        return ev_main.compute_initial_baseline(cal_seg[cal_seg <= q75])
    elif calib_mode == "untrimmed_mad":
        return ev_main.compute_initial_baseline(src)
    raise ValueError(f"Unknown calib_mode: {calib_mode}")


def run_cusum_trace(signal, new_pkt, k_ref, h, calib_mode="untrimmed_mad",
                    unbounded=False, calib_start=40, calib_end=140):
    """
    Strictly causal packet-rate upper one-sided Page's CUSUM:
      - Calibrated on [40:140] (t in [4.95, 9.90] s)
      - S_k updated ONLY on GNSS packet arrival epochs (eliminates 20 Hz ZOH accumulation)
      - Alarm state held between GNSS packets.
    """
    N = len(signal)
    mu0, sig0 = compute_calib_stats(signal, new_pkt, calib_mode=calib_mode, calib_start=calib_start, calib_end=calib_end)
    z = (signal - mu0) / sig0

    alarm_states = np.zeros(N, dtype=bool)
    S = 0.0
    cap = None if unbounded else (1.25 * h)
    for i in range(calib_end, N):
        if new_pkt[i]:
            S = max(0.0, S + float(z[i]) - k_ref)
            if cap is not None and S > cap:
                S = cap
        alarm_states[i] = (S >= h)
    return alarm_states


def extract_signal(X_raw, kind):
    if kind == "ev":
        return np.abs(np.arctanh(np.clip(X_raw[:, 0, -1], -0.999, 0.999)) * 1.5)
    elif kind == "rkin":
        return np.abs(np.arctanh(np.clip(X_raw[:, 15, -1], -0.999999, 0.999999)) * 0.8)
    elif kind == "c15":
        return X_raw[:, 15, -1].astype(np.float64)
    raise ValueError(kind)


def eval_dataset_cusum(files_data, k_ref, h, calib_mode="untrimmed_mad", unbounded=False):
    fa_s, cl_s, ep_s, ic_s, at_s, ttds = 0, 0, 0, 0, 0, []
    for sig, new_pkt, y_raw, y_frame in files_data:
        al = run_cusum_trace(sig, new_pkt, k_ref, h, calib_mode=calib_mode, unbounded=unbounded)
        fa, cl, ep, ic, at, ts_l = bs_eval.eval_alarm_trace(al, y_raw, y_frame)
        fa_s += fa
        cl_s += cl
        ep_s += ep
        ic_s += ic
        at_s += at
        ttds.extend(ts_l)
    far_pct = fa_s / cl_s * 100.0
    rec_pct = ic_s / at_s * 100.0
    prec_ep = ic_s / max(1, ic_s + ep_s)
    rec_frac = ic_s / max(1, at_s)
    event_f1 = 2.0 * prec_ep * rec_frac / max(1e-9, prec_ep + rec_frac)
    return {
        "far_pct": far_pct,
        "fp_windows": int(fa_s),
        "clean_windows": int(cl_s),
        "fa_episodes": int(ep_s),
        "detected": int(ic_s),
        "total_attacks": int(at_s),
        "recall_pct": rec_pct,
        "event_f1": event_f1,
        "mean_ttd_s": float(np.mean(ttds)) if ttds else None,
        "med_ttd_s": float(np.median(ttds)) if ttds else None,
    }


def eval_physical_cusum(sig_sp, pkt_sp, yf_sp, sig_bn, pkt_bn, yf_bn, k_ref, h,
                        calib_mode="untrimmed_mad", unbounded=False):
    calib = 140
    al_sp = run_cusum_trace(sig_sp, pkt_sp, k_ref, h, calib_mode=calib_mode, unbounded=unbounded)
    al_bn = run_cusum_trace(sig_bn, pkt_bn, k_ref, h, calib_mode=calib_mode, unbounded=unbounded)

    cl_sp = (yf_sp == 0)
    cl_sp[:calib] = False
    cl_bn = np.ones(len(yf_bn), dtype=bool)
    cl_bn[:calib] = False

    fa_sp = int(np.sum(al_sp & cl_sp))
    n_sp = int(np.sum(cl_sp))
    fa_bn = int(np.sum(al_bn & cl_bn))
    n_bn = int(np.sum(cl_bn))
    ep_bn = int(np.sum(np.diff((al_bn & cl_bn).astype(int), prepend=0) == 1))
    ep_sp = int(np.sum(np.diff((al_sp & cl_sp).astype(int), prepend=0) == 1))

    s0 = int(np.where(yf_sp > 0)[0][0])
    sub = np.where(al_sp[s0:])[0]
    ttd = float((sub[0] + 1) * 0.05) if len(sub) > 0 else None

    return {
        "pre_attack_far_pct": fa_sp / n_sp * 100.0,
        "pre_attack_fp_win": fa_sp,
        "benign_far_pct": fa_bn / n_bn * 100.0,
        "benign_fp_win": fa_bn,
        "benign_ep": ep_bn,
        "combined_far_pct": (fa_sp + fa_bn) / (n_sp + n_bn) * 100.0,
        "combined_fp_win": fa_sp + fa_bn,
        "pre_ep": ep_sp,
        "live_detected": ttd is not None,
        "live_ttd_s": ttd,
    }


def search_cusum_regime(val_data, test_data, phys_pair, yf_sp, yf_bn, k_grid, h_grid,
                        calib_mode="untrimmed_mad", unbounded=False):
    sig_sp, pkt_sp, sig_bn, pkt_bn = phys_pair
    grid_rows = []
    for k_ref in k_grid:
        for h in h_grid:
            vr = eval_dataset_cusum(val_data, k_ref, h, calib_mode=calib_mode, unbounded=unbounded)
            grid_rows.append({"k_ref": k_ref, "h": h, "val": vr})

    def is_interior(r):
        return (min(k_grid) < r["k_ref"] < max(k_grid)) and (min(h_grid) < r["h"] < max(h_grid))

    low_far = [r for r in grid_rows if r["val"]["far_pct"] <= 0.50]
    low_far_int = [r for r in low_far if is_interior(r)]
    if low_far_int:
        best_low_far = max(low_far_int, key=lambda r: (r["val"]["recall_pct"], r["val"]["event_f1"], -r["val"]["far_pct"]))
    elif low_far:
        best_low_far = max(low_far, key=lambda r: (r["val"]["recall_pct"], r["val"]["event_f1"], -r["val"]["far_pct"]))
    else:
        best_low_far = min(grid_rows, key=lambda r: (r["val"]["far_pct"], -r["val"]["recall_pct"]))

    med_far = [r for r in grid_rows if r["val"]["far_pct"] <= 2.50]
    med_far_int = [r for r in med_far if is_interior(r)]
    if med_far_int:
        best_med_far = max(med_far_int, key=lambda r: (r["val"]["recall_pct"], r["val"]["event_f1"], -r["val"]["far_pct"]))
    elif med_far:
        best_med_far = max(med_far, key=lambda r: (r["val"]["recall_pct"], r["val"]["event_f1"], -r["val"]["far_pct"]))
    else:
        best_med_far = best_low_far

    best_f1_candidates = [r for r in grid_rows if is_interior(r)] or grid_rows
    best_f1 = max(best_f1_candidates, key=lambda r: (r["val"]["event_f1"], r["val"]["recall_pct"], -r["val"]["far_pct"]))

    out_kind = {}
    for tag, chosen in [("low_far_op", best_low_far), ("matched_2p5_op", best_med_far), ("best_f1_op", best_f1)]:
        kr, hh = chosen["k_ref"], chosen["h"]
        tr = eval_dataset_cusum(test_data, kr, hh, calib_mode=calib_mode, unbounded=unbounded)
        pr = eval_physical_cusum(sig_sp, pkt_sp, yf_sp, sig_bn, pkt_bn, yf_bn, kr, hh,
                                 calib_mode=calib_mode, unbounded=unbounded)
        out_kind[tag] = {
            "k_ref": kr,
            "h": hh,
            "interior_point": bool(is_interior(chosen)),
            "calib_mode": calib_mode,
            "unbounded": unbounded,
            "val": chosen["val"],
            "blind_test": tr,
            "physical_dataport": pr,
        }
    return out_kind


def main():
    out_json = os.path.join(OUT_DIR, "cusum_baseline.json")
    prior_legacy = None
    if os.path.exists(out_json):
        try:
            old_data = json.load(open(out_json, "r", encoding="utf-8"))
            if "legacy_20hz_zoh_trace" in old_data:
                prior_legacy = old_data["legacy_20hz_zoh_trace"]
            elif "ev" in old_data and "low_far_op" in old_data["ev"]:
                prior_legacy = {
                    "note": "Prior 20 Hz ZOH repeated-accumulation bounded (1.25*h) CUSUM trace (Q75 MAD)",
                    "ev": old_data.get("ev"),
                    "rkin": old_data.get("rkin"),
                    "c15": old_data.get("c15"),
                }
        except Exception:
            prior_legacy = None

    dataset_dir = os.path.join(BASE_DIR, "datasets_60frame")
    all_files = sorted(glob.glob(os.path.join(dataset_dir, "dataset_chunk_*.npz")))
    val_files = [f for f in all_files if 81 <= ev_main.parse_chunk_id(f) <= 100]
    test_files = [f for f in all_files if ev_main.parse_chunk_id(f) >= 101]

    live_root = os.path.join(BASE_DIR, "IEEEDataport", "UAVAttackData", "Live GPS Spoofing and Jamming")
    X_sp, yf_sp, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "GPS Spoofing"))
    X_bn, yf_bn, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "Benign Flight"), spoof_onset_sec=None)

    # Expanded search grid so every operating point sits strictly inside the interior
    k_grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 30.0, 50.0]
    h_grid = [1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 18.0, 25.0, 35.0, 50.0, 75.0, 100.0, 150.0, 220.0, 320.0, 500.0, 800.0, 1200.0, 2000.0]

    val_cache = {k: [] for k in ["ev", "rkin", "c15"]}
    test_cache = {k: [] for k in ["ev", "rkin", "c15"]}
    for cache, flist in [(val_cache, val_files), (test_cache, test_files)]:
        for f in flist:
            d = np.load(f)
            X, y, yf = d["X"], d["y"], d["y_frame"]
            pkt = extract_new_pkt_mask(X)
            for kind in ["ev", "rkin", "c15"]:
                cache[kind].append((extract_signal(X, kind), pkt, y, yf))

    pkt_sp = extract_new_pkt_mask(X_sp)
    pkt_bn = extract_new_pkt_mask(X_bn)
    phys_sigs = {
        kind: (extract_signal(X_sp, kind), pkt_sp, extract_signal(X_bn, kind), pkt_bn)
        for kind in ["ev", "rkin", "c15"]
    }

    configs = [
        ("packet_rate_untrimmed_mad_unbounded", "untrimmed_mad", True),
        ("packet_rate_q75_mad_unbounded",       "q75_mad",       True),
        ("packet_rate_untrimmed_mad_cap1p25",   "untrimmed_mad", False),
        ("packet_rate_q75_mad_cap1p25",         "q75_mad",       False),
    ]

    cal_comp = {}
    for cfg_name, cmode, unb in configs:
        print("=" * 108)
        print(f"[*] Running Packet-Rate CUSUM: {cfg_name} (calib={cmode}, unbounded={unb})")
        cfg_res = {}
        for kind, label in [("ev", "CUSUM (||e_v||_2)"), ("rkin", "CUSUM (r_kin)"), ("c15", "CUSUM (c15)")]:
            out_kind = search_cusum_regime(
                val_cache[kind], test_cache[kind], phys_sigs[kind], yf_sp, yf_bn,
                k_grid, h_grid, calib_mode=cmode, unbounded=unb
            )
            cfg_res[kind] = out_kind
            for tag in ["low_far_op", "matched_2p5_op", "best_f1_op"]:
                r = out_kind[tag]
                v, tr, pr = r["val"], r["blind_test"], r["physical_dataport"]
                print(f"[{label:<18} | {tag:<14}] (k={r['k_ref']:5.2f}, h={r['h']:6.1f}, int={r['interior_point']}) -> "
                      f"Val Rec={v['recall_pct']:5.2f}% FAR={v['far_pct']:6.4f}% | "
                      f"Test Rec={tr['recall_pct']:5.2f}% ({tr['detected']}/{tr['total_attacks']}) FAR={tr['far_pct']:6.4f}% ({tr['fp_windows']}w, {tr['fa_episodes']}ep) TTD={tr['mean_ttd_s']} | "
                      f"Phys CombFAR={pr['combined_far_pct']:5.2f}% TTD={pr['live_ttd_s']}",
                      flush=True)
        cal_comp[cfg_name] = cfg_res

    # Primary top-level protocol: packet_rate_untrimmed_mad_unbounded (pure packet-rate unbounded Page's CUSUM)
    primary_key = "packet_rate_untrimmed_mad_unbounded"
    primary = cal_comp[primary_key]
    results = {
        "protocol": {
            "primary_key": primary_key,
            "update_rate": "gnss_packet_epochs_only",
            "calibration_window_indices": [40, 140],
            "calibration_window_time_s": [4.95, 9.90],
            "search_grid": {"k_grid": k_grid, "h_grid": h_grid},
        },
        "ev": primary["ev"],
        "rkin": primary["rkin"],
        "c15": primary["c15"],
        "calibration_comparison": cal_comp,
    }
    if prior_legacy is not None:
        results["legacy_20hz_zoh_trace"] = prior_legacy

    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(results, jf, indent=2)
    print(f"[*] Saved: {out_json}", flush=True)


if __name__ == "__main__":
    main()
