"""
Phase 2B Comprehensive 5-Seed Evaluation & Paired Statistical Tests (rev_03_eval_5seed_and_stats.py)
Evaluates across seeds {42, 43, 44, 45, 46} under the default 1-Branch (Branch 3 only) ramp gate
plus 2-frame Step fast-path on Blind-Test Sorties 101-129 AND Real-World Holybro S500 ULogs:
  - Full KineShield (16-ch + APL + MAD + 1-Branch)
  - Full 3-Branch Ref (16-ch + APL + MAD + 3-Branch)
  - 2-Layer GRU + APL + MAD + 1-Branch
  - Dilated Causal TCN + APL + MAD + 1-Branch
  - CNN w/o KCR (15-ch + CE + MAD + 1-Branch)
  - w/o c10-c12 (13-ch + APL + MAD + 1-Branch)
  - Without APL (16-ch + CE + MAD + 1-Branch)
  - Focal Loss (16-ch + Focal gamma=2.0 + MAD + 1-Branch)
  - Without MAD (16-ch + APL + Val-tuned fixed thresholds + 1-Branch)
  - XGB/GBDT (30-dim 1f/15f) and XGB/GBDT + KCR (32-dim 15f) trained at stride=2 for exact parity
Computes both seed-level (n=5) and sortie-level (n=29) two-sided Wilcoxon / paired t-tests.
Outputs:
  results/revision_audit/multiseed_baselines_and_stats.json
  results/revision_audit/multiseed_summary.csv
"""

import os
import sys
import csv
import json
import glob
import importlib
import numpy as np
import torch
import xgboost as xgb
from scipy import stats

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from model import SingleStreamGMPDetector, SingleStreamGRUDetector, SingleStreamTCNDetector

ev_main = importlib.import_module("03_eval_main")
bs_eval = importlib.import_module("05_baseline_eval")
hw_eval = importlib.import_module("06_real_hardware_eval")

OUT_DIR = os.path.join(BASE_DIR, "results", "revision_audit")
os.makedirs(OUT_DIR, exist_ok=True)

KEEP_CH_WO_C10_C12 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14, 15]


def eval_neural_on_all(model, test_files, X_sp, yf_sp, X_bn, yf_bn, mean, std, mean3, std3, device,
                       in_channels=16, use_mad=True, ramp_mode="branch3_only",
                       channel_indices=None, clean_cruise_hours=1.46045833):
    fa_s, cl_s, ep_s, ic_s, at_s, ttds = 0, 0, 0, 0, 0, []
    per_sortie_fa = {}
    for f in test_files:
        cid = ev_main.parse_chunk_id(f)
        r = ev_main.evaluate_flight(
            model, f, mean, std, device=device, in_channels=in_channels,
            use_mad=use_mad, ramp_mode=ramp_mode, channel_indices=channel_indices
        )
        fa_s += r["fa_frames"]
        cl_s += r["clean_frames"]
        ep_s += r["fa_episodes"]
        per_sortie_fa[str(cid)] = int(r["fa_frames"])
        at_s += len(r["events"])
        for e in r["events"]:
            if e["intercepted"]:
                ic_s += 1
                ttds.append(e["ttd"])

    sim_res = {
        "recall_pct": ic_s / at_s * 100.0,
        "detected": int(ic_s),
        "total_attacks": int(at_s),
        "far_pct": fa_s / cl_s * 100.0,
        "fp_windows": int(fa_s),
        "clean_windows": int(cl_s),
        "fa_episodes": int(ep_s),
        "ep_per_clean_h": float(ep_s / clean_cruise_hours),
        "mean_ttd_s": float(np.mean(ttds)) if ttds else None,
        "med_ttd_s": float(np.median(ttds)) if ttds else None,
        "per_sortie_fp": per_sortie_fa,
    }

    rsp = hw_eval.evaluate_physical_flight(
        model, X_sp, yf_sp, mean3, std3, device=device, in_channels=in_channels,
        use_mad=use_mad, ramp_mode=ramp_mode, channel_indices=channel_indices
    )
    rbn = hw_eval.evaluate_physical_flight(
        model, X_bn, yf_bn, mean3, std3, device=device, in_channels=in_channels,
        use_mad=use_mad, ramp_mode=ramp_mode, channel_indices=channel_indices
    )
    bn_ep = int(np.sum(np.diff((rbn["alarm_states"] & (np.arange(len(yf_bn)) >= 140)).astype(int), prepend=0) == 1))
    sp_clean = (yf_sp == 0) & (np.arange(len(yf_sp)) >= 140)
    sp_ep = int(np.sum(np.diff((rsp["alarm_states"] & sp_clean).astype(int), prepend=0) == 1))
    phys_res = {
        "pre_attack_far_pct": rsp["fa_frames"] / rsp["clean_frames"] * 100.0,
        "pre_attack_fp_win": int(rsp["fa_frames"]),
        "pre_attack_ep": sp_ep,
        "benign_far_pct": rbn["fa_frames"] / rbn["clean_frames"] * 100.0,
        "benign_fp_win": int(rbn["fa_frames"]),
        "benign_ep": bn_ep,
        "combined_far_pct": (rsp["fa_frames"] + rbn["fa_frames"]) / (rsp["clean_frames"] + rbn["clean_frames"]) * 100.0,
        "combined_fp_win": int(rsp["fa_frames"] + rbn["fa_frames"]),
        "total_ep": int(sp_ep + bn_ep),
        "live_detected": bool(rsp["intercepted"]),
        "live_ttd_s": float(rsp["ttd"]) if rsp["ttd"] is not None else None,
    }

    return {"sim": sim_res, "phys": phys_res}


def fit_xgb_classifier(train_files, include_kcr, seed, subsample=1.0, colsample=1.0, stride=2):
    xs, ys = [], []
    for f in train_files:
        d = np.load(f)
        x_f = bs_eval.extract_ml_features(d["X"][::stride], include_kcr=include_kcr)
        y_sub = d["y"][::stride]
        valid = (y_sub >= 0)
        xs.append(x_f[valid])
        ys.append((y_sub[valid] > 0).astype(int))
    X_tr = np.concatenate(xs, axis=0)
    y_tr = np.concatenate(ys, axis=0)

    clf = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.08,
        subsample=subsample,
        colsample_bytree=colsample,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=4,
    )
    clf.fit(X_tr, y_tr)
    return clf


def eval_xgb_classifier(clf, test_data, X_sp, yf_sp, X_bn, yf_bn, include_kcr, confirm_len,
                        seed, stride=2, clean_cruise_hours=1.46045833):
    fa_s, cl_s, ep_s, ic_s, at_s, ttds = 0, 0, 0, 0, 0, []
    per_sortie_fa = {}
    for cid, X, y, yf in test_data:
        preds = (clf.predict(bs_eval.extract_ml_features(X, include_kcr=include_kcr)) == 1)
        al = bs_eval.apply_confirmation(preds, confirm_len=confirm_len)
        fa, cl, ep, ic, at, ts_l = bs_eval.eval_alarm_trace(al, y, yf)
        fa_s += fa; cl_s += cl; ep_s += ep; ic_s += ic; at_s += at; ttds.extend(ts_l)
        per_sortie_fa[str(cid)] = int(fa)

    sim_res = {
        "recall_pct": ic_s / at_s * 100.0,
        "detected": int(ic_s),
        "total_attacks": int(at_s),
        "far_pct": fa_s / cl_s * 100.0,
        "fp_windows": int(fa_s),
        "clean_windows": int(cl_s),
        "fa_episodes": int(ep_s),
        "ep_per_clean_h": float(ep_s / clean_cruise_hours),
        "mean_ttd_s": float(np.mean(ttds)) if ttds else None,
        "med_ttd_s": float(np.median(ttds)) if ttds else None,
        "per_sortie_fp": per_sortie_fa,
        "train_stride": int(stride),
    }

    al_sp = bs_eval.apply_confirmation(clf.predict(bs_eval.extract_ml_features(X_sp, include_kcr=include_kcr)) == 1, confirm_len)
    al_bn = bs_eval.apply_confirmation(clf.predict(bs_eval.extract_ml_features(X_bn, include_kcr=include_kcr)) == 1, confirm_len)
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

    phys_res = {
        "pre_attack_far_pct": fa_sp / n_sp * 100.0,
        "pre_attack_fp_win": fa_sp,
        "pre_attack_ep": ep_sp,
        "benign_far_pct": fa_bn / n_bn * 100.0,
        "benign_fp_win": fa_bn,
        "benign_ep": ep_bn,
        "combined_far_pct": (fa_sp + fa_bn) / (n_sp + n_bn) * 100.0,
        "combined_fp_win": fa_sp + fa_bn,
        "total_ep": ep_sp + ep_bn,
        "live_detected": ttd is not None,
        "live_ttd_s": ttd,
    }
    return {"seed": seed, "train_stride": int(stride), "sim": sim_res, "phys": phys_res}


def summarize_runs(runs):
    def agg(section, key):
        vals = [r[section][key] for r in runs if r[section] is not None and r[section][key] is not None]
        if not vals:
            return None
        return [float(np.mean(vals)), float(np.std(vals))]

    out = {
        "n_seeds": len(runs),
        "sim": {k: agg("sim", k) for k in [
            "recall_pct", "detected", "far_pct", "fp_windows", "fa_episodes", "ep_per_clean_h", "mean_ttd_s", "med_ttd_s"
        ]},
    }
    if runs[0]["phys"] is not None:
        out["phys"] = {k: agg("phys", k) for k in [
            "pre_attack_far_pct", "pre_attack_fp_win", "benign_far_pct", "benign_fp_win", "benign_ep",
            "combined_far_pct", "combined_fp_win", "total_ep", "live_ttd_s"
        ]}
        out["phys"]["live_detected_count"] = sum(1 for r in runs if r["phys"]["live_detected"])
    else:
        out["phys"] = None
    return out


def paired_tests(a, b, label_a, label_b):
    a_arr, b_arr = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    diff = a_arr - b_arr
    res = {
        "comparison": f"{label_a} vs {label_b}",
        "n": len(a),
        "mean_diff": float(np.mean(diff)),
        "diffs": diff.tolist(),
    }
    if np.all(diff == 0):
        res["wilcoxon_two_sided_p"] = 1.0
        res["wilcoxon_one_sided_less_p"] = 1.0
        res["ttest_two_sided_p"] = 1.0
    else:
        _, p_w2 = stats.wilcoxon(a_arr, b_arr, alternative="two-sided", zero_method="wilcox")
        _, p_wl = stats.wilcoxon(a_arr, b_arr, alternative="less", zero_method="wilcox")
        _, p_t = stats.ttest_rel(a_arr, b_arr)
        res["wilcoxon_two_sided_p"] = float(p_w2)
        res["wilcoxon_one_sided_less_p"] = float(p_wl)
        res["ttest_two_sided_p"] = float(p_t) if not np.isnan(p_t) else 1.0
    return res


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = np.load(os.path.join(BASE_DIR, "scaler_params_60frame.npz"))
    mean, std = sc["mean"][:, None], sc["std"][:, None]
    mean3, std3 = sc["mean"].reshape(1, -1, 1), sc["std"].reshape(1, -1, 1)

    dataset_dir = os.path.join(BASE_DIR, "datasets_60frame")
    all_files = sorted(glob.glob(os.path.join(dataset_dir, "dataset_chunk_*.npz")))
    train_files = [f for f in all_files if 1 <= ev_main.parse_chunk_id(f) <= 80]
    test_files = [f for f in all_files if ev_main.parse_chunk_id(f) >= 101]
    test_data = [(ev_main.parse_chunk_id(f), np.load(f)["X"], np.load(f)["y"], np.load(f)["y_frame"]) for f in test_files]

    clean_cruise_hours = 105153 * 0.05 / 3600.0

    live_root = os.path.join(BASE_DIR, "IEEEDataport", "UAVAttackData", "Live GPS Spoofing and Jamming")
    X_sp, yf_sp, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "GPS Spoofing"))
    X_bn, yf_bn, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "Benign Flight"), spoof_onset_sec=None)

    seeds = [42, 43, 44, 45, 46]
    model_dir = os.path.join(BASE_DIR, "models")
    ms_dir = os.path.join(model_dir, "multiseed")
    rev_dir = os.path.join(model_dir, "revision_audit")

    full_paths = [os.path.join(model_dir, "spoofing_detector_60frame_weights.pth")] + [os.path.join(ms_dir, f"full_seed{s}.pth") for s in seeds[1:]]
    noapl_paths = [os.path.join(model_dir, "ablation_no_apl_weights.pth")] + [os.path.join(ms_dir, f"noapl_seed{s}.pth") for s in seeds[1:]]
    ch15_paths = [os.path.join(model_dir, "ablation_15ch_no_kcr_weights.pth")] + [os.path.join(ms_dir, f"15ch_seed{s}.pth") for s in seeds[1:]]
    focal_paths = [os.path.join(rev_dir, f"focal_seed{s}.pth") for s in seeds]
    wo_c10_paths = [os.path.join(rev_dir, "wo_c10_c12", f"wo_c10_c12_seed{s}.pth") for s in seeds]
    gru_paths = [os.path.join(model_dir, "baseline_gru_16ch_weights.pth")] + [os.path.join(rev_dir, f"gru_seed{s}.pth") for s in seeds[1:]]
    tcn_paths = [os.path.join(model_dir, "baseline_tcn_16ch_weights.pth")] + [os.path.join(rev_dir, f"tcn_seed{s}.pth") for s in seeds[1:]]

    specs = [
        ("full_kineshield",  SingleStreamGMPDetector, 16, True,  "branch3_only", None, full_paths),
        ("full_3branch_ref", SingleStreamGMPDetector, 16, True,  "full_3branch", None, full_paths),
        ("gru_apl_mad",      SingleStreamGRUDetector, 16, True,  "branch3_only", None, gru_paths),
        ("tcn_apl_mad",      SingleStreamTCNDetector, 16, True,  "branch3_only", None, tcn_paths),
        ("without_kcr_15ch", SingleStreamGMPDetector, 15, True,  "branch3_only", None, ch15_paths),
        ("wo_c10_c12",       SingleStreamGMPDetector, 13, True,  "branch3_only", KEEP_CH_WO_C10_C12, wo_c10_paths),
        ("without_apl",      SingleStreamGMPDetector, 16, True,  "branch3_only", None, noapl_paths),
        ("focal_loss",       SingleStreamGMPDetector, 16, True,  "branch3_only", None, focal_paths),
        ("without_mad",      SingleStreamGMPDetector, 16, False, "branch3_only", None, full_paths),
    ]

    all_models = {}
    for key, cls, in_ch, use_mad, rmode, ch_idx, paths in specs:
        runs = []
        for sd, p in zip(seeds, paths):
            m = cls(in_channels=in_ch, seq_len=60, num_classes=3).to(device)
            m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            m.eval()
            res = eval_neural_on_all(
                m, test_files, X_sp, yf_sp, X_bn, yf_bn, mean, std, mean3, std3,
                device, in_channels=in_ch, use_mad=use_mad, ramp_mode=rmode,
                channel_indices=ch_idx, clean_cruise_hours=clean_cruise_hours
            )
            res["seed"] = sd
            runs.append(res)
        summ = summarize_runs(runs)
        all_models[key] = {"runs": runs, "summary": summ}
        s_sim = summ["sim"]; s_phy = summ["phys"]
        print(f"[{key:<18}] Sim Rec={s_sim['recall_pct'][0]:.2f}+/-{s_sim['recall_pct'][1]:.2f}% "
              f"FAR={s_sim['far_pct'][0]:.4f}+/-{s_sim['far_pct'][1]:.4f}% ({s_sim['fp_windows'][0]:.1f}+/-{s_sim['fp_windows'][1]:.1f}w, {s_sim['fa_episodes'][0]:.1f}+/-{s_sim['fa_episodes'][1]:.1f}ep) "
              f"TTD={s_sim['mean_ttd_s'][0]:.3f}+/-{s_sim['mean_ttd_s'][1]:.3f}s | "
              f"Phys CombFAR={s_phy['combined_far_pct'][0]:.2f}+/-{s_phy['combined_far_pct'][1]:.2f}% TTD={s_phy['live_ttd_s'][0]:.3f}s", flush=True)

    # EKF analytical rows
    ekf_rows = {}
    for mode_k in ["conservative", "sensitive"]:
        fa_s, cl_s, ep_s, ic_s, at_s, ttds = 0, 0, 0, 0, 0, []
        for _, X, y, yf in test_data:
            al = bs_eval.run_ekf_on_tensor(X, mode=mode_k)
            fa, cl, ep, ic, at, ts_l = bs_eval.eval_alarm_trace(al, y, yf)
            fa_s += fa; cl_s += cl; ep_s += ep; ic_s += ic; at_s += at; ttds.extend(ts_l)
        al_sp = bs_eval.run_ekf_on_tensor(X_sp, mode=mode_k)
        al_bn = bs_eval.run_ekf_on_tensor(X_bn, mode=mode_k)
        cl_sp = (yf_sp == 0); cl_sp[:140] = False
        cl_bn = np.ones(len(yf_bn), dtype=bool); cl_bn[:140] = False
        fa_sp = int(np.sum(al_sp & cl_sp)); n_sp = int(np.sum(cl_sp))
        fa_bn = int(np.sum(al_bn & cl_bn)); n_bn = int(np.sum(cl_bn))
        ep_bn = int(np.sum(np.diff((al_bn & cl_bn).astype(int), prepend=0) == 1))
        ep_sp = int(np.sum(np.diff((al_sp & cl_sp).astype(int), prepend=0) == 1))
        s0 = int(np.where(yf_sp > 0)[0][0])
        sub = np.where(al_sp[s0:])[0]
        ekf_rows[f"ekf_{mode_k}"] = {
            "sim": {
                "recall_pct": ic_s / at_s * 100.0, "detected": ic_s, "total_attacks": at_s,
                "far_pct": fa_s / cl_s * 100.0, "fp_windows": fa_s, "fa_episodes": ep_s,
                "ep_per_clean_h": ep_s / clean_cruise_hours,
                "mean_ttd_s": float(np.mean(ttds)), "med_ttd_s": float(np.median(ttds)),
            },
            "phys": {
                "pre_attack_far_pct": fa_sp / n_sp * 100.0, "pre_attack_fp_win": fa_sp, "pre_attack_ep": ep_sp,
                "benign_far_pct": fa_bn / n_bn * 100.0, "benign_fp_win": fa_bn, "benign_ep": ep_bn,
                "combined_far_pct": (fa_sp + fa_bn) / (n_sp + n_bn) * 100.0, "combined_fp_win": fa_sp + fa_bn,
                "total_ep": ep_sp + ep_bn,
                "live_ttd_s": float((sub[0] + 1) * 0.05) if len(sub) > 0 else None,
            },
        }

    # XGBoost at unified stride=2 (exact parity with neural models)
    xgb_stride = 2
    xgb_clf_cache = {}
    xgb_specs = [
        ("xgb_30dim_1f_canon42",      False, 1,  [42],  1.0, 1.0),
        ("xgb_30dim_15f_canon42",     False, 15, [42],  1.0, 1.0),
        ("xgb_32dim_kcr_15f_canon42", True,  15, [42],  1.0, 1.0),
        ("xgb_30dim_1f_5seed",        False, 1,  seeds, 0.8, 0.8),
        ("xgb_30dim_15f_5seed",       False, 15, seeds, 0.8, 0.8),
        ("xgb_32dim_kcr_15f_5seed",   True,  15, seeds, 0.8, 0.8),
    ]
    for key, inc_kcr, conf_len, sd_list, sub_s, col_s in xgb_specs:
        runs = []
        for sd in sd_list:
            ck = (inc_kcr, sd, sub_s, col_s)
            if ck not in xgb_clf_cache:
                xgb_clf_cache[ck] = fit_xgb_classifier(train_files, inc_kcr, sd, sub_s, col_s, stride=xgb_stride)
            r = eval_xgb_classifier(
                xgb_clf_cache[ck], test_data, X_sp, yf_sp, X_bn, yf_bn,
                inc_kcr, conf_len, sd, stride=xgb_stride, clean_cruise_hours=clean_cruise_hours
            )
            runs.append(r)
        summ = summarize_runs(runs)
        summ["train_stride"] = xgb_stride
        all_models[key] = {"runs": runs, "summary": summ}
        s_sim = summ["sim"]; s_phy = summ["phys"]
        print(f"[{key:<26}] (stride={xgb_stride}) Sim Rec={s_sim['recall_pct'][0]:.2f}+/-{s_sim['recall_pct'][1]:.2f}% "
              f"FAR={s_sim['far_pct'][0]:.4f}+/-{s_sim['far_pct'][1]:.4f}% TTD={s_sim['mean_ttd_s'][0]:.3f}s | "
              f"Phys CombFAR={s_phy['combined_far_pct'][0]:.2f}+/-{s_phy['combined_far_pct'][1]:.2f}% TTD={s_phy['live_ttd_s'][0]:.3f}s", flush=True)

    # Paired statistical tests (Seed-level n=5 AND Sortie-level n=29)
    stat_tests = {"seed_level_n5": [], "sortie_level_n29": []}
    full_runs = all_models["full_kineshield"]["runs"]
    sids = sorted(full_runs[0]["sim"]["per_sortie_fp"].keys(), key=int)

    for comp_key, comp_label in [
        ("gru_apl_mad", "2-Layer GRU"),
        ("tcn_apl_mad", "Dilated TCN"),
        ("xgb_32dim_kcr_15f_5seed", "XGBoost + KCR (15f)"),
        ("without_kcr_15ch", "CNN w/o KCR (15-ch)"),
        ("wo_c10_c12", "w/o c10-c12 (13-ch)"),
        ("without_apl", "Without APL (CE)"),
        ("focal_loss", "Focal Loss (gamma=2)"),
        ("without_mad", "Without MAD (fixed)"),
        ("full_3branch_ref", "Full 3-Branch Ref"),
    ]:
        comp_runs = all_models[comp_key]["runs"]
        for metric_scope, m_key, desc in [
            ("sim", "far_pct", "Sim Cruise FAR (%)"),
            ("sim", "fp_windows", "Sim FP Windows"),
            ("sim", "recall_pct", "Sim Recall (%)"),
            ("sim", "mean_ttd_s", "Sim Mean TTD (s)"),
            ("phys", "combined_far_pct", "Physical Combined FAR (%)"),
        ]:
            va = [r[metric_scope][m_key] for r in full_runs]
            vb = [r[metric_scope][m_key] for r in comp_runs]
            t_res = paired_tests(va, vb, "Full KineShield (1-Branch)", f"{comp_label} [{desc}]")
            t_res["metric"] = desc
            t_res["baseline"] = comp_key
            stat_tests["seed_level_n5"].append(t_res)

        sortie_a = [float(np.mean([r["sim"]["per_sortie_fp"][sid] for r in full_runs])) for sid in sids]
        sortie_b = [float(np.mean([r["sim"]["per_sortie_fp"][sid] for r in comp_runs])) for sid in sids]
        st_res = paired_tests(sortie_a, sortie_b, "Full KineShield (1-Branch)", f"{comp_label} [Sortie Mean FP Win, n=29]")
        st_res["metric"] = "Sortie-mean FP Windows (n=29)"
        st_res["baseline"] = comp_key
        stat_tests["sortie_level_n29"].append(st_res)

    out_payload = {
        "default_ramp_mode": "branch3_only",
        "xgb_train_stride": xgb_stride,
        "without_mad_fixed_thresholds": {
            "tau_s": ev_main.FAIR_FIXED_THRESHOLDS[0],
            "tau_l": ev_main.FAIR_FIXED_THRESHOLDS[1],
            "k_gate": ev_main.FAIR_FIXED_THRESHOLDS[2],
        },
        "seeds": seeds,
        "clean_cruise_hours": clean_cruise_hours,
        "models": all_models,
        "ekf": ekf_rows,
        "statistical_tests": stat_tests,
    }
    out_json = os.path.join(OUT_DIR, "multiseed_baselines_and_stats.json")
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(out_payload, jf, indent=2)

    csv_path = os.path.join(OUT_DIR, "multiseed_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow([
            "model", "n_seeds", "sim_recall_mean", "sim_recall_std", "sim_far_mean", "sim_far_std",
            "sim_fp_win_mean", "sim_fp_win_std", "sim_ep_mean", "sim_ep_std", "sim_ep_per_clean_h_mean", "sim_ep_per_clean_h_std",
            "sim_mean_ttd_mean", "sim_mean_ttd_std", "sim_med_ttd_mean", "sim_med_ttd_std",
            "phys_pre_far_mean", "phys_benign_far_mean", "phys_benign_ep_mean", "phys_comb_far_mean", "phys_comb_far_std",
            "phys_ttd_mean", "phys_ttd_std"
        ])
        for k, v in all_models.items():
            s = v["summary"]["sim"]
            p = v["summary"]["phys"]
            w.writerow([
                k, v["summary"]["n_seeds"],
                s["recall_pct"][0], s["recall_pct"][1], s["far_pct"][0], s["far_pct"][1],
                s["fp_windows"][0], s["fp_windows"][1], s["fa_episodes"][0], s["fa_episodes"][1],
                s["ep_per_clean_h"][0], s["ep_per_clean_h"][1],
                s["mean_ttd_s"][0], s["mean_ttd_s"][1], s["med_ttd_s"][0], s["med_ttd_s"][1],
                p["pre_attack_far_pct"][0] if p else "", p["benign_far_pct"][0] if p else "", p["benign_ep"][0] if p else "",
                p["combined_far_pct"][0] if p else "", p["combined_far_pct"][1] if p else "",
                p["live_ttd_s"][0] if p else "", p["live_ttd_s"][1] if p else "",
            ])
    print(f"[*] Saved: {out_json} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
