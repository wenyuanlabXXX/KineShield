"""
Pipeline Step 4: Multi-Seed Controlled Factorial Ablation & Cross-Domain Generalization Benchmark
Evaluates all 6 ablation rows of Table VI across 5 random seeds (42, 43, 44, 45, 46):
  1. KCR only (Static physics gate, deterministic)
  2. KCR + MAD (Adaptive physics gate, deterministic)
  3. CNN without KCR (15-channel CNN; KCR removed from input, loss, and gate)
  4. Without physics loss (16-channel CNN trained w/ standard Cross-Entropy)
  5. Without MAD (Full 16-ch model w/ fixed offline thresholds)
  6. Full KineShield (16-ch + APL + MAD adaptive dual-gating)
Also reports 5-seed Zero-Shot Physical FAR on IEEE DataPort (Holybro S500) to quantify APL's domain generalization gain.
"""

import os
import glob
import importlib
import numpy as np
import torch
from model import SingleStreamGMPDetector

ev_main = importlib.import_module("03_eval_main")
hw_eval = importlib.import_module("06_real_hardware_eval")
parse_chunk_id = ev_main.parse_chunk_id
compute_initial_baseline = ev_main.compute_initial_baseline
evaluate_flight = ev_main.evaluate_flight


def evaluate_physics_only_flight(fpath, mode="kcr_only"):
    data = np.load(fpath)
    X_raw = data['X']
    y_raw = data['y']
    y_frame = data['y_frame'] if 'y_frame' in data else y_raw
    N = len(y_raw)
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
        base_kcr, sig_kcr = compute_initial_baseline(c15[calib_start:calib_end])
        hits = 0
        for i in range(calib_end, N):
            dyn_gate = float(np.clip(base_kcr + 2.2 * sig_kcr, 0.20, 0.45))
            if c15[i] < 0.20:
                base_kcr = 0.97 * base_kcr + 0.03 * c15[i]
            hits = hits + 1 if c15[i] >= dyn_gate else 0
            if hits >= 10:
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

    events = []
    for s, e in zip(starts, ends):
        eff_s = max(s, calib_end)
        if e <= calib_end or (e - eff_s) < 10:
            continue
        sub = np.where(alarm_states[eff_s:e])[0]
        if len(sub) > 0:
            events.append({'intercepted': True, 'ttd': float(sub[0] + 1) * 0.05})
        else:
            events.append({'intercepted': False, 'ttd': None})

    return fa_frames, clean_frames, fa_eps, events


def eval_sim_run(test_files, fn_flight):
    tot_fa, tot_clean, tot_eps, all_ev = 0, 0, 0, []
    for f in test_files:
        fa, cl, eps, evs = fn_flight(f)
        tot_fa += fa
        tot_clean += cl
        tot_eps += eps
        all_ev.extend(evs)
    rec = sum(1 for e in all_ev if e['intercepted']) / len(all_ev) * 100.0
    far = tot_fa / tot_clean * 100.0
    ttd = float(np.mean([e['ttd'] for e in all_ev if e['ttd'] is not None]))
    return rec, far, ttd, tot_fa, tot_eps


def run_ablation_04():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "models")
    ms_dir = os.path.join(model_dir, "multiseed")
    scaler = np.load(os.path.join(base_dir, "scaler_params_60frame.npz"))
    mean, std = scaler['mean'][:, None], scaler['std'][:, None]
    mean3, std3 = scaler['mean'].reshape(1, -1, 1), scaler['std'].reshape(1, -1, 1)

    dataset_dir = os.path.join(base_dir, "datasets_60frame")
    test_files = [f for f in sorted(glob.glob(os.path.join(dataset_dir, "dataset_chunk_*.npz"))) if parse_chunk_id(f) >= 101]

    def load_ckpt(path, in_ch=16):
        m = SingleStreamGMPDetector(in_channels=in_ch, seq_len=60, num_classes=3).to(device)
        m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        m.eval()
        return m

    seeds = [42, 43, 44, 45, 46]
    full_paths  = [os.path.join(model_dir, "spoofing_detector_60frame_weights.pth")] + [os.path.join(ms_dir, f"full_seed{s}.pth") for s in seeds[1:]]
    noapl_paths = [os.path.join(model_dir, "ablation_no_apl_weights.pth")] + [os.path.join(ms_dir, f"noapl_seed{s}.pth") for s in seeds[1:]]
    ch15_paths  = [os.path.join(model_dir, "ablation_15ch_no_kcr_weights.pth")] + [os.path.join(ms_dir, f"15ch_seed{s}.pth") for s in seeds[1:]]

    avail_seeds = [idx for idx, p in enumerate(full_paths) if os.path.exists(p) and os.path.exists(noapl_paths[idx]) and os.path.exists(ch15_paths[idx])]
    print("=" * 116)
    print(f"[*] 受控消融实验基准评估 (1-Branch Default | Sorties 101–129 | 有效随机种子数: {len(avail_seeds)} -> {[seeds[i] for i in avail_seeds]})")
    print("=" * 116)

    # Deterministic physics-only rows
    r_kcr = eval_sim_run(test_files, lambda f: evaluate_physics_only_flight(f, "kcr_only"))
    r_kmad = eval_sim_run(test_files, lambda f: evaluate_physics_only_flight(f, "kcr_mad"))

    res_15ch, res_noapl, res_nomad, res_full = [], [], [], []
    for idx in avail_seeds:
        m_f  = load_ckpt(full_paths[idx], 16)
        m_na = load_ckpt(noapl_paths[idx], 16)
        m_15 = load_ckpt(ch15_paths[idx], 15)

        res_15ch.append(eval_sim_run(test_files, lambda f: (lambda r: (r['fa_frames'], r['clean_frames'], r['fa_episodes'], r['events']))(evaluate_flight(m_15, f, mean, std, device, 15, True, ramp_mode="branch3_only"))))
        res_noapl.append(eval_sim_run(test_files, lambda f: (lambda r: (r['fa_frames'], r['clean_frames'], r['fa_episodes'], r['events']))(evaluate_flight(m_na, f, mean, std, device, 16, True, ramp_mode="branch3_only"))))
        res_nomad.append(eval_sim_run(test_files, lambda f: (lambda r: (r['fa_frames'], r['clean_frames'], r['fa_episodes'], r['events']))(evaluate_flight(m_f,  f, mean, std, device, 16, False, ramp_mode="branch3_only"))))
        res_full.append(eval_sim_run(test_files, lambda f: (lambda r: (r['fa_frames'], r['clean_frames'], r['fa_episodes'], r['events']))(evaluate_flight(m_f,  f, mean, std, device, 16, True, ramp_mode="branch3_only"))))

    def fmt_ms(arr, col, fmt=".2f"):
        vals = [x[col] for x in arr]
        if len(vals) == 1:
            return f"{vals[0]:{fmt}}"
        return f"{np.mean(vals):{fmt}} ± {np.std(vals):{fmt}}"

    print("\n【1. 5-Seed 仿真盲测消融表 (Mean ± Std across 5 Seeds, 1-Branch Default)】")
    print("-" * 116)
    print(f"{'Variant':<22} | {'Recall (%)':<16} | {'Cruise FAR (%)':<19} | {'Mean TTD (s)':<16} | {'FP Windows':<16} | {'FA Episodes'}")
    print("-" * 116)
    print(f"{'KCR only':<22} | {r_kcr[0]:>7.2f} (det.)   | {r_kcr[1]:>8.4f} (det.)     | {r_kcr[2]:>6.3f} (det.)   | {r_kcr[3]:>6,}          | {r_kcr[4]:>5}")
    print(f"{'KCR + MAD':<22} | {r_kmad[0]:>7.2f} (det.)   | {r_kmad[1]:>8.4f} (det.)     | {r_kmad[2]:>6.3f} (det.)   | {r_kmad[3]:>6,}          | {r_kmad[4]:>5}")
    for name, bucket in [
        ("CNN without KCR",      res_15ch),
        ("Without physics loss", res_noapl),
        ("Without MAD",          res_nomad),
        ("Full KineShield",      res_full),
    ]:
        print(f"{name:<22} | {fmt_ms(bucket,0,'.2f'):<16} | {fmt_ms(bucket,1,'.4f'):<19} | {fmt_ms(bucket,2,'.3f'):<16} | {fmt_ms(bucket,3,'.1f'):<16} | {fmt_ms(bucket,4,'.1f')}")
    print("-" * 116)

    # Cross-domain Zero-Shot IEEE DataPort evaluation across all 5 seeds
    live_root = os.path.join(base_dir, "IEEEDataport", "UAVAttackData", "Live GPS Spoofing and Jamming")
    dp_summary = {}
    if os.path.exists(live_root):
        X_sp, yf_sp, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "GPS Spoofing"))
        X_bn, yf_bn, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "Benign Flight"), spoof_onset_sec=999999.0)

        dp_15ch, dp_noapl, dp_nomad, dp_full = [], [], [], []
        for idx in avail_seeds:
            m_f  = load_ckpt(full_paths[idx], 16)
            m_na = load_ckpt(noapl_paths[idx], 16)
            m_15 = load_ckpt(ch15_paths[idx], 15)
            for mdl, in_ch, umad, out_list in [
                (m_15, 15, True,  dp_15ch),
                (m_na, 16, True,  dp_noapl),
                (m_f,  16, False, dp_nomad),
                (m_f,  16, True,  dp_full),
            ]:
                rsp = hw_eval.evaluate_physical_flight(mdl, X_sp, yf_sp, mean3, std3, device=device, in_channels=in_ch, use_mad=umad, ramp_mode="branch3_only")
                rbn = hw_eval.evaluate_physical_flight(mdl, X_bn, yf_bn, mean3, std3, device=device, in_channels=in_ch, use_mad=umad, ramp_mode="branch3_only")
                tot_p_fa = rsp['fa_frames'] + rbn['fa_frames']
                tot_p_cl = rsp['clean_frames'] + rbn['clean_frames']
                bn_clean = (np.arange(len(yf_bn)) >= 140)
                sp_clean = (yf_sp == 0) & (np.arange(len(yf_sp)) >= 140)
                bn_eps = int(np.sum(np.diff((rbn['alarm_states'] & bn_clean).astype(int), prepend=0) == 1))
                sp_eps = int(np.sum(np.diff((rsp['alarm_states'] & sp_clean).astype(int), prepend=0) == 1))
                out_list.append((rsp['fa_frames'], rbn['fa_frames'], tot_p_fa / tot_p_cl * 100.0, rsp['ttd'], sp_eps + bn_eps))

        print("\n【2. 跨域零样本泛化价值验证 (IEEE DataPort Physical Benchmark across 5 Seeds, 1-Branch)】")
        for label, arr in [
            ("CNN without KCR (15-ch)",   dp_15ch),
            ("Without physics loss (CE)", dp_noapl),
            ("Without MAD (fixed)",       dp_nomad),
            ("Full KineShield (with APL)", dp_full),
        ]:
            pre_fa = [x[0] for x in arr]
            comb_far = [x[2] for x in arr]
            ttds = [x[3] for x in arr if x[3] is not None]
            eps = [x[4] for x in arr]
            dp_summary[label] = {
                "pre_fa_mean": float(np.mean(pre_fa)),
                "comb_far_mean": float(np.mean(comb_far)),
                "comb_far_std": float(np.std(comb_far)),
                "eps_mean": float(np.mean(eps)),
                "ttd_mean": float(np.mean(ttds)) if ttds else None,
            }
            ttd_s = f"{np.mean(ttds):.3f} ± {np.std(ttds):.3f} s" if ttds else "N/A"
            print(f" • {label:<28} | Spoof Pre-Attack FP: {np.mean(pre_fa):.1f} ± {np.std(pre_fa):.1f} win | "
                  f"Combined Phys FAR: {np.mean(comb_far):.3f}% ± {np.std(comb_far):.3f}% | "
                  f"Phys Episodes: {np.mean(eps):.1f} ± {np.std(eps):.1f} | TTD: {ttd_s}")

    return {
        "cnn_without_kcr": {
            "sim_far_mean": float(np.mean([x[1] for x in res_15ch])),
            "sim_far_std": float(np.std([x[1] for x in res_15ch])),
            "sim_recall_mean": float(np.mean([x[0] for x in res_15ch])),
            "sim_ttd_mean": float(np.mean([x[2] for x in res_15ch])),
        },
        "without_apl": {"sim_far_mean": float(np.mean([x[1] for x in res_noapl]))},
        "without_mad": {"sim_far_mean": float(np.mean([x[1] for x in res_nomad]))},
        "full_kineshield": {"sim_far_mean": float(np.mean([x[1] for x in res_full]))},
        "physical": dp_summary,
    }


def main():
    run_ablation_04()


if __name__ == '__main__':
    main()
