"""
Pipeline Step 3: Blind Test Sortie Evaluation (Sorties 101–129)
Generates comprehensive, transparent Table II & Operational metrics:
  1. Complete 4-way window accounting across all 29 blind test sorties (174,871 windows):
     - Post-takeoff calibration windows (4,060; 2.32%)
     - Active spoofing windows y_frame > 0 (50,018; 28.60%)
     - Onset/recovery transition masks y == -1 + 1.5 s settling buffer (15,640; 8.94%)
     - Clean nominal cruise evaluation windows (105,153; 60.13%)
  2. True injector schedule stratification (Aggressive / Medium / Long-Slow Ramp, Two-Stage Hybrid, Step)
     with Mean, Median, Std, P95, Max TTD, Velocity/Position Divergence at Detection, and 95% Clopper-Pearson CI.
  3. Both window-level FAR and Operational Discrete False-Alarm Episodes per Flight Hour.
  4. Gate threshold sensitivity analysis (±10%, ±20% scaling) verifying absence of brittle threshold tuning.
"""

import os
import re
import glob
import importlib
import numpy as np
import torch
from scipy.stats import beta
from model import SingleStreamGMPDetector

proc = importlib.import_module("01_process_data")
rotate_body_to_ned_horiz = proc.rotate_body_to_ned_horiz

# Validation-tuned (Sorties 081-100) fair fixed thresholds strictly inside MAD legal clip bounds:
# tau_s in [0.08, 0.48], tau_l in [0.05, 0.32], k_gate in [0.055, 0.32]
FAIR_FIXED_THRESHOLDS = (0.1600, 0.1000, 0.1500)

TABLE3_STRATA = [
    "Short ramp (12-18 s)",
    "Medium ramp (>18-25 s)",
    "Long-slow ramp (>25-60 s)",
    "Two-stage hybrid (jump > 5.5 m)",
    "Step spoofing",
]


def parse_chunk_id(filepath):
    m = re.search(r"chunk_(\d+)\.npz", os.path.basename(filepath))
    return int(m.group(1)) if m else -1


def compute_initial_baseline(calib_innov):
    med = np.median(calib_innov)
    mad = np.median(np.abs(calib_innov - med))
    sigma_rob = max(1.4826 * mad, 0.015)
    return float(med), float(sigma_rob)


def precompute_observer_bias_trace(raw_data):
    imu_acc = raw_data[:, 0:3]
    att_q = raw_data[:, 6:10]
    gps_vn, gps_ve = raw_data[:, 10], raw_data[:, 11]
    lat, lon = raw_data[:, 13], raw_data[:, 14]
    ts = raw_data[:, 20] - raw_data[0, 20]
    a_n, a_e = rotate_body_to_ned_horiz(att_q, imu_acc)

    lat0, lon0 = float(lat[0]), float(lon[0])
    cos_lat = max(float(np.cos(np.radians(lat0))), 1e-4)
    pn_g = (lat - lat0) * 111132.92
    pe_g = (lon - lon0) * (111412.84 * cos_lat)

    N_s = len(ts)
    vp_n, vp_e = float(gps_vn[0]), float(gps_ve[0])
    ba_n, ba_e = 0.0, 0.0
    ba_hist = np.zeros((N_s, 2), dtype=np.float64)
    last_g = 0
    for k in range(1, N_s):
        dtk = float(np.clip(ts[k] - ts[k - 1], 1e-4, 0.20))
        vp_n += (float(a_n[k]) - ba_n) * dtk
        vp_e += (float(a_e[k]) - ba_e) * dtk
        upd = (
            (abs(gps_vn[k] - gps_vn[k - 1]) > 1e-12) or
            (abs(gps_ve[k] - gps_ve[k - 1]) > 1e-12) or
            (abs(lat[k] - lat[k - 1]) > 1e-12) or
            (abs(lon[k] - lon[k - 1]) > 1e-12)
        )
        dtg = float(ts[k] - ts[last_g])
        if upd and dtg >= 0.04:
            evn, eve = float(gps_vn[k]) - vp_n, float(gps_ve[k]) - vp_e
            agn = (gps_vn[k] - gps_vn[last_g]) / dtg
            age = (gps_ve[k] - gps_ve[last_g]) / dtg
            ain = float(np.mean(a_n[last_g + 1 : k + 1])) - ba_n
            aie = float(np.mean(a_e[last_g + 1 : k + 1])) - ba_e
            rk = float(np.hypot(agn - ain, age - aie))
            vp_n += 0.45 * evn
            vp_e += 0.45 * eve
            if rk < 0.35:
                ba_n = float(np.clip(ba_n - 0.02 * evn, -0.40, 0.40))
                ba_e = float(np.clip(ba_e - 0.02 * eve, -0.40, 0.40))
            last_g = k
        ba_hist[k] = [ba_n, ba_e]
    ev_norm, ep_norm, _, _, _, _ = proc.compute_multirate_causal_kinematics(
        ts, a_n, a_e, gps_vn, gps_ve, lat, lon
    )
    return ts, a_n, a_e, gps_vn, gps_ve, pn_g, pe_g, cos_lat, ba_hist, ev_norm, ep_norm


def classify_and_measure_observables(raw_ctx, start_w, end_w, base_type, ttd_sec,
                                     ev_fallback=None, ep_fallback=None):
    """
    Classifies each event using transparent observable duration/jump bounds
    and extracts causal observer innovations ||e_v(t_det)||_2 and ||e_p(t_det)||_2
    at alarm confirmation (eliminating polluted long-horizon open-loop INS drift).
    For Step spoofing ONLY (~0.2 s horizon where INS drift < 0.01 m), also
    returns the instantaneous open-loop jump magnitude for reference.
    """
    if raw_ctx is None:
        regime = "Step spoofing" if base_type == "Step" else base_type
        if ttd_sec is None:
            return regime, None, None, None, None, None
        w_det = start_w + int(round(ttd_sec / 0.05)) - 1
        ev_det = float(ev_fallback[w_det]) if ev_fallback is not None else None
        ep_det = float(ep_fallback[w_det]) if ep_fallback is not None else None
        return regime, None, ev_det, ep_det, None, None

    ts, a_n, a_e, gps_vn, gps_ve, pn_g, pe_g, cos_lat, ba_hist, ev_norm, ep_norm = raw_ctx
    N_raw = len(ts)
    dur_s = (end_w - start_w) * 0.05
    rs = min(N_raw - 2, start_w + 59)
    re_idx = min(N_raw, end_w + 59)

    dp_n = np.diff(pn_g[rs:re_idx])
    dp_e = np.diff(pe_g[rs:re_idx])
    max_pjump = float(np.max(np.hypot(dp_n, dp_e))) if len(dp_n) > 0 else 0.0

    if base_type == "Step":
        regime = "Step spoofing"
    else:
        if 29.0 <= dur_s <= 31.0 and max_pjump > 5.5:
            regime = "Two-stage hybrid (jump > 5.5 m)"
        elif dur_s > 25.0:
            regime = "Long-slow ramp (>25-60 s)"
        elif dur_s > 18.0:
            regime = "Medium ramp (>18-25 s)"
        else:
            regime = "Short ramp (12-18 s)"

    if ttd_sec is None:
        return regime, max_pjump, None, None, None, None

    w_det = start_w + int(round(ttd_sec / 0.05)) - 1
    r_det = min(N_raw - 1, w_det + 59)
    ev_det_ms = float(ev_norm[r_det])
    ep_det_m = float(ep_norm[r_det])

    step_ol_dv_ms = None
    step_ol_dp_m = None
    if regime == "Step spoofing":
        bn, be = ba_hist[max(0, rs - 1)]
        vn_i, ve_i = float(gps_vn[max(0, rs - 1)]), float(gps_ve[max(0, rs - 1)])
        pn_i, pe_i = float(pn_g[max(0, rs - 1)]), float(pe_g[max(0, rs - 1)])
        for k in range(rs, r_det + 1):
            dtk = float(np.clip(ts[k] - ts[k - 1], 1e-4, 0.20))
            an_c, ae_c = float(a_n[k]) - bn, float(a_e[k]) - be
            pn_i += vn_i * dtk + 0.5 * an_c * (dtk ** 2)
            pe_i += ve_i * dtk + 0.5 * ae_c * (dtk ** 2)
            vn_i += an_c * dtk
            ve_i += ae_c * dtk
        step_ol_dp_m = float(np.hypot(pn_g[r_det] - pn_i, pe_g[r_det] - pe_i))
        step_ol_dv_ms = float(np.hypot(gps_vn[r_det] - vn_i, gps_ve[r_det] - ve_i))

    return regime, max_pjump, ev_det_ms, ep_det_m, step_ol_dv_ms, step_ol_dp_m


def evaluate_flight(model, fpath, mean, std, device='cuda', in_channels=16, use_mad=True,
                    gate_scale=1.0, raw_ctx=None, ramp_mode="branch3_only",
                    fixed_thresholds=None, channel_indices=None, neutralize_c13_c14=False):
    data = np.load(fpath)
    X_raw = data['X']
    y_raw = data['y']
    y_frame = data['y_frame'] if 'y_frame' in data else y_raw
    N = len(y_raw)

    if channel_indices is not None:
        ch_idx = list(channel_indices)
        has_kcr = (15 in ch_idx)
    else:
        ch_idx = list(range(in_channels))
        has_kcr = (in_channels == 16)

    calib_start, calib_end = int(2.0 / 0.05), int(7.0 / 0.05)
    ev_true = np.abs(np.arctanh(np.clip(X_raw[:, 0, -1], -0.999, 0.999)) * 1.5)
    ep_true = np.abs(np.arctanh(np.clip(X_raw[:, 2, -1], -0.999, 0.999)) * 3.0)
    # gamma_p = 0.35 s^-1 converts position innovation (m) into commensurate velocity units (m/s)
    innov_score = np.maximum(ev_true, 0.35 * ep_true)
    kin_inconsistency = X_raw[:, 15, -1] if X_raw.shape[1] >= 16 else np.zeros(N, dtype=np.float32)

    cal_seg = innov_score[calib_start:calib_end]
    q75 = np.percentile(cal_seg, 75)
    baseline_level, sigma_robust = compute_initial_baseline(cal_seg[cal_seg <= q75])
    kcr_base = float(np.median(kin_inconsistency[calib_start:calib_end])) if has_kcr else 0.06

    X_in = X_raw[:, ch_idx, :]
    m_arr = mean.reshape(1, -1, 1)[:, ch_idx, :]
    s_arr = std.reshape(1, -1, 1)[:, ch_idx, :]
    X_norm = (X_in - m_arr) / s_arr
    if neutralize_c13_c14:
        for raw_c in (13, 14):
            if raw_c in ch_idx:
                X_norm[:, ch_idx.index(raw_c), :] = 0.0

    with torch.no_grad():
        bx = torch.tensor(X_norm, dtype=torch.float32).to(device)
        probs = torch.softmax(model(bx), dim=-1).cpu().numpy()

    p_ramp, p_step = probs[:, 1], probs[:, 2]
    p_attack = p_ramp + p_step

    alarm_states = np.zeros(N, dtype=bool)
    step_hits, ramp_hits, ramp_gps_pkts = 0, 0, 0
    alpha_track = 0.02
    strict_gates_hist, loose_gates_hist = [], []
    ft_s, ft_l, ft_k = fixed_thresholds if fixed_thresholds is not None else FAIR_FIXED_THRESHOLDS
    init_kgate = (float(np.clip(1.05 * kcr_base, 0.0550, 0.3200)) if use_mad else ft_k) * gate_scale
    k_gate_trace = np.full(N, init_kgate, dtype=np.float64)

    for i in range(calib_end, N):
        if use_mad:
            cur_strict_gate = float(np.clip(baseline_level + 2.4 * sigma_robust, 0.0800, 0.4800)) * gate_scale
            cur_loose_gate  = float(np.clip(baseline_level + 1.0 * sigma_robust, 0.0500, 0.3200)) * gate_scale
            kcr_gate        = float(np.clip(1.05 * kcr_base, 0.0550, 0.3200)) * gate_scale
            if p_attack[i] < 0.15:
                dev = abs(innov_score[i] - baseline_level)
                if innov_score[i] < cur_strict_gate:
                    baseline_level = (1.0 - alpha_track) * baseline_level + alpha_track * innov_score[i]
                sigma_robust = float(np.clip((1.0 - alpha_track) * sigma_robust + alpha_track * min(1.4826 * dev, 0.25), 0.0100, 0.2500))
                if has_kcr and kin_inconsistency[i] < 0.45:
                    kcr_base = (1.0 - alpha_track) * kcr_base + alpha_track * float(kin_inconsistency[i])
        else:
            cur_strict_gate = ft_s * gate_scale
            cur_loose_gate  = ft_l * gate_scale
            kcr_gate        = ft_k * gate_scale

        strict_gates_hist.append(cur_strict_gate)
        loose_gates_hist.append(cur_loose_gate)
        k_gate_trace[i] = kcr_gate

        new_gnss_pkt = (
            (abs(X_raw[i, 0, -1] - X_raw[i - 1, 0, -1]) > 1e-7) or
            (abs(X_raw[i, 13, -1] - X_raw[i - 1, 13, -1]) > 1e-7) or
            (abs(X_raw[i, 14, -1] - X_raw[i - 1, 14, -1]) > 1e-7)
        )

        # 1. Step Spoofing Fast-Path (N_step = 2 frames -> 0.10 s confirmation window)
        if has_kcr:
            cond_step = (p_step[i] >= 0.70 and innov_score[i] >= cur_loose_gate and kin_inconsistency[i] >= max(0.10 * gate_scale, kcr_gate))
            b1 = (p_ramp[i] >= 0.84 and innov_score[i] >= cur_loose_gate and kin_inconsistency[i] >= kcr_gate)
            b2 = (p_ramp[i] >= 0.70 and innov_score[i] >= cur_strict_gate and kin_inconsistency[i] >= 0.85 * kcr_gate)
            b3 = (p_ramp[i] >= 0.90 and innov_score[i] >= 0.35 * cur_loose_gate and kin_inconsistency[i] >= kcr_gate)
        else:
            cond_step = (p_step[i] >= 0.70 and innov_score[i] >= cur_loose_gate)
            b1 = (p_ramp[i] >= 0.84 and innov_score[i] >= cur_loose_gate)
            b2 = (p_ramp[i] >= 0.70 and innov_score[i] >= cur_strict_gate)
            b3 = (p_ramp[i] >= 0.90 and innov_score[i] >= 0.35 * cur_loose_gate)

        step_hits = step_hits + 1 if cond_step else 0

        # 2. Ramp Spoofing Robust-Path (Default: 1-Branch B3; N_ramp >= 15 frames AND >= 2 GNSS packets)
        if ramp_mode == "branch3_only":
            cond_ramp = b3
        elif ramp_mode == "full_3branch":
            cond_ramp = b1 or b2 or b3
        elif ramp_mode == "two_branch_b1_b2":
            cond_ramp = b1 or b2
        else:
            raise ValueError(f"Unsupported ramp_mode: {ramp_mode}")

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

    # Exclude additional 30-frame (1.5 s) filter-settling buffer after non-nominal segments
    # (on top of preprocessing transition masks y == -1 covering 4.0-6.0 s injector exponential decay)
    is_non_nominal = (y_raw != 0)
    diff_nominal = np.diff(is_non_nominal.astype(np.int32), prepend=0)
    nominal_recovery_points = np.where(diff_nominal == -1)[0]
    recovery_tail_mask = np.zeros(N, dtype=bool)
    for pt in nominal_recovery_points:
        recovery_tail_mask[pt : min(N, pt + 30)] = True

    eval_mask = np.zeros(N, dtype=bool)
    eval_mask[calib_end:] = True
    clean_normal_mask = (y_raw == 0) & eval_mask & (~recovery_tail_mask)
    active_atk_mask = (y_frame > 0) & eval_mask
    trans_mask = eval_mask & (~clean_normal_mask) & (~active_atk_mask)

    fa_seq = (alarm_states & clean_normal_mask).astype(np.int32)
    fa_frames = int(np.sum(fa_seq))
    total_clean_frames = int(np.sum(clean_normal_mask))

    d_ep = np.diff(fa_seq, prepend=0, append=0)
    ep_starts, ep_ends = np.where(d_ep == 1)[0], np.where(d_ep == -1)[0]
    fa_episodes = int(len(ep_starts))
    fa_ep_durations = ((ep_ends - ep_starts) * 0.05).tolist()

    # Event-level TTD measured strictly from frame-accurate onset y_frame > 0
    in_attack = (y_frame > 0)
    diff = np.diff(in_attack.astype(np.int32), prepend=0)
    attack_starts = np.where(diff == 1)[0]
    attack_ends = np.where(diff == -1)[0]
    if len(attack_ends) < len(attack_starts):
        attack_ends = np.append(attack_ends, N)

    attack_events = []
    for start, end in zip(attack_starts, attack_ends):
        eff_start = max(start, calib_end)
        if end <= calib_end or (end - eff_start) < 10:
            continue
        target_label = int(np.median(y_frame[eff_start:end]))
        atk_type = "Step" if target_label == 2 else "Ramp"

        sub_alarms = np.where(alarm_states[eff_start:end])[0]
        if len(sub_alarms) > 0:
            ttd = float(sub_alarms[0] + 1) * 0.05
            intercepted = True
        else:
            ttd = None
            intercepted = False

        regime, max_jump, ev_det, ep_det, step_dv, step_dp = classify_and_measure_observables(
            raw_ctx, eff_start, end, atk_type, ttd, ev_fallback=ev_true, ep_fallback=ep_true
        )
        attack_events.append({
            'start_w': int(eff_start),
            'end_w': int(end),
            'type': atk_type,
            'regime': regime,
            'max_gnss_jump_m': max_jump,
            'intercepted': intercepted,
            'ttd': ttd,
            'ev_det_ms': ev_det,
            'ep_det_m': ep_det,
            'step_ol_dv_ms': step_dv,
            'step_ol_dp_m': step_dp,
        })

    return {
        'total_windows': N,
        'calib_windows': int(min(calib_end, N)),
        'active_atk_windows': int(np.sum(active_atk_mask)),
        'transition_windows': int(np.sum(trans_mask)),
        'fa_frames': fa_frames,
        'clean_frames': total_clean_frames,
        'fa_episodes': fa_episodes,
        'fa_ep_durations': fa_ep_durations,
        'events': attack_events,
        'alarm_states': alarm_states,
        'p_ramp': p_ramp,
        'p_step': p_step,
        'p_attack': p_attack,
        'ev_true': ev_true,
        'ep_true': ep_true,
        'c15': kin_inconsistency,
        'k_gate_trace': k_gate_trace,
        'mean_strict': float(np.mean(strict_gates_hist)) if strict_gates_hist else 0.0,
        'mean_loose': float(np.mean(loose_gates_hist)) if loose_gates_hist else 0.0,
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base_dir = os.path.dirname(os.path.abspath(__file__))

    weights_path = os.path.join(base_dir, "models", "spoofing_detector_60frame_weights.pth")
    scaler_path = os.path.join(base_dir, "scaler_params_60frame.npz")
    dataset_dir = os.path.join(base_dir, "datasets_60frame")
    raw_dir = os.path.join(base_dir, "raw_datasets")

    scaler = np.load(scaler_path)
    mean = scaler['mean'][:, None]
    std = scaler['std'][:, None]

    model = SingleStreamGMPDetector(in_channels=16, seq_len=60, num_classes=3, dropout_rate=0.15).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    test_files = [f for f in sorted(glob.glob(os.path.join(dataset_dir, "dataset_chunk_*.npz"))) if parse_chunk_id(f) >= 101]
    raw_files  = [f for f in sorted(glob.glob(os.path.join(raw_dir, "raw_flight_chunk_*.npz"))) if parse_chunk_id(f) >= 101]
    raw_map = {parse_chunk_id(rf): rf for rf in raw_files}
    tot_raw_frames = sum(len(np.load(rf)['raw_data']) for rf in raw_files)

    print("=" * 108)
    print(f"[*] 正在评估 29 个盲测架次 (Sorties 101–129 | 设备: {device})")
    print("=" * 108)

    tot_win, tot_calib, tot_atk_win, tot_trans, total_fa, total_clean = 0, 0, 0, 0, 0, 0
    total_fa_eps = 0
    all_fa_durs = []
    all_events = []
    zero_fa_sorties = 0
    raw_ctx_cache = {}

    for f in test_files:
        cid = parse_chunk_id(f)
        raw_ctx = None
        if cid in raw_map:
            rd = np.load(raw_map[cid])['raw_data']
            raw_ctx = precompute_observer_bias_trace(rd)
            raw_ctx_cache[cid] = raw_ctx

        res = evaluate_flight(model, f, mean, std, device=device, raw_ctx=raw_ctx)
        tot_win += res['total_windows']
        tot_calib += res['calib_windows']
        tot_atk_win += res['active_atk_windows']
        tot_trans += res['transition_windows']
        total_fa += res['fa_frames']
        total_clean += res['clean_frames']
        total_fa_eps += res['fa_episodes']
        all_fa_durs.extend(res['fa_ep_durations'])
        all_events.extend(res['events'])
        if res['fa_frames'] == 0:
            zero_fa_sorties += 1

    tot_attacks = len(all_events)
    tot_intercepted = sum(1 for e in all_events if e['intercepted'])
    overall_recall = tot_intercepted / tot_attacks * 100.0
    overall_far = total_fa / total_clean * 100.0
    all_valid_ttds = [e['ttd'] for e in all_events if e['ttd'] is not None]
    overall_mean_ttd = float(np.mean(all_valid_ttds))
    overall_med_ttd  = float(np.median(all_valid_ttds))
    zero_fa_rate = zero_fa_sorties / len(test_files) * 100.0

    # Two-sided 95% Clopper-Pearson exact binomial confidence interval for k/n
    k_ic, n_ev = tot_intercepted, tot_attacks
    cp_lo = 0.0 if k_ic == 0 else float(beta.ppf(0.025, k_ic, n_ev - k_ic + 1)) * 100.0
    cp_hi = 100.0 if k_ic == n_ev else float(beta.ppf(0.975, k_ic + 1, n_ev - k_ic)) * 100.0

    total_flight_hours = tot_raw_frames * 0.05 / 3600.0
    clean_cruise_hours = total_clean * 0.05 / 3600.0

    print("\n【1. 盲测集 174,871 滑窗全透明四分账目 (Window Accounting)】")
    print(f" • 原始 20 Hz 遥测总帧数       : {tot_raw_frames:,} 帧 ({total_flight_hours:.2f} 飞行小时)")
    print(f" • 60 帧因果滑动窗口总数       : {tot_win:,} 窗 (100.00%)")
    print(f"   ├─ ① 起飞稳态校准窗 (0–7s)  : {tot_calib:,} 窗 ({tot_calib/tot_win*100:.2f}%)")
    print(f"   ├─ ② 真实攻击激活期 (y_f>0) : {tot_atk_win:,} 窗 ({tot_atk_win/tot_win*100:.2f}%)")
    print(f"   ├─ ③ 边界/恢复衰减过渡屏蔽  : {tot_trans:,} 窗 ({tot_trans/tot_win*100:.2f}%)")
    print(f"   └─ ④ 纯净正常巡航评估窗     : {total_clean:,} 窗 ({total_clean/tot_win*100:.2f}%)")

    print("\n【2. 全局检测率与运行级误报指标 (Operational Metrics)】")
    print(f" • 攻击事件召回率 (Recall)     : {overall_recall:.2f}% ({k_ic}/{n_ev}) | 95% Clopper–Pearson CI: [{cp_lo:.2f}%, {cp_hi:.2f}%]")
    print(f" • 窗口级巡航误报率 (FAR)      : {overall_far:.4f}% ({total_fa}/{total_clean} 窗)")
    print(f" • 零误报架次比例              : {zero_fa_rate:.2f}% ({zero_fa_sorties}/{len(test_files)} 架次)")
    print(f" • 离散误触发事件数 (Episodes) : 共 {total_fa_eps} 次短时告警簇 (中位持续 {np.median(all_fa_durs):.2f} s, 均值 {np.mean(all_fa_durs):.2f} s)")
    print(f" • 运行级单位时间误告警率      : {total_fa_eps / total_flight_hours:.2f} 次/总飞行小时 ({total_fa_eps / clean_cruise_hours:.2f} 次/纯巡航小时)")

    print("\n【3. 按可观测持续时间/跳变幅度分层的检测延迟与观测器残差表 (Updated Table III, 1-Branch Default)】")
    print("-" * 136)
    print(f"{'Attack Stratum':<32} | {'Events':>6} | {'Recall':>13} | {'Mean TTD':>8} | {'Med TTD':>7} | {'Std':>6} | {'P95 / Max TTD':>14} | {'Med/P95 ||e_v||':>16} | {'Med/P95 ||e_p||'}")
    print("-" * 136)

    for key in TABLE3_STRATA:
        sub = [e for e in all_events if e['regime'] == key]
        n_t = len(sub)
        n_i = sum(1 for e in sub if e['intercepted'])
        ts_v = [e['ttd'] for e in sub if e['ttd'] is not None]
        ev_v = [e['ev_det_ms'] for e in sub if e['ev_det_ms'] is not None]
        ep_v = [e['ep_det_m'] for e in sub if e['ep_det_m'] is not None]
        p95_max_ttd = f"{np.percentile(ts_v, 95):5.2f} / {np.max(ts_v):5.2f}s"
        ev_str = f"{np.median(ev_v):4.2f} / {np.percentile(ev_v, 95):4.2f}m/s"
        ep_str = f"{np.median(ep_v):5.2f} / {np.percentile(ep_v, 95):5.2f}m"
        print(f"{key:<32} | {n_t:>6} | {f'{n_i}/{n_t} ({n_i/n_t*100:.1f}%)':>13} | "
              f"{np.mean(ts_v):>7.3f}s | {np.median(ts_v):>6.3f}s | {np.std(ts_v):>5.2f}s | "
              f"{p95_max_ttd:>14} | {ev_str:>16} | {ep_str}")
    print("-" * 136)
    all_ev_v = [e['ev_det_ms'] for e in all_events if e['ev_det_ms'] is not None]
    all_ep_v = [e['ep_det_m'] for e in all_events if e['ep_det_m'] is not None]
    all_p95_max = f"{np.percentile(all_valid_ttds, 95):5.2f} / {np.max(all_valid_ttds):5.2f}s"
    all_ev_str = f"{np.median(all_ev_v):4.2f} / {np.percentile(all_ev_v, 95):4.2f}m/s"
    all_ep_str = f"{np.median(all_ep_v):5.2f} / {np.percentile(all_ep_v, 95):5.2f}m"
    print(f"{'Overall':<32} | {n_ev:>6} | {f'{k_ic}/{n_ev} ({overall_recall:.1f}%)':>13} | "
          f"{overall_mean_ttd:>7.3f}s | {overall_med_ttd:>6.3f}s | {np.std(all_valid_ttds):>5.2f}s | "
          f"{all_p95_max:>14} | {all_ev_str:>16} | {all_ep_str}")
    print("=" * 136)
    step_ol_dp = [e['step_ol_dp_m'] for e in all_events if e['regime'] == 'Step spoofing' and e['step_ol_dp_m'] is not None]
    step_ol_dv = [e['step_ol_dv_ms'] for e in all_events if e['regime'] == 'Step spoofing' and e['step_ol_dv_ms'] is not None]
    print(f" • Step-only open-loop jump ref (~0.2 s horizon): Med ||Δv||={np.median(step_ol_dv):.2f} m/s, Med/P95 ||Δp||={np.median(step_ol_dp):.2f}/{np.percentile(step_ol_dp, 95):.2f} m")
    print(" • Long-slow ramp analytical injector upper-bound note: ||Δp_inj(t_det)||_2 <= 0.5 * alpha_eff * TTD^2")

    print("\n【4. 门控阈值缩放敏感性检验 (Gate Threshold Sensitivity Sweep)】")
    for gs in [0.80, 0.90, 1.00, 1.10, 1.20]:
        s_fa, s_cl, s_ic, s_tot, s_ttds = 0, 0, 0, 0, []
        for f in test_files:
            r = evaluate_flight(model, f, mean, std, device=device, gate_scale=gs)
            s_fa += r['fa_frames']; s_cl += r['clean_frames']
            s_tot += len(r['events'])
            for e in r['events']:
                if e['intercepted']:
                    s_ic += 1
                    s_ttds.append(e['ttd'])
        print(f" • Gate Scale ×{gs:.2f} : Recall = {s_ic}/{s_tot} ({s_ic/s_tot*100:.2f}%) | "
              f"Cruise FAR = {s_fa/s_cl*100:.4f}% ({s_fa}/{s_cl}) | Mean TTD = {np.mean(s_ttds):.3f} s")


if __name__ == '__main__':
    main()
