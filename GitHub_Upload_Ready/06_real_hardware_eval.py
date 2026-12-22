"""
Pipeline Step 6: True Zero-Shot Sim-to-Real Cross-Domain Evaluation on Physical Hardware
Target: IEEE DataPort UAV Attack Dataset (Holybro S500 Quadcopter + Pixhawk 4 + HackRF One RF Spoofing)
Ingests raw multi-rate PX4 ULog topics strictly causally onto the 20 Hz telemetry grid:
  - sensor_combined_0.csv   (~200 Hz) -> causal 50 ms box-average anti-aliasing filter
  - vehicle_attitude_0.csv  (~20 Hz)  -> causal zero-order hold (ZOH)
  - vehicle_gps_position_0.csv (~1 Hz)-> causal event-synchronized GNSS arrival
Uses the EXACT SAME 16-channel feature formulation & sigma_a = 0.8 m/s^2 acceleration residual as simulation
(100% resolving Issue 8 & Table IV/VI consistency, with zero model retraining and zero feature substitution).
"""

import os
import glob
import argparse
import importlib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from model import SingleStreamGMPDetector

proc = importlib.import_module("01_process_data")
ev_main = importlib.import_module("03_eval_main")

rotate_body_to_ned_horiz = proc.rotate_body_to_ned_horiz
compute_multirate_causal_kinematics = proc.compute_multirate_causal_kinematics
build_16ch_windows = proc.build_16ch_windows
compute_initial_baseline = ev_main.compute_initial_baseline
parse_chunk_id = ev_main.parse_chunk_id


def ingest_raw_ulog_multirate(ulog_dir, spoof_onset_sec=None, target_dt=0.05, window_size=60):
    """
    Causal multi-rate ingestion from raw PX4 ULog topic CSVs onto a synchronous 20 Hz grid.
    Zero future lookahead (no non-causal np.interp or central np.gradient).
    """
    sc_path  = glob.glob(os.path.join(ulog_dir, "*sensor_combined_0.csv"))[0]
    att_path = glob.glob(os.path.join(ulog_dir, "*vehicle_attitude_0.csv"))[0]
    gps_path = glob.glob(os.path.join(ulog_dir, "*vehicle_gps_position_0.csv"))[0]

    sc  = pd.read_csv(sc_path)
    att = pd.read_csv(att_path)
    gps = pd.read_csv(gps_path)

    # Common time origin aligned to the merged reference timestamp if available
    merged_candidates = glob.glob(os.path.join(ulog_dir, "Processed", "*merged*.csv"))
    if merged_candidates:
        df_m = pd.read_csv(merged_candidates[0], usecols=['timestamp', 'label'])
        t0_us = int(df_m['timestamp'].iloc[0])
        if spoof_onset_sec is None and (df_m['label'] == 'malicious').any():
            t_mal_us = int(df_m.loc[df_m['label'] == 'malicious', 'timestamp'].iloc[0])
            spoof_onset_sec = (t_mal_us - t0_us) / 1e6
    else:
        t0_us = max(int(sc['timestamp'].iloc[0]), int(att['timestamp'].iloc[0]), int(gps['timestamp'].iloc[0]))

    sc_t  = (sc['timestamp'].values - t0_us) / 1e6
    att_t = (att['timestamp'].values - t0_us) / 1e6
    gps_t = (gps['timestamp'].values - t0_us) / 1e6

    t_start = max(0.0, float(sc_t[0]), float(att_t[0]), float(gps_t[0])) + target_dt
    t_end   = min(float(sc_t[-1]), float(att_t[-1]), float(gps_t[-1]))
    t_grid  = np.arange(t_start, t_end, target_dt, dtype=np.float64)
    N = len(t_grid)

    # 1. 200 Hz IMU -> 20 Hz causal 50 ms anti-aliasing box-average over (t_k - 0.05, t_k]
    imu_acc = np.zeros((N, 3), dtype=np.float64)
    imu_gyro = np.zeros((N, 3), dtype=np.float64)
    sc_acc = sc[['accelerometer_m_s2[0]', 'accelerometer_m_s2[1]', 'accelerometer_m_s2[2]']].values
    sc_gyr = sc[['gyro_rad[0]', 'gyro_rad[1]', 'gyro_rad[2]']].values

    s_idx = np.searchsorted(sc_t, t_grid - target_dt, side='right')
    e_idx = np.searchsorted(sc_t, t_grid, side='right')
    for k in range(N):
        if e_idx[k] > s_idx[k]:
            imu_acc[k]  = np.mean(sc_acc[s_idx[k]:e_idx[k]], axis=0)
            imu_gyro[k] = np.mean(sc_gyr[s_idx[k]:e_idx[k]], axis=0)
        elif k > 0:
            imu_acc[k]  = imu_acc[k - 1]
            imu_gyro[k] = imu_gyro[k - 1]
        else:
            imu_acc[k]  = sc_acc[0]
            imu_gyro[k] = sc_gyr[0]

    # 2. 20 Hz Attitude quaternion -> causal zero-order hold (latest sample <= t_k)
    att_idx = np.clip(np.searchsorted(att_t, t_grid, side='right') - 1, 0, len(att_t) - 1)
    attitude_q = att[['q[0]', 'q[1]', 'q[2]', 'q[3]']].values[att_idx]

    # 3. 1.0 Hz GNSS -> causal zero-order hold (latest packet <= t_k; updates detected causally)
    gps_idx = np.clip(np.searchsorted(gps_t, t_grid, side='right') - 1, 0, len(gps_t) - 1)
    gps_vn  = gps['vel_n_m_s'].values[gps_idx]
    gps_ve  = gps['vel_e_m_s'].values[gps_idx]
    lat_deg = gps['lat'].values[gps_idx] * 1e-7
    lon_deg = gps['lon'].values[gps_idx] * 1e-7

    # 4. Exact same causal multi-rate observer & 16-channel window builder as simulation!
    a_imu_n, a_imu_e = rotate_body_to_ned_horiz(attitude_q, imu_acc)
    ev_norm, ep_norm, d_ev, r_kin, _, _ = compute_multirate_causal_kinematics(
        t_grid, a_imu_n, a_imu_e, gps_vn, gps_ve, lat_deg, lon_deg
    )

    X = build_16ch_windows(
        imu_acc, imu_gyro, attitude_q, gps_vn, gps_ve, t_grid,
        ev_norm, ep_norm, d_ev, r_kin, window_size=window_size, dt_nom=target_dt
    )

    t_win = t_grid[window_size - 1:]
    if spoof_onset_sec is not None:
        y_frame = (t_win >= spoof_onset_sec).astype(np.int64)
    else:
        y_frame = np.zeros(len(t_win), dtype=np.int64)

    return X, y_frame, t_win, spoof_onset_sec


def evaluate_physical_flight(model, X_raw, y_frame, mean, std, device='cuda',
                             in_channels=16, use_mad=True, ramp_mode="branch3_only",
                             fixed_thresholds=None, channel_indices=None, neutralize_c13_c14=False):
    N = len(y_frame)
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
    c15 = X_raw[:, 15, -1] if X_raw.shape[1] >= 16 else np.zeros(N, dtype=np.float32)

    cal_seg = innov_score[calib_start:calib_end]
    q75 = np.percentile(cal_seg, 75)
    baseline_level, sigma_robust = compute_initial_baseline(cal_seg[cal_seg <= q75])
    kcr_base = float(np.median(c15[calib_start:calib_end])) if has_kcr else 0.06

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
    strict_hist, loose_hist = [], []
    ft_s, ft_l, ft_k = fixed_thresholds if fixed_thresholds is not None else ev_main.FAIR_FIXED_THRESHOLDS

    # Identical gating parameters as 03_eval_main.py (strict zero-shot transfer!)
    for i in range(calib_end, N):
        if use_mad:
            cur_strict_gate = float(np.clip(baseline_level + 2.4 * sigma_robust, 0.0800, 0.4800))
            cur_loose_gate  = float(np.clip(baseline_level + 1.0 * sigma_robust, 0.0500, 0.3200))
            kcr_gate        = float(np.clip(1.05 * kcr_base, 0.0550, 0.3200))
            if p_attack[i] < 0.15:
                dev = abs(innov_score[i] - baseline_level)
                if innov_score[i] < cur_strict_gate:
                    baseline_level = (1.0 - alpha_track) * baseline_level + alpha_track * innov_score[i]
                sigma_robust = float(np.clip((1.0 - alpha_track) * sigma_robust + alpha_track * min(1.4826 * dev, 0.25), 0.0100, 0.2500))
                if has_kcr and c15[i] < 0.45:
                    kcr_base = (1.0 - alpha_track) * kcr_base + alpha_track * float(c15[i])
        else:
            cur_strict_gate = ft_s
            cur_loose_gate  = ft_l
            kcr_gate        = ft_k

        strict_hist.append(cur_strict_gate)
        loose_hist.append(cur_loose_gate)

        new_gnss_pkt = (
            (abs(X_raw[i, 0, -1] - X_raw[i - 1, 0, -1]) > 1e-7) or
            (abs(X_raw[i, 13, -1] - X_raw[i - 1, 13, -1]) > 1e-7) or
            (abs(X_raw[i, 14, -1] - X_raw[i - 1, 14, -1]) > 1e-7)
        )

        if has_kcr:
            cond_step = (p_step[i] >= 0.70 and innov_score[i] >= cur_loose_gate and c15[i] >= max(0.10, kcr_gate))
            b1 = (p_ramp[i] >= 0.84 and innov_score[i] >= cur_loose_gate and c15[i] >= kcr_gate)
            b2 = (p_ramp[i] >= 0.70 and innov_score[i] >= cur_strict_gate and c15[i] >= 0.85 * kcr_gate)
            b3 = (p_ramp[i] >= 0.90 and innov_score[i] >= 0.35 * cur_loose_gate and c15[i] >= kcr_gate)
        else:
            cond_step = (p_step[i] >= 0.70 and innov_score[i] >= cur_loose_gate)
            b1 = (p_ramp[i] >= 0.84 and innov_score[i] >= cur_loose_gate)
            b2 = (p_ramp[i] >= 0.70 and innov_score[i] >= cur_strict_gate)
            b3 = (p_ramp[i] >= 0.90 and innov_score[i] >= 0.35 * cur_loose_gate)

        step_hits = step_hits + 1 if cond_step else 0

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

    eval_mask = np.zeros(N, dtype=bool)
    eval_mask[calib_end:] = True
    clean_mask = (y_frame == 0) & eval_mask

    fa_frames = int(np.sum(alarm_states & clean_mask))
    clean_frames = int(np.sum(clean_mask))

    atk_indices = np.where((y_frame > 0) & eval_mask)[0]
    if len(atk_indices) > 0:
        s_idx = atk_indices[0]
        sub_alarms = np.where(alarm_states[s_idx:])[0]
        intercepted = len(sub_alarms) > 0
        ttd = float(sub_alarms[0] + 1) * 0.05 if intercepted else None
    else:
        intercepted, ttd = None, None

    return {
        'fa_frames': fa_frames,
        'clean_frames': clean_frames,
        'intercepted': intercepted,
        'ttd': ttd,
        'alarm_states': alarm_states,
        'p_attack': p_attack,
        'c15': c15,
        'mean_strict': float(np.mean(strict_hist)),
        'mean_loose': float(np.mean(loose_hist))
    }


def print_table_vi_c15_distributions(dataset_dir, phys_c15_nom, phys_c15_atk):
    test_files = [f for f in sorted(glob.glob(os.path.join(dataset_dir, "dataset_chunk_*.npz"))) if parse_chunk_id(f) >= 101]
    sim_nom, sim_atk = [], []
    for f in test_files:
        d = np.load(f)
        c15 = d['X'][:, 15, -1]
        y = d['y']
        sim_nom.append(c15[(y == 0) & (np.arange(len(y)) >= 140)])
        sim_atk.append(c15[y > 0])
    sim_nom = np.concatenate(sim_nom)
    sim_atk = np.concatenate(sim_atk)

    def stats_vec(v):
        return np.median(v), np.percentile(v, 5), np.percentile(v, 95), np.mean(v > 0.95) * 100.0

    sn = stats_vec(sim_nom)
    pn = stats_vec(phys_c15_nom)
    sa = stats_vec(sim_atk)
    pa = stats_vec(phys_c15_atk)

    print("\n" + "=" * 88)
    print("【跨物理域归一化运动学残差 c15 分布对比表 (Table VI — 统一加速度量纲 σ_a = 0.8 m/s²)】")
    print("=" * 88)
    print(f"{'Statistic':<16} | {'Sim. nominal':>14} | {'Physical nominal':>16} | {'Sim. attack':>14} | {'Physical attack':>15}")
    print("-" * 88)
    print(f"{'Median':<16} | {sn[0]:>14.4f} | {pn[0]:>16.4f} | {sa[0]:>14.4f} | {pa[0]:>15.4f}")
    print(f"{'P5':<16} | {sn[1]:>14.4f} | {pn[1]:>16.4f} | {sa[1]:>14.4f} | {pa[1]:>15.4f}")
    print(f"{'P95':<16} | {sn[2]:>14.4f} | {pn[2]:>16.4f} | {sa[2]:>14.4f} | {pa[2]:>15.4f}")
    print(f"{'c15 > 0.95':<16} | {sn[3]:>13.2f}% | {pn[3]:>15.2f}% | {sa[3]:>13.2f}% | {pa[3]:>14.2f}%")
    print("=" * 88)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-fig", action="store_true", help="Skip saving fig5_ieee_dataport_eval.png")
    args, _ = parser.parse_known_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(base_dir, "models", "spoofing_detector_60frame_weights.pth")
    scaler_path  = os.path.join(base_dir, "scaler_params_60frame.npz")

    live_root = os.path.join(base_dir, "IEEEDataport", "UAVAttackData", "Live GPS Spoofing and Jamming")
    spoof_dir = os.path.join(live_root, "GPS Spoofing")
    benign_dir = os.path.join(live_root, "Benign Flight")

    model = SingleStreamGMPDetector(in_channels=16, seq_len=60, num_classes=3).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    scaler = np.load(scaler_path)
    mean, std = scaler['mean'][:, None], scaler['std'][:, None]

    print("=" * 90)
    print("[*] 正在执行 IEEE DataPort 原始多速率 ULog 零样本跨域物理验证 (Holybro S500 + HackRF)...")
    print("=" * 90)

    X_sp, y_sp, t_sp, onset_sec = ingest_raw_ulog_multirate(spoof_dir)
    res_sp = evaluate_physical_flight(model, X_sp, y_sp, mean, std, device=device, ramp_mode="branch3_only")

    X_bn, y_bn, t_bn, _ = ingest_raw_ulog_multirate(benign_dir, spoof_onset_sec=None)
    res_bn = evaluate_physical_flight(model, X_bn, y_bn, mean, std, device=device, ramp_mode="branch3_only")

    far_sp = res_sp['fa_frames'] / res_sp['clean_frames'] * 100.0
    far_bn = res_bn['fa_frames'] / res_bn['clean_frames'] * 100.0
    comb_fa = res_sp['fa_frames'] + res_bn['fa_frames']
    comb_cl = res_sp['clean_frames'] + res_bn['clean_frames']
    far_comb = comb_fa / comb_cl * 100.0

    print(f" • 实机欺骗航次 (GPS Spoofing Log, 注入起点 t = {onset_sec:.2f} s):")
    print(f"   - Event Recall : {'100.00% (1/1 截获)' if res_sp['intercepted'] else '0.00%'}")
    print(f"   - Time-to-Detect: {res_sp['ttd']:.3f} s ({int(round(res_sp['ttd']/0.05))} 帧)")
    print(f"   - Pre-Attack FAR: {far_sp:.4f}% ({res_sp['fa_frames']}/{res_sp['clean_frames']} 窗)")
    print(f" • 实机纯正常航次 (Benign Flight Log, 246 s 全程机动):")
    print(f"   - Benign FAR    : {far_bn:.4f}% ({res_bn['fa_frames']}/{res_bn['clean_frames']} 窗)")
    print(f" • 实机双航次综合正常巡航 FAR: {far_comb:.4f}% ({comb_fa}/{comb_cl} 窗)")

    phys_nom_c15 = np.concatenate([
        res_sp['c15'][(y_sp == 0) & (np.arange(len(y_sp)) >= 140)],
        res_bn['c15'][140:]
    ])
    phys_atk_c15 = res_sp['c15'][y_sp > 0]
    print_table_vi_c15_distributions(os.path.join(base_dir, "datasets_60frame"), phys_nom_c15, phys_atk_c15)

    if not args.no_fig:
        # Render publication-grade Fig. 5
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
        plt.rcParams['axes.unicode_minus'] = False
        plt.figure(figsize=(11, 4.2), dpi=300)

        latched_alarm = np.maximum.accumulate(res_sp['alarm_states'].astype(int))
        al_indices = np.where(res_sp['alarm_states'])[0]
        t_latch_s = float(t_sp[al_indices[0]]) if len(al_indices) > 0 else float(onset_sec)
        plt.plot(t_sp, res_sp['p_attack'], label=r'Posterior Attack Probability ($p_{\mathrm{attack}}$)', color='#1f77b4', linewidth=1.5, alpha=0.88)
        plt.plot(t_sp, res_sp['c15'], label=r'Kinematic Consistency Residual ($c_{15}, \sigma_a = 0.8\ \mathrm{m/s}^2$)', color='#ff7f0e', linestyle='--', linewidth=1.7, alpha=0.9)
        plt.fill_between(t_sp, 0, 1, where=(y_sp > 0), color='#d62728', alpha=0.18, label=f'Ground Truth HackRF Spoofing ($t \\geq {onset_sec:.2f}\\,\\mathrm{{s}}$)')
        plt.step(t_sp, latched_alarm * 0.96, where='post', label='KineShield Latch Alarm', color='#2ca02c', linewidth=2.1)
        if res_sp['ttd'] is not None:
            plt.annotate(
                f'Latched (t = {t_latch_s:.2f} s)\n'
                f'TTD = {res_sp["ttd"]:.3f} s\n'
                f'Pre-Attack FP = {res_sp["fa_frames"]}/{res_sp["clean_frames"]:,}',
                xy=(t_latch_s, 0.68), xytext=(105.5, 0.66),
                ha='center', va='center', fontsize=8.6, fontweight='bold', color='#1b7a1b',
                bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#2ca02c', alpha=0.92),
                arrowprops=dict(arrowstyle='->', color='#2ca02c', lw=1.4),
            )
        print(f" • Fig. 5 Latch Timestamp: t = {t_latch_s:.2f} s | TTD = {res_sp['ttd']:.3f} s | Pre-Attack FP = {res_sp['fa_frames']}/{res_sp['clean_frames']}")

        plt.xlabel('Flight Time (seconds)', fontsize=11)
        plt.ylabel('Score / Probability', fontsize=11)
        plt.ylim(-0.05, 1.05)
        plt.xlim(t_sp[0], t_sp[-1])
        plt.title('Zero-Shot Sim-to-Real Transfer: Multi-Rate Causal Defense Response on Holybro S500 (IEEE DataPort)', fontsize=11.5, fontweight='bold')
        plt.legend(loc='upper left', frameon=True, fontsize=9.2)
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()

        out_fig = os.path.join(base_dir, "fig5_ieee_dataport_eval.png")
        plt.savefig(out_fig, dpi=300)
        plt.close()
        print(f"\n[✓] 更新版 Fig. 5 已保存至: {out_fig}")
    else:
        print("\n[*] --no-fig enabled: skipped modifying fig5_ieee_dataport_eval.png")


if __name__ == '__main__':
    main()
