"""
Pipeline Step 1: Multi-Rate Causal 16-Channel Invariant Feature Extraction & Slicing
Handles asynchronous sensor rates strictly causally (20 Hz strapdown IMU/Attitude + ~2.53 Hz GNSS)
Outputs: datasets_60frame/dataset_chunk_001..129.npz (all 129 sorties)
"""

import os
import glob
import numpy as np


def compute_signed_slope(series):
    N = len(series)
    t = np.arange(N, dtype=np.float32) - (N - 1) / 2.0
    raw_slope = float(np.sum(t * series) / (np.sum(t ** 2) + 1e-6))
    return float(np.tanh(raw_slope / 0.05))


def compute_signed_mer(series):
    half = len(series) // 2
    e_pre = np.sum(series[:half] ** 2) + 1e-6
    e_post = np.sum(series[half:] ** 2) + 1e-6
    mer_ratio = e_post / e_pre
    log_mer = np.log(np.clip(mer_ratio, 1e-4, 1e4))
    return float(np.tanh(0.5 * log_mer))


def quaternion_to_euler(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def rotate_body_to_ned_horiz(q, acc_b):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r11 = 1.0 - 2.0 * (y ** 2 + z ** 2)
    r12 = 2.0 * (x * y - w * z)
    r13 = 2.0 * (x * z + w * y)
    r21 = 2.0 * (x * y + w * z)
    r22 = 1.0 - 2.0 * (x ** 2 + z ** 2)
    r23 = 2.0 * (y * z - w * x)

    ax_b, ay_b, az_b = acc_b[:, 0], acc_b[:, 1], acc_b[:, 2]
    a_north = r11 * ax_b + r12 * ay_b + r13 * az_b
    a_east  = r21 * ax_b + r22 * ay_b + r23 * az_b
    return a_north, a_east


def compute_multirate_causal_kinematics(timestamps, a_imu_n, a_imu_e, gps_vn, gps_ve, lat_deg, lon_deg):
    """
    Strictly causal multi-rate GNSS/INS observer & Newton-Leibniz interval-matched residual:
      - Strapdown IMU propagates state at 20 Hz (dt ~ 0.05s)
      - Asynchronous GNSS packets (~2.53 Hz in Gazebo, 1.0 Hz on Holybro S500) trigger
        causal innovations (e_v, e_p), innovation rate d||e_v||/dt_gps, and interval-matched
        horizontal acceleration discrepancy r_kin (m/s^2), eliminating ZOH staircase spikes.
    """
    N = len(timestamps)
    lat0, lon0 = float(lat_deg[0]), float(lon_deg[0])
    cos_lat = max(float(np.cos(np.radians(lat0))), 1e-4)
    pn = (lat_deg - lat0) * 111132.92
    pe = (lon_deg - lon0) * (111412.84 * cos_lat)

    vp_n, vp_e = float(gps_vn[0]), float(gps_ve[0])
    pp_n, pp_e = float(pn[0]), float(pe[0])
    ba_n, ba_e = 0.0, 0.0

    ev_norm = np.zeros(N, dtype=np.float32)
    ep_norm = np.zeros(N, dtype=np.float32)
    d_ev = np.zeros(N, dtype=np.float32)
    r_kin = np.zeros(N, dtype=np.float32)
    ev_n_out = np.zeros(N, dtype=np.float32)
    ev_e_out = np.zeros(N, dtype=np.float32)

    last_gps_k = 0
    cur_ev_n, cur_ev_e = 0.0, 0.0
    cur_ev_norm, prev_ev_norm = 0.0, 0.0
    cur_ep_norm = 0.0
    cur_d_ev = 0.0
    cur_rkin = 0.0

    # Loosely-coupled GNSS/INS observer gains
    Kv, Kp, Kb = 0.45, 0.55, 0.02

    for k in range(1, N):
        dt = float(np.clip(timestamps[k] - timestamps[k - 1], 1e-4, 0.20))
        an_corr = float(a_imu_n[k]) - ba_n
        ae_corr = float(a_imu_e[k]) - ba_e

        # 1. 20 Hz causal strapdown prediction
        pp_n += vp_n * dt + 0.5 * an_corr * (dt ** 2)
        pp_e += vp_e * dt + 0.5 * ae_corr * (dt ** 2)
        vp_n += an_corr * dt
        vp_e += ae_corr * dt

        # 2. Event-triggered GNSS packet arrival check (eliminates ZOH zero-diff artifacts)
        gps_updated = (
            (abs(gps_vn[k] - gps_vn[k - 1]) > 1e-12) or
            (abs(gps_ve[k] - gps_ve[k - 1]) > 1e-12) or
            (abs(lat_deg[k] - lat_deg[k - 1]) > 1e-12) or
            (abs(lon_deg[k] - lon_deg[k - 1]) > 1e-12)
        )
        dt_g = float(timestamps[k] - timestamps[last_gps_k])

        if gps_updated and dt_g >= 0.04:
            cur_ev_n = float(gps_vn[k]) - vp_n
            cur_ev_e = float(gps_ve[k]) - vp_e
            ep_n = float(pn[k]) - pp_n
            ep_e = float(pe[k]) - pp_e

            new_ev_norm = float(np.hypot(cur_ev_n, cur_ev_e))
            cur_ep_norm = float(np.hypot(ep_n, ep_e))
            cur_d_ev = (new_ev_norm - prev_ev_norm) / dt_g
            prev_ev_norm = new_ev_norm
            cur_ev_norm = new_ev_norm

            # Newton-Leibniz interval-matched acceleration residual (units: m/s^2)
            ag_n = float(gps_vn[k] - gps_vn[last_gps_k]) / dt_g
            ag_e = float(gps_ve[k] - gps_ve[last_gps_k]) / dt_g
            ai_n = float(np.mean(a_imu_n[last_gps_k + 1 : k + 1])) - ba_n
            ai_e = float(np.mean(a_imu_e[last_gps_k + 1 : k + 1])) - ba_e
            cur_rkin = float(np.hypot(ag_n - ai_n, ag_e - ai_e))

            # Observer measurement update + bounded bias tracking under consistent motion
            vp_n += Kv * cur_ev_n
            vp_e += Kv * cur_ev_e
            pp_n += Kp * ep_n
            pp_e += Kp * ep_e
            if cur_rkin < 0.35:
                ba_n = float(np.clip(ba_n - Kb * cur_ev_n, -0.40, 0.40))
                ba_e = float(np.clip(ba_e - Kb * cur_ev_e, -0.40, 0.40))

            last_gps_k = k

        ev_n_out[k] = cur_ev_n
        ev_e_out[k] = cur_ev_e
        ev_norm[k] = cur_ev_norm
        ep_norm[k] = cur_ep_norm
        d_ev[k] = cur_d_ev
        r_kin[k] = cur_rkin

    return ev_norm, ep_norm, d_ev, r_kin, ev_n_out, ev_e_out


def build_16ch_windows(imu_acc, imu_gyro, attitude_q, gps_vn, gps_ve, timestamps,
                       ev_norm, ep_norm, d_ev, r_kin, window_size=60, dt_nom=0.05):
    """
    Constructs the exact 16-channel coordinate-free causal spatio-temporal tensor X in R^{N_win x 16 x 60}.
    Shared 1:1 between simulation and real-world Holybro S500 ULog evaluation.
    """
    roll, pitch = quaternion_to_euler(attitude_q)
    kinematic_inconsistency = np.tanh(r_kin / 0.8)  # sigma_a = 0.8 m/s^2

    N_samples = len(timestamps)
    num_windows = N_samples - window_size + 1
    X = np.zeros((num_windows, 16, window_size), dtype=np.float32)

    # Precompute per-step tanh transforms for speed and numerical exactness
    c0_all  = np.tanh(ev_norm / 1.5)
    c1_all  = np.tanh(d_ev / 2.0)
    c2_all  = np.tanh(ep_norm / 3.0)
    c3_all  = np.tanh(imu_acc[:, 0] / 5.0)
    c4_all  = np.tanh(imu_acc[:, 1] / 5.0)
    c5_all  = np.tanh(imu_gyro[:, 2] / 1.0)  # yaw rate omega_z^b
    c6_all  = pitch
    c7_all  = roll
    c8_all  = np.tanh(imu_gyro[:, 0] / 1.0)  # roll rate omega_x^b (replaces duplicate |ev|)
    c9_all  = np.tanh(imu_gyro[:, 1] / 1.0)  # pitch rate omega_y^b (replaces dead zero PWM)
    c13_all = np.tanh(gps_vn / 15.0)
    c14_all = np.tanh(gps_ve / 15.0)
    c15_all = kinematic_inconsistency

    for i in range(num_windows):
        idx_end = i + window_size
        w_ev = ev_norm[i:idx_end]

        X[i, 0, :]  = c0_all[i:idx_end]
        X[i, 1, :]  = c1_all[i:idx_end]
        X[i, 2, :]  = c2_all[i:idx_end]
        X[i, 3, :]  = c3_all[i:idx_end]
        X[i, 4, :]  = c4_all[i:idx_end]
        X[i, 5, :]  = c5_all[i:idx_end]
        X[i, 6, :]  = c6_all[i:idx_end]
        X[i, 7, :]  = c7_all[i:idx_end]
        X[i, 8, :]  = c8_all[i:idx_end]
        X[i, 9, :]  = c9_all[i:idx_end]
        X[i, 10, :] = np.tanh(np.cumsum(w_ev * dt_nom) / 5.0)
        X[i, 11, :] = compute_signed_slope(w_ev)
        X[i, 12, :] = compute_signed_mer(w_ev)
        X[i, 13, :] = c13_all[i:idx_end]
        X[i, 14, :] = c14_all[i:idx_end]
        X[i, 15, :] = c15_all[i:idx_end]

    return X


def process_chunk(raw_path, out_path, window_size=60, dt=0.05):
    data = np.load(raw_path)
    raw = data['raw_data']

    N_samples = len(raw)
    if N_samples < window_size + 10:
        return 0, 0

    imu_acc = raw[:, 0:3]
    imu_gyro = raw[:, 3:6]
    attitude_q = raw[:, 6:10]
    gps_vn = raw[:, 10]
    gps_ve = raw[:, 11]
    lat_deg = raw[:, 13]
    lon_deg = raw[:, 14]
    timestamps = raw[:, 20] - raw[0, 20]
    label_source = np.round(raw[:, 21]).astype(np.int64)
    flight_id = int(np.round(raw[0, 22]))

    a_imu_n, a_imu_e = rotate_body_to_ned_horiz(attitude_q, imu_acc)
    ev_norm, ep_norm, d_ev, r_kin, _, _ = compute_multirate_causal_kinematics(
        timestamps, a_imu_n, a_imu_e, gps_vn, gps_ve, lat_deg, lon_deg
    )

    X = build_16ch_windows(
        imu_acc, imu_gyro, attitude_q, gps_vn, gps_ve, timestamps,
        ev_norm, ep_norm, d_ev, r_kin, window_size=window_size, dt_nom=dt
    )

    num_windows = len(X)
    y = np.zeros(num_windows, dtype=np.int64)
    y_frame = label_source[window_size - 1:].astype(np.int64)

    # Isolate post-attack injector exponential-decay recovery window (delta_vel *= 0.85 while label==0)
    in_recovery_countdown = 0
    for i in range(num_windows):
        idx_end = i + window_size
        w_lbl = label_source[i:idx_end]
        step_cnt = np.sum(w_lbl == 2)
        ramp_cnt = np.sum(w_lbl == 1)

        if step_cnt >= 8:
            y[i] = 2
            in_recovery_countdown = 120  # covers ~6s of 2.5Hz exponential decay + 3s GMP window
        elif ramp_cnt >= 18:
            y[i] = 1
            in_recovery_countdown = 80
        else:
            if in_recovery_countdown > 0:
                in_recovery_countdown -= 1
                y[i] = -1
            elif step_cnt > 0 or ramp_cnt > 0:
                # Early attack onset transition frames (1..7 for step, 1..17 for ramp) excluded from nominal training
                y[i] = -1
            else:
                y[i] = 0

    flight_ids = np.full(num_windows, flight_id, dtype=np.int32)
    np.savez_compressed(out_path, X=X, y=y, y_frame=y_frame, flight_ids=flight_ids)
    return N_samples, num_windows


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "datasets_60frame")
    os.makedirs(out_dir, exist_ok=True)
    raw_files = sorted(glob.glob(os.path.join(base_dir, "raw_datasets", "raw_flight_chunk_*.npz")))

    print("=" * 85)
    print(f"[*] 启动多速率因果对齐 16 通道特征切片流水线 (共 {len(raw_files)} 个独立飞行架次)...")
    print("=" * 85)

    tot_raw, tot_win = 0, 0
    for idx, f in enumerate(raw_files, 1):
        fname = os.path.basename(f).replace("raw_flight_", "dataset_")
        out_file = os.path.join(out_dir, fname)
        n_raw, n_win = process_chunk(f, out_file)
        tot_raw += n_raw
        tot_win += n_win
        if idx % 20 == 0 or idx == len(raw_files):
            print(f"  [+] 进度: {idx:03d}/{len(raw_files):03d} 架次处理完成 ({fname})")

    print("=" * 85)
    print(f"[✓] 全部 {len(raw_files)} 架次因果切片重构完成！原始总帧数: {tot_raw:,} | 60帧滑窗总数: {tot_win:,}")
    print("=" * 85)


if __name__ == '__main__':
    main()
