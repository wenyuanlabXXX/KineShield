"""
Pipeline Step 7: End-to-End Single-Thread CPU Complexity & Streaming Latency Benchmark
Evaluates:
  1. Exact streaming-vs-offline feature parity (< 1e-5 max abs error across all 16 channels,
     specifically c10 running causal cumsum vector, c11 frame-indexed OLS slope / 0.05 broadcast,
     and c12 clipped log energy ratio broadcast).
  2. Precomputed-Window Inference+Gating AND True End-to-End Streaming Telemetry Step
     (Quaternion Projection + Multi-Rate Causal Observer & KCR + Incremental 16x60 Ring-Buffer
      Feature Engineering + Standardization + Neural Forward Pass + Online MAD 1-Branch Dual-Gating).
  3. 1D-CNN (KineShield) vs capacity-matched 2-Layer Unidirectional GRU and Dilated TCN
     under single-thread FP32 CPU execution (batch_size=1, 3 runs x (300 warm-up + 3,000 timed steps)).
"""

import os
import math
import time
import platform
import numpy as np


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_macs(arch_type="cnn", in_channels=16, seq_len=60):
    if arch_type in ("cnn", "tcn"):
        total = in_channels * 64 * 5 * seq_len
        total += 64 * 128 * 5 * seq_len
        total += 128 * 128 * 3 * seq_len
        total += 128 * 64 + 64 * 3
        return total
    elif arch_type == "gru":
        h = 100
        l0 = 3 * (in_channels * h + h * h) * seq_len
        l1 = 3 * (h * h + h * h) * seq_len
        fc = h * 64 + 64 * 3
        return l0 + l1 + fc
    return 0


class StreamingFeatureFrontend:
    """
    Strictly causal 1-step-at-a-time streaming telemetry frontend matching 01_process_data.py
    to float32 numerical precision (< 1e-5 across all 16 channels).
    """

    def __init__(self, in_channels=16, window_size=60, dt_nom=0.05):
        self.in_channels = in_channels
        self.L = window_size
        self.dt_nom = np.float32(dt_nom)
        self.win_buf = np.zeros((1, in_channels, window_size), dtype=np.float32)
        self.ev_ring = np.zeros(window_size, dtype=np.float32)

        t_idx = np.arange(window_size, dtype=np.float32) - (window_size - 1) / 2.0
        self.slope_w = t_idx / (np.sum(t_idx ** 2) + np.float32(1e-6))

        self.initialized = False
        self.step_count = 0
        self.lat0 = 0.0
        self.lon0 = 0.0
        self.cos_lat = 1.0
        self.vp_n = 0.0
        self.vp_e = 0.0
        self.pp_n = 0.0
        self.pp_e = 0.0
        self.ba_n = 0.0
        self.ba_e = 0.0

        self.prev_ts = 0.0
        self.last_gps_ts = 0.0
        self.last_gvn = 0.0
        self.last_gve = 0.0
        self.prev_gvn = 0.0
        self.prev_gve = 0.0
        self.prev_lat = 0.0
        self.prev_lon = 0.0

        self.cur_ev_norm = 0.0
        self.prev_ev_norm = 0.0
        self.cur_ep_norm = 0.0
        self.cur_d_ev = 0.0
        self.cur_rkin = 0.0
        self.acc_sum_n = 0.0
        self.acc_sum_e = 0.0
        self.acc_cnt = 0

    def step(self, ax, ay, az, gx, gy, gz, qw, qx, qy, qz, gvn, gve, lat_deg, lon_deg, ts):
        # 1. Body-to-NED horizontal acceleration & Euler angles
        r11 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r12 = 2.0 * (qx * qy - qw * qz)
        r13 = 2.0 * (qx * qz + qw * qy)
        r21 = 2.0 * (qx * qy + qw * qz)
        r22 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r23 = 2.0 * (qy * qz - qw * qx)
        an = r11 * ax + r12 * ay + r13 * az
        ae = r21 * ax + r22 * ay + r23 * az

        roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))

        new_pkt = False
        if not self.initialized:
            self.initialized = True
            self.lat0 = float(lat_deg)
            self.lon0 = float(lon_deg)
            self.cos_lat = max(math.cos(math.radians(self.lat0)), 1e-4)
            self.vp_n, self.vp_e = float(gvn), float(gve)
            self.pp_n, self.pp_e = 0.0, 0.0
            self.ba_n, self.ba_e = 0.0, 0.0
            self.prev_ts = float(ts)
            self.last_gps_ts = float(ts)
            self.last_gvn, self.last_gve = float(gvn), float(gve)
            self.prev_gvn, self.prev_gve = float(gvn), float(gve)
            self.prev_lat, self.prev_lon = float(lat_deg), float(lon_deg)
        else:
            dt = min(0.20, max(1e-4, float(ts) - self.prev_ts))
            an_c = float(an) - self.ba_n
            ae_c = float(ae) - self.ba_e
            self.pp_n += self.vp_n * dt + 0.5 * an_c * dt * dt
            self.pp_e += self.vp_e * dt + 0.5 * ae_c * dt * dt
            self.vp_n += an_c * dt
            self.vp_e += ae_c * dt
            self.acc_sum_n += float(an)
            self.acc_sum_e += float(ae)
            self.acc_cnt += 1

            gps_upd = (
                (abs(float(gvn) - self.prev_gvn) > 1e-12) or
                (abs(float(gve) - self.prev_gve) > 1e-12) or
                (abs(float(lat_deg) - self.prev_lat) > 1e-12) or
                (abs(float(lon_deg) - self.prev_lon) > 1e-12)
            )
            dt_g = float(ts) - self.last_gps_ts
            if gps_upd and dt_g >= 0.04:
                new_pkt = True
                pn = (float(lat_deg) - self.lat0) * 111132.92
                pe = (float(lon_deg) - self.lon0) * (111412.84 * self.cos_lat)
                evn, eve = float(gvn) - self.vp_n, float(gve) - self.vp_e
                epn, epe = pn - self.pp_n, pe - self.pp_e

                new_ev_norm = math.hypot(evn, eve)
                self.cur_ep_norm = math.hypot(epn, epe)
                self.cur_d_ev = (new_ev_norm - self.prev_ev_norm) / dt_g
                self.prev_ev_norm = new_ev_norm
                self.cur_ev_norm = new_ev_norm

                agn = (float(gvn) - self.last_gvn) / dt_g
                age = (float(gve) - self.last_gve) / dt_g
                ain = (self.acc_sum_n / self.acc_cnt) - self.ba_n
                aie = (self.acc_sum_e / self.acc_cnt) - self.ba_e
                self.cur_rkin = math.hypot(agn - ain, age - aie)

                self.vp_n += 0.45 * evn
                self.vp_e += 0.45 * eve
                self.pp_n += 0.55 * epn
                self.pp_e += 0.55 * epe
                if self.cur_rkin < 0.35:
                    self.ba_n = max(-0.40, min(0.40, self.ba_n - 0.02 * evn))
                    self.ba_e = max(-0.40, min(0.40, self.ba_e - 0.02 * eve))

                self.last_gps_ts = float(ts)
                self.last_gvn, self.last_gve = float(gvn), float(gve)
                self.acc_sum_n, self.acc_sum_e, self.acc_cnt = 0.0, 0.0, 0

            self.prev_ts = float(ts)
            self.prev_gvn, self.prev_gve = float(gvn), float(gve)
            self.prev_lat, self.prev_lon = float(lat_deg), float(lon_deg)

        self.step_count += 1
        ev_f32 = np.float32(self.cur_ev_norm)
        self.ev_ring[:-1] = self.ev_ring[1:]
        self.ev_ring[-1] = ev_f32
        self.win_buf[:, :, :-1] = self.win_buf[:, :, 1:]

        w_last = self.win_buf[0, :, -1]
        w_last[0] = math.tanh(float(ev_f32) / 1.5)
        w_last[1] = math.tanh(float(np.float32(self.cur_d_ev)) / 2.0)
        w_last[2] = math.tanh(float(np.float32(self.cur_ep_norm)) / 3.0)
        w_last[3] = math.tanh(float(ax) / 5.0)
        w_last[4] = math.tanh(float(ay) / 5.0)
        w_last[5] = math.tanh(float(gz))
        w_last[6] = pitch
        w_last[7] = roll
        w_last[8] = math.tanh(float(gx))
        w_last[9] = math.tanh(float(gy))
        if self.in_channels >= 14:
            w_last[13] = math.tanh(float(gvn) / 15.0)
            w_last[14] = math.tanh(float(gve) / 15.0)
        if self.in_channels >= 16:
            w_last[15] = math.tanh(float(np.float32(self.cur_rkin)) / 0.8)

        # Window-level statistics c10, c11, c12 matching 01_process_data.py identically
        self.win_buf[0, 10, :] = np.tanh(np.cumsum(self.ev_ring * self.dt_nom) / np.float32(5.0))
        slope_ev = float(np.dot(self.slope_w, self.ev_ring))
        self.win_buf[0, 11, :] = math.tanh(slope_ev / 0.05)
        half = self.L // 2
        e_pre = float(np.dot(self.ev_ring[:half], self.ev_ring[:half])) + 1e-6
        e_post = float(np.dot(self.ev_ring[half:], self.ev_ring[half:])) + 1e-6
        mer_ratio = min(1e4, max(1e-4, e_post / e_pre))
        self.win_buf[0, 12, :] = math.tanh(0.5 * math.log(mer_ratio))

        isc = max(self.cur_ev_norm, 0.35 * self.cur_ep_norm)
        c15 = float(w_last[15]) if self.in_channels >= 16 else 0.08
        return self.win_buf, isc, c15, new_pkt


def verify_streaming_parity(raw_npz_path, dataset_npz_path, max_tol=1e-5):
    """Replays a full raw sortie frame-by-frame through StreamingFeatureFrontend and compares against offline 01_process_data.py."""
    raw = np.load(raw_npz_path)["raw_data"]
    X_off = np.load(dataset_npz_path)["X"]
    L = X_off.shape[2]

    fe = StreamingFeatureFrontend(in_channels=16, window_size=L, dt_nom=0.05)
    ts_arr = raw[:, 20] - raw[0, 20]
    X_stream = np.zeros_like(X_off)

    for k in range(len(raw)):
        win_buf, _, _, _ = fe.step(
            raw[k, 0], raw[k, 1], raw[k, 2],
            raw[k, 3], raw[k, 4], raw[k, 5],
            raw[k, 6], raw[k, 7], raw[k, 8], raw[k, 9],
            raw[k, 10], raw[k, 11], raw[k, 13], raw[k, 14], ts_arr[k]
        )
        if k >= L - 1:
            X_stream[k - (L - 1)] = win_buf[0]

    per_ch = [float(np.max(np.abs(X_stream[:, c, :] - X_off[:, c, :]))) for c in range(16)]
    max_all = max(per_ch)
    assert max_all < max_tol, f"Streaming parity failed: max_abs_diff={max_all:.3e} >= {max_tol}"
    return {
        "raw_file": os.path.basename(raw_npz_path),
        "dataset_file": os.path.basename(dataset_npz_path),
        "num_windows_checked": int(len(X_off)),
        "max_abs_diff_all": float(max_all),
        "c10_max_diff": per_ch[10],
        "c11_max_diff": per_ch[11],
        "c12_max_diff": per_ch[12],
        "per_channel_max_abs_diff": per_ch,
        "passed": bool(max_all < max_tol),
    }


def run_benchmark(model, in_channels=16, gate_mode="adaptive", include_frontend=False, warmup=300, num_passes=3000):
    import torch
    torch.set_num_threads(1)
    model.eval()

    mean_np = np.zeros((1, in_channels, 1), dtype=np.float32)
    std_np = np.ones((1, in_channels, 1), dtype=np.float32)
    fe = StreamingFeatureFrontend(in_channels=in_channels, window_size=60, dt_nom=0.05)
    # Seed ring buffers with non-zero realistic values
    fe.ev_ring[:] = np.abs(np.random.randn(60).astype(np.float32) * 0.08) + 0.02
    fe.win_buf[:] = np.random.randn(1, in_channels, 60).astype(np.float32) * 0.15

    base_lvl, sig_rob, kcr_base = 0.06, 0.03, 0.08
    sh, rh, rgps = 0, 0, 0
    alpha = 0.02
    step_idx = 0

    def single_step():
        nonlocal base_lvl, sig_rob, kcr_base, sh, rh, rgps, step_idx
        step_idx += 1

        if include_frontend:
            ts = step_idx * 0.05
            gvn = 5.05 if (step_idx % 8 == 0) else fe.prev_gvn
            win_buf, isc, c15, new_pkt = fe.step(
                0.42, -0.31, -9.79, 0.05, -0.03, 0.12,
                0.996, 0.045, -0.035, 0.065,
                gvn, 1.98, 22.50001 + (step_idx // 8) * 1e-6, 113.90001, ts
            )
        else:
            win_buf = fe.win_buf
            isc = 0.08
            c15 = 0.12
            new_pkt = (step_idx % 8 == 0)

        x_norm = (win_buf - mean_np) / std_np
        bx = torch.from_numpy(x_norm)
        with torch.no_grad():
            probs = torch.softmax(model(bx), dim=-1)[0].numpy()
        pred_cls = int(np.argmax(probs))

        if gate_mode == "fixed":
            lg, kg = 0.100, 0.150
            sh = sh + 1 if (probs[2] >= 0.70 and isc >= lg and c15 >= max(0.10, kg)) else 0
            cr = (probs[1] >= 0.90 and isc >= 0.35 * lg and c15 >= kg)
            if cr:
                rgps = 1 if rh == 0 else (rgps + (1 if new_pkt else 0))
                rh += 1
            else:
                rh, rgps = 0, 0
            _ = (sh >= 2) or (rh >= 15 and rgps >= 2)
        elif gate_mode == "adaptive":
            p_atk = float(probs[1] + probs[2])
            sg = min(max(base_lvl + 2.4 * sig_rob, 0.08), 0.48)
            lg = min(max(base_lvl + 1.0 * sig_rob, 0.05), 0.32)
            kg = min(max(1.05 * kcr_base, 0.055), 0.32)
            if p_atk < 0.15:
                dev = abs(isc - base_lvl)
                if isc < sg:
                    base_lvl = (1.0 - alpha) * base_lvl + alpha * isc
                sig_rob = min(max((1.0 - alpha) * sig_rob + alpha * min(1.4826 * dev, 0.25), 0.01), 0.25)
                if c15 < 0.45:
                    kcr_base = (1.0 - alpha) * kcr_base + alpha * c15
            sh = sh + 1 if (probs[2] >= 0.70 and isc >= lg and c15 >= max(0.10, kg)) else 0
            # Default 1-Branch (Branch 3 only) ramp gate
            cr = (probs[1] >= 0.90 and isc >= 0.35 * lg and c15 >= kg)
            if cr:
                rgps = 1 if rh == 0 else (rgps + (1 if new_pkt else 0))
                rh += 1
            else:
                rh, rgps = 0, 0
            _ = (sh >= 2) or (rh >= 15 and rgps >= 2)
        return pred_cls

    run_means = []
    for _ in range(3):
        for _ in range(warmup):
            single_step()
        t_start = time.perf_counter()
        for _ in range(num_passes):
            single_step()
        t_end = time.perf_counter()
        run_means.append((t_end - t_start) * 1000.0 / num_passes)

    step_times_ms = []
    for _ in range(num_passes):
        ts0 = time.perf_counter()
        single_step()
        ts1 = time.perf_counter()
        step_times_ms.append((ts1 - ts0) * 1000.0)
    arr = np.array(step_times_ms, dtype=np.float64)
    return float(np.mean(run_means)), float(np.std(run_means)), float(np.percentile(arr, 95)), float(np.percentile(arr, 99))


def main():
    import torch
    from model import SingleStreamGMPDetector, SingleStreamGRUDetector, SingleStreamTCNDetector
    torch.set_num_threads(1)
    base_dir = os.path.dirname(os.path.abspath(__file__))

    parity = verify_streaming_parity(
        os.path.join(base_dir, "raw_datasets", "raw_flight_chunk_125.npz"),
        os.path.join(base_dir, "datasets_60frame", "dataset_chunk_125.npz"),
    )
    print(f"[Parity Check Sortie 125] Max abs diff across all 16 channels = {parity['max_abs_diff_all']:.3e} "
          f"(c10={parity['c10_max_diff']:.3e}, c11={parity['c11_max_diff']:.3e}, c12={parity['c12_max_diff']:.3e}) -> PASS")

    m15 = SingleStreamGMPDetector(in_channels=15, seq_len=60, num_classes=3).to('cpu')
    m16 = SingleStreamGMPDetector(in_channels=16, seq_len=60, num_classes=3).to('cpu')
    mgru = SingleStreamGRUDetector(in_channels=16, seq_len=60, num_classes=3).to('cpu')
    mtcn = SingleStreamTCNDetector(in_channels=16, seq_len=60, num_classes=3).to('cpu')

    configs = [
        ("15-ch CNN (window only)",                 m15,  "cnn", 15, None,       False),
        ("16-ch CNN (window only)",                 m16,  "cnn", 16, None,       False),
        ("16-ch CNN + fixed gate (window only)",    m16,  "cnn", 16, "fixed",    False),
        ("16-ch CNN + adaptive gate (window only)", m16,  "cnn", 16, "adaptive", False),
        ("KineShield Full Streaming End-to-End",    m16,  "cnn", 16, "adaptive", True),
        ("Dilated TCN Full Streaming End-to-End",   mtcn, "tcn", 16, "adaptive", True),
        ("2-Layer GRU Full Streaming End-to-End",   mgru, "gru", 16, "adaptive", True),
    ]

    print("=" * 128)
    print(f"[*] 单线程 FP32 CPU 计算复杂度与全链路耗时测试 (PyTorch {torch.__version__} | {platform.processor()} | 1-Branch Gate)")
    print("=" * 128)
    print(f"{'Configuration':<40} | {'Params':>9} | {'FP32 KiB':>8} | {'MMACs':>6} | {'Latency (ms)':>16} | {'P95 / P99 (ms)':>15} | {'Period Ratio'}")
    print("-" * 128)
    for name, mdl, atype, ch, gmode, inc_fe in configs:
        p = count_parameters(mdl)
        kib = (p * 4) / 1024.0
        mmacs = estimate_macs(atype, ch, 60) / 1e6
        lat_m, lat_s, p95, p99 = run_benchmark(mdl, ch, gmode, include_frontend=inc_fe)
        ratio = (lat_m / 50.0) * 100.0
        print(f"{name:<40} | {p:>9,} | {kib:>8.2f} | {mmacs:>6.3f} | {f'{lat_m:.3f} +/- {lat_s:.3f}':>16} | {f'{p95:.3f} / {p99:.3f}':>15} | {ratio:>9.3f}%")
    print("=" * 128)


if __name__ == '__main__':
    main()
