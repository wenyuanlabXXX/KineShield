"""
Phase 2B Lightweight Deployment Benchmark (rev_05_onnx_benchmark.py)
Exports Seed 42..46 KineShield 1D-CNN to ONNX (FP32, and static QDQ INT8 calibrated across ALL 20 Validation
Sorties 081-100), verifies streaming c10-c12 parity (< 1e-5 max abs diff), evaluates INT8 Simulation +
Holybro S500 Physical Replay under the default 1-Branch gate, and benchmarks isolated single-thread CPU
latency + RSS memory footprint for PyTorch FP32 (CNN window/stream, TCN stream, GRU stream) AND ORT (FP32 & INT8).
Outputs:
  results/revision_audit/onnx_benchmark.json
"""

import os
import sys
import json
import glob
import time
import argparse
import subprocess
import importlib
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

OUT_DIR = os.path.join(BASE_DIR, "results", "revision_audit")
CKPT_DIR = os.path.join(BASE_DIR, "models", "revision_audit")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)


def run_worker(mode, onnx_path=None):
    import psutil
    edge = importlib.import_module("07_edge_benchmark")
    proc = psutil.Process(os.getpid())

    in_ch = 15 if mode == "torch_15ch_window" else 16
    mean_np = np.zeros((1, in_ch, 1), dtype=np.float32)
    std_np = np.ones((1, in_ch, 1), dtype=np.float32)

    fe = edge.StreamingFeatureFrontend(in_channels=in_ch, window_size=60, dt_nom=0.05)
    fe.ev_ring[:] = np.abs(np.random.randn(60).astype(np.float32) * 0.08) + 0.02
    fe.win_buf[:] = np.random.randn(1, in_ch, 60).astype(np.float32) * 0.15

    base_lvl, sig_rob, kcr_base = 0.06, 0.03, 0.08
    sh, rh, rgps = 0, 0, 0
    alpha = 0.02
    step_idx = 0

    include_frontend = mode in ("torch_stream", "torch_tcn_stream", "torch_gru_stream", "ort_fp32_stream", "ort_int8_stream")

    if mode.startswith("torch_"):
        import torch
        from model import SingleStreamGMPDetector, SingleStreamGRUDetector, SingleStreamTCNDetector
        torch.set_num_threads(1)
        if mode == "torch_tcn_stream":
            mdl = SingleStreamTCNDetector(in_channels=16, seq_len=60, num_classes=3).to("cpu")
            wpath = os.path.join(BASE_DIR, "models", "baseline_tcn_16ch_weights.pth")
        elif mode == "torch_gru_stream":
            mdl = SingleStreamGRUDetector(in_channels=16, seq_len=60, num_classes=3).to("cpu")
            wpath = os.path.join(BASE_DIR, "models", "baseline_gru_16ch_weights.pth")
        elif mode == "torch_15ch_window":
            mdl = SingleStreamGMPDetector(in_channels=15, seq_len=60, num_classes=3).to("cpu")
            wpath = os.path.join(BASE_DIR, "models", "ablation_15ch_no_kcr_weights.pth")
        else:
            mdl = SingleStreamGMPDetector(in_channels=16, seq_len=60, num_classes=3).to("cpu")
            wpath = os.path.join(BASE_DIR, "models", "spoofing_detector_60frame_weights.pth")
        mdl.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True))
        mdl.eval()

        def infer_fn(x_arr):
            with torch.no_grad():
                logits = mdl(torch.from_numpy(x_arr)).numpy()[0]
            e = np.exp(logits - np.max(logits))
            return e / np.sum(e)
    else:
        assert "torch" not in sys.modules, "PyTorch must NOT be imported in isolated ORT worker!"
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name

        def infer_fn(x_arr):
            logits = sess.run(None, {in_name: x_arr})[0][0]
            e = np.exp(logits - np.max(logits))
            return e / np.sum(e)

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
        probs = infer_fn(x_norm)

        if include_frontend:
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

    warmup, num_passes = 300, 3000
    for _ in range(warmup):
        single_step()
    t0 = time.perf_counter()
    for _ in range(num_passes):
        single_step()
    t1 = time.perf_counter()
    mean_ms = (t1 - t0) * 1000.0 / num_passes

    step_times = []
    for _ in range(num_passes):
        ts0 = time.perf_counter()
        single_step()
        ts1 = time.perf_counter()
        step_times.append((ts1 - ts0) * 1000.0)
    arr = np.array(step_times, dtype=np.float64)
    rss_mib = proc.memory_info().rss / (1024.0 * 1024.0)

    print(json.dumps({
        "mode": mode,
        "mean_ms": mean_ms,
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "rss_mib": rss_mib,
    }))


def export_quantize_and_eval():
    import torch
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
    from model import SingleStreamGMPDetector

    ev_main = importlib.import_module("03_eval_main")
    hw_eval = importlib.import_module("06_real_hardware_eval")

    torch.set_num_threads(1)
    sc = np.load(os.path.join(BASE_DIR, "scaler_params_60frame.npz"))
    mean2, std2 = sc["mean"][:, None], sc["std"][:, None]
    mean3, std3 = sc["mean"].reshape(1, -1, 1), sc["std"].reshape(1, -1, 1)

    val_files = [f for f in sorted(glob.glob(os.path.join(BASE_DIR, "datasets_60frame", "dataset_chunk_*.npz")))
                 if 81 <= ev_main.parse_chunk_id(f) <= 100]
    test_files = [f for f in sorted(glob.glob(os.path.join(BASE_DIR, "datasets_60frame", "dataset_chunk_*.npz")))
                  if ev_main.parse_chunk_id(f) >= 101]

    cal_sorties = [ev_main.parse_chunk_id(vf) for vf in val_files]
    cal_batches = []
    samples_per_sortie = 20
    for vf in val_files:
        xv_raw = np.load(vf)["X"]
        idx = np.linspace(0, len(xv_raw) - 1, samples_per_sortie, dtype=int)
        xv = ((xv_raw[idx] - mean3) / std3).astype(np.float32)
        for row in xv:
            cal_batches.append({"input": row[None, :, :]})

    class Reader(CalibrationDataReader):
        def __init__(self, items):
            self.it = iter(items)
        def get_next(self):
            return next(self.it, None)

    live_root = os.path.join(BASE_DIR, "IEEEDataport", "UAVAttackData", "Live GPS Spoofing and Jamming")
    X_sp, yf_sp, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "GPS Spoofing"))
    X_bn, yf_bn, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "Benign Flight"), spoof_onset_sec=None)

    seeds = [42, 43, 44, 45, 46]
    m_dir = os.path.join(BASE_DIR, "models")
    ms_dir = os.path.join(m_dir, "multiseed")
    ckpts = [os.path.join(m_dir, "spoofing_detector_60frame_weights.pth")] + [
        os.path.join(ms_dir, f"full_seed{s}.pth") for s in seeds[1:]
    ]

    d125 = np.load(os.path.join(BASE_DIR, "datasets_60frame", "dataset_chunk_125.npz"))
    x_test = ((d125["X"][2954:3154] - mean3) / std3).astype(np.float32)

    fp32_onnx_42 = os.path.join(CKPT_DIR, "kineshield_cnn_fp32.onnx")
    int8_onnx_42 = os.path.join(CKPT_DIR, "kineshield_cnn_int8.onnx")
    max_diff_42 = None
    int8_sim_runs = []
    int8_phys_runs = []

    for sd, cp in zip(seeds, ckpts):
        mdl = SingleStreamGMPDetector(in_channels=16, seq_len=60, num_classes=3).to("cpu")
        mdl.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
        mdl.eval()

        fp32_path = fp32_onnx_42 if sd == 42 else os.path.join(CKPT_DIR, f"kineshield_cnn_seed{sd}_fp32.onnx")
        int8_path = int8_onnx_42 if sd == 42 else os.path.join(CKPT_DIR, f"kineshield_cnn_seed{sd}_int8.onnx")

        dummy = torch.randn(1, 16, 60, dtype=torch.float32)
        torch.onnx.export(
            mdl, dummy, fp32_path,
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17, do_constant_folding=True, dynamo=False,
        )

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        if sd == 42:
            with torch.no_grad():
                pt_logits = mdl(torch.from_numpy(x_test)).numpy()
            sess = ort.InferenceSession(fp32_path, sess_options=so, providers=["CPUExecutionProvider"])
            ort_logits = sess.run(None, {"input": x_test})[0]
            max_diff_42 = float(np.max(np.abs(pt_logits - ort_logits)))
            print(f"[ONNX FP32 Seed 42] File size = {os.path.getsize(fp32_path)/1024:.2f} KiB | Max logit diff = {max_diff_42:.3e}", flush=True)

        quantize_static(
            model_input=fp32_path,
            model_output=int8_path,
            calibration_data_reader=Reader(cal_batches),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )

        sess8 = ort.InferenceSession(int8_path, sess_options=so, providers=["CPUExecutionProvider"])

        class ORTWrapper:
            def __call__(self, tensor_bx):
                arr = tensor_bx.cpu().numpy().astype(np.float32)
                out = sess8.run(None, {"input": arr})[0]
                return torch.from_numpy(out)

        w = ORTWrapper()
        fa_s, cl_s, ep_s, ic_s, at_s, ttds = 0, 0, 0, 0, 0, []
        for tf in test_files:
            r = ev_main.evaluate_flight(w, tf, mean2, std2, device="cpu", ramp_mode="branch3_only")
            fa_s += r["fa_frames"]; cl_s += r["clean_frames"]; ep_s += r["fa_episodes"]
            at_s += len(r["events"])
            for e in r["events"]:
                if e["intercepted"]:
                    ic_s += 1
                    ttds.append(e["ttd"])

        int8_sim_runs.append({
            "seed": sd,
            "file_kib": os.path.getsize(int8_path) / 1024.0,
            "recall_pct": ic_s / at_s * 100.0,
            "detected": int(ic_s),
            "total": int(at_s),
            "far_pct": fa_s / cl_s * 100.0,
            "fp_windows": int(fa_s),
            "clean_windows": int(cl_s),
            "fa_episodes": int(ep_s),
            "mean_ttd_s": float(np.mean(ttds)) if ttds else None,
            "med_ttd_s": float(np.median(ttds)) if ttds else None,
        })

        rsp = hw_eval.evaluate_physical_flight(w, X_sp, yf_sp, mean3, std3, device="cpu", ramp_mode="branch3_only")
        rbn = hw_eval.evaluate_physical_flight(w, X_bn, yf_bn, mean3, std3, device="cpu", ramp_mode="branch3_only")
        sp_clean = (yf_sp == 0) & (np.arange(len(yf_sp)) >= 140)
        bn_clean = (np.arange(len(yf_bn)) >= 140)
        sp_ep = int(np.sum(np.diff((rsp["alarm_states"] & sp_clean).astype(int), prepend=0) == 1))
        bn_ep = int(np.sum(np.diff((rbn["alarm_states"] & bn_clean).astype(int), prepend=0) == 1))
        int8_phys_runs.append({
            "seed": sd,
            "pre_attack_far_pct": rsp["fa_frames"] / rsp["clean_frames"] * 100.0,
            "pre_attack_fp_win": int(rsp["fa_frames"]),
            "pre_attack_ep": sp_ep,
            "benign_far_pct": rbn["fa_frames"] / rbn["clean_frames"] * 100.0,
            "benign_fp_win": int(rbn["fa_frames"]),
            "benign_ep": bn_ep,
            "combined_far_pct": (rsp["fa_frames"] + rbn["fa_frames"]) / (rsp["clean_frames"] + rbn["clean_frames"]) * 100.0,
            "combined_fp_win": int(rsp["fa_frames"] + rbn["fa_frames"]),
            "total_clean_win": int(rsp["clean_frames"] + rbn["clean_frames"]),
            "total_ep": sp_ep + bn_ep,
            "live_detected": bool(rsp["intercepted"]),
            "live_ttd_s": float(rsp["ttd"]) if rsp["ttd"] is not None else None,
        })
        print(f"[ONNX INT8 Seed {sd}] Sim Rec={ic_s}/{at_s} FAR={fa_s/cl_s*100:.4f}% ({fa_s}w, {ep_s}ep) | "
              f"Phys CombFAR={int8_phys_runs[-1]['combined_far_pct']:.2f}% TTD={int8_phys_runs[-1]['live_ttd_s']:.2f}s", flush=True)

    def ms_agg(rows, key):
        vals = [r[key] for r in rows if r[key] is not None]
        return [float(np.mean(vals)), float(np.std(vals))] if vals else None

    s42 = int8_sim_runs[0]
    int8_info = {
        "available": True,
        "ramp_mode": "branch3_only",
        "calibration_sorties": cal_sorties,
        "samples_per_sortie": samples_per_sortie,
        "total_calibration_windows": len(cal_batches),
        "file_kib": s42["file_kib"],
        "blind_test_recall_pct": s42["recall_pct"],
        "blind_test_detected": s42["detected"],
        "blind_test_total": s42["total"],
        "blind_test_far_pct": s42["far_pct"],
        "blind_test_fp_win": s42["fp_windows"],
        "blind_test_episodes": s42["fa_episodes"],
        "blind_test_mean_ttd_s": s42["mean_ttd_s"],
        "five_seed_sim_summary": {
            "recall_pct": ms_agg(int8_sim_runs, "recall_pct"),
            "detected": ms_agg(int8_sim_runs, "detected"),
            "far_pct": ms_agg(int8_sim_runs, "far_pct"),
            "fp_windows": ms_agg(int8_sim_runs, "fp_windows"),
            "fa_episodes": ms_agg(int8_sim_runs, "fa_episodes"),
            "mean_ttd_s": ms_agg(int8_sim_runs, "mean_ttd_s"),
        },
        "per_seed_sim": int8_sim_runs,
    }
    int8_physical_eval = {
        "ramp_mode": "branch3_only",
        "calibration_sorties": cal_sorties,
        "seed42": int8_phys_runs[0],
        "five_seed_summary": {
            "pre_attack_far_pct": ms_agg(int8_phys_runs, "pre_attack_far_pct"),
            "pre_attack_fp_win": ms_agg(int8_phys_runs, "pre_attack_fp_win"),
            "benign_far_pct": ms_agg(int8_phys_runs, "benign_far_pct"),
            "benign_fp_win": ms_agg(int8_phys_runs, "benign_fp_win"),
            "benign_ep": ms_agg(int8_phys_runs, "benign_ep"),
            "combined_far_pct": ms_agg(int8_phys_runs, "combined_far_pct"),
            "combined_fp_win": ms_agg(int8_phys_runs, "combined_fp_win"),
            "total_ep": ms_agg(int8_phys_runs, "total_ep"),
            "live_ttd_s": ms_agg(int8_phys_runs, "live_ttd_s"),
            "live_detected_count": sum(1 for r in int8_phys_runs if r["live_detected"]),
        },
        "per_seed": int8_phys_runs,
    }
    return fp32_onnx_42, max_diff_42, int8_onnx_42, int8_info, int8_physical_eval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--onnx", type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        run_worker(args.worker, args.onnx)
        return

    edge = importlib.import_module("07_edge_benchmark")
    parity = edge.verify_streaming_parity(
        os.path.join(BASE_DIR, "raw_datasets", "raw_flight_chunk_125.npz"),
        os.path.join(BASE_DIR, "datasets_60frame", "dataset_chunk_125.npz"),
    )
    print(f"[Parity Check Sortie 125] max_abs_diff={parity['max_abs_diff_all']:.3e} "
          f"(c10={parity['c10_max_diff']:.3e}, c11={parity['c11_max_diff']:.3e}, c12={parity['c12_max_diff']:.3e})", flush=True)

    fp32_onnx, max_diff, int8_onnx, int8_info, int8_physical_eval = export_quantize_and_eval()

    modes = [
        ("torch_15ch_window", None),
        ("torch_16ch_window", None),
        ("torch_stream", None),
        ("torch_tcn_stream", None),
        ("torch_gru_stream", None),
        ("ort_fp32_model", fp32_onnx),
        ("ort_fp32_stream", fp32_onnx),
        ("ort_int8_stream", int8_onnx),
    ]

    bench_results = {}
    for mode, opath in modes:
        runs = []
        for _ in range(3):
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", mode]
            if opath:
                cmd += ["--onnx", opath]
            out = subprocess.check_output(cmd, text=True).strip()
            runs.append(json.loads(out.splitlines()[-1]))
        bench_results[mode] = {
            "runs": runs,
            "mean_ms": float(np.mean([r["mean_ms"] for r in runs])),
            "std_ms": float(np.std([r["mean_ms"] for r in runs])),
            "p95_ms": float(np.mean([r["p95_ms"] for r in runs])),
            "p99_ms": float(np.mean([r["p99_ms"] for r in runs])),
            "rss_mib_mean": float(np.mean([r["rss_mib"] for r in runs])),
            "rss_mib_min": float(np.min([r["rss_mib"] for r in runs])),
            "rss_mib_max": float(np.max([r["rss_mib"] for r in runs])),
            "period_ratio_pct": float(np.mean([r["mean_ms"] for r in runs])) / 50.0 * 100.0,
        }
        b = bench_results[mode]
        print(f"[{mode:<18}] {b['mean_ms']:.3f} +/- {b['std_ms']:.3f} ms (P95={b['p95_ms']:.3f}, P99={b['p99_ms']:.3f}) | "
              f"Ratio={b['period_ratio_pct']:.3f}% | RSS={b['rss_mib_mean']:.1f} MiB", flush=True)

    # Structured PyTorch streaming summary matching Table VIII/Complexity metrics
    from model import SingleStreamGMPDetector, SingleStreamGRUDetector, SingleStreamTCNDetector
    pytorch_streaming_benchmark = {}
    for bkey, cls, atype, ch in [
        ("torch_15ch_window", SingleStreamGMPDetector, "cnn", 15),
        ("torch_16ch_window", SingleStreamGMPDetector, "cnn", 16),
        ("torch_stream",      SingleStreamGMPDetector, "cnn", 16),
        ("torch_tcn_stream",  SingleStreamTCNDetector, "tcn", 16),
        ("torch_gru_stream",  SingleStreamGRUDetector, "gru", 16),
    ]:
        m_tmp = cls(in_channels=ch, seq_len=60, num_classes=3)
        n_params = edge.count_parameters(m_tmp)
        pytorch_streaming_benchmark[bkey] = {
            "params": int(n_params),
            "fp32_kib": float(n_params * 4 / 1024.0),
            "mmacs": float(edge.estimate_macs(atype, ch, 60) / 1e6),
            **bench_results[bkey],
        }

    summary = {
        "default_ramp_mode": "branch3_only",
        "fp32_onnx_file_kib": os.path.getsize(fp32_onnx) / 1024.0,
        "fp32_max_logit_diff": max_diff,
        "streaming_parity_check": parity,
        "pytorch_streaming_benchmark": pytorch_streaming_benchmark,
        "int8_info": int8_info,
        "int8_physical_eval": int8_physical_eval,
        "benchmarks": bench_results,
    }
    out_json = os.path.join(OUT_DIR, "onnx_benchmark.json")
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2)
    print(f"[*] Saved: {out_json}", flush=True)


if __name__ == "__main__":
    main()
