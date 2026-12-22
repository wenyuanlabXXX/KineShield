"""Helper to inspect all Phase 1/2 JSON outputs and verify ONNX INT8 full sim/phys metrics."""
import os, sys, json, glob, importlib
import numpy as np
import torch
import onnxruntime as ort

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
OUT_DIR = os.path.join(BASE_DIR, "results", "revision_audit")

ev_main = importlib.import_module("03_eval_main")
hw_eval = importlib.import_module("06_real_hardware_eval")

ms = json.load(open(os.path.join(OUT_DIR, "multiseed_baselines_and_stats.json"), encoding="utf-8"))
print("=== 5-SEED & CANONICAL SEED-42 SUMMARY ===")
for k, v in ms["models"].items():
    s = v["summary"]["sim"]
    p = v["summary"]["phys"]
    print(f"{k:26s} | Sim Rec={s['recall_pct'][0]:.2f}+/-{s['recall_pct'][1]:.2f}% "
          f"FAR={s['far_pct'][0]:.4f}+/-{s['far_pct'][1]:.4f}% "
          f"FP={s['fp_windows'][0]:.1f}+/-{s['fp_windows'][1]:.1f} "
          f"Ep={s['fa_episodes'][0]:.1f}+/-{s['fa_episodes'][1]:.1f} "
          f"Ep/h={s['ep_per_clean_h'][0]:.2f}+/-{s['ep_per_clean_h'][1]:.2f} "
          f"TTD={s['mean_ttd_s'][0]:.3f}+/-{s['mean_ttd_s'][1]:.3f}s (med {s['med_ttd_s'][0]:.2f}s)")
    if p:
        print(f"   PHYS: Pre={p['pre_attack_far_pct'][0]:.2f}+/-{p['pre_attack_far_pct'][1]:.2f}% ({p['pre_attack_fp_win'][0]:.1f}) | "
              f"Ben={p['benign_far_pct'][0]:.2f}+/-{p['benign_far_pct'][1]:.2f}% ({p['benign_fp_win'][0]:.1f}, {p['benign_ep'][0]:.1f}ep) | "
              f"Comb={p['combined_far_pct'][0]:.2f}+/-{p['combined_far_pct'][1]:.2f}% ({p['combined_fp_win'][0]:.1f}) | "
              f"Det={p['live_detected_count']}/{v['summary']['n_seeds']} TTD={p['live_ttd_s'][0]:.2f}+/-{p['live_ttd_s'][1]:.2f}s")
    if len(v["runs"]) > 1:
        r42 = v["runs"][0]
        print(f"   SEED42: Sim Rec={r42['sim']['recall_pct']:.2f}% FAR={r42['sim']['far_pct']:.4f}% ({r42['sim']['fp_windows']}w, {r42['sim']['fa_episodes']}ep) TTD={r42['sim']['mean_ttd_s']:.3f}/{r42['sim']['med_ttd_s']:.2f}s" +
              (f" | Phys Comb={r42['phys']['combined_far_pct']:.2f}% TTD={r42['phys']['live_ttd_s']:.2f}s" if r42["phys"] else ""))

print("\n=== EKF ANALYTICAL ===")
for k, v in ms["ekf"].items():
    print(k, "SIM:", v["sim"], "PHYS:", v["phys"])

# Also verify ONNX INT8 full sim TTD + physical performance
int8_path = os.path.join(BASE_DIR, "models", "revision_audit", "kineshield_cnn_int8.onnx")
if os.path.exists(int8_path):
    sc = np.load(os.path.join(BASE_DIR, "scaler_params_60frame.npz"))
    mean2, std2 = sc["mean"][:, None], sc["std"][:, None]
    mean3, std3 = sc["mean"].reshape(1, -1, 1), sc["std"].reshape(1, -1, 1)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(int8_path, sess_options=so, providers=["CPUExecutionProvider"])
    class ORTWrap:
        def __call__(self, bx):
            return torch.from_numpy(sess.run(None, {"input": bx.cpu().numpy().astype(np.float32)})[0])
    w = ORTWrap()
    test_files = [f for f in sorted(glob.glob(os.path.join(BASE_DIR, "datasets_60frame", "dataset_chunk_*.npz"))) if ev_main.parse_chunk_id(f) >= 101]
    fa_s, cl_s, ep_s, ic_s, at_s, ttds = 0, 0, 0, 0, 0, []
    for f in test_files:
        r = ev_main.evaluate_flight(w, f, mean2, std2, device="cpu")
        fa_s += r["fa_frames"]; cl_s += r["clean_frames"]; ep_s += r["fa_episodes"]; at_s += len(r["events"])
        for e in r["events"]:
            if e["intercepted"]:
                ic_s += 1; ttds.append(e["ttd"])
    live_root = os.path.join(BASE_DIR, "IEEEDataport", "UAVAttackData", "Live GPS Spoofing and Jamming")
    X_sp, yf_sp, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "GPS Spoofing"))
    X_bn, yf_bn, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "Benign Flight"), spoof_onset_sec=None)
    rsp = hw_eval.evaluate_physical_flight(w, X_sp, yf_sp, mean3, std3, device="cpu")
    rbn = hw_eval.evaluate_physical_flight(w, X_bn, yf_bn, mean3, std3, device="cpu")
    comb_far = (rsp["fa_frames"] + rbn["fa_frames"]) / (rsp["clean_frames"] + rbn["clean_frames"]) * 100.0
    print(f"\n=== ONNX INT8 VERIFICATION ===\nSim: {ic_s}/{at_s} ({ic_s/at_s*100:.2f}%) FAR={fa_s/cl_s*100:.4f}% ({fa_s}w, {ep_s}ep) MeanTTD={np.mean(ttds):.3f}s MedTTD={np.median(ttds):.2f}s | Phys CombFAR={comb_far:.2f}% TTD={rsp['ttd']:.2f}s")
