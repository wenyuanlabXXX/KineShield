"""
Pipeline Step 5: Comprehensive Baseline Benchmark (Simulation Sorties 101–129 & Real-World IEEE DataPort)
Addresses Reviewer Concerns #10, #11, and Section II-2 / V-5:
  1. Reports Cruise/Turn FAR, FP Windows, Operational FA Episodes, Event Recall, AND Mean/Median TTD for all methods.
  2. Compares against:
     - EKF χ² Conservative Gate (p_fa = 1e-4, 2-frame confirmation)
     - EKF χ² Sensitive Gate (τ_v = 0.45 m/s, 2-frame confirmation)
     - XGBoost / GBDT (30-dim INFOCOM 2024 features, 1-frame decision)
     - XGBoost / GBDT (30-dim + 15-frame sequential confirmation latch — fair confirmation control)
     - XGBoost / GBDT + KCR (32-dim w/ KCR snapshot & mean + 15-frame confirmation — same-feature ML control)
     - 2-Layer Unidirectional GRU (16-ch × 60 + APL + MAD, 102,659 params — recurrent neural control)
     - Dilated Causal TCN (16-ch × 60 + APL + MAD, 104,643 params — dilated conv control)
     - KineShield (Ours: 1D-CNN + GMP + APL + MAD, 104,643 params)
  3. Evaluates Zero-Shot Cross-Domain baselines on the physical Holybro S500 IEEE DataPort ULogs.
"""

import os
import glob
import importlib
import numpy as np
import torch
from scipy import stats
from model import SingleStreamGMPDetector, SingleStreamGRUDetector, SingleStreamTCNDetector

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB = False

ev_main = importlib.import_module("03_eval_main")
hw_eval = importlib.import_module("06_real_hardware_eval")
parse_chunk_id = ev_main.parse_chunk_id
evaluate_flight = ev_main.evaluate_flight


def eval_alarm_trace(alarm_states, y_raw, y_frame, calib_end=140):
    N = len(y_raw)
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

    ic, tot_atk, ttds = 0, 0, []
    for s, e in zip(starts, ends):
        eff_s = max(s, calib_end)
        if e <= calib_end or (e - eff_s) < 10:
            continue
        tot_atk += 1
        sub = np.where(alarm_states[eff_s:e])[0]
        if len(sub) > 0:
            ic += 1
            ttds.append(float(sub[0] + 1) * 0.05)
    return fa_frames, clean_frames, fa_eps, ic, tot_atk, ttds


def run_ekf_on_tensor(X_raw, mode="conservative", calib_end=140):
    N = len(X_raw)
    ev_norm = np.abs(np.arctanh(np.clip(X_raw[:, 0, -1], -0.999, 0.999)) * 1.5)
    ep_norm = np.abs(np.arctanh(np.clip(X_raw[:, 2, -1], -0.999, 0.999)) * 3.0)
    if mode == "conservative":
        chi2_stat = (ev_norm ** 2) / (0.35 ** 2) + (ep_norm ** 2) / (1.20 ** 2)
        thresh = stats.chi2.ppf(1.0 - 1e-4, df=2)
        raw_alarm = (chi2_stat >= thresh)
    else:
        raw_alarm = (ev_norm >= 0.45)

    alarm_states = np.zeros(N, dtype=bool)
    hits = 0
    for i in range(calib_end, N):
        hits = hits + 1 if raw_alarm[i] else 0
        if hits >= 2:
            alarm_states[i] = True
    return alarm_states


def extract_ml_features(X_tensor, include_kcr=False):
    ch = 16 if include_kcr else 15
    snap = X_tensor[:, :ch, -1]
    w_mean = np.mean(X_tensor[:, :ch, :], axis=-1)
    return np.concatenate([snap, w_mean], axis=1)


def apply_confirmation(raw_preds, confirm_len=1, calib_end=140):
    N = len(raw_preds)
    out = np.zeros(N, dtype=bool)
    hits = 0
    for i in range(calib_end, N):
        hits = hits + 1 if raw_preds[i] else 0
        if hits >= confirm_len:
            out[i] = True
    return out


def train_xgb_model(train_files, include_kcr=False, stride=2):
    xs, ys = [], []
    for f in train_files:
        d = np.load(f)
        x_f = extract_ml_features(d['X'][::stride], include_kcr=include_kcr)
        y_sub = d['y'][::stride]
        valid = (y_sub >= 0)
        xs.append(x_f[valid])
        ys.append((y_sub[valid] > 0).astype(int))
    X_tr = np.concatenate(xs, axis=0)
    y_tr = np.concatenate(ys, axis=0)
    if HAS_XGB:
        clf = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.08, eval_metric='logloss', random_state=42)
    else:
        clf = GradientBoostingClassifier(n_estimators=80, max_depth=4, learning_rate=0.08, random_state=42)
    clf.fit(X_tr, y_tr)
    return clf


def eval_neural_baseline(model, test_files, mean, std, device):
    fa_s, cl_s, ep_s, ic_s, at_s, ttds = 0, 0, 0, 0, 0, []
    for f in test_files:
        r = evaluate_flight(model, f, mean, std, device=device)
        fa_s += r['fa_frames']
        cl_s += r['clean_frames']
        ep_s += r['fa_episodes']
        at_s += len(r['events'])
        for e in r['events']:
            if e['intercepted']:
                ic_s += 1
                ttds.append(e['ttd'])
    return fa_s, cl_s, ep_s, ic_s, at_s, ttds


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, "datasets_60frame")
    model_dir = os.path.join(base_dir, "models")

    all_files = sorted(glob.glob(os.path.join(dataset_dir, "dataset_chunk_*.npz")))
    train_files = [f for f in all_files if 1 <= parse_chunk_id(f) <= 80]
    test_files  = [f for f in all_files if parse_chunk_id(f) >= 101]

    sc = np.load(os.path.join(base_dir, "scaler_params_60frame.npz"))
    mean, std = sc['mean'][:, None], sc['std'][:, None]
    mean3, std3 = sc['mean'].reshape(1, -1, 1), sc['std'].reshape(1, -1, 1)

    print("=" * 122)
    print("[*] 正在执行全架构公平对比基准评测 (Table III Simulation + Zero-Shot Real-World Hardware)...")
    print("=" * 122)

    results = []

    # 1 & 2. EKF Conservative and Sensitive
    for mode_k, name, rep in [
        ("conservative", "EKF (χ² conservative, p_fa=1e-4)", "Raw innovations (2f)"),
        ("sensitive",    "EKF (χ² sensitive, τ_v=0.45 m/s)", "Raw innovations (2f)"),
    ]:
        fa_s, cl_s, ep_s, ic_s, at_s, ttds = 0, 0, 0, 0, 0, []
        for f in test_files:
            d = np.load(f)
            al = run_ekf_on_tensor(d['X'], mode=mode_k)
            fa, cl, ep, ic, at, ts_l = eval_alarm_trace(al, d['y'], d['y_frame'])
            fa_s += fa; cl_s += cl; ep_s += ep; ic_s += ic; at_s += at; ttds.extend(ts_l)
        results.append((name, rep, fa_s, cl_s, ep_s, ic_s, at_s, ttds))

    # 3, 4, 5. XGBoost / GBDT (30-dim 1-frame, 30-dim 15-frame, 32-dim w/ KCR 15-frame)
    clf_30 = train_xgb_model(train_files, include_kcr=False)
    clf_32 = train_xgb_model(train_files, include_kcr=True)

    for clf, inc_kcr, conf_n, name, rep in [
        (clf_30, False, 1,  "XGB/GBDT (INFOCOM 2024, 1-frame)", "30-dim stats (1f)"),
        (clf_30, False, 15, "XGB/GBDT (Fair 15-frame latch)",   "30-dim stats (15f)"),
        (clf_32, True,  15, "XGB/GBDT + KCR (15-frame latch)",  "32-dim + KCR (15f)"),
    ]:
        fa_s, cl_s, ep_s, ic_s, at_s, ttds = 0, 0, 0, 0, 0, []
        for f in test_files:
            d = np.load(f)
            preds = (clf.predict(extract_ml_features(d['X'], include_kcr=inc_kcr)) == 1)
            al = apply_confirmation(preds, confirm_len=conf_n)
            fa, cl, ep, ic, at, ts_l = eval_alarm_trace(al, d['y'], d['y_frame'])
            fa_s += fa; cl_s += cl; ep_s += ep; ic_s += ic; at_s += at; ttds.extend(ts_l)
        results.append((name, rep, fa_s, cl_s, ep_s, ic_s, at_s, ttds))

    # 6, 7, 8. Neural Temporal Backbones (2-Layer GRU, Dilated TCN, KineShield 1D-CNN+GMP)
    neural_specs = [
        (SingleStreamGRUDetector, "baseline_gru_16ch_weights.pth",        "2-Layer GRU + APL + MAD",    "16×60 tensor (102.7K)"),
        (SingleStreamTCNDetector, "baseline_tcn_16ch_weights.pth",        "Dilated TCN + APL + MAD",    "16×60 tensor (104.6K)"),
        (SingleStreamGMPDetector, "spoofing_detector_60frame_weights.pth","KineShield (1D-CNN + GMP)",  "16×60 tensor (104.6K)"),
    ]
    loaded_neural = {}
    for cls, wfile, name, rep in neural_specs:
        wpath = os.path.join(model_dir, wfile)
        if os.path.exists(wpath):
            m = cls(in_channels=16, seq_len=60, num_classes=3).to(device)
            m.load_state_dict(torch.load(wpath, map_location=device, weights_only=True))
            m.eval()
            loaded_neural[name] = m
            fa_s, cl_s, ep_s, ic_s, at_s, ttds = eval_neural_baseline(m, test_files, mean, std, device)
            results.append((name, rep, fa_s, cl_s, ep_s, ic_s, at_s, ttds))

    print("\n【1. 仿真盲测集全基线对比表 (Sorties 101–129; 105,153 Clean Windows; 95 Attacks)】")
    print("-" * 122)
    print(f"{'Method':<35} | {'Representation':<22} | {'Cruise FAR':>10} | {'FP Win':>6} | {'FA Ep':>5} | {'Recall':>14} | {'Mean / Med TTD'}")
    print("-" * 122)
    for name, rep, fa, cl, ep, ic, at, ttds in results:
        far = fa / cl * 100.0
        rec = ic / at * 100.0
        ttd_s = f"{np.mean(ttds):5.2f} / {np.median(ttds):5.2f}s" if ttds else "N/A"
        print(f"{name:<35} | {rep:<22} | {far:>9.4f}% | {fa:>6,} | {ep:>5} | {f'{rec:6.2f}% ({ic}/{at})':>14} | {ttd_s}")
    print("-" * 122)

    # Zero-shot IEEE DataPort Real-World Baseline Comparison
    live_root = os.path.join(base_dir, "IEEEDataport", "UAVAttackData", "Live GPS Spoofing and Jamming")
    if os.path.exists(live_root):
        X_sp, yf_sp, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "GPS Spoofing"))
        X_bn, yf_bn, _, _ = hw_eval.ingest_raw_ulog_multirate(os.path.join(live_root, "Benign Flight"), spoof_onset_sec=999999.0)

        print("\n【2. 真机离线回放零样本基线对比 (IEEE DataPort Holybro S500: GPS Spoofing + Benign Flight)】")
        print("-" * 122)
        print(f"{'Method':<35} | {'Pre-Atk FAR (2,138w)':<22} | {'Benign FAR (4,719w)':<22} | {'Combined FAR (6,857w)':<22} | {'Detected / TTD'}")
        print("-" * 122)

        def report_phys(name, al_sp, al_bn):
            calib = 140
            cl_sp = (yf_sp == 0); cl_sp[:calib] = False
            cl_bn = np.ones(len(yf_bn), dtype=bool); cl_bn[:calib] = False
            fa_sp = int(np.sum(al_sp & cl_sp)); n_sp = int(np.sum(cl_sp))
            fa_bn = int(np.sum(al_bn & cl_bn)); n_bn = int(np.sum(cl_bn))
            ep_bn = int(np.sum(np.diff((al_bn & cl_bn).astype(int), prepend=0) == 1))
            atk_idx = np.where(yf_sp > 0)[0]
            s0 = atk_idx[0]
            sub = np.where(al_sp[s0:])[0]
            det_str = f"1/1 ({(sub[0]+1)*0.05:.2f} s)" if len(sub) > 0 else "0/1 (Missed)"
            comb_far = (fa_sp + fa_bn) / (n_sp + n_bn) * 100.0
            print(f"{name:<35} | {fa_sp/n_sp*100:6.2f}% ({fa_sp:>4})       | {fa_bn/n_bn*100:6.2f}% ({fa_bn:>4}, {ep_bn:>2} ep) | {comb_far:6.2f}% ({fa_sp+fa_bn:>4})       | {det_str}")

        report_phys("EKF (χ² conservative, p_fa=1e-4)", run_ekf_on_tensor(X_sp, "conservative"), run_ekf_on_tensor(X_bn, "conservative"))
        report_phys("EKF (χ² sensitive, τ_v=0.45 m/s)", run_ekf_on_tensor(X_sp, "sensitive"),    run_ekf_on_tensor(X_bn, "sensitive"))
        report_phys("XGB/GBDT (30-dim + 15f latch)",
                    apply_confirmation(clf_30.predict(extract_ml_features(X_sp, False)) == 1, 15),
                    apply_confirmation(clf_30.predict(extract_ml_features(X_bn, False)) == 1, 15))
        report_phys("XGB/GBDT + KCR (32-dim + 15f)",
                    apply_confirmation(clf_32.predict(extract_ml_features(X_sp, True)) == 1, 15),
                    apply_confirmation(clf_32.predict(extract_ml_features(X_bn, True)) == 1, 15))
        for n_name, mdl in loaded_neural.items():
            rsp = hw_eval.evaluate_physical_flight(mdl, X_sp, yf_sp, mean3, std3, device=device)
            rbn = hw_eval.evaluate_physical_flight(mdl, X_bn, yf_bn, mean3, std3, device=device)
            report_phys(n_name, rsp['alarm_states'], rbn['alarm_states'])
        print("-" * 122)


if __name__ == '__main__':
    main()
