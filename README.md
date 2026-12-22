# KineShield: Causal Multi-Rate Kinematic Consistency for GNSS Spoofing Detection in UAVs

This repository provides the reproducible implementation, pre-trained 5-seed PyTorch and ONNX (FP32 / INT8) checkpoints, SSOT audit logs (`results/revision_audit/`), ROS 2 simulation data generator (`UbantuDataGenerator/new/`), and verification scripts corresponding to the accompanying manuscript under double-anonymous review.

---

## 1. Environment Setup

Python `3.10+` is recommended (PyTorch with CUDA is optional for training; evaluation and ONNX CPU benchmarks run on standard x86/ARM CPUs):

```bash
pip install -r requirements.txt
```

---

## 2. Dataset Layout (For GitHub Code Release Users)

If you downloaded the lightweight **GitHub Code Release** archive (`KineShield_Code_Release_GitHub.zip`), place the datasets into the following paths (or download the turnkey **Full Reproducibility Artifact** which already bundles them):

1. **Simulation Raw Sorties (`129` sorties, `793,369` frames at 20 Hz):**
   - Place `raw_flight_chunk_001.npz` .. `raw_flight_chunk_129.npz` under `raw_datasets/` (or generate new sorties via `UbantuDataGenerator/new/`).
2. **Real-World Holybro S500 PX4 ULog Topics (IEEE DataPort, doi: `10.21227/00dg-0d12`):**
   - Download the **UAV Attack Dataset** from IEEE DataPort (`Live GPS Spoofing and Jamming/` -> `GPS Spoofing/` and `Benign Flight/`) and place the exported CSVs under:
     - `IEEEDataport/UAVAttackData/Live GPS Spoofing and Jamming/GPS Spoofing/`
     - `IEEEDataport/UAVAttackData/Live GPS Spoofing and Jamming/Benign Flight/`

---

## 3. Reproduction Commands

Run all commands from the repository root (`KineShield_Reproducibility/`, containing `run_all.py`).

### Mode A: Standard Turnkey Pipeline (`eval` / `full` / `hardware-only`)
```bash
# Default: builds datasets_60frame/ from raw_datasets/ if absent, then runs 03..07 + figure generation
python run_all.py

# Full re-slice + Seed-42 retrain (main & ablations) + all evaluations & figures
python run_all.py --mode full

# Hardware ULog replay + CPU benchmark only (requires IEEEDataport/ & raw_flight_chunk_125 + datasets_60frame)
python run_all.py --mode hardware-only
```

### Mode B: Full 5-Seed SSOT Audit & Paper Reconciliation (`revision_scripts/`)
Once `datasets_60frame/` is built (either via `python 01_process_data.py` or `python run_all.py`):

```bash
python revision_scripts/rev_01_phase1_audit.py            # Table III observable metrics, Fig. 3-5 traces, operational FAR
python revision_scripts/rev_03_eval_5seed_and_stats.py    # 5-seed (42..46) main/baselines + n=5 & n=29 statistical tests
python revision_scripts/rev_04_cusum_baseline.py          # Packet-rate MAD-CUSUM grid tuning & evaluation
python revision_scripts/rev_06_gate_ablation.py           # Validation 1-Branch vs. 3-Branch gate selection
python revision_scripts/rev_09_ablation_v3.py             # Controlled 5-seed ablations (KCR, APL, Focal, MAD, Gate)
python revision_scripts/rev_10_ablation_c10_c12.py          # 13-channel ablation w/o trend channels c10-c12
python revision_scripts/rev_05_onnx_benchmark.py          # Isolated single-thread CPU PyTorch/ORT FP32 & INT8 benchmarks
python revision_scripts/rev_07_print_summary.py           # Print 5-seed summary + ONNX INT8 verification
```

To retrain the multi-seed GRU/TCN/Focal checkpoints from scratch:
```bash
python train_multiseed_and_baselines.py
python revision_scripts/rev_02_train_5seed_baselines.py --group all
```

---

## 4. Repository Structure

| Path | Description |
| :--- | :--- |
| `model.py` | `SingleStreamGMPDetector` (1D-CNN + GMP, `104,643` params), `SingleStreamGRUDetector` (`102,659` params), and `SingleStreamTCNDetector` (`104,643` params) |
| `01_process_data.py` | Causal multi-rate synchronization (200->20 Hz IMU + event-triggered GNSS) and 16x60 window construction |
| `02_train.py` | Seed-42 training engine with Asymmetric Physics-Informed Loss (APL) and validation macro-F1 early stopping |
| `train_multiseed_and_baselines.py` | Multi-seed training for CNN variants (Seeds `42–46`) and GRU/TCN baselines |
| `03_eval_main.py` | Blind-test evaluation (Sorties `101–129`) under the `1-Branch` ramp + 2-frame step confirmation gate |
| `04_eval_ablation.py` | Ablation evaluation across simulation and physical ULog logs |
| `05_baseline_eval.py` | Observer proxy gates, stride-2 XGBoost (30/32-dim), GRU, TCN, and KineShield comparisons |
| `06_real_hardware_eval.py` | Zero-shot offline replay on raw IEEE DataPort Holybro S500 PX4 ULog CSVs |
| `07_edge_benchmark.py` | Causal ring-buffer streaming parity verification (`< 3.13e-7`) and single-thread CPU runtime profiler |
| `generate_paper_figures.py` | Publication figure generator for Fig. 1–4 |
| `run_all.py` | Turnkey reproduction orchestrator (`--mode eval / full / hardware-only`) |
| `revision_scripts/rev_01..10.py` | Full 5-seed, CUSUM, ablation, ONNX FP32/INT8, and LaTeX SSOT audit suite |
| `UbantuDataGenerator/new/` | ROS 2 + PX4 + Gazebo 6-DOF closed-loop simulation collector and spoofing injector nodes |
| `models/` | Pre-trained 5-seed PyTorch `.pth` and exported FP32 / static QDQ INT8 `.onnx` models |
| `scaler_params_60frame.npz` | Channel-wise z-score standardization statistics fitted strictly on Train Sorties `001–080` |
| `results/revision_audit/` | SSOT JSON/CSV audit outputs backing every metric in the manuscript |

---

## 5. Reference Verified Benchmark Results (`1-Branch` Default Gate)

- **Blind-Test Simulation (Sorties `101–129`; `95` attacks; `105,153` clean cruise windows / `1.4605 h`):**
  - **5-Seed Mean ± Std (`{42..46}`):** Recall **`99.58% ± 0.52%`**, Cruise FAR **`0.1025% ± 0.0208%`** (`9.18 ± 4.17` episodes / clean cruise h), Mean TTD **`6.817 ± 0.783 s`** (Med `4.825 s`).
  - **Canonical Seed 42 Reference:** Recall **`98.95%` (`94/95`)**, Cruise FAR **`0.0761%`** (`80/105,153` windows; `5.48` ep/clean-h), Overall Mean TTD **`7.860 s`**, Step TTD **`0.212 s`** (Med `0.200 s`).
- **Zero-Shot Offline Replay on Holybro S500 PX4 ULogs (IEEE DataPort; `6,857` clean windows):**
  - **5-Seed Mean ± Std (`{42..46}`):** Detects the live HackRF spoofing attack on **`5/5` seeds** (`1.56 ± 0.20 s` TTD) at **`5.03% ± 3.04%`** combined physical FAR (`3.84% ± 3.11%` pre-attack, `5.57% ± 3.16%` benign flight).
  - **Canonical Seed 42 Reference:** **`0.00%` (`0/2,138`)** pre-attack FAR, **`2.46%` (`116/4,719`)** benign FAR, **`1.69%`** combined FAR, **`1.900 s`** TTD.
- **Isolated Single-Thread Desktop x86 Streaming Complexity (ONNX Runtime `1.32.0`, 50 ms period):**
  - **ORT FP32 Full Streaming (`407.92 KiB`):** **`0.128 ms`** mean (`0.256%` period), **`64.4 MiB`** RSS.
  - **ORT Static QDQ INT8 (`110.43 KiB`, calibrated on Val `081–100`):** **`0.057 ms`** mean (`0.114%` period), **`63.8 MiB`** RSS; preserves 5-seed **`99.58% ± 0.52%`** sim recall, **`0.1040% ± 0.0271%`** sim FAR, and **`4.89% ± 2.83%`** phys FAR (`5/5` live).
