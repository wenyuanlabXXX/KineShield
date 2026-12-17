# KineShield Manuscript Revision Summary, Traceability Report & 5-Round Self-Audit

**Target Venue & Page Budget:** IEEE Transactions on Aerospace and Electronic Systems (IEEE TAES), **$\le 10$ pages**  
**Compiled Final Page Count:** **10 pages** (`d:\uav_training_v2\uav_training_v2\main.pdf` / `d:\uav_training_v2\KineShield_Manuscript_Compiled.pdf`)  
**Abstract Word Count:** **214 whitespace words** ($\le 235$ limit; `249` raw regex alphanumeric tokens including LaTeX math symbols)  
**LaTeX Health:** `0` compilation errors, `0` `Overfull \hbox`, `0` `Overfull \vbox`, `0` undefined references/citations, `100%` pure ASCII, `36 == 36` strict citation appearance order.

---

## 1. Root Cause & Fix Summary (Phase 1 & Phase 3)

| Issue Audited | Root Cause Found | Verification & Fix Applied |
| :--- | :--- | :--- |
| **Table III Physical Consistency & Tail Drift** | `Medium ramp` (`0.42 m/s`, `0.63 m`) vs `Aggressive ramp` (`0.60 m/s`, `1.04 m`) is physically consistent (lower drift slope at comparable ~6 s median TTD; no unit/column bug in `03_eval_main.py:classify_and_measure_drift`). However, `P95/Max \|\Delta p\|` and the mathematical formula for `\|\Delta v\|` were missing. | Ran `rev_01_phase1_audit.py` across all 95 events (`table3_events.csv`). Added `Med / P95 ||Δp||` and `Max ||Δp||` columns (Long-slow `P95 = 62.58 m`, `Max = 96.89 m`; Overall `46.28 / 96.89 m`) and documented exact open-loop strapdown formulas for both `||Δv||` and `||Δp||` in Table III's footnote. |
| **Operational FAR Denominator** | Section IV-B divided `11` FA episodes by total flight time (`2.45 h` $\to$ `4.49 ep/h`) instead of clean nominal cruise exposure (`105,153 / 20 / 3600 = 1.4605 h`). | Corrected to **`7.53 ep / clean cruise h`** (Seed 42) and **`13.42 ± 4.97 ep / clean cruise h`** (5-seed `19.6 ± 7.3` ep). Recomputed physical benign log Seed 42 (`6` ep over `4,719` clean windows = `235.95 s` $\to$ **`91.5 ep / clean cruise h`**), adding a practical mission-level soft-fallback/debouncing recommendation in Section III-E. |
| **PyTorch Version & Citations** | `torch.__version__` is `2.12.0.dev20260408+cu128` (valid nightly, not a typo). Ref `[10]` (`wang2025ion`) is specific-force detection, misattributed in Sec. I-C.4 as hybrid LSTM switches. Old `psiaki2013` mismatched 2014 ION GNSS+ paper; `raissi2019` over-claimed PDE PINN framing; DOIs missing on `[14],[28],[29],[30],[35]`. | Explicitly labeled `PyTorch 2.12.0 (nightly dev20260408+cu128)`. Moved `wang2025ion` strictly to specific-force rows/sections. Fixed `psiaki2014`, removed `raissi2019`, added `page1954` & `lin2017focal`, added verified DOIs for `[25],[28],[29],[30],[35],[36]`, maintained strict `[1]..[36]` appearance order. |
| **Sec. IV-A Transition Mask & Multi-Event State** | Blind-test `trans_mask` masks post-attack exponential damping + 1.5 s settling (`03_eval_main.py` L233-244), NOT attack onset. Residual bias carry-over across multi-event sorties was unquantified. | Removed `"onset/"` from Sec. IV-A; quantified pre-Event-1 ($n=29$) vs subsequent ($n=66$) observer state: `||b_res^n||_2` `0.0637` vs `0.0629 m/s^2`, `tau_l` `0.1312` vs `0.1237 m/s`, `k_gate` `0.1132` vs `0.1161`. |
| **Fig. 2(b) & Fig. 3 Visuals** | Fig. 2(b) orange `\bar{a}_IMU` arrow (`dy=0.45`) visually contradicted `\approx 0`. Fig. 3 left the ~19.8 s EKF threshold crossing unexplained and showed a static `0.08` line instead of actual `k_gate(t)`. | Shrunk Fig. 2(b) orange arrow to `dy=0.22` tiny stub on smaller marker; expanded Fig. 3 Panel 2 y-limit to `0.72` (unclipped `0.613 m/s` peak), annotated exact `19.40 s` attack termination / recovery start (`19.80 s` EKF crossing), and plotted true adaptive `k_gate(t)` (`0.106` at latch). |

---

## 2. Full Numeric Traceability Matrix

| Manuscript Location | Reported Metrics | Source Script | Raw Evidence Artifact |
| :--- | :--- | :--- | :--- |
| **Table III** & **Sec. IV-B** | All 95-event TTD, `Med ||dv||`, `Med/P95/Max ||dp||`, `1.4605 h`, `7.53` & `13.42 ± 4.97 ep/h`, `91.5 ep/h` phys benign, Sortie 125 (`19.40 s`, `19.80 s`, `k_gate=0.106`), multi-event `||b_res||_2` | `revision_scripts/rev_01_phase1_audit.py` | `results/revision_audit/phase1_audit.json`, `results/revision_audit/table3_events.csv` |
| **Table IV**, **Table V**, **Abstract**, **Sec. IV-C/D** | 5-seed (`42..46`) `Full KineShield`, `2-Layer GRU`, `Dilated TCN`, `XGB 30-dim (1f/15f)`, `XGB+KCR 32-dim`, `Without APL`, `Focal Loss`, `Without MAD`, `CNN w/o KCR` + EKF + Seed/Sortie Wilcoxon & paired t-tests | `revision_scripts/rev_02_train_5seed_baselines.py` + `revision_scripts/rev_03_eval_5seed_and_stats.py` | `results/revision_audit/training_log.json`, `results/revision_audit/multiseed_baselines_and_stats.json`, `results/revision_audit/multiseed_summary.csv` |
| **Table IV**, **Table V**, **Sec. IV-C/D** | Validation-locked `CUSUM (||e_v||_2)` low-FAR (`16.84%` rec, `0.2368%` sim FAR) & best-F1 (`44.21%` rec, `3.4378%` sim FAR), `CUSUM (r_kin)` (`23.16%` rec, `1.3190%` sim FAR) & Holybro S500 ULog replay | `revision_scripts/rev_04_cusum_baseline.py` | `results/revision_audit/cusum_baseline.json` |
| **Table VI** & **Sec. IV-E** | Control-variable-clean 5-seed ablation (`CNN w/o KCR` fair 3-branch: `100.00%` rec, `0.4882±0.0983%` sim FAR, `8.567±0.251 s` TTD, `10.82±2.87%` phys FAR; `Without MAD` phys `13.87±6.51%`; `KCR only/MAD` phys `43.94%/28.77%`; `Focal Loss`; `Gate` `13.2`/`13.4` ep) | `revision_scripts/rev_09_ablation_v3.py` | `results/revision_audit/ablation_v3.json`, `results/revision_audit/table_ablation_v3.tex` |
| **Table VII**, **Abstract**, **Sec. IV-F** | ONNX FP32 (`0.125±0.004 ms`, P99 `0.255 ms`, `407.92 KiB`, `64.0 MiB` RSS, `3.338e-6` max diff) & Static QDQ INT8 (`0.051±0.001 ms`, `110.43 KiB`, `63.9 MiB` RSS, `95/95`, `0.0770%` sim FAR, `2.03%` phys FAR) vs PyTorch (`0.299 ms` isolated / `0.316 ms` unified, `488.5 MiB` CUDA-linked RSS) | `revision_scripts/rev_05_onnx_benchmark.py` + `revision_scripts/rev_07_print_summary.py` | `results/revision_audit/onnx_benchmark.json` |

---

## 3. Five-Round Progressive Self-Audit Ledger

- **Round 1 — Automated Numeric & JSON Traceability Reconciliation** (`rev_08_audit_round1_2.py`):
  - *Check*: Verified all 31 core metrics across Abstract, Tables III–VII, and body prose against `phase1_audit.json`, `multiseed_baselines_and_stats.json`, `cusum_baseline.json`, `onnx_benchmark.json`, and `gate_ablation.json`, plus Abstract word limit (`214 <= 235` words).
  - *Result*: **31/31 PASSED** with zero discrepancy.
- **Round 2 — Mathematical, Symbol, Reference & Compliance Check** (`rev_08_audit_round1_2.py`):
  - *Findings & Fixes*: Initial scan flagged a stray single backtick around `` `{42..46}` `` in Sec. IV-C and `eq:agnss` not directly cited as a single bound. Fixed Sec. IV-C to `$\{42..46\}$`, updated Sec. III-A.2 reference to `\eqref{eq:spoof_obs}, and~\eqref{eq:agnss}--\eqref{eq:rkin}`, verified `100%` pure ASCII (`0` non-ASCII chars), `0` `**` tokens, `5` `% TODO_AUTHOR_INFO` markers preserved, and `36 == 36` exact citation appearance order.
- **Round 3 — Harsh IEEE TAES Reviewer & Technical Audit**:
  - *Findings & Fixes*:
    1. Found hardcoded `Eq.~(31)` in Table VI (`Branches 1 v 2`) and dangling `Section~V-B` in Sec. II-B after merging Section V for TAES page compression — replaced with dynamic `\label{eq:ramp_gate}` / `\eqref{eq:ramp_gate}` and `Section~V`.
    2. Caught bold numeric cells in Tables V–VII where columns had competing trade-off winners — unbolded non-row-label numbers so only method headers are emphasized.
    3. Clarified `0.299 ms` (isolated PyTorch subprocess) vs `0.316 ms` (unified GRU/TCN PyTorch harness) directly in Table VII's footnote.
    4. Verified honest framing of all mixed results: 5-seed `GRU` (`2.23%`) & `TCN` (`3.82%`) outperforming `1D-CNN+GMP` (`6.22%`) on real physical ULogs (explained via GMP peak sensitivity to isolated $4$--$7\sigma$ vibration spikes), `Focal Loss` trading recall (`98.95%`) & `+2.78 s` TTD for lower FAR (`0.0930%` sim / `1.99%` phys), and `Branch 3 only` offering a `39%` lower-FAR 1-branch gate alternative.
- **Round 4 — Full-Page 200 DPI Visual Inspection** (`audit_phase4_log_and_render.py` + `read_file` on `page_01.png`..`page_10.png`):
  - *Findings & Fixes*: Initial compile triggered `cmmib7` / `cmbx5` / `msam7` font errors in `\scriptsize` tables (`\mathbf` and `\triangleq` in 7pt context), plus **Table VII (`tab:complexity`) shrunk to micro-font on Page 9** due to an unwrapped `\multicolumn{8}{l}` footnote inside `\fittextwidth{}`. Switched tables back to `\footnotesize`, replaced `\triangleq` with `=`, moved Table VII's footnote cleanly outside `\fittextwidth{}` into `\parbox{\textwidth}`, and re-verified **all 10 rendered PNG pages** — crisp typography, zero clipping, Fig. 2(b) and Fig. 3 updates clear, balanced 10-page IEEE TAES layout (`Overfull \hbox = 0`, `Overfull \vbox = 0`). Adjusted `\IEEEtriggeratref{25}` for optimal final-page column balance.
- **Round 5 — Final Pre-Submission Compliance & Archive Synchronization**:
  - Verified `0` compilation errors, `0` undefined refs/cites, `10` pages, `214` abstract words, synced `d:\uav_training_v2\KineShield_Manuscript_Compiled.pdf`, and rebuilt CRC-verified submission & reproducibility ZIP archives.

---

## 4. Remaining Manual Pre-Submission Checklist

1. **Author Information (`% TODO_AUTHOR_INFO` in `main.tex` L18–22):** Replace `[Affiliation Pending Confirmation]`, `[email.pending@domain.com]`, and `Dilshani~[Lastname Pending]` with confirmed author details, then recompile.
2. **Code Repository & Grant Numbers (`main.tex` L526–530):** Insert the public GitHub/Zenodo URL under `Data and Code Availability` upon acceptance, and add any funding grant numbers to `Acknowledgment` if applicable.
3. **References Without Official DOIs (Verified Non-Artifact Omissions):** `[12]` (Shen *et al.*, USENIX Security 2020), `[14]` (Psiaki *et al.*, ION GNSS+ 2014 — ION Article ID only, no Crossref DOI), `[18]` (Quinonez *et al.*, USENIX Security 2020), `[19]` (U.S. Patent US11719828B2), and `[21]` (Finn *et al.*, IEEE INFOCOM Workshops 2024 — proceedings series has DOI prefix `10.1109/INFOCOMWKSHPS61880.2024` while individual paper IEEE Xplore article suffix should be confirmed directly against IEEE Xplore PDF before final camera-ready).
4. **Optional Graphical Abstract:** Not required by IEEE TAES; add only if preparing a parallel submission to a graphical-abstract venue (e.g., MDPI *Sensors*).
