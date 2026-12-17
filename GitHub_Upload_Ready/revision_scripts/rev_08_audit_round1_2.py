"""
Automated Self-Audit Script for Final Gate (rev_08_audit_round1_2.py)
Performs programmatic verification of main.tex, main.log, and main.pdf against
results/revision_audit/{phase1_audit,multiseed_baselines_and_stats,ablation_v3,
cusum_baseline,onnx_benchmark,training_audit,gate_ablation}.json:
  Round 1: Zero-drift SSOT numeric traceability across Abstract, Main Text, and Tables I-VII.
  Round 2: Math/method alignment, citation appearance order, label/ref integrity, pure-ASCII,
           % TODO_AUTHOR_INFO preservation, and banned legacy-token checks.
  Round 3: pdflatex compiler & main.log gate (pdfTeX engine, pages <= 10, Abstract <= 250 words,
           0 math-mode \\small warnings, 0 undefined refs/citations, 0 overfull boxes).
"""

import os
import re
import json
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "results", "revision_audit")
TEX_PATH = os.path.join(BASE_DIR, "main.tex")
LOG_PATH = os.path.join(BASE_DIR, "main.log")
PDF_PATH = os.path.join(BASE_DIR, "main.pdf")


def count_abstract_words(tex):
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    if not m_abs:
        return 9999, 9999
    abs_raw = re.sub(r"\s+", " ", m_abs.group(1)).strip()
    ws_tokens = len(abs_raw.split(" "))
    plain = re.sub(r"\\text\{([^}]*)\}", r"\1", abs_raw)
    plain = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", plain)
    plain = re.sub(r"\\[a-zA-Z]+", " ", plain)
    plain = re.sub(r"[\$~{}]", " ", plain)
    plain_words = len(re.sub(r"\s+", " ", plain).strip().split(" "))
    return ws_tokens, plain_words


def check_round1(tex, p1, ms, av3, cu, ox, ta, ga):
    errors = []
    checks = []

    def must_contain(snippet, desc):
        ok = snippet in tex
        checks.append((desc, snippet, ok))
        if not ok:
            errors.append(f"[R1 MISSING] {desc}: expected `{snippet}`")

    # 1. Abstract word count (strictly <= 250 under BOTH whitespace and plain word counts)
    ws_words, plain_words = count_abstract_words(tex)
    abs_ok = (ws_words <= 250) and (plain_words <= 250)
    checks.append(("Abstract <= 250 words", f"{ws_words} ws / {plain_words} plain words", abs_ok))
    if not abs_ok:
        errors.append(f"[R1] Abstract exceeds 250 words: ws={ws_words}, plain={plain_words}")

    # 2. Phase 1 Table III observable innovations & stratification checks
    t3 = p1["table3_summary"]
    t3_5s = p1["table3_five_seed_summary"]["five_seed_mean_std"]["Overall"]
    for s_key, tex_label in [
        ("Short ramp (12-18 s)", "Short ramp (12--18~s)"),
        ("Medium ramp (>18-25 s)", "Medium ramp ($>$18--25~s)"),
        ("Long-slow ramp (>25-60 s)", "Long-slow ramp ($>$25--60~s)"),
        ("Two-stage hybrid (jump > 5.5 m)", "Two-stage hybrid (jump $>$5.5~m)"),
        ("Step spoofing", "Step spoofing"),
    ]:
        row = t3[s_key]
        must_contain(tex_label, f"Table III stratum `{s_key}`")
        must_contain(f"{row['mean_ttd_s']:.3f}~s", f"Table III {s_key} Mean TTD")
        must_contain(
            f"{row['med_ev_det_ms']:.2f} / {row['p95_ev_det_ms']:.2f}~m/s",
            f"Table III {s_key} Med/P95 ||e_v||",
        )
        must_contain(
            f"{row['med_ep_det_m']:.2f} / {row['p95_ep_det_m']:.2f}~m",
            f"Table III {s_key} Med/P95 ||e_p||",
        )

    ov = t3["Overall"]
    must_contain(f"{ov['detected']} ({ov['recall_pct']:.2f}\\%)", "Table III Seed-42 Overall Recall")
    must_contain(f"{ov['mean_ttd_s']:.3f}~s", "Table III Seed-42 Overall Mean TTD")
    must_contain(f"{ov['med_ev_det_ms']:.2f} / {ov['p95_ev_det_ms']:.2f}~m/s", "Table III Seed-42 Overall ||e_v||")
    must_contain(f"{ov['med_ep_det_m']:.2f} / {ov['p95_ep_det_m']:.2f}~m", "Table III Seed-42 Overall ||e_p||")
    must_contain(
        f"${t3_5s['detected'][0]:.1f} \\pm {t3_5s['detected'][1]:.1f}$ (${t3_5s['recall_pct'][0]:.2f}\\%$)",
        "Table III 5-Seed Overall Detected/Recall",
    )
    step_ol = t3["Step spoofing"]["step_open_loop_ref"]
    must_contain(f"{step_ol['med_dv_ms']:.2f}\\text{{ m/s}}", "Step open-loop Med ||dv||")
    must_contain(f"{step_ol['med_dp_m']:.2f} / {step_ol['p95_dp_m']:.2f}\\text{{ m}}", "Step open-loop Med/P95 ||dp||")

    # 3. Operational FAR, Roll, Sortie 121 sensitivity & c13/c14 neutralization
    far_audit = p1["operational_far_audit"]
    must_contain(f"{far_audit['sim_clean_cruise_hours']:.4f}", "Clean cruise exposure 1.4605 h")
    s42_audit = far_audit["per_seed"][0]
    must_contain(f"{s42_audit['sim_ep_per_clean_cruise_h']:.2f}", "Seed-42 clean-cruise ep/h (5.48)")
    ms_ep_m, ms_ep_s = far_audit["five_seed_mean_std"]["sim_ep_per_clean_cruise_h"]
    must_contain(f"{ms_ep_m:.2f} \\pm {ms_ep_s:.2f}", "5-seed clean-cruise ep/h (9.18 +/- 4.17)")
    must_contain(f"{s42_audit['phys_bn_ep_per_clean_h']:.1f}", "Physical benign Seed-42 ep/clean-h (76.3)")

    roll_a = p1["nominal_roll_audit"]
    must_contain(f"{roll_a['max_nominal_roll_deg']:.2f}^\\circ", "Exact max nominal roll (52.95 deg)")

    s121 = p1["sortie121_sensitivity"]
    must_contain(
        f"{s121['five_seed_all_95']['recall_pct'][0]:.2f}\\% \\pm {s121['five_seed_all_95']['recall_pct'][1]:.2f}\\%",
        "Sortie 121 all-95 5-seed recall",
    )
    must_contain(
        f"{s121['five_seed_excl_s121_e1_94']['recall_pct'][0]:.2f}\\% \\pm {s121['five_seed_excl_s121_e1_94']['recall_pct'][1]:.2f}\\%",
        "Sortie 121 excl-Event1 5-seed recall",
    )
    must_contain(
        f"{s121['five_seed_excl_s121_e1_94']['mean_ttd_s'][0]:.3f} \\pm {s121['five_seed_excl_s121_e1_94']['mean_ttd_s'][1]:.3f}",
        "Sortie 121 excl-Event1 5-seed TTD",
    )

    neut = p1["c13_c14_neutralized"]
    must_contain(f"{neut['seed42']['sim']['far_pct']:.4f}\\%", "c13/c14 neutralized Seed-42 FAR")
    must_contain(
        f"{neut['five_seed_summary']['sim_far_pct'][0]:.4f}\\% \\pm {neut['five_seed_summary']['sim_far_pct'][1]:.4f}\\%",
        "c13/c14 neutralized 5-seed Sim FAR",
    )
    must_contain(
        f"{neut['five_seed_summary']['phys_combined_far_pct'][0]:.2f}\\% \\pm {neut['five_seed_summary']['phys_combined_far_pct'][1]:.2f}\\%",
        "c13/c14 neutralized 5-seed Phys FAR",
    )

    tm = p1["turn_masked_attacks"]
    must_contain(f"{tm['seed42_turn_masked']['mean_ttd_s']:.3f}\\text{{ s}}", "Turn-masked Seed-42 mean TTD")
    must_contain(f"{tm['seed42_level_cruise']['mean_ttd_s']:.3f}\\text{{ s}}", "Level-cruise Seed-42 mean TTD")

    # 4. Gate selection on Val Sorties 081-100
    g3 = ga["full_3branch"]["summary"]
    g1 = ga["branch3_only"]["summary"]
    must_contain(f"{g1['val_recall_pct'][0]:.2f}\\% \\pm {g1['val_recall_pct'][1]:.2f}\\%", "Val 1-Branch Recall")
    must_contain(f"{g1['val_far_pct'][0]:.4f}\\%", "Val 1-Branch FAR")
    must_contain(f"{g3['val_far_pct'][0]:.4f}\\%", "Val 3-Branch FAR")

    # 5. Table IV & V Baselines (1-Branch default, stride-2 XGB, packet-rate CUSUM, Observer proxy names)
    must_contain("Observer-Innovation $\\chi^2$ Gate (fixed-variance EKF proxy)", "Observer chi2 proxy naming")
    must_contain("Observer Velocity Gate ($\\tau_v = 0.45\\text{ m/s}$)", "Observer velocity gate naming")

    full_s = ms["models"]["full_kineshield"]["summary"]["sim"]
    full_p = ms["models"]["full_kineshield"]["summary"]["phys"]
    must_contain(f"{full_s['recall_pct'][0]:.2f}\\% \\pm {full_s['recall_pct'][1]:.2f}\\%", "Full 1-Branch 5-seed Sim Recall")
    must_contain(f"{full_s['far_pct'][0]:.4f}\\% \\pm {full_s['far_pct'][1]:.4f}\\%", "Full 1-Branch 5-seed Sim FAR")
    must_contain(f"{full_s['mean_ttd_s'][0]:.3f} \\pm {full_s['mean_ttd_s'][1]:.3f}", "Full 1-Branch 5-seed Mean TTD")
    must_contain(f"{full_p['combined_far_pct'][0]:.2f}\\% \\pm {full_p['combined_far_pct'][1]:.2f}\\%", "Full 1-Branch 5-seed Phys CombFAR")

    gru_s = ms["models"]["gru_apl_mad"]["summary"]["sim"]
    gru_p = ms["models"]["gru_apl_mad"]["summary"]["phys"]
    must_contain(f"{gru_s['far_pct'][0]:.4f} \\pm {gru_s['far_pct'][1]:.4f}", "GRU 1-Branch 5-seed Sim FAR")
    must_contain(f"{gru_p['combined_far_pct'][0]:.2f}\\% \\pm {gru_p['combined_far_pct'][1]:.2f}\\%", "GRU 1-Branch 5-seed Phys CombFAR")

    tcn_s = ms["models"]["tcn_apl_mad"]["summary"]["sim"]
    tcn_p = ms["models"]["tcn_apl_mad"]["summary"]["phys"]
    must_contain(f"{tcn_s['far_pct'][0]:.4f} \\pm {tcn_s['far_pct'][1]:.4f}", "TCN 1-Branch 5-seed Sim FAR")
    must_contain(f"{tcn_p['combined_far_pct'][0]:.2f}\\% \\pm {tcn_p['combined_far_pct'][1]:.2f}\\%", "TCN 1-Branch 5-seed Phys CombFAR")

    for xk, desc in [
        ("xgb_30dim_1f_5seed", "XGB 30-dim 1f stride-2"),
        ("xgb_30dim_15f_5seed", "XGB 30-dim 15f stride-2"),
        ("xgb_32dim_kcr_15f_5seed", "XGB+KCR 32-dim 15f stride-2"),
    ]:
        xs = ms["models"][xk]["summary"]["sim"]
        must_contain(f"{xs['far_pct'][0]:.4f} \\pm {xs['far_pct'][1]:.4f}", f"{desc} Sim FAR")
    for xk, desc in [
        ("xgb_30dim_15f_5seed", "XGB 30-dim 15f"),
        ("xgb_32dim_kcr_15f_5seed", "XGB+KCR 32-dim 15f"),
    ]:
        xp = ms["models"][xk]["summary"]["phys"]
        must_contain(f"{xp['combined_far_pct'][0]:.2f}\\% \\pm {xp['combined_far_pct'][1]:.2f}\\%", f"{desc} Phys CombFAR")

    # Packet-rate CUSUM checks
    must_contain(f"{cu['ev']['low_far_op']['blind_test']['far_pct']:.4f}", "CUSUM ev low-FAR test FAR")
    must_contain(f"{cu['ev']['matched_2p5_op']['blind_test']['far_pct']:.4f}", "CUSUM ev mod-FAR test FAR")
    must_contain(f"{cu['ev']['best_f1_op']['blind_test']['far_pct']:.4f}", "CUSUM ev best-F1 test FAR")
    must_contain(
        f"{cu['rkin']['low_far_op']['blind_test']['far_pct']:.4f} / {cu['rkin']['matched_2p5_op']['blind_test']['far_pct']:.4f}",
        "CUSUM rkin low/mod-FAR test FAR",
    )

    # Paired n=5 and n=29 statistical p-values from multiseed_baselines_and_stats.json
    st_n5 = {(d["baseline"], d["metric"]): d for d in ms["statistical_tests"]["seed_level_n5"]}
    st_n29 = {d["baseline"]: d for d in ms["statistical_tests"]["sortie_level_n29"]}
    must_contain(f"{st_n5[('gru_apl_mad', 'Sim Cruise FAR (%)')]['ttest_two_sided_p']:.4f}", "GRU n=5 Sim FAR t-test p")
    must_contain(f"{st_n29['gru_apl_mad']['wilcoxon_two_sided_p']:.4f}", "GRU n=29 Wilcoxon p")
    must_contain(f"{st_n5[('tcn_apl_mad', 'Sim Cruise FAR (%)')]['ttest_two_sided_p']:.4f}", "TCN n=5 Sim FAR t-test p")
    must_contain(f"{st_n29['tcn_apl_mad']['wilcoxon_two_sided_p']:.4f}", "TCN n=29 Wilcoxon p")

    # 6. Table VI Ablation v3 checks (all 5-seed, 1-Branch)
    d_ko = av3["deterministic"]["kcr_only"]
    d_km = av3["deterministic"]["kcr_mad"]
    must_contain(f"{d_ko['phys']['combined_far_pct']:.2f} / {d_km['phys']['combined_far_pct']:.2f}", "Table VI KCR-only/MAD Phys FAR")
    for ak, desc in [
        ("cnn_no_kcr", "Table VI CNN w/o KCR"),
        ("wo_c10_c12", "Table VI w/o c10-c12"),
        ("without_apl", "Table VI Without APL"),
        ("focal_loss", "Table VI Focal Loss"),
        ("without_mad", "Table VI Without MAD"),
        ("gate_branches_1_2", "Table VI Gate Branches 1v2"),
        ("full_3branch_ref", "Table VI Gate Full 3-Branch Ref"),
        ("full_kineshield", "Table VI Full KineShield 1-Branch"),
    ]:
        asum = av3["multiseed"][ak]["summary"]
        must_contain(f"${asum['sim']['recall_pct'][0]:.2f} \\pm {asum['sim']['recall_pct'][1]:.2f}$", f"{desc} Sim Recall")
        must_contain(f"${asum['sim']['far_pct'][0]:.4f} \\pm {asum['sim']['far_pct'][1]:.4f}$", f"{desc} Sim FAR")
        must_contain(f"${asum['sim']['mean_ttd_s'][0]:.3f} \\pm {asum['sim']['mean_ttd_s'][1]:.3f}$", f"{desc} Sim TTD")
        must_contain(f"${asum['phys']['combined_far_pct'][0]:.2f} \\pm {asum['phys']['combined_far_pct'][1]:.2f}$", f"{desc} Phys FAR")

    # 13-ch param count check against training_audit.json
    p13 = ta["models"]["w/o c10-c12 (13-ch + APL)"][0]["param_count"]
    must_contain(f"{p13 / 1000.0:.2f}~K", "13-ch w/o c10-c12 parameter count (103.68 K)")

    # 7. Table VII ONNX & PyTorch benchmark checks
    pt = ox["pytorch_streaming_benchmark"]
    must_contain(f"${pt['torch_15ch_window']['mean_ms']:.3f}$ / ${pt['torch_16ch_window']['mean_ms']:.3f}$", "PyTorch 15/16-ch window ms")
    must_contain(f"${pt['torch_gru_stream']['mean_ms']:.3f} \\pm {pt['torch_gru_stream']['std_ms']:.3f}$", "PyTorch GRU stream ms")
    must_contain(f"${pt['torch_tcn_stream']['mean_ms']:.3f} \\pm {pt['torch_tcn_stream']['std_ms']:.3f}$", "PyTorch TCN stream ms")
    must_contain(f"${pt['torch_stream']['mean_ms']:.3f} \\pm {pt['torch_stream']['std_ms']:.3f}$", "PyTorch CNN stream ms")

    bm = ox["benchmarks"]
    must_contain(f"${bm['ort_fp32_model']['mean_ms']:.3f} \\pm {bm['ort_fp32_model']['std_ms']:.3f}$", "ORT FP32 model-only ms")
    must_contain(f"${bm['ort_fp32_stream']['mean_ms']:.3f} \\pm {bm['ort_fp32_stream']['std_ms']:.3f}$", "ORT FP32 stream ms")
    must_contain(f"{bm['ort_fp32_stream']['rss_mib_mean']:.1f}", "ORT FP32 stream RSS MiB (64.4)")
    must_contain(f"${bm['ort_int8_stream']['mean_ms']:.3f} \\pm {bm['ort_int8_stream']['std_ms']:.3f}$", "ORT INT8 stream ms")
    must_contain(f"{bm['ort_int8_stream']['rss_mib_mean']:.1f}", "ORT INT8 stream RSS MiB (63.8)")

    i8s = ox["int8_info"]["five_seed_sim_summary"]
    i8p = ox["int8_physical_eval"]["five_seed_summary"]
    must_contain(f"{i8s['recall_pct'][0]:.2f}\\% \\pm {i8s['recall_pct'][1]:.2f}\\%", "INT8 5-seed Sim Recall")
    must_contain(f"{i8s['far_pct'][0]:.4f}\\% \\pm {i8s['far_pct'][1]:.4f}\\%", "INT8 5-seed Sim FAR")
    must_contain(f"{i8p['combined_far_pct'][0]:.2f}\\% \\pm {i8p['combined_far_pct'][1]:.2f}\\%", "INT8 5-seed Phys FAR")

    # 8. Micro-polish checks: Abstract expanded acronyms & dimensional wording + Table VII footnote precision
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    abs_blk = m_abs.group(1) if m_abs else ""
    for snippet, desc in [
        ("Unmanned Aerial Vehicles (UAVs)", "Abstract expands UAVs"),
        ("Global Navigation Satellite Systems (GNSS)", "Abstract expands GNSS"),
        ("Inertial Measurement Unit (IMU)", "Abstract expands IMU"),
        ("velocity change rate", "Abstract dimensional wording (velocity change rate)"),
        ("$0.6172\\%$--$0.7948\\%$", "Abstract XGBoost FAR range precision"),
    ]:
        ok = snippet in abs_blk
        checks.append((desc, snippet, ok))
        if not ok:
            errors.append(f"[R1 MISSING] {desc}: expected `{snippet}` in abstract")

    m_t7 = re.search(r"\\label\{tab:complexity\}.*?\\end\{table\*\}", tex, re.S)
    t7_blk = m_t7.group(0) if m_t7 else ""
    for snippet, desc in [
        ("4.89\\% \\pm 2.83\\%", "Table VII footnote INT8 Phys FAR (4.89% +- 2.83%)"),
        ("6.929 \\pm 0.922\\text{ s}$ TTD", "Table VII footnote INT8 Sim TTD"),
    ]:
        ok = snippet in t7_blk
        checks.append((desc, snippet, ok))
        if not ok:
            errors.append(f"[R1 MISSING] {desc}: expected `{snippet}` in Table VII")
    ttl_absent = "TTL" not in t7_blk
    checks.append(("Table VII has no TTL typo", "no TTL", ttl_absent))
    if not ttl_absent:
        errors.append("[R1 TYPO] Found `TTL` typo inside Table VII")

    return checks, errors


def check_round2(tex):
    errors = []
    # 1. Pure ASCII
    non_ascii = [(idx + 1, ch) for idx, ch in enumerate(tex) if ord(ch) >= 128]
    if non_ascii:
        errors.append(f"[R2 NON-ASCII] Found {len(non_ascii)} non-ASCII chars: {non_ascii[:5]}")

    # 2. Stray markdown ** or unpaired single backticks
    if "**" in tex:
        errors.append("[R2 MARKDOWN] Found `**` in main.tex")
    stray_bt = re.findall(r"(?<!`)`(?!`)", tex)
    if stray_bt:
        errors.append(f"[R2 BACKTICK] Found {len(stray_bt)} unpaired single backtick(s) in main.tex")

    # 3. Required TODO_AUTHOR_INFO markers
    todo_lines = [
        f"L{idx}: {line.strip()}"
        for idx, line in enumerate(tex.splitlines(), 1)
        if "TODO_AUTHOR_INFO" in line
    ]
    if len(todo_lines) < 5:
        errors.append(f"[R2 PLACEHOLDER] Expected >=5 % TODO_AUTHOR_INFO comments, found {len(todo_lines)}")

    # 4. Zero \small inside math / display math environments
    small_in_tex = re.findall(r"\\small\b", tex)
    if small_in_tex:
        errors.append(f"[R2 MATH SMALL] Found `\\small` in main.tex ({len(small_in_tex)} occurrence(s))")

    # 5. Forbidden legacy/stale strings
    banned_legacy = [
        "raissi2019",
        "psiaki2013",
        "103421",
        "hybrid LSTM switches~\\cite{wang2025ion}",
        "onset/recovery",
        "PyTorch 2.12}",
        "53.1^\\circ",
        "[2.0, 7.0]",
        "[2.0\\text{ s}, 7.0\\text{ s}]",
        "[2,7]",
        "0.125\\text{ ms}",
        "0.125~ms",
        "0.051\\text{ ms}",
        "1D-CNN + $\\omega^b$ + APL",
        "EKF ($\\chi^2$ conservative",
        "EKF (velocity gate",
        " Slope_{\\text{OLS}}(\\|\\mathbf{e}_v\\|_{k-L+1:k}) / 0.05",
    ]
    for bad in banned_legacy:
        if bad in tex:
            errors.append(f"[R2 BANNED/STALE STRING] Found `{bad}`")

    # 6. Required mathematical, methodological & bibliographic fixes
    required_snippets = [
        "$-160$~dBW",
        "1D-CNN + $\\boldsymbol{\\omega}^b$ + APL",
        "\\sum_{u=0}^{j}\\|\\mathbf{e}_v(k-L+1+u)\\|_2\\Delta t",
        "\\text{Slope}_{\\text{OLS}}(\\|\\mathbf{e}_v\\|_{k-L+1:k}[\\text{m/s}^2]) / 1.0",
        "broadcast across all $L = 60$ frames",
        "[4.95, 9.90]\\text{ s}",
        "Sortie~121",
        "Aug.~8, 2023",
        "US20210405213A1, Dec.~30, 2021",
        "r_{\\text{kin}}(k)",
        "\\tau_l(k)",
        "\\tau_s(k)",
        "\\tanh(r_{\\text{kin}}(k) / \\sigma_a)",
    ]
    for req in required_snippets:
        if req not in tex:
            errors.append(f"[R2 MISSING REQUIRED] Missing `{req}`")

    # 7. Citation appearance order check
    body, bib = tex.split("\\begin{thebibliography}", 1)
    cite_order = []
    for m in re.finditer(r"\\cite\{([^}]+)\}", body):
        for key in [k.strip() for k in m.group(1).split(",")]:
            if key not in cite_order:
                cite_order.append(key)
    bib_order = re.findall(r"\\bibitem\{([^}]+)\}", bib)

    if cite_order != bib_order:
        errors.append(
            f"[R2 CITE ORDER MISMATCH]\n  First appearance ({len(cite_order)}): {cite_order}\n  Bibitem order    ({len(bib_order)}): {bib_order}"
        )
        for idx, (c, b) in enumerate(zip(cite_order, bib_order), 1):
            if c != b:
                errors.append(f"    First mismatch at [{idx}]: body cites `{c}` vs bibitem `{b}`")
                break

    # 8. Label/Ref integrity
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    missing_lbl = refs - labels
    unused_lbl = labels - refs
    if missing_lbl:
        errors.append(f"[R2 MISSING LABELS] {missing_lbl}")
    if unused_lbl:
        errors.append(f"[R2 UNUSED LABELS] {unused_lbl}")

    return {
        "non_ascii_count": len(non_ascii),
        "todo_author_markers": len(todo_lines),
        "small_command_count": len(small_in_tex),
        "cite_count": len(cite_order),
        "bib_count": len(bib_order),
        "cite_order_exact": cite_order == bib_order,
        "labels_count": len(labels),
        "refs_count": len(refs),
        "missing_labels": sorted(missing_lbl),
        "unused_labels": sorted(unused_lbl),
    }, errors


def check_round3_log_and_pdf(tex):
    errors = []
    ws_words, plain_words = count_abstract_words(tex)

    if not os.path.exists(LOG_PATH):
        errors.append(f"[R3 MISSING LOG] {LOG_PATH} does not exist")
        return {}, errors
    if not os.path.exists(PDF_PATH):
        errors.append(f"[R3 MISSING PDF] {PDF_PATH} does not exist")

    log = open(LOG_PATH, "r", encoding="latin-1").read()
    first_line = log.splitlines()[0] if log.splitlines() else ""
    is_pdftex = ("This is pdfTeX" in log) and ("XeTeX" not in first_line)
    if not is_pdftex:
        errors.append(f"[R3 ENGINE] Expected pdfTeX (pdflatex), got header: `{first_line}`")

    m_pages = re.search(r"Output written on .*?\((\d+)\s+page", log, re.S)
    page_count = int(m_pages.group(1)) if m_pages else None
    if page_count is None or page_count > 10:
        errors.append(f"[R3 PAGE BUDGET] Expected <= 10 pages, got {page_count}")

    small_math_warns = re.findall(r"Command \\small invalid in math mode.*", log)
    undef_warns = re.findall(r"LaTeX Warning: (?:Reference|Citation).*undefined.*|There were undefined.*", log)
    overfull_hbox = re.findall(r"Overfull \\hbox.*", log)
    overfull_vbox = re.findall(r"Overfull \\vbox.*", log)
    tu_font_warns = re.findall(r"Font shape `TU/.*", log)

    if small_math_warns:
        errors.append(f"[R3 MATH SMALL WARN] Found {len(small_math_warns)}: {small_math_warns[:3]}")
    if undef_warns:
        errors.append(f"[R3 UNDEFINED REFS/CITES] Found {len(undef_warns)}: {undef_warns[:3]}")
    if overfull_hbox:
        errors.append(f"[R3 OVERFULL HBOX] Found {len(overfull_hbox)}: {overfull_hbox[:5]}")
    if overfull_vbox:
        errors.append(f"[R3 OVERFULL VBOX] Found {len(overfull_vbox)}: {overfull_vbox[:5]}")
    if tu_font_warns:
        errors.append(f"[R3 XETEX TU FONT FALLBACK] Found {len(tu_font_warns)} TU font warnings")

    info = {
        "engine_header": first_line,
        "is_pdflatex_pdftex": is_pdftex,
        "pdf_page_count": page_count,
        "page_budget_le_10": (page_count is not None and page_count <= 10),
        "abstract_whitespace_words": ws_words,
        "abstract_plain_words": plain_words,
        "abstract_le_250": (ws_words <= 250 and plain_words <= 250),
        "math_small_warnings": len(small_math_warns),
        "undefined_ref_cite_warnings": len(undef_warns),
        "overfull_hbox_count": len(overfull_hbox),
        "overfull_vbox_count": len(overfull_vbox),
    }
    return info, errors


def main():
    tex = open(TEX_PATH, "r", encoding="utf-8").read()
    p1 = json.load(open(os.path.join(OUT_DIR, "phase1_audit.json"), encoding="utf-8"))
    ms = json.load(open(os.path.join(OUT_DIR, "multiseed_baselines_and_stats.json"), encoding="utf-8"))
    av3 = json.load(open(os.path.join(OUT_DIR, "ablation_v3.json"), encoding="utf-8"))
    cu = json.load(open(os.path.join(OUT_DIR, "cusum_baseline.json"), encoding="utf-8"))
    ox = json.load(open(os.path.join(OUT_DIR, "onnx_benchmark.json"), encoding="utf-8"))
    ta = json.load(open(os.path.join(OUT_DIR, "training_audit.json"), encoding="utf-8"))
    ga = json.load(open(os.path.join(OUT_DIR, "gate_ablation.json"), encoding="utf-8"))

    r1_checks, r1_errs = check_round1(tex, p1, ms, av3, cu, ox, ta, ga)
    r2_info, r2_errs = check_round2(tex)
    r3_info, r3_errs = check_round3_log_and_pdf(tex)

    print("=== ROUND 1: SSOT JSON NUMERIC TRACEABILITY RECONCILIATION ===")
    for desc, snip, ok in r1_checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {desc:<44} -> {snip}")

    print("\n=== ROUND 2: MATH, SYMBOL, CITATION ORDER & SOURCE HYGIENE AUDIT ===")
    print(json.dumps(r2_info, indent=2))

    print("\n=== ROUND 3: PDFLATEX ENGINE, PAGE COUNT & MAIN.LOG GATE ===")
    print(json.dumps(r3_info, indent=2))

    all_errs = r1_errs + r2_errs + r3_errs
    if all_errs:
        print(f"\n[!] AUDIT ERRORS DETECTED ({len(all_errs)}):")
        for e in all_errs:
            print("  -", e)
        sys.exit(1)
    else:
        print(f"\n[OK] ALL {len(r1_checks)} ROUND 1 CHECKS, ROUND 2 HYGIENE, AND ROUND 3 PDFLATEX GATE PASSED WITH 0 ERRORS!")


if __name__ == "__main__":
    main()
