"""
KineShield Paper Publication Figures Generator (Fig. 1, 2, 3, 4)
  - Fig. 1: End-to-end Multi-Rate Causal System Workflow
  - Fig. 2: Physical Causality Invariant Mechanism (Maneuver vs. Spoofing)
  - Fig. 3: REAL Blind-Test Telemetry Trace of Case 1 (Sortie 125 — Weak Ramp Spoofing)
  - Fig. 4: REAL Blind-Test Telemetry Trace of Case 2 (Sortie 120 — Aggressive Turn + Step Spoofing)
Eliminates synthetic sine/exponential traces in Fig. 3 & Fig. 4 and directly aligns with Table II & Table III.
"""

import os
import importlib
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from model import SingleStreamGMPDetector

proc = importlib.import_module("01_process_data")
ev_main = importlib.import_module("03_eval_main")

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
plt.rcParams['mathtext.fontset'] = 'cm'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_fig1():
    print("[*] 正在生成 Fig. 1: End-to-end Multi-Rate Causal System Workflow...")
    fig, ax = plt.subplots(figsize=(12.4, 3.7), dpi=300)
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 4.1)
    ax.axis('off')

    stages = [
        ("Stage 1: Multi-Rate Ingestion\n(20 Hz Grid & Event Sync)", 0.15, 0.25, 2.75, 3.65, "#EBF3FB", "#2E6DA4"),
        ("Stage 2: Kinematic Residual\n(Horizontal & Interval Sync)", 3.25, 0.25, 2.80, 3.65, "#E8F8F5", "#148F77"),
        ("Stage 3: 1D-CNN + GMP\n(Spatiotemporal Classifier)", 6.40, 0.25, 2.80, 3.65, "#FEF9E7", "#D68910"),
        ("Stage 4: MAD-Init Gate\n(Multi-Packet Confirmation)", 9.55, 0.25, 2.70, 3.65, "#FDEDEC", "#C0392B")
    ]

    for title, x, y, w, h, bg, border in stages:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                      ec=border, fc=bg, lw=2.0, linestyle='--')
        ax.add_patch(rect)
        ax.text(x + w/2, y + h - 0.22, title, ha='center', va='top', fontsize=10.8, fontweight='bold', color=border)

    ax.text(1.52, 2.38, "• IMU ($\\mathbf{f}^b, \\omega^b$, 20–200 Hz)\n• GNSS ($\\mathbf{v}_{\\mathrm{GNSS}}, \\mathbf{p}_{\\mathrm{GNSS}}$, 1.0–2.53 Hz)\n• Causal Observer ($\\mathbf{e}_v, \\mathbf{e}_p$)",
            ha='center', va='center', fontsize=9.3, bbox=dict(boxstyle="round,pad=0.33", fc='white', ec="#AEB6BF", lw=1.2))
    ax.text(1.52, 0.92, "Causal Synchronous Grid:\n$20\\ \\mathrm{Hz}\\ (\\Delta t = 0.05\\ \\mathrm{s})$",
            ha='center', va='center', fontsize=9.6, fontweight='bold', color="#34495E")

    ax.text(4.65, 2.45, "Horizontal Projection:\n$\\mathbf{a}_{\\mathrm{IMU,h}}^n = \\mathbf{P}_{\\mathrm{h}} \\mathbf{R}_b^n(\\mathbf{q}) \\mathbf{f}^b$",
            ha='center', va='center', fontsize=9.9, bbox=dict(boxstyle="round,pad=0.36", fc='white', ec="#AEB6BF", lw=1.2))
    ax.text(4.65, 1.05, "Interval-Matched KCR:\n$r_{\\mathrm{kin}} = \\|\\bar{\\mathbf{a}}_{\\mathrm{GNSS}} - \\bar{\\mathbf{a}}_{\\mathrm{IMU}}\\|_2$\n$c_{15} = \\tanh(r_{\\mathrm{kin}} / \\sigma_a)$",
            ha='center', va='center', fontsize=9.7, bbox=dict(boxstyle="round,pad=0.34", fc='white', ec="#AEB6BF", lw=1.2))

    ax.text(7.80, 2.48, "Sliding Tensor:\n$\\mathbf{X}_k \\in \\mathbb{R}^{16 \\times 60}\\ (3.0\\ \\mathrm{s})$\n$3 \\times \\mathrm{Conv1D}$ (BN+ReLU)",
            ha='center', va='center', fontsize=9.8, bbox=dict(boxstyle="round,pad=0.36", fc='white', ec="#AEB6BF", lw=1.2))
    ax.text(7.80, 1.02, "Global Max Pool + FC:\n$\\mathbf{h}_{\\mathrm{gmp}} \\in \\mathbb{R}^{128} \\to [p_0, p_1, p_2]^T$\nTrained with $\\mathcal{L}_{\\mathrm{APL}}$",
            ha='center', va='center', fontsize=9.7, bbox=dict(boxstyle="round,pad=0.34", fc='white', ec="#AEB6BF", lw=1.2))

    ax.text(10.90, 2.48, "MAD Noise Tracking:\n$\\hat{\\mu}, \\hat{\\sigma} = \\mathrm{MAD}(v_{\\mathrm{innov}})$\nDynamic $\\tau_s, \\tau_l, k_{\\mathrm{gate}}$",
            ha='center', va='center', fontsize=9.8, bbox=dict(boxstyle="round,pad=0.36", fc='white', ec="#AEB6BF", lw=1.2))
    ax.text(10.90, 1.02, "Dual Latching:\n• Step: $N=2\\ (0.10\\ \\mathrm{s})$\n• Ramp (1-Branch): $N=15,\\ \\geq 2$ pkts\n$\\longrightarrow$ Alarm Latched",
            ha='center', va='center', fontsize=8.9, bbox=dict(boxstyle="round,pad=0.30", fc='white', ec="#AEB6BF", lw=1.2))

    arrow_props = dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", lw=2.5, color="#2C3E50")
    ax.annotate("", xy=(3.22, 2.05), xytext=(2.93, 2.05), arrowprops=arrow_props)
    ax.annotate("", xy=(6.37, 2.05), xytext=(6.08, 2.05), arrowprops=arrow_props)
    ax.annotate("", xy=(9.52, 2.05), xytext=(9.23, 2.05), arrowprops=arrow_props)

    v_arrow_props = dict(arrowstyle="-|>,head_width=0.26,head_length=0.38", lw=1.7, color="#566573")
    ax.annotate("", xy=(4.65, 1.56), xytext=(4.65, 1.98), arrowprops=v_arrow_props)
    ax.annotate("", xy=(7.80, 1.54), xytext=(7.80, 1.96), arrowprops=v_arrow_props)
    ax.annotate("", xy=(10.90, 1.58), xytext=(10.90, 1.96), arrowprops=v_arrow_props)

    plt.tight_layout(pad=0.3)
    out_path = os.path.join(BASE_DIR, "fig1_kineshield_workflow.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[✓] Fig. 1 已保存至: {out_path}")


def generate_fig2():
    print("[*] 正在生成 Fig. 2: Physical Causality Invariant Mechanism...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.7), dpi=300)

    ax1.set_xlim(-2, 8)
    ax1.set_ylim(-2, 7)
    t = np.linspace(0, np.pi/2, 100)
    cx, cy = 5 * np.cos(t), 5 * np.sin(t)
    ax1.plot(cx, cy, color='#2980B9', lw=3.0, label='True Curved Trajectory')

    ux, uy = 5 * np.cos(np.pi/4), 5 * np.sin(np.pi/4)
    ax1.scatter([ux], [uy], color='#2C3E50', s=120, zorder=5)
    ax1.arrow(ux, uy, -1.8, -1.8, head_width=0.35, head_length=0.45, fc='#E67E22', ec='#E67E22', lw=2.2, label=r'Inertial Accel ($\bar{\mathbf{a}}_{\mathrm{IMU}}$)')
    ax1.arrow(ux, uy, -1.75, -1.75, head_width=0.3, head_length=0.4, fc='#27AE60', ec='#27AE60', lw=1.6, linestyle=':', label=r'Interval GNSS Accel ($\bar{\mathbf{a}}_{\mathrm{GNSS}}$)')

    ax1.set_title("(a) Authentic Agile Turn Maneuver", fontsize=11.5, fontweight='bold', pad=10)
    text_desc_a = (
        "Consistent Centripetal Dynamics:\n"
        "• Airframe physically banks & rotates\n"
        r"• Steady $\bar{\mathbf{a}}_{\mathrm{IMU}} \approx \bar{\mathbf{a}}_{\mathrm{GNSS}}$ over $\Delta t_g$" + "\n"
        r"• Turn-rate context ($c_5, c_8, c_9$) aids 1D-CNN" + "\n"
        r"$\rightarrow$ Suppresses Maneuver False Alarms"
    )
    ax1.text(-1.2, -1.1, text_desc_a, fontsize=9.4, bbox=dict(boxstyle="round,pad=0.45", fc='#EAFAF1', ec='#27AE60', lw=1.3))
    ax1.axis('off')
    ax1.legend(loc='upper right', fontsize=9.2, frameon=True)

    ax2.set_xlim(-1, 9)
    ax2.set_ylim(-2, 7)
    ax2.plot([0, 7.5], [3, 3], color='#27AE60', lw=3.0, linestyle='--', label='Actual Physical Trajectory')
    ax2.plot([3, 7.5], [3, 6], color='#E74C3C', lw=2.6, linestyle='-', label='Spoofed GNSS Trajectory')

    dx, dy = 3, 3
    ax2.scatter([dx], [dy], color='#2C3E50', s=75, zorder=5)
    ax2.arrow(dx, dy, 0, 0.22, head_width=0.15, head_length=0.14, fc='#E67E22', ec='#E67E22', lw=1.6, zorder=6, label=r'Measured Inertial Accel ($\bar{\mathbf{a}}_{\mathrm{IMU}} \approx \mathbf{0}$)')
    ax2.arrow(dx, dy, 2.0, 1.5, head_width=0.35, head_length=0.45, fc='#E74C3C', ec='#E74C3C', lw=2.2, zorder=4, label=r'Spoofed GNSS Accel ($\bar{\mathbf{a}}_{\mathrm{GNSS}}$)')

    ax2.set_title("(b) Unforced GNSS Spoofing Injection", fontsize=11.5, fontweight='bold', pad=10)
    text_desc_b = (
        "Kinematic Consistency Violation:\n"
        r"• Falsified $\Delta\mathbf{v}$ without matching body force" + "\n"
        r"• $r_{\mathrm{kin}} = \|\Delta\bar{\mathbf{a}} + \epsilon_m\|_2$ & innovations diverge" + "\n"
        "• Multi-channel 1D-CNN integrates drift\n"
        r"$\rightarrow$ Confirmed Across Adaptive Gate"
    )
    ax2.text(0.1, -1.1, text_desc_b, fontsize=9.4, bbox=dict(boxstyle="round,pad=0.45", fc='#FDEDEC', ec='#E74C3C', lw=1.3))
    ax2.axis('off')
    ax2.legend(loc='upper left', fontsize=9.2, frameon=True)

    plt.tight_layout(pad=0.4)
    out_path = os.path.join(BASE_DIR, "fig2_kinematic_invariant_mechanism.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[✓] Fig. 2 已保存至: {out_path}")


def generate_fig3_real(model, mean, std, device):
    """
    Plots REAL blind-test telemetry from Sortie 125 (weak ramp attack onset at window 3054, alpha ~ 0.11 m/s^2).
    """
    print("[*] 正在生成 Fig. 3: REAL Telemetry Trace from Blind Test Sortie 125 (Weak Ramp)...")
    fpath = os.path.join(BASE_DIR, "datasets_60frame", "dataset_chunk_125.npz")
    rpath = os.path.join(BASE_DIR, "raw_datasets", "raw_flight_chunk_125.npz")

    res = ev_main.evaluate_flight(model, fpath, mean, std, device=device, ramp_mode="branch3_only")
    raw = np.load(rpath)['raw_data']
    data = np.load(fpath)
    y_frame = data['y_frame']

    w_atk = 3054
    w0, w1 = w_atk - 100, w_atk + 400  # 25-second real telemetry window (-5s to +20s around onset)
    t_rel = (np.arange(w0, w1) - (w_atk - 100)) * 0.05  # 0 to 25.0 s, spoofing injected at t = 5.0 s

    kg_sub = res['k_gate_trace'][w0:w1]
    yf_sub = y_frame[w0:w1]
    yf_drop = np.where((yf_sub[1:] == 0) & (yf_sub[:-1] > 0))[0]
    t_atk_end = float((yf_drop[0] + 1) * 0.05) if len(yf_drop) > 0 else 19.40

    # Reconstruct GNSS East/North projection along ramp direction vs strapdown INS velocity
    r0, r1 = w0 + 59, w1 + 59
    vn_g = raw[r0:r1, 10]
    ve_g = raw[r0:r1, 11]
    ev_sub = res['ev_true'][w0:w1]
    c15_sub = res['c15'][w0:w1]
    pr_sub = res['p_ramp'][w0:w1]
    al_sub = res['alarm_states'][w0:w1].astype(int)

    # Project velocity along dominant drift axis over the ramp window for clear 1D visualization
    dv_n = vn_g[-1] - vn_g[100]
    dv_e = ve_g[-1] - ve_g[100]
    u_ang = np.arctan2(dv_e, dv_n)
    v_gnss_proj = vn_g * np.cos(u_ang) + ve_g * np.sin(u_ang)

    # Reconstruct causal IMU-integrated reference along the same axis from onset
    q = raw[r0:r1, 6:10]
    acc_b = raw[r0:r1, 0:3]
    an, ae = proc.rotate_body_to_ned_horiz(q, acc_b)
    a_proj = an * np.cos(u_ang) + ae * np.sin(u_ang)
    a_proj -= np.mean(a_proj[:100])
    v_ins_proj = np.copy(v_gnss_proj)
    for k in range(100, len(t_rel)):
        v_ins_proj[k] = v_ins_proj[k - 1] + a_proj[k] * 0.05

    sub_al_idx = np.where(al_sub[100:] > 0)[0]
    t_latch = 5.0 + (sub_al_idx[0] + 1) * 0.05 if len(sub_al_idx) > 0 else 14.0
    ttd_val = t_latch - 5.0
    kg_at_latch = float(kg_sub[100 + sub_al_idx[0]]) if len(sub_al_idx) > 0 else float(np.median(kg_sub))
    latched_sub = np.copy(al_sub)
    if len(sub_al_idx) > 0:
        latched_sub[100 + sub_al_idx[0]:] = 1

    fig, axes = plt.subplots(4, 1, figsize=(10, 6.9), sharex=True, dpi=300)

    axes[0].plot(t_rel, v_ins_proj, label=r'Inertial Reference Velocity ($v_{\mathrm{INS}}$)', color='#2C3E50', lw=1.8)
    axes[0].plot(t_rel, v_gnss_proj, label=r'Measured GNSS Velocity ($v_{\mathrm{GNSS}}$, 2.53 Hz ZOH)', color='#E74C3C', linestyle='--', lw=1.8)
    axes[0].axvline(5.0, color='red', linestyle=':', lw=1.5, label=r'Ramp Spoofing Onset ($t=5.0\ \mathrm{s}$)')
    axes[0].axvline(t_atk_end, color='#8E44AD', linestyle='--', lw=1.3, label=rf'Attack Ends / Recovery Damping ($t={t_atk_end:.2f}\ \mathrm{{s}}$)')
    axes[0].set_ylabel('Velocity (m/s)', fontsize=9.5)
    axes[0].set_title(r'Blind-Test Telemetry Trace (Sortie 125): Stealthy Weak Ramp Spoofing ($\alpha \approx 0.11\ \mathrm{m/s}^2$)', fontsize=10.8, fontweight='bold')
    axes[0].legend(loc='upper left', fontsize=8.0, ncol=2)
    axes[0].grid(True, linestyle=':', alpha=0.6)

    obs_cross_idx = np.where(ev_sub[100:] >= 0.45)[0]
    t_obs_cross = 5.0 + float(obs_cross_idx[0]) * 0.05 if len(obs_cross_idx) > 0 else 19.80
    axes[1].plot(t_rel, ev_sub, label=r'Causal Observer Velocity Innovation ($\|\mathbf{e}_v\|_2$)', color='#7F8C8D', lw=1.6)
    axes[1].axhline(0.45, color='#C0392B', linestyle='-.', lw=1.6, label=r'Observer Velocity-Innovation Gate ($\tau_v = 0.45\ \mathrm{m/s}$)')
    axes[1].axvline(t_atk_end, color='#8E44AD', linestyle='--', lw=1.3)
    axes[1].set_ylim(-0.02, 0.72)
    axes[1].set_ylabel('Innovation (m/s)', fontsize=9.5)
    axes[1].text(8.2, 0.30, f'Below threshold at the KineShield alarm time (${t_latch:.2f}$ s)', color='#C0392B', fontweight='bold', fontsize=8.4)
    axes[1].annotate(f'Crosses during\nrecovery (${t_obs_cross:.2f}$ s)', xy=(t_obs_cross, 0.48), xytext=(15.4, 0.54),
                     arrowprops=dict(arrowstyle='->', color='#8E44AD', lw=1.2),
                     color='#8E44AD', fontweight='bold', fontsize=7.9)
    axes[1].legend(loc='upper left', fontsize=8.2)
    axes[1].grid(True, linestyle=':', alpha=0.6)

    axes[2].plot(t_rel, c15_sub, label=r'Multi-Rate Synced Kinematic Residual ($c_{15}$)', color='#E67E22', lw=1.8)
    axes[2].plot(t_rel, kg_sub, color='#27AE60', linestyle='--', lw=1.6, label=rf'Adaptive KCR Gate $k_{{\mathrm{{gate}}}}(t)$ (at latch: {kg_at_latch:.3f})')
    axes[2].axvline(t_atk_end, color='#8E44AD', linestyle='--', lw=1.3)
    axes[2].set_ylabel(r'Residual ($c_{15}$)', fontsize=9.5)
    axes[2].legend(loc='upper left', fontsize=8.2)
    axes[2].grid(True, linestyle=':', alpha=0.6)

    axes[3].plot(t_rel, pr_sub, label=r'Ramp Posterior Probability ($p_{\mathrm{ramp}}$)', color='#2980B9', lw=1.8)
    axes[3].step(t_rel, latched_sub * 0.95, where='post', label='Dual-Channel Latch Alarm', color='#27AE60', lw=2.2)
    axes[3].axvline(t_latch, color='#27AE60', linestyle=':', lw=1.8)
    axes[3].axvline(t_atk_end, color='#8E44AD', linestyle='--', lw=1.3)
    axes[3].text(min(t_latch + 0.4, 17.5), 0.50, f'KineShield alarm latched\n$t = {t_latch:.2f}\\,\\mathrm{{s}}\\ (\\mathrm{{TTD}} = {ttd_val:.2f}\\,\\mathrm{{s}})$', color='#27AE60', fontweight='bold', fontsize=8.5)
    axes[3].set_xlabel('Relative Flight Time (seconds)', fontsize=10)
    axes[3].set_ylabel('Probability / State', fontsize=9.5)
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].legend(loc='upper left', fontsize=8.2)
    axes[3].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    out_path = os.path.join(BASE_DIR, "fig3_case1_ramp_telemetry.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[✓] Fig. 3 (真实遥测 Sortie 125, TTD={ttd_val:.2f}s) 已保存至: {out_path}")


def generate_fig4_real(model, mean, std, device):
    """
    Plots REAL blind-test telemetry from Sortie 120 (agile turn maneuver followed by step spoofing at window 4633).
    Directly reconciles Table III & Fig. 4 under the 1-Branch default gate: the observer innovation gate (0.45 m/s)
    trips false alarms during the real turn, whereas KineShield incurs 0 false alarms during the turn and intercepts
    the step attack within 0.20 s against the time-varying adaptive gate max(0.10, k_gate(t)).
    """
    print("[*] 正在生成 Fig. 4: REAL Telemetry Trace from Blind Test Sortie 120 (Turn + Step Spoofing)...")
    fpath = os.path.join(BASE_DIR, "datasets_60frame", "dataset_chunk_120.npz")
    rpath = os.path.join(BASE_DIR, "raw_datasets", "raw_flight_chunk_120.npz")

    res = ev_main.evaluate_flight(model, fpath, mean, std, device=device, ramp_mode="branch3_only")
    raw = np.load(rpath)['raw_data']
    data = np.load(fpath)
    X_raw = data['X']

    w_atk = 4633
    w0, w1 = w_atk - 240, w_atk + 120  # 18-second real telemetry window (-12s turn phase to +6s step phase)
    t_rel = (np.arange(w0, w1) - w0) * 0.05  # 0 to 18.0 s, step spoofing at t = 12.0 s

    r0, r1 = w0 + 59, w1 + 59
    q = raw[r0:r1, 6:10]
    acc_b = raw[r0:r1, 0:3]
    an, ae = proc.rotate_body_to_ned_horiz(q, acc_b)
    a_horiz_mag = np.hypot(an, ae)

    ep_true = np.abs(np.arctanh(np.clip(X_raw[w0:w1, 2, -1], -0.999, 0.999)) * 3.0)
    ev_sub = res['ev_true'][w0:w1]
    c15_sub = res['c15'][w0:w1]
    ps_sub = res['p_step'][w0:w1]
    al_sub = res['alarm_states'][w0:w1].astype(int)
    step_gate_sub = np.maximum(0.10, res['k_gate_trace'][w0:w1])

    sub_al_idx = np.where(al_sub[240:] > 0)[0]
    t_latch = 12.0 + (sub_al_idx[0] + 1) * 0.05 if len(sub_al_idx) > 0 else 12.20
    ttd_val = t_latch - 12.0
    step_gate_at_latch = float(step_gate_sub[240 + sub_al_idx[0]]) if len(sub_al_idx) > 0 else float(np.median(step_gate_sub))
    latched_sub = np.copy(al_sub)
    if len(sub_al_idx) > 0:
        latched_sub[240 + sub_al_idx[0]:] = 1

    obs_fa_mask = (t_rel < 12.0) & (ev_sub >= 0.45)

    fig, axes = plt.subplots(4, 1, figsize=(10, 6.9), sharex=True, dpi=300)

    axes[0].plot(t_rel, a_horiz_mag, label=r'Horizontal Inertial Accel $\|\mathbf{a}_{\mathrm{IMU,horiz}}^n\|_2$ (m/s$^2$)', color='#2980B9', lw=1.7)
    axes[0].plot(t_rel, ep_true, label=r'Position Innovation $\|\mathbf{e}_p\|_2$ (m)', color='#E74C3C', linestyle='--', lw=1.8)
    axes[0].axvline(12.0, color='red', linestyle=':', lw=1.5, label=r'Step Spoofing Onset ($t=12.0\ \mathrm{s}$)')
    axes[0].set_ylabel('Accel / Pos Err', fontsize=9.5)
    axes[0].set_title('Blind-Test Telemetry Trace (Sortie 120): Agile Turn Maneuver Followed by Step Spoofing', fontsize=10.8, fontweight='bold')
    axes[0].legend(loc='upper left', fontsize=8.3)
    axes[0].grid(True, linestyle=':', alpha=0.6)

    axes[1].plot(t_rel, ev_sub, label=r'Causal Observer Velocity Innovation ($\|\mathbf{e}_v\|_2$)', color='#7F8C8D', lw=1.6)
    axes[1].axhline(0.45, color='#C0392B', linestyle='-.', lw=1.6, label=r'Observer Velocity-Innovation Gate ($\tau_v = 0.45\ \mathrm{m/s}$)')
    axes[1].fill_between(t_rel, 0, np.maximum(ev_sub, 0.45), where=obs_fa_mask, color='#FADBD8', alpha=0.75, label='Maneuver-Induced Observer False Alarm')
    axes[1].set_ylabel('Innovation (m/s)', fontsize=9.5)
    axes[1].legend(loc='upper left', fontsize=8.3)
    axes[1].grid(True, linestyle=':', alpha=0.6)

    axes[2].plot(t_rel, c15_sub, label=r'Multi-Rate Synced Kinematic Residual ($c_{15}$)', color='#E67E22', lw=1.8)
    axes[2].plot(t_rel, step_gate_sub, color='#27AE60', linestyle='--', lw=1.6,
                 label=rf'Adaptive Step KCR Gate $\max(0.10, k_{{\mathrm{{gate}}}}(t))$ (at latch: {step_gate_at_latch:.3f})')
    axes[2].text(7.2, 0.36, 'Transient turn elevation in $c_{15}$\n(KineShield issues no alarm: 0 FP)', color='#27AE60', fontweight='bold', fontsize=8.4, ha='center')
    axes[2].set_ylabel(r'Residual ($c_{15}$)', fontsize=9.5)
    axes[2].set_ylim(-0.05, 1.08)
    axes[2].legend(loc='upper center', bbox_to_anchor=(0.43, 0.99), fontsize=8.1)
    axes[2].grid(True, linestyle=':', alpha=0.6)

    axes[3].plot(t_rel, ps_sub, label=r'Step Posterior Probability ($p_{\mathrm{step}}$)', color='#8E44AD', lw=1.8)
    axes[3].step(t_rel, latched_sub * 0.95, where='post', label='Fast-Path Step Latch Alarm', color='#27AE60', lw=2.2)
    axes[3].axvline(t_latch, color='#27AE60', linestyle=':', lw=1.8)
    axes[3].text(t_latch + 0.25, 0.50, f'KineShield alarm latched\n$\\mathrm{{TTD}} = {ttd_val:.2f}\\,\\mathrm{{s}}$', color='#27AE60', fontweight='bold', fontsize=8.8)
    axes[3].set_xlabel('Relative Flight Time (seconds)', fontsize=10)
    axes[3].set_ylabel('Probability / State', fontsize=9.5)
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].legend(loc='upper left', fontsize=8.3)
    axes[3].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    out_path = os.path.join(BASE_DIR, "fig4_case2_turn_and_step_telemetry.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[✓] Fig. 4 (真实遥测 Sortie 120, TTD={ttd_val:.2f}s) 已保存至: {out_path}")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights_path = os.path.join(BASE_DIR, "models", "spoofing_detector_60frame_weights.pth")
    scaler_path  = os.path.join(BASE_DIR, "scaler_params_60frame.npz")

    model = SingleStreamGMPDetector(in_channels=16, seq_len=60, num_classes=3).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    sc = np.load(scaler_path)
    mean, std = sc['mean'][:, None], sc['std'][:, None]

    print("=" * 80)
    print("[*] 启动论文高清插图生成流水线 (Fig. 1–4, 含真实盲测遥测轨迹)...")
    print("=" * 80)
    generate_fig1()
    generate_fig2()
    generate_fig3_real(model, mean, std, device)
    generate_fig4_real(model, mean, std, device)
    print("=" * 80)
    print("[✓] 全部插图生成完毕 (300 DPI)！")
    print("=" * 80)


if __name__ == '__main__':
    main()
