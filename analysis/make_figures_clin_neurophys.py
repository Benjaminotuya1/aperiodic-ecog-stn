"""Generate 4 publication-grade 300-dpi figures for Clinical Neurophysiology (Elsevier)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_JSON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "clin_neurophys_results.json")
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

R = json.load(open(RES_JSON, encoding="utf-8"))
SA = R["subject_arrays"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.labelsize": 8.5, "axes.linewidth": 0.8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 7.3, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
})
BLUE, TEAL, AMBER, RED, GREY, GREEN = "#1f4e79", "#2b8cbe", "#d95f02", "#b02418", "#7f7f7f", "#2e7d32"

# ==================================================================== Fig 1: Paired Cortico-Subthalamic Dissociation
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.3))

# Panel A: Periodic beta r (paired n=12)
a0 = ax[0]
ep = np.array(SA["paired_ecog_per"]); sp = np.array(SA["paired_stn_per"])
for e, s in zip(ep, sp):
    a0.plot([0, 1], [e, s], color="#bbbbbb", lw=0.9, zorder=1)
a0.scatter(np.zeros_like(ep), ep, s=28, color=BLUE, zorder=3, label="ECoG")
a0.scatter(np.ones_like(sp), sp, s=28, color=AMBER, zorder=3, label="STN LFP")
a0.plot([-0.15, 0.15], [np.median(ep)] * 2, color="black", lw=2.2, zorder=4)
a0.plot([0.85, 1.15], [np.median(sp)] * 2, color="black", lw=2.2, zorder=4)
a0.axhline(0, color="black", lw=0.7, ls=":")
a0.set_xticks([0, 1]); a0.set_xticklabels(["Sensorimotor\nECoG", "Subthalamic\nSTN LFP"])
a0.set_xlim(-0.4, 1.4); a0.set_ylim(-0.46, 0.22)
a0.set_ylabel("Spearman r with grip force")
a0.set_title("A  Periodic beta oscillations (n = 12 paired)", loc="left", fontweight="bold")
a0.text(0.5, 0.94, "Both significant (STN p = 0.005)\nECoG > STN (p = 0.0015)", transform=a0.transAxes,
        ha="center", va="top", fontsize=7.2, color="#222222")

# Panel B: Aperiodic 1/f exponent r (paired n=12)
a1 = ax[1]
ee = np.array(SA["paired_ecog_exp"]); se = np.array(SA["paired_stn_exp"])
for e, s in zip(ee, se):
    a1.plot([0, 1], [e, s], color="#bbbbbb", lw=0.9, zorder=1)
a1.scatter(np.zeros_like(ee), ee, s=28, color=RED, zorder=3)
a1.scatter(np.ones_like(se), se, s=28, color=GREY, zorder=3)
a1.plot([-0.15, 0.15], [np.median(ee)] * 2, color="black", lw=2.2, zorder=4)
a1.plot([0.85, 1.15], [np.median(se)] * 2, color="black", lw=2.2, zorder=4)
a1.axhline(0, color="black", lw=0.7, ls=":")
a1.set_xticks([0, 1]); a1.set_xticklabels(["Sensorimotor\nECoG", "Subthalamic\nSTN LFP"])
a1.set_xlim(-0.4, 1.4); a1.set_ylim(-0.46, 0.22)
a1.set_ylabel("Spearman r with grip force")
a1.set_title("B  Aperiodic 1/f exponent (n = 12 paired)", loc="left", fontweight="bold")
a1.text(0.5, 0.94, "12/12 patients ECoG > STN (p = 0.00049)\nSTN null (p = 0.13)", transform=a1.transAxes,
        ha="center", va="top", fontsize=7.2, color=RED, fontweight="bold")

fig.tight_layout(pad=1.2)
fig.savefig(os.path.join(OUT_DIR, "Fig1_cortico_subthalamic_dissociation.png"), bbox_inches="tight")
plt.close(fig)

# ==================================================================== Fig 2: Multi-contact Decoding
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.3))

# Panel A: Grouped bar chart ECoG (n=16) vs STN (n=12)
a0 = ax[0]
keys = ["m_r2_raw", "m_r2_per", "m_r2_ap", "m_r2_pa", "m_r2_all"]
lbls = ["Raw\nBeta", "Periodic\nBeta", "Aperiodic\n1/f", "Periodic +\nAperiodic", "+ High\nGamma"]
e_means = [R["ECoG"]["stats"][k]["mean"] for k in keys]
e_sems = [R["ECoG"]["stats"][k]["sd"] / np.sqrt(16) for k in keys]
s_means = [R["STN"]["stats"][k]["mean"] for k in keys]
s_sems = [R["STN"]["stats"][k]["sd"] / np.sqrt(12) for k in keys]

xi = np.arange(len(keys)); w = 0.36
b1 = a0.bar(xi - w/2, e_means, yerr=e_sems, capsize=2.5, width=w, color=BLUE, label="ECoG (n = 16)", error_kw=dict(lw=0.9))
b2 = a0.bar(xi + w/2, s_means, yerr=s_sems, capsize=2.5, width=w, color=AMBER, label="STN LFP (n = 12)", error_kw=dict(lw=0.9))
a0.axhline(0, color="black", lw=0.7)
for bar, val in zip(b1, e_means):
    a0.text(bar.get_x() + bar.get_width()/2, val + 0.042, f"{val:.3f}", ha="center", va="bottom", fontsize=6.6, color=BLUE, fontweight="bold")
a0.set_xticks(xi); a0.set_xticklabels(lbls, fontsize=7.0)
a0.set_ylim(-0.04, 0.35)
a0.set_ylabel("5-fold CV decoding R² (mean ± SEM)")
a0.set_title("A  Multi-contact force decoding", loc="left", fontweight="bold")
a0.legend(loc="upper left", fontsize=7.0)
a0.annotate("+41.5% vs. Raw Beta\n(p = 0.00015)", xy=(3 - w/2, 0.28), xytext=(1.4, 0.305),
            fontsize=6.8, color=RED, fontweight="bold", arrowprops=dict(arrowstyle="->", color=RED, lw=0.7))

# Panel B: Subject-level scatter Raw Beta vs Periodic+Aperiodic (ECoG n=16)
a1 = ax[1]
mr = np.array(SA["ecog_m_raw"]); mpa = np.array(SA["ecog_m_pa"])
a1.plot([0, 0.55], [0, 0.55], color="black", lw=0.9, ls="--", label="Identity (no gain)")
a1.scatter(mr, mpa, s=34, color=BLUE, alpha=0.85, edgecolor="white", lw=0.5, zorder=4)
a1.set_xlim(0, 0.52); a1.set_ylim(0, 0.58)
a1.set_xlabel("Multi-contact Raw Beta R²")
a1.set_ylabel("Multi-contact Periodic + Aperiodic R²")
a1.set_title("B  Subject-level decoding gain (ECoG, n = 16)", loc="left", fontweight="bold")
n_imp = int(np.sum(mpa > mr))
a1.text(0.05, 0.92, f"{n_imp}/16 patients improved\nMean ΔR² = +0.071 (p = 0.00015)", transform=a1.transAxes,
        va="top", fontsize=7.3, color=BLUE, fontweight="bold")
a1.legend(loc="lower right", fontsize=7.0)

fig.tight_layout(pad=1.2)
fig.savefig(os.path.join(OUT_DIR, "Fig2_multicontact_decoding.png"), bbox_inches="tight")
plt.close(fig)

# ==================================================================== Fig 3: LOPO Transfer & Band Sensitivity
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2))

# Panel A: LOPO Cross-Patient Transfer (ECoG n=16)
a0 = ax[0]
fkeys = ["raw_beta", "periodic_beta", "aperiodic", "per_plus_ap"]
flbls = ["Raw\nBeta", "Periodic\nBeta", "Aperiodic\n1/f", "Periodic +\nAperiodic"]
l_raw = [R["lopo"]["ECoG"]["raw_unscaled"][k]["mean"] for k in fkeys]
l_raw_se = [R["lopo"]["ECoG"]["raw_unscaled"][k]["sd"] / np.sqrt(16) for k in fkeys]
l_z = [R["lopo"]["ECoG"]["within_run_z"][k]["mean"] for k in fkeys]
l_z_se = [R["lopo"]["ECoG"]["within_run_z"][k]["sd"] / np.sqrt(16) for k in fkeys]

xi = np.arange(len(fkeys)); w = 0.36
b1 = a0.bar(xi - w/2, l_raw, yerr=l_raw_se, capsize=2.5, width=w, color=TEAL, label="Zero-calibration (unscaled)", error_kw=dict(lw=0.9))
b2 = a0.bar(xi + w/2, l_z, yerr=l_z_se, capsize=2.5, width=w, color=BLUE, label="Within-run z-scored", error_kw=dict(lw=0.9))
for bar, val in zip(b1, l_raw):
    a0.text(bar.get_x() + bar.get_width()/2, val + 0.022, f"{val:.3f}", ha="center", va="bottom", fontsize=6.6, color=TEAL, fontweight="bold")
a0.set_xticks(xi); a0.set_xticklabels(flbls, fontsize=7.2)
a0.set_ylim(0, 0.205)
a0.set_ylabel("LOPO cross-patient R² (mean ± SEM)")
a0.set_title("A  Cross-patient generalization (ECoG, n = 16)", loc="left", fontweight="bold")
a0.legend(loc="upper left", fontsize=6.9)
a0.annotate("+108% zero-cal.\ntransfer gain", xy=(3 - w/2, 0.125), xytext=(1.55, 0.145),
            fontsize=6.8, color=RED, fontweight="bold", arrowprops=dict(arrowstyle="->", color=RED, lw=0.7))

# Panel B: Alternative flanking frequency band sensitivity (paired n=12)
a1 = ax[1]
pc = R["paired"]["comparisons"]
cats = ["Primary\nAperiodic Exp.", "Alt. Band\nAperiodic Exp.", "Primary\nAperiodic Off.", "Alt. Band\nAperiodic Off."]
ev = [abs(pc["r_ap_exp"]["ecog_med"]), abs(pc["alt_r_ap_exp"]["ecog_med"]), abs(pc["r_ap_off"]["ecog_med"]), abs(pc["alt_r_ap_off"]["ecog_med"])]
sv = [abs(pc["r_ap_exp"]["stn_med"]), abs(pc["alt_r_ap_exp"]["stn_med"]), abs(pc["r_ap_off"]["stn_med"]), abs(pc["alt_r_ap_off"]["stn_med"])]
xi = np.arange(len(cats))
a1.bar(xi - w/2, ev, width=w, color=RED, label="ECoG (median |r|)")
a1.bar(xi + w/2, sv, width=w, color=GREY, label="STN LFP (median |r|)")
for i in range(len(cats)):
    a1.text(i, max(ev[i], sv[i]) + 0.012, "***", ha="center", fontsize=8.5, color="#222222", fontweight="bold")
a1.set_xticks(xi); a1.set_xticklabels(cats, fontsize=6.9)
a1.set_ylim(0, 0.27)
a1.set_ylabel("Absolute force correlation |r|")
a1.set_title("B  Frequency-band sensitivity (n = 12 paired)", loc="left", fontweight="bold")
a1.legend(loc="upper right", fontsize=7.0)
a1.text(0.03, 0.92, "All p = 0.00049 (12/12 pts)", transform=a1.transAxes, va="top", fontsize=7.0, color="#333333")

fig.tight_layout(pad=1.2)
fig.savefig(os.path.join(OUT_DIR, "Fig3_lopo_transfer.png"), bbox_inches="tight")
plt.close(fig)

# ==================================================================== Fig 4: Anatomical MNI Gradient (266 Contacts)
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.3))
an = R["anatomy"]
regs = ["Frontal / Premotor", "Precentral (M1)", "Postcentral (S1)", "Parietal"]
rlbls = ["Frontal /\nPremotor\n(n=69)", "Precentral\nM1\n(n=76)", "Postcentral\nS1\n(n=69)", "Parietal\n(n=48)"]
per_m = [abs(an["regions"][r]["r_per_beta_mean"]) for r in regs]
ap_m = [abs(an["regions"][r]["r_ap_exp_mean"]) for r in regs]

# Panel A: Regional bar chart
a0 = ax[0]
xi = np.arange(len(regs)); w = 0.36
a0.bar(xi - w/2, per_m, width=w, color=BLUE, label="Periodic beta |r|")
a0.bar(xi + w/2, ap_m, width=w, color=RED, label="Aperiodic 1/f exponent |r|")
a0.set_xticks(xi); a0.set_xticklabels(rlbls, fontsize=6.9)
a0.set_ylim(0, 0.275)
a0.set_ylabel("Mean |Spearman r| with force")
a0.set_title("A  Cortical topography (266 MNI contacts)", loc="left", fontweight="bold")
a0.legend(loc="upper left", fontsize=7.0)
a0.text(0.98, 0.94, "S1 > M1 aperiodic (p = 0.040)\nM1 vs S1 periodic (p = 0.98)", transform=a0.transAxes,
        ha="right", va="top", fontsize=6.8, color="#222222")

# Panel B: MNI Y-coordinate scatter (posterior -> anterior)
a1 = ax[1]
cpd = R["contact_plot_data"]
ys = np.array([c["y_mm"] for c in cpd if c["y_mm"] is not None and np.isfinite(c["y_mm"])])
aps = np.array([abs(c["r_ap_exp"]) for c in cpd if c["y_mm"] is not None and np.isfinite(c["y_mm"])])
reg_c = [c["region"] for c in cpd if c["y_mm"] is not None and np.isfinite(c["y_mm"])]
rmap = {"Parietal": "#6a3d9a", "Postcentral (S1)": RED, "Precentral (M1)": BLUE, "Frontal / Premotor": TEAL, "Other": GREY}
for rname, col in rmap.items():
    m = [rc == rname for rc in reg_c]
    if any(m):
        a1.scatter(ys[m], aps[m], s=14, color=col, alpha=0.65, linewidth=0, label=rname if rname != "Other" else None)
# Linear trend line
slope, icpt = np.polyfit(ys, aps, 1)
xs = np.linspace(ys.min(), ys.max(), 100)
a1.plot(xs, icpt + slope * xs, color="black", lw=1.5)
a1.set_xlabel("MNI anterior–posterior coordinate y (mm)")
a1.set_ylabel("Aperiodic 1/f exponent |r|")
a1.set_title("B  Posterior–anterior aperiodic gradient", loc="left", fontweight="bold")
a1.text(0.97, 0.94, f"Spearman r = {an['mni_y_vs_abs_ap_exp']['r']:.3f}\np = 2.3 × 10⁻⁸ (n = 266)",
        transform=a1.transAxes, ha="right", va="top", fontsize=7.2, color=RED, fontweight="bold")
a1.legend(loc="lower left", fontsize=6.5, markerscale=1.1, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)

fig.tight_layout(pad=1.2)
fig.savefig(os.path.join(OUT_DIR, "Fig4_mni_anatomical_gradient.png"), bbox_inches="tight")
plt.close(fig)
print("All 4 Clinical Neurophysiology figures saved to:", OUT_DIR)

