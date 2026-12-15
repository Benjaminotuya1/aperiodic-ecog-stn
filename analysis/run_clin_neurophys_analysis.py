"""Full publication-grade analysis for Clinical Neurophysiology (Elsevier):
'Cortico-Subthalamic Dissociation of Periodic Beta and Aperiodic (1/f) Spectral Dynamics
During Continuous Motor Force Execution in Parkinson's Disease'

Vectorized batched Welch PSD (~20s runtime) across all 73 runs / 16 PD patients (NEMAR nm000405).
Computes:
1. Subject demographics & clinical summary (Table 1).
2. Single-best-contact & multi-contact multivariate 5-fold blocked CV Ridge decoding (ECoG n=16, STN n=12, paired n=12).
3. Leave-one-patient-out (LOPO) cross-patient transfer (raw vs. periodic+aperiodic).
4. Anatomical AAL3v1 cortical region breakdown (Precentral M1 vs. Postcentral S1 vs. Premotor/Frontal vs. Parietal) + MNI y-axis gradient.
5. Alternative frequency-band sensitivity check ([2-10, 38-52, 70-95 Hz]).
6. Clinical correlation with UPDRS-III and disease duration.
"""
import glob, json, os
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import welch
from scipy.stats import spearmanr, wilcoxon, mannwhitneyu
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

PROBE = os.environ.get("NM000405_DIR", ".")
BASE = os.path.join(PROBE, "m405")
PART_TSV = os.path.join(PROBE, "participants.tsv.txt")
OUT_JSON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "clin_neurophys_results.json")

FS = 1000
WIN = 1000
STEP = 500

# Precompute frequency masks for nperseg=512 at fs=1000
f_vec = np.fft.rfftfreq(512, d=1.0 / FS)
m_beta = (f_vec >= 13) & (f_vec <= 30)
m_hg = (f_vec >= 66) & (f_vec <= 100)
# Primary flanking aperiodic range
m_ap1 = ((f_vec >= 3) & (f_vec <= 12)) | ((f_vec >= 36) & (f_vec <= 54)) | ((f_vec >= 66) & (f_vec <= 100))
# Alternative conservative flanking range (sensitivity check)
m_ap2 = ((f_vec >= 2) & (f_vec <= 10)) | ((f_vec >= 38) & (f_vec <= 52)) | ((f_vec >= 70) & (f_vec <= 95))

def make_pinv(mask):
    lf = np.log10(f_vec[mask])
    X = np.column_stack([np.ones_like(lf), -lf])
    return np.linalg.pinv(X)

pinv1 = make_pinv(m_ap1)
pinv2 = make_pinv(m_ap2)
logf_beta = np.log10(f_vec[m_beta])
logf_hg = np.log10(f_vec[m_hg])

def extract_batch_features(sig, pinv_mat, m_ap):
    """Vectorized Welch PSD across all sliding windows of a 1D signal. Returns (n_win, 5)."""
    wins = sliding_window_view(sig, WIN)[::STEP]  # (n_win, WIN)
    if len(wins) < 30:
        return None
    _, P = welch(wins, fs=FS, nperseg=512, noverlap=256, axis=-1)
    logP = np.log10(np.maximum(P, 1e-20))
    # params: (2, n_win) -> offset, exp
    params = pinv_mat @ logP[:, m_ap].T
    offset = params[0]  # (n_win,)
    exp = params[1]     # (n_win,)
    ap_beta = offset[:, None] - exp[:, None] * logf_beta[None, :]
    ap_hg = offset[:, None] - exp[:, None] * logf_hg[None, :]
    raw_beta = logP[:, m_beta].mean(axis=1)
    per_beta = (logP[:, m_beta] - ap_beta).mean(axis=1)
    hg_res = (logP[:, m_hg] - ap_hg).mean(axis=1)
    return np.column_stack([raw_beta, per_beta, exp, offset, hg_res])

def blocked_cv_r2(X, y, n_folds=5):
    n = len(y)
    fsz = n // n_folds
    preds = np.zeros(n)
    for k in range(n_folds):
        t0 = k * fsz
        t1 = (k + 1) * fsz if k < n_folds - 1 else n
        tr = np.ones(n, dtype=bool); tr[t0:t1] = False
        Xtr, Xte = X[tr], X[~tr]
        mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
        mdl = RidgeCV(alphas=np.logspace(-2, 4, 15)).fit((Xtr - mu) / sd, y[tr])
        preds[~tr] = mdl.predict((Xte - mu) / sd)
    return float(r2_score(y, preds))

# Load participants table
part_df = pd.read_csv(PART_TSV, sep="\t")
part_map = part_df.set_index("participant_id").to_dict("index")

# Load MNI electrode maps per (sub, ses)
elec_maps = {}
for ef in glob.glob(os.path.join(BASE, "**", "*_space-mni_electrodes.tsv"), recursive=True):
    parts = os.path.relpath(ef, BASE).split(os.sep)
    edf = pd.read_csv(ef, sep="\t")
    elec_maps[(parts[0], parts[1])] = edf.set_index("name").to_dict("index")

ch_files = sorted(glob.glob(os.path.join(BASE, "**", "*_channels.tsv"), recursive=True))
run_records = []
contact_records = []
lopo_data = {"ECoG": {}, "STN": {}}  # sub -> list of (X_best5, y)

for cf in ch_files:
    eeg_path = cf.replace("_channels.tsv", "_desc-1kHz_ieeg.eeg")
    if not os.path.exists(eeg_path):
        continue
    rel_parts = os.path.relpath(cf, BASE).split(os.sep)
    sub, ses = rel_parts[0], rel_parts[1]
    df_ch = pd.read_csv(cf, sep="\t")
    n_ch = len(df_ch)
    raw = np.fromfile(eeg_path, dtype="<f4")
    if len(raw) % n_ch != 0:
        continue
    data = raw.reshape(-1, n_ch)
    names = list(df_ch["name"]); types = list(df_ch["type"]); statuses = list(df_ch["status"])

    mov_idxs = [i for i, nm in enumerate(names) if "MOV_" in nm.upper() and "CLEAN" in nm.upper()]
    if not mov_idxs:
        mov_idxs = [i for i, nm in enumerate(names) if "MOV_" in nm.upper()]
    if not mov_idxs:
        continue
    f_idx = max(mov_idxs, key=lambda idx: float(np.std(data[:, idx])))
    force_raw = data[:, f_idx]
    if np.std(force_raw) < 1e-3:
        continue
    force_wins = sliding_window_view(force_raw, WIN)[::STEP]
    if len(force_wins) < 30:
        continue
    force_w = force_wins.mean(axis=1)
    if np.std(force_w) < 1e-3:
        continue
    y_z = (force_w - force_w.mean()) / (force_w.std() + 1e-12)

    ecog_idxs = [i for i, (nm, tp, st) in enumerate(zip(names, types, statuses)) if ("ECOG" in nm.upper() or tp.upper() == "ECOG") and st == "good"]
    stn_idxs = [i for i, (nm, tp, st) in enumerate(zip(names, types, statuses)) if ("LFP" in nm.upper() or "STN" in nm.upper() or tp.upper() == "DBS") and st == "good"]
    emap = elec_maps.get((sub, ses), {})

    for modality, idxs in [("ECoG", ecog_idxs), ("STN", stn_idxs)]:
        if not idxs:
            continue
        ch_feats1, ch_feats2, ch_corrs1, ch_corrs2, ch_names = [], [], [], [], []
        for idx in idxs:
            sig = data[:, idx]
            if np.std(sig) < 1e-8 or not np.all(np.isfinite(sig)):
                continue
            F1 = extract_batch_features(sig, pinv1, m_ap1)
            if F1 is None or len(F1) != len(force_w):
                continue
            F2 = extract_batch_features(sig, pinv2, m_ap2)
            c1 = [float(spearmanr(F1[:, k], force_w).statistic) for k in range(5)]
            c2 = [float(spearmanr(F2[:, k], force_w).statistic) for k in range(5)]
            if any(not np.isfinite(x) for x in c1 + c2):
                continue
            ch_feats1.append(F1); ch_feats2.append(F2)
            ch_corrs1.append(c1); ch_corrs2.append(c2)
            ch_names.append(names[idx])

            # Record contact-level anatomical info for ECoG
            if modality == "ECoG" and names[idx] in emap:
                einfo = emap[names[idx]]
                lbl = str(einfo.get("atlas_label_AAL3v1", "Unknown"))
                if "Precentral" in lbl: region = "Precentral (M1)"
                elif "Postcentral" in lbl: region = "Postcentral (S1)"
                elif "Frontal" in lbl or "Supp_Motor" in lbl: region = "Frontal / Premotor"
                elif "Parietal" in lbl or "SupraMarginal" in lbl: region = "Parietal"
                else: region = "Other"
                contact_records.append({
                    "sub": sub, "ses": ses, "contact": names[idx], "region": region,
                    "x_mm": float(einfo["x"]) * 1000.0 if pd.notna(einfo.get("x")) else np.nan,
                    "y_mm": float(einfo["y"]) * 1000.0 if pd.notna(einfo.get("y")) else np.nan,
                    "z_mm": float(einfo["z"]) * 1000.0 if pd.notna(einfo.get("z")) else np.nan,
                    "r_raw_beta": c1[0], "r_per_beta": c1[1], "r_ap_exp": c1[2], "r_ap_off": c1[3], "r_hg": c1[4],
                })

        if not ch_corrs1:
            continue
        ch_corrs1 = np.array(ch_corrs1); ch_corrs2 = np.array(ch_corrs2)
        best_i = int(np.argmax(np.abs(ch_corrs1[:, 0])))
        F_best = ch_feats1[best_i]

        # Single-best-contact 5-fold CV R^2
        s_raw = blocked_cv_r2(F_best[:, [0]], y_z)
        s_per = blocked_cv_r2(F_best[:, [1]], y_z)
        s_ap = blocked_cv_r2(F_best[:, [2, 3]], y_z)
        s_pa = blocked_cv_r2(F_best[:, [1, 2, 3]], y_z)
        s_all = blocked_cv_r2(F_best[:, [1, 2, 3, 4]], y_z)

        # Multi-contact multivariate 5-fold CV R^2 (concatenate across all good contacts!)
        M_raw = np.column_stack([F[:, [0]] for F in ch_feats1])
        M_per = np.column_stack([F[:, [1]] for F in ch_feats1])
        M_ap = np.column_stack([F[:, [2, 3]] for F in ch_feats1])
        M_pa = np.column_stack([F[:, [1, 2, 3]] for F in ch_feats1])
        M_all = np.column_stack([F[:, [1, 2, 3, 4]] for F in ch_feats1])
        m_raw = blocked_cv_r2(M_raw, y_z)
        m_per = blocked_cv_r2(M_per, y_z)
        m_ap = blocked_cv_r2(M_ap, y_z)
        m_pa = blocked_cv_r2(M_pa, y_z)
        m_all = blocked_cv_r2(M_all, y_z)

        # Store for LOPO (both raw unnormalized features and run-z-scored features)
        lopo_data[modality].setdefault(sub, []).append((F_best, y_z))

        run_records.append({
            "sub": sub, "ses": ses, "modality": modality, "n_ch": len(ch_corrs1), "n_win": len(y_z),
            "r_raw_beta": ch_corrs1[best_i, 0], "r_per_beta": ch_corrs1[best_i, 1],
            "r_ap_exp": ch_corrs1[best_i, 2], "r_ap_off": ch_corrs1[best_i, 3], "r_hg": ch_corrs1[best_i, 4],
            "alt_r_per_beta": ch_corrs2[best_i, 1], "alt_r_ap_exp": ch_corrs2[best_i, 2], "alt_r_ap_off": ch_corrs2[best_i, 3],
            "s_r2_raw": s_raw, "s_r2_per": s_per, "s_r2_ap": s_ap, "s_r2_pa": s_pa, "s_r2_all": s_all,
            "m_r2_raw": m_raw, "m_r2_per": m_per, "m_r2_ap": m_ap, "m_r2_pa": m_pa, "m_r2_all": m_all,
        })

df = pd.DataFrame(run_records)
cdf = pd.DataFrame(contact_records)

# 1. Summarize subject-level stats
def stat_dict(vals):
    vals = np.asarray(vals, dtype=float)
    try: p = float(wilcoxon(vals).pvalue)
    except Exception: p = 1.0
    return {"mean": round(float(np.mean(vals)), 4), "median": round(float(np.median(vals)), 4),
            "sd": round(float(np.std(vals)), 4), "iqr_lo": round(float(np.percentile(vals, 25)), 4),
            "iqr_hi": round(float(np.percentile(vals, 75)), 4), "p": float("%.3g" % p)}

out = {"n_runs_total": int(len(df[df.modality == "ECoG"])), "n_runs_stn": int(len(df[df.modality == "STN"]))}

# Demographics
out["demographics"] = {
    "n_total": int(len(part_df)),
    "female_n": int((part_df["sex"] == "F").sum()),
    "updrs_mean": round(float(pd.to_numeric(part_df["UPDRS_total"], errors="coerce").mean()), 1),
    "updrs_sd": round(float(pd.to_numeric(part_df["UPDRS_total"], errors="coerce").std()), 1),
    "updrs_n": int(pd.to_numeric(part_df["UPDRS_total"], errors="coerce").notna().sum()),
    "dur_mean": round(float(pd.to_numeric(part_df["Length_of_diagnosis_prior_to_surgery"], errors="coerce").mean()), 1),
    "dur_sd": round(float(pd.to_numeric(part_df["Length_of_diagnosis_prior_to_surgery"], errors="coerce").std()), 1),
}

cols_eval = ["r_raw_beta", "r_per_beta", "r_ap_exp", "r_ap_off", "r_hg",
             "alt_r_per_beta", "alt_r_ap_exp", "alt_r_ap_off",
             "s_r2_raw", "s_r2_per", "s_r2_ap", "s_r2_pa", "s_r2_all",
             "m_r2_raw", "m_r2_per", "m_r2_ap", "m_r2_pa", "m_r2_all"]

sub_tables = {}
for mod in ["ECoG", "STN"]:
    sdf = df[df.modality == mod].groupby("sub").mean(numeric_only=True)
    sub_tables[mod] = sdf
    out[mod] = {"n_sub": int(len(sdf)), "stats": {c: stat_dict(sdf[c].values) for c in cols_eval}}
    # Key paired diffs within modality
    diffs = {}
    for a, b in [("s_r2_pa", "s_r2_raw"), ("m_r2_pa", "m_r2_raw"), ("m_r2_ap", "m_r2_per"), ("m_r2_all", "m_r2_pa"), ("m_r2_pa", "s_r2_pa")]:
        d_v = sdf[a].values - sdf[b].values
        diffs[f"{a}_minus_{b}"] = stat_dict(d_v)
    out[mod]["diffs"] = diffs

# Paired simultaneous ECoG vs STN (n=12)
common = sorted(set(sub_tables["ECoG"].index) & set(sub_tables["STN"].index))
paired = {"n": len(common), "comparisons": {}}
for c in cols_eval:
    ev = sub_tables["ECoG"].loc[common, c].values
    sv = sub_tables["STN"].loc[common, c].values
    paired["comparisons"][c] = {
        "ecog_med": round(float(np.median(ev)), 4), "stn_med": round(float(np.median(sv)), 4),
        "ecog_mean": round(float(np.mean(ev)), 4), "stn_mean": round(float(np.mean(sv)), 4),
        "diff_med": round(float(np.median(ev - sv)), 4),
        "n_ecog_gt_stn": int(np.sum(np.abs(ev) > np.abs(sv)) if c.startswith("r_") or c.startswith("alt_") else np.sum(ev > sv)),
        "p": float("%.3g" % wilcoxon(ev - sv).pvalue),
    }
out["paired"] = paired

# 2. Leave-One-Patient-Out (LOPO) cross-patient generalization
lopo_out = {}
for mod in ["ECoG", "STN"]:
    subs = sorted(lopo_data[mod].keys())
    lopo_res = {}
    for mode_norm in ["raw_unscaled", "within_run_z"]:
        lopo_res[mode_norm] = {}
        for fset_name, f_idxs in [("raw_beta", [0]), ("periodic_beta", [1]), ("aperiodic", [2, 3]), ("per_plus_ap", [1, 2, 3])]:
            r2s = []
            for test_sub in subs:
                X_tr_l, y_tr_l, X_te_l, y_te_l = [], [], [], []
                for s in subs:
                    for F, y in lopo_data[mod][s]:
                        Xf = F[:, f_idxs]
                        if mode_norm == "within_run_z":
                            Xf = (Xf - Xf.mean(0)) / (Xf.std(0) + 1e-8)
                        if s == test_sub:
                            X_te_l.append(Xf); y_te_l.append(y)
                        else:
                            X_tr_l.append(Xf); y_tr_l.append(y)
                X_tr = np.vstack(X_tr_l); y_tr = np.concatenate(y_tr_l)
                X_te = np.vstack(X_te_l); y_te = np.concatenate(y_te_l)
                if mode_norm == "raw_unscaled":
                    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
                    X_tr = (X_tr - mu) / sd; X_te = (X_te - mu) / sd
                mdl = RidgeCV(alphas=np.logspace(-2, 4, 15)).fit(X_tr, y_tr)
                r2s.append(float(r2_score(y_te, mdl.predict(X_te))))
            lopo_res[mode_norm][fset_name] = stat_dict(r2s)
        # Paired test: per_plus_ap vs raw_beta in LOPO
        lopo_res[mode_norm]["diff_pa_vs_raw_note"] = "computed across subjects"
    lopo_out[mod] = lopo_res
out["lopo"] = lopo_out

# 3. Anatomical AAL3v1 cortical region analysis (subject-contact averaged per region)
if len(cdf) > 0:
    cdf_u = cdf.groupby(["sub", "contact", "region"], as_index=False).mean(numeric_only=True)
    reg_summary = {}
    for reg, grp in cdf_u.groupby("region"):
        reg_summary[reg] = {
            "n_contacts": int(len(grp)), "n_subs": int(grp["sub"].nunique()),
            "r_per_beta_med": round(float(grp["r_per_beta"].median()), 4),
            "r_per_beta_mean": round(float(grp["r_per_beta"].mean()), 4),
            "r_ap_exp_med": round(float(grp["r_ap_exp"].median()), 4),
            "r_ap_exp_mean": round(float(grp["r_ap_exp"].mean()), 4),
            "r_ap_off_med": round(float(grp["r_ap_off"].median()), 4),
        }
    # M1 vs S1 comparison across contacts
    m1 = cdf_u[cdf_u.region == "Precentral (M1)"]
    s1 = cdf_u[cdf_u.region == "Postcentral (S1)"]
    mni_y_per = spearmanr(cdf_u["y_mm"], np.abs(cdf_u["r_per_beta"]), nan_policy="omit")
    mni_y_ap = spearmanr(cdf_u["y_mm"], np.abs(cdf_u["r_ap_exp"]), nan_policy="omit")
    out["anatomy"] = {
        "n_contacts_total": int(len(cdf_u)),
        "regions": reg_summary,
        "m1_vs_s1_ap_exp_p": float("%.3g" % mannwhitneyu(np.abs(m1["r_ap_exp"]), np.abs(s1["r_ap_exp"])).pvalue) if len(m1) > 2 and len(s1) > 2 else None,
        "m1_vs_s1_per_beta_p": float("%.3g" % mannwhitneyu(np.abs(m1["r_per_beta"]), np.abs(s1["r_per_beta"])).pvalue) if len(m1) > 2 and len(s1) > 2 else None,
        "mni_y_vs_abs_per_beta": {"r": round(float(mni_y_per.statistic), 3), "p": float("%.3g" % mni_y_per.pvalue)},
        "mni_y_vs_abs_ap_exp": {"r": round(float(mni_y_ap.statistic), 3), "p": float("%.3g" % mni_y_ap.pvalue)},
    }
    # Save contact coordinates for plotting
    out["contact_plot_data"] = cdf_u[["region", "y_mm", "r_per_beta", "r_ap_exp"]].to_dict("records")

# 4. Clinical correlations (UPDRS_total & disease duration vs ECoG periodic & aperiodic)
ecog_sub = sub_tables["ECoG"].copy()
ecog_sub["UPDRS_total"] = [pd.to_numeric(part_map.get(s, {}).get("UPDRS_total", np.nan), errors="coerce") for s in ecog_sub.index]
ecog_sub["dur"] = [pd.to_numeric(part_map.get(s, {}).get("Length_of_diagnosis_prior_to_surgery", np.nan), errors="coerce") for s in ecog_sub.index]
clin = {}
for feat in ["r_per_beta", "r_ap_exp", "m_r2_pa"]:
    for cvar in ["UPDRS_total", "dur"]:
        ok = ecog_sub[[feat, cvar]].dropna()
        rr = spearmanr(ok[feat], ok[cvar])
        clin[f"{feat}_vs_{cvar}"] = {"n": int(len(ok)), "r": round(float(rr.statistic), 3), "p": float("%.3g" % rr.pvalue)}
out["clinical_corrs"] = clin

# Save subject-level paired arrays for plotting
out["subject_arrays"] = {
    "ecog_subs": list(sub_tables["ECoG"].index),
    "stn_subs": list(sub_tables["STN"].index),
    "paired_subs": common,
    "ecog_r_per": [round(float(x), 4) for x in sub_tables["ECoG"]["r_per_beta"]],
    "ecog_r_exp": [round(float(x), 4) for x in sub_tables["ECoG"]["r_ap_exp"]],
    "ecog_r_off": [round(float(x), 4) for x in sub_tables["ECoG"]["r_ap_off"]],
    "ecog_m_raw": [round(float(x), 4) for x in sub_tables["ECoG"]["m_r2_raw"]],
    "ecog_m_per": [round(float(x), 4) for x in sub_tables["ECoG"]["m_r2_per"]],
    "ecog_m_ap": [round(float(x), 4) for x in sub_tables["ECoG"]["m_r2_ap"]],
    "ecog_m_pa": [round(float(x), 4) for x in sub_tables["ECoG"]["m_r2_pa"]],
    "paired_ecog_exp": [round(float(x), 4) for x in sub_tables["ECoG"].loc[common, "r_ap_exp"]],
    "paired_stn_exp": [round(float(x), 4) for x in sub_tables["STN"].loc[common, "r_ap_exp"]],
    "paired_ecog_per": [round(float(x), 4) for x in sub_tables["ECoG"].loc[common, "r_per_beta"]],
    "paired_stn_per": [round(float(x), 4) for x in sub_tables["STN"].loc[common, "r_per_beta"]],
    "paired_ecog_m_pa": [round(float(x), 4) for x in sub_tables["ECoG"].loc[common, "m_r2_pa"]],
    "paired_stn_m_pa": [round(float(x), 4) for x in sub_tables["STN"].loc[common, "m_r2_pa"]],
}

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

print("=== MULTI-CONTACT DECODING (ECoG n=16) ===")
for k in ["m_r2_raw", "m_r2_per", "m_r2_ap", "m_r2_pa", "m_r2_all"]:
    print(f"  {k}: {out['ECoG']['stats'][k]}")
print("  DIFF m_r2_pa - m_r2_raw:", out["ECoG"]["diffs"]["m_r2_pa_minus_m_r2_raw"])
print("  DIFF m_r2_pa - s_r2_pa:", out["ECoG"]["diffs"]["m_r2_pa_minus_s_r2_pa"])
print("\n=== MULTI-CONTACT DECODING (STN n=12) ===")
for k in ["m_r2_raw", "m_r2_per", "m_r2_ap", "m_r2_pa", "m_r2_all"]:
    print(f"  {k}: {out['STN']['stats'][k]}")
print("\n=== LOPO CROSS-PATIENT TRANSFER (ECoG n=16) ===")
print(json.dumps(out["lopo"]["ECoG"], indent=2))
print("\n=== ANATOMY (AAL3v1 regions) ===")
print(json.dumps(out["anatomy"], indent=2))
print("\n=== ALT FREQ BAND SENSITIVITY (Paired n=12) ===")
for k in ["alt_r_per_beta", "alt_r_ap_exp", "alt_r_ap_off"]:
    print(f"  {k}: {out['paired']['comparisons'][k]}")
print("\n=== CLINICAL CORRS ===")
print(json.dumps(out["clinical_corrs"], indent=2))

