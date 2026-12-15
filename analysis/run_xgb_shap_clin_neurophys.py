"""Nonlinear XGBoost + exact TreeSHAP attribution analysis for Clinical Neurophysiology.

Evaluates 5-fold blocked CV XGBoost (max_depth=3, n_estimators=80, lr=0.08, reg_lambda=2.0)
on multi-contact features (Periodic Beta, Aperiodic Exponent, Aperiodic Offset, High-Gamma)
and computes exact TreeSHAP attribution shares (%) in ECoG (n=16) vs. STN LFP (n=12).
"""
import glob, json, os
import numpy as np
import pandas as pd
import xgboost as xgb
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import welch
from scipy.stats import wilcoxon
from sklearn.metrics import r2_score

PROBE = os.environ.get("NM000405_DIR", ".")
BASE = os.path.join(PROBE, "m405")
MAIN_JSON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "clin_neurophys_results.json")

FS, WIN, STEP = 1000, 1000, 500
f_vec = np.fft.rfftfreq(512, d=1.0 / FS)
m_beta = (f_vec >= 13) & (f_vec <= 30)
m_hg = (f_vec >= 66) & (f_vec <= 100)
m_ap = ((f_vec >= 3) & (f_vec <= 12)) | ((f_vec >= 36) & (f_vec <= 54)) | ((f_vec >= 66) & (f_vec <= 100))
lf = np.log10(f_vec[m_ap])
pinv = np.linalg.pinv(np.column_stack([np.ones_like(lf), -lf]))
logf_b = np.log10(f_vec[m_beta]); logf_h = np.log10(f_vec[m_hg])

def extract_feats(sig):
    wins = sliding_window_view(sig, WIN)[::STEP]
    if len(wins) < 30: return None
    _, P = welch(wins, fs=FS, nperseg=512, noverlap=256, axis=-1)
    logP = np.log10(np.maximum(P, 1e-20))
    params = pinv @ logP[:, m_ap].T
    off, exp = params[0], params[1]
    per_b = (logP[:, m_beta] - (off[:, None] - exp[:, None] * logf_b[None, :])).mean(axis=1)
    hg_r = (logP[:, m_hg] - (off[:, None] - exp[:, None] * logf_h[None, :])).mean(axis=1)
    raw_b = logP[:, m_beta].mean(axis=1)
    return np.column_stack([raw_b, per_b, exp, off, hg_r])

def xgb_cv_and_shap(X_list, y, n_folds=5):
    """X_list: list of (n_win, 4) arrays per contact: [per_beta, exp, off, hg].
    Returns (cv_r2, shap_shares_4) where shap_shares_4 sums to 100% across [per_beta, exp, off, hg].
    """
    X = np.hstack(X_list)
    n_c = len(X_list)
    n = len(y); fsz = n // n_folds
    preds = np.zeros(n)
    shap_abs_sum = np.zeros(4)
    params = dict(max_depth=3, eta=0.08, subsample=0.8, colsample_bytree=0.8,
                  reg_lambda=2.0, objective="reg:squarederror", nthread=8, seed=42, verbosity=0)
    for k in range(n_folds):
        t0 = k * fsz; t1 = (k + 1) * fsz if k < n_folds - 1 else n
        tr = np.ones(n, dtype=bool); tr[t0:t1] = False
        dtr = xgb.DMatrix(X[tr], label=y[tr])
        dte = xgb.DMatrix(X[~tr])
        bst = xgb.train(params, dtr, num_boost_round=50)
        preds[~tr] = bst.predict(dte)
        # Exact native TreeSHAP on held-out fold! Shape: (n_te, n_feat + 1)
        contribs = bst.predict(dte, pred_contribs=True)[:, :-1]
        # Sum |SHAP| per feature category across all contacts
        abs_c = np.abs(contribs).reshape(-1, n_c, 4).sum(axis=1).mean(axis=0)
        shap_abs_sum += abs_c
    tot = shap_abs_sum.sum() + 1e-12
    shares = 100.0 * shap_abs_sum / tot
    return float(r2_score(y, preds)), shares

ch_files = sorted(glob.glob(os.path.join(BASE, "**", "*_channels.tsv"), recursive=True))
recs = []
for cf in ch_files:
    eeg_path = cf.replace("_channels.tsv", "_desc-1kHz_ieeg.eeg")
    if not os.path.exists(eeg_path): continue
    sub = os.path.relpath(cf, BASE).split(os.sep)[0]
    df_ch = pd.read_csv(cf, sep="\t")
    n_ch = len(df_ch)
    raw = np.fromfile(eeg_path, dtype="<f4")
    if len(raw) % n_ch != 0: continue
    data = raw.reshape(-1, n_ch)
    names = list(df_ch["name"]); types = list(df_ch["type"]); statuses = list(df_ch["status"])
    mov_idxs = [i for i, nm in enumerate(names) if "MOV_" in nm.upper() and "CLEAN" in nm.upper()] or [i for i, nm in enumerate(names) if "MOV_" in nm.upper()]
    if not mov_idxs: continue
    f_idx = max(mov_idxs, key=lambda idx: float(np.std(data[:, idx])))
    fw = sliding_window_view(data[:, f_idx], WIN)[::STEP]
    if len(fw) < 30: continue
    force_w = fw.mean(axis=1)
    if np.std(force_w) < 1e-3: continue
    y_z = (force_w - force_w.mean()) / (force_w.std() + 1e-12)

    ecog_idxs = [i for i, (nm, tp, st) in enumerate(zip(names, types, statuses)) if ("ECOG" in nm.upper() or tp.upper() == "ECOG") and st == "good"]
    stn_idxs = [i for i, (nm, tp, st) in enumerate(zip(names, types, statuses)) if ("LFP" in nm.upper() or "STN" in nm.upper() or tp.upper() == "DBS") and st == "good"]

    for mod, idxs in [("ECoG", ecog_idxs), ("STN", stn_idxs)]:
        if not idxs: continue
        X_list = []
        for idx in idxs:
            sig = data[:, idx]
            if np.std(sig) < 1e-8 or not np.all(np.isfinite(sig)): continue
            F = extract_feats(sig)
            if F is not None and len(F) == len(y_z):
                X_list.append(F[:, [1, 2, 3, 4]])  # per_beta, exp, off, hg
        if not X_list: continue
        r2_xgb, shares = xgb_cv_and_shap(X_list, y_z)
        recs.append({
            "sub": sub, "mod": mod, "xgb_r2": r2_xgb,
            "shap_per_beta": shares[0], "shap_ap_exp": shares[1],
            "shap_ap_off": shares[2], "shap_hg": shares[3],
            "shap_ap_total": shares[1] + shares[2],
        })

df = pd.DataFrame(recs)
def sd(vals):
    vals = np.asarray(vals, dtype=float)
    try: p = float(wilcoxon(vals).pvalue)
    except Exception: p = 1.0
    return {"mean": round(float(np.mean(vals)), 3), "median": round(float(np.median(vals)), 3),
            "sd": round(float(np.std(vals)), 3), "p": float("%.3g" % p)}

R = json.load(open(MAIN_JSON, encoding="utf-8"))
xgb_out = {}
sub_dfs = {}
for mod in ["ECoG", "STN"]:
    sdf = df[df["mod"] == mod].groupby("sub").mean(numeric_only=True)
    sub_dfs[mod] = sdf
    xgb_out[mod] = {c: sd(sdf[c].values) for c in ["xgb_r2", "shap_per_beta", "shap_ap_exp", "shap_ap_off", "shap_ap_total", "shap_hg"]}

common = sorted(set(sub_dfs["ECoG"].index) & set(sub_dfs["STN"].index))
e_ap = sub_dfs["ECoG"].loc[common, "shap_ap_total"].values
s_ap = sub_dfs["STN"].loc[common, "shap_ap_total"].values
e_r2 = sub_dfs["ECoG"].loc[common, "xgb_r2"].values
s_r2 = sub_dfs["STN"].loc[common, "xgb_r2"].values
xgb_out["paired"] = {
    "n": len(common),
    "xgb_r2_p": float("%.3g" % wilcoxon(e_r2 - s_r2).pvalue),
    "shap_ap_total_ecog_med": round(float(np.median(e_ap)), 1),
    "shap_ap_total_stn_med": round(float(np.median(s_ap)), 1),
    "shap_ap_total_p": float("%.3g" % wilcoxon(e_ap - s_ap).pvalue),
}
R["xgb_shap"] = xgb_out
with open(MAIN_JSON, "w", encoding="utf-8") as f:
    json.dump(R, f, indent=2)

print("=== XGBoost + TreeSHAP Results ===")
print(json.dumps(xgb_out, indent=2))

