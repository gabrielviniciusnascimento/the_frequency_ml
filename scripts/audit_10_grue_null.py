#!/usr/bin/env python3
"""
audit_10_grue_null.py  —  adversarial ("grue") null for the inter-ear contrast tail

Question
--------
audit_01 / audit_04 / audit_05 calibrate the |z|>4 inter-ear contrast count against null
families that share the data's empirical marginals and rank-correlation matrix
(Gaussian copula, heteroscedastic noise, t-copula nu=4). The finding is "real" *relative to
those families*.

But marginals + a Spearman matrix do not determine a joint distribution. This script asks:
is there a copula with the SAME empirical marginals (exactly) and the SAME Spearman matrix
(to a stated tolerance) that reproduces the observed tail?

Construction (mixture copula)
-----------------------------
    C_w = (1 - w) * C_gauss(R_boost)  +  w * C_split

  * C_split: within-ear dependence kept (Gaussian copula on each 7-freq block), but the two
    ears drawn independently of each other ("decoupled ears").
  * Spearman's rho is linear in the copula, so cross-ear rho_S(C_w) = (1-w) * rho_S(C1).
    We set C1's cross-ear Spearman to rho_target / (1 - w) and convert to the normal-score
    correlation with r = 2 sin(pi * rho_S / 6). Within-ear entries are left at target.
  * Marginals are mapped through the empirical quantiles, so they are preserved exactly.

For each w we report the null tail counts at |z| > 2,3,4,5 and the max |Delta Spearman|
between synthetic and real data (also reported for w = 0, i.e. the exact-Spearman Gaussian).

Reading
-------
If some w matches the tail, the "excess" is not excess over *every* null compatible with
the observed summaries; it is excess over nulls without a decoupled-ears component. Whether
that component is "noise" or "signal" is not decided by the arithmetic — the same mixture is
a null or a finding depending on what one counts as mechanism. The other z-levels act as
the discriminating test: a grue null tuned to |z|>4 must also fit |z|>2,3,5.

Output: outputs/json/audit_10_grue_null.json
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/json/audit_10_grue_null.json"
B = 300
Z_LEVELS = [2, 3, 4, 5]
GRIDS = {"split": [0.0, 0.01, 0.02, 0.04, 0.06],
         "anti": [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.14, 0.16, 0.18]}
FREQS = [500, 1000, 2000, 3000, 4000, 6000, 8000]
R14 = [f"thr_R_{f}" for f in FREQS]; L14 = [f"thr_L_{f}" for f in FREQS]; COLS14 = R14 + L14


def nearest_psd_corr(C):
    w, V = np.linalg.eigh(C); w = np.clip(w, 1e-6, None)
    C2 = V @ np.diag(w) @ V.T; d = np.sqrt(np.diag(C2)); return C2 / np.outer(d, d)


def spearman_matrix(X):
    return pd.DataFrame(X).rank().corr().to_numpy().copy()


def deq(M, step, seed):
    return np.asarray(M, float) + np.random.RandomState(seed).uniform(-step / 2, step / 2, size=np.asarray(M).shape)


def contrast(M):
    return np.nanmean(M[:, :7], 1) - np.nanmean(M[:, 7:], 1)


def counts(c, sd):
    z = np.abs(c) / sd
    return np.array([int(np.nansum(z > lv)) for lv in Z_LEVELS])


def build_components(rho_target, w, mode):
    """Normal-score correlation matrices for C1 (boosted Gaussian) and the second component.

    mode="split": second component has independent ears (cross-ear rho_S = 0).
    mode="anti":  second component has mirrored ears, Z_L = -Z_R (cross-ear rho_S < 0),
                  the most contrast-friendly Gaussian-type component.
    """
    Rw = 2 * np.sin(np.pi * rho_target / 6); np.fill_diagonal(Rw, 1.0)
    if mode == "split":
        R2 = Rw.copy(); R2[:7, 7:] = 0.0; R2[7:, :7] = 0.0; R2 = nearest_psd_corr(R2)
        rho2_cross = np.zeros((7, 7))
    else:
        RR = Rw[:7, :7]
        R2 = np.block([[RR, -RR], [-RR, RR]])      # singular but valid: Z_L = -Z_R
        rho2_cross = (6 / np.pi) * np.arcsin(-RR / 2)
    rho1 = rho_target.copy()
    if w > 0:
        cross = (rho_target[:7, 7:] - w * rho2_cross) / (1 - w)
        rho1[:7, 7:] = cross; rho1[7:, :7] = cross.T
    if np.abs(rho1[~np.eye(14, dtype=bool)]).max() >= 0.999:
        return None, None
    R1 = nearest_psd_corr(2 * np.sin(np.pi * rho1 / 6)); np.fill_diagonal(R1, 1.0)
    return R1, R2


def draw(R1, Rs, w, sc, n, seed):
    rng = np.random.RandomState(seed)
    Z = rng.multivariate_normal(np.zeros(14), R1, size=n)
    if w > 0:
        k = rng.rand(n) < w
        if k.any():
            Z[k] = rng.multivariate_normal(np.zeros(14), Rs, size=int(k.sum()), check_valid="ignore")
    U = stats.norm.cdf(Z)
    syn = np.empty((n, 14))
    for j in range(14):
        syn[:, j] = sc[j][np.clip((U[:, j] * len(sc[j])).astype(int), 0, len(sc[j]) - 1)]
    return syn


def main():
    df = pd.read_csv(ROOT / "data/processed/frequencia_feature_matrix_v1.csv", low_memory=False)
    age = pd.to_numeric(df["RIDAGEYR"], errors="coerce"); df = df[(age >= 20) & (age <= 69)]
    thr = df[COLS14].apply(pd.to_numeric, errors="coerce"); thr = thr[thr.notna().sum(axis=1) >= 10]
    thr = thr[(thr > 25).any(axis=1)]
    X = thr.to_numpy(np.float64); n = X.shape[0]

    c_real = contrast(deq(X, 5.0, seed=107)); sd = float(np.nanstd(c_real))
    real_counts = counts(c_real, sd)
    rho_target = spearman_matrix(X); np.fill_diagonal(rho_target, 1.0)
    sc = [np.sort(X[~np.isnan(X[:, j]), j]) for j in range(14)]

    rows = []
    for mode, grid in GRIDS.items():
      for w in grid:
        R1, Rs = build_components(rho_target, w, mode)
        if R1 is None:
            rows.append({"mode": mode, "w": w, "feasible": False}); print(f"{mode} w={w}: infeasible"); continue
        null = np.zeros((B, len(Z_LEVELS)), int); dsp = []
        for b in range(B):
            syn = draw(R1, Rs, w, sc, n, seed=b)
            if b < 20:
                dsp.append(np.abs(spearman_matrix(syn) - rho_target).max())
            null[b] = counts(contrast(deq(syn, 5.0, seed=b + 100000)), sd)
        row = {"mode": mode, "w": w, "feasible": True,
               "max_abs_delta_spearman_mean20": round(float(np.mean(dsp)), 4), "levels": {}}
        for i, lv in enumerate(Z_LEVELS):
            col = null[:, i]; r = int(real_counts[i])
            row["levels"][str(lv)] = {
                "real": r, "null_mean": round(float(col.mean()), 2),
                "null_ci95": [int(np.percentile(col, 2.5)), int(np.percentile(col, 97.5))],
                "p_emp_upper": round((int(np.sum(col >= r)) + 1) / (B + 1), 4),
                "real_inside_ci95": bool(np.percentile(col, 2.5) <= r <= np.percentile(col, 97.5)),
            }
        rows.append(row)
        print(f"{mode:5} w={w:<6} dSpearman={row['max_abs_delta_spearman_mean20']:.4f}  " +
              "  ".join(f"|z|>{lv}: {row['levels'][str(lv)]['null_mean']:7.1f} (real {real_counts[i]})"
                        for i, lv in enumerate(Z_LEVELS)))

    OUT.write_text(json.dumps({
        "script": "audit_10_grue_null.py",
        "task": "adversarial mixture-copula null: same marginals, same Spearman, decoupled-ears component",
        "n": n, "B": B, "sd_contrast": round(sd, 3), "real_counts": dict(zip(map(str, Z_LEVELS), map(int, real_counts))),
        "rows": rows, "status": "EXECUTED",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nOutput: {OUT}")


if __name__ == "__main__":
    main()
