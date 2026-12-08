"""Orion planetary-mass objects vs Galactic microlensing, with a Roman forecast.

Inputs (all from published papers, see paper draft for citations):
  - Sumi et al. 2023 (MOA-II): planetary PL  dN/dlogM = Z (M/8 Me)^-a4, Z=2.18(+0.52-1.40), a4=0.96(+0.47-0.27)
    stellar broken PL: a1=1.32 (M>M1=0.86), a2=0.13 (0.08-0.86), a3=-0.60(+0.08-0.13) (3e-4 - 0.08 Msun)
  - Gould et al. 2022 (KMTNet): planetary PL  dN/dlogM = 0.28+-0.09 (M/38 Me)^-p, 0.9<p<1.2
  - Yee & Kenyon 2025 Table 2 (validation targets, per 100 Chabrier 0.08-8 Msun stars)
  - Johnson et al. 2020 Table 2: Roman detections for one FFP per star at mass M
  - Pearson & McCaughrean 2023: 540 PMO candidates (0.6-13 MJ), 3090 catalogue sources, 11x7.5 arcmin
  - Luhman 2024: ~245 substellar (>M6) candidates from the same images
"""
import json, numpy as np
from scipy.integrate import quad

ME_PER_MJ = 317.83
MSUN_ME = 332946.0
MJ_MSUN = ME_PER_MJ / MSUN_ME
rng = np.random.default_rng(42)

# ---------------- mass functions (dN/dlogM per star) ----------------
def planet_sumi(m_me, Z=2.18, a4=0.96):
    return Z * (m_me / 8.0) ** (-a4)

def planet_gould(m_me, Z=0.28, p=1.05):
    return Z * (m_me / 38.0) ** (-p)

def stellar_shape(m_sun, a1=1.32, a2=0.13, a3=-0.60, M1=0.86):
    """Unnormalised Sumi+23 broken power law, continuous at breaks."""
    m = np.asarray(m_sun, float)
    s3 = (m / 0.08) ** (-a3)
    s2 = (m / 0.08) ** (-a2)
    s1 = (M1 / 0.08) ** (-a2) * (m / M1) ** (-a1)
    return np.where(m < 0.08, s3, np.where(m < M1, s2, s1))

def integ_logm(f, lo, hi):
    """integrate f(M) dlog10 M between masses lo, hi (same units as f's argument)."""
    return quad(lambda x: f(10 ** x), np.log10(lo), np.log10(hi), limit=200)[0]

def stellar_per_star(lo_sun, hi_sun, **kw):
    """objects from the stellar MF between lo,hi per (0.08-8 Msun) star."""
    norm = integ_logm(lambda m: stellar_shape(m, **kw), 0.08, 8.0)
    return integ_logm(lambda m: stellar_shape(m, **kw), lo_sun, hi_sun) / norm

# Yee & Kenyon renormalise Sumi's planet MF from 'per (3e-4..8 Msun) object' to
# 'per Chabrier (0.08..8) star'. We calibrate that factor so that our Sumi 1-13 MJ
# planetary number reproduces their Table 2 value (3.44 per 100); Gould is used as published.
YK = {"sumi": {"planet_1_13": 3.44, "stellar_1_13": 13.92, "total_1_13": 17.37},
      "gould": {"planet_1_13": 2.35, "stellar_1_13": 1.85, "total_1_13": 4.20}}

def planet_count(fn, lo_mj, hi_mj, **kw):
    return integ_logm(lambda m: fn(m, **kw), lo_mj * ME_PER_MJ, hi_mj * ME_PER_MJ)

raw_sumi_1_13 = planet_count(planet_sumi, 1, 13)
SUMI_RENORM = (YK["sumi"]["planet_1_13"] / 100) / raw_sumi_1_13
raw_gould_1_13 = planet_count(planet_gould, 1, 13)
GOULD_RENORM = (YK["gould"]["planet_1_13"] / 100) / raw_gould_1_13
raw_stellar_1_13 = stellar_per_star(1 * MJ_MSUN, 13 * MJ_MSUN)
# Sumi stellar-tail renormalisation to the Chabrier star count (YK convention)
STELLAR_RENORM_SUMI = (YK["sumi"]["stellar_1_13"] / 100) / raw_stellar_1_13
STELLAR_RENORM_GOULD = (YK["gould"]["stellar_1_13"] / 100) / raw_stellar_1_13

validation = {
    "sumi_planet_1_13_raw_per100": 100 * raw_sumi_1_13,
    "sumi_renorm_factor": SUMI_RENORM,
    "gould_planet_1_13_per100_raw": 100 * raw_gould_1_13,
    "gould_renorm_factor": GOULD_RENORM,
    "gould_planet_1_13_per100_YK": YK["gould"]["planet_1_13"],
    "sumi_stellar_1_13_per100_ours_unrenormalised": 100 * raw_stellar_1_13,
    "sumi_stellar_1_13_per100_YK": YK["sumi"]["stellar_1_13"],
    "stellar_renorm_sumi": STELLAR_RENORM_SUMI,
}

# ---------------- Orion ratio ----------------
N_PMO = 540
N_SOURCES = 3090
N_LUHMAN_SUBSTELLAR = 245
frac_1_13_of_06_13_flat = np.log10(13 / 1) / np.log10(13 / 0.6)

def orion_ratio(f_contam, n_star, mass_range="1-13"):
    r = N_PMO * (1 - f_contam) / n_star
    return r * (frac_1_13_of_06_13_flat if mass_range == "1-13" else 1.0)

contam_grid = [0.0, 0.3, 0.55, 0.65, 0.7]
nstar_grid = [N_SOURCES - N_PMO, 1500, 1050, 1000, 900, 870]
orion_table = [{"f_contam": f, "n_star": n, "per100_0.6-13": 100 * orion_ratio(f, n, "0.6-13"),
                "per100_1-13": 100 * orion_ratio(f, n)} for f in contam_grid for n in nstar_grid]

# ---------------- Monte Carlo over microlensing MF uncertainties ----------------
def split_normal(c, up, lo, size):
    z = rng.standard_normal(size)
    return np.where(z > 0, c + z * up, c + z * lo)

NMC = 4000
Zs = np.clip(split_normal(2.18, 0.52, 1.40, NMC), 0.05, None)
a4s = split_normal(0.96, 0.47, 0.27, NMC)
a3s = split_normal(-0.60, 0.08, 0.13, NMC)
Zg = np.clip(rng.normal(0.28, 0.09, NMC), 0.02, None)
pg = rng.uniform(0.9, 1.2, NMC)

def sumi_planet_1_13(Z, a4):
    # analytic integral of Z (M/8)^-a4 over log M
    m1, m2 = 1 * ME_PER_MJ, 13 * ME_PER_MJ
    return SUMI_RENORM * Z * ((m1 / 8) ** (-a4) - (m2 / 8) ** (-a4)) / (a4 * np.log(10))

def gould_planet_1_13(Z, p):
    m1, m2 = 1 * ME_PER_MJ, 13 * ME_PER_MJ
    return GOULD_RENORM * Z * ((m1 / 38) ** (-p) - (m2 / 38) ** (-p)) / (p * np.log(10))

sp = sumi_planet_1_13(Zs, a4s)
gp = gould_planet_1_13(Zg, pg)
ss = np.array([STELLAR_RENORM_SUMI * stellar_per_star(MJ_MSUN, 13 * MJ_MSUN, a3=a) for a in a3s[:800]])

def pct(x):
    q = np.percentile(x, [2.5, 16, 50, 84, 97.5])
    return dict(zip(["p2.5", "p16", "p50", "p84", "p97.5"], (100 * q).round(3).tolist()))

micro = {"sumi_planet_1_13_per100": pct(sp), "gould_planet_1_13_per100": pct(gp),
         "sumi_stellar_tail_1_13_per100": pct(ss)}

# max planet fraction allowed for Orion PMOs if Orion is Galactically typical
def max_planet_fraction(R, planet_draws):
    return np.clip(planet_draws / R, 0, 1)

planet_frac = []
for row in orion_table:
    R = row["per100_1-13"] / 100
    planet_frac.append({**{k: row[k] for k in ("f_contam", "n_star")},
                        "R_per100": round(row["per100_1-13"], 2),
                        "max_planet_frac_sumi_p97.5": float(np.percentile(max_planet_fraction(R, sp), 97.5)),
                        "max_planet_frac_gould_p97.5": float(np.percentile(max_planet_fraction(R, gp), 97.5)),
                        "max_planet_frac_sumi_median": float(np.median(max_planet_fraction(R, sp)))})

# ---------------- Roman forecast ----------------
J_M = np.array([0.01, 0.1, 1, 10, 100, 1000, 10000])
J_Y = np.array([1.22, 17.9, 88.3, 349, 1250, 4100, 13300])
def roman_yield_one_per_star(m_me):
    return 10 ** np.interp(np.log10(m_me), np.log10(J_M), np.log10(J_Y))

def roman_detections(dndlogm, lo_mj, hi_mj):
    return integ_logm(lambda m: roman_yield_one_per_star(m) * dndlogm(m), lo_mj * ME_PER_MJ, hi_mj * ME_PER_MJ)

def flat_mf(total_per_star, lo_mj=1, hi_mj=13):
    level = total_per_star / np.log10(hi_mj / lo_mj)
    return lambda m: level

def stellar_mf_me(renorm, a3=-0.60):
    norm = integ_logm(lambda m: stellar_shape(m, a3=a3), 0.08, 8.0)
    return lambda m_me: renorm * stellar_shape(m_me / MSUN_ME, a3=a3) / norm

sumi_planet_mf = lambda m: SUMI_RENORM * planet_sumi(m)
gould_planet_mf = lambda m: GOULD_RENORM * planet_gould(m)
sumi_stellar_mf = stellar_mf_me(STELLAR_RENORM_SUMI)
gould_stellar_mf = stellar_mf_me(STELLAR_RENORM_GOULD)

N_STAR_IR = 900                                          # VISION near-IR census of the NIRCam footprint
R_fid = orion_ratio(0.0, N_SOURCES - N_PMO)            # most conservative Orion ratio (floor)
R_ir = orion_ratio(0.0, N_STAR_IR)
R_ir65 = orion_ratio(0.65, N_STAR_IR)
scen = {
    "A_orion_IR (f_c=0, N*=900)": flat_mf(R_ir),
    "A2_orion_IR_contam (f_c=0.65, N*=900)": flat_mf(R_ir65),
    "B_sumi_total (planets+stellar tail)": lambda m: sumi_planet_mf(m) + sumi_stellar_mf(m),
    "C_sumi_planets_only": sumi_planet_mf,
    "D_gould_total": lambda m: gould_planet_mf(m) + gould_stellar_mf(m),
    "E_gould_planets_only": gould_planet_mf,
    "F_orion_floor (f_c=0, N*=2550)": flat_mf(R_fid),
}
bins = [(1, 3), (3, 5), (5, 13)]
forecast = {}
for name, f in scen.items():
    tot = roman_detections(f, 1, 13)
    forecast[name] = {"N_det_1_13MJ": round(tot, 1),
                      "per_bin": {f"{lo}-{hi}MJ": round(roman_detections(f, lo, hi), 1) for lo, hi in bins},
                      "frac_5_13": round(roman_detections(f, 5, 13) / tot, 3),
                      "abundance_per100": round(100 * integ_logm(f, ME_PER_MJ, 13 * ME_PER_MJ), 2)}

def sep_sigma(a, b):
    na, nb = forecast[a]["N_det_1_13MJ"], forecast[b]["N_det_1_13MJ"]
    return round(abs(na - nb) / np.sqrt(na + nb), 1)
keys = list(scen)
separations = {f"{a} vs {b}": sep_sigma(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]}

# number of Roman detections needed so that a planet-like (p~1) and Orion-like (flat) MF shape
# differ at 3 sigma in the 5-13 / 1-13 MJ fraction (binomial)
fA, fC = forecast[keys[0]]["frac_5_13"], forecast[keys[3]]["frac_5_13"]
n_shape_3sig = int(np.ceil(9 * (np.sqrt(fA * (1 - fA)) + np.sqrt(fC * (1 - fC))) ** 2 / (fA - fC) ** 2))

out = {"validation": validation, "orion_ratio_table": orion_table, "frac_1_13_of_06_13_flat": frac_1_13_of_06_13_flat,
       "microlensing_1_13MJ": micro, "max_planet_fraction": planet_frac, "roman_forecast": forecast,
       "roman_count_separation_sigma": separations, "n_det_for_3sigma_shape_test": n_shape_3sig}
import os
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
