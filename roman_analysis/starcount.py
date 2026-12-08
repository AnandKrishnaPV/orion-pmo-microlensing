"""Roman star count inside the JWST NIRCam footprint, compared with VISION over the same area.
Usage: .venv/bin/python -I starcount.py ; writes starcount_results.json"""
import csv, json, os
import numpy as np
from matplotlib.path import Path
from scipy.spatial import cKDTree
import roman_datamodels as rdm
HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda f: list(csv.DictReader(open(os.path.join(HERE, f))))
hull = Path(np.array(json.load(open(os.path.join(HERE, "jwst_hull.json")))))
DM = 5 * np.log10(390.0) - 5
MK = [5.4, 5.7, 6.0]
COS = np.cos(np.radians(-5.39))
POINT = {"0002": ("r0108303005001004007_0002_wfi16_f158", "r0108303005001001002_0002_wfi16_f213"),
         "0003": ("r0108303005001004007_0003_wfi16_f158", "r0108303005001001002_0003_wfi16_f213")}

def arr(rows, k): return np.array([float(r[k]) for r in rows])

def poly(frame):
    m = rdm.open(os.path.join(HERE, "..", "data", "roman", frame + "_cal.asdf"))
    v = np.array(m.meta.wcsinfo.s_region.split()[2:], float).reshape(-1, 2)
    c = v.mean(0); v = c + (v - c) * 0.985   # trim edge pixels
    return Path(v)

KSAT = 11.5   # Roman 294 s F213 cores are DO_NOT_USE brighter than this: take those stars from VISION
AST = json.load(open(os.path.join(HERE, "astrometry_results.json")))
ZP = json.load(open(os.path.join(HERE, "zeropoints.json")))

def forced_mag(frame, ra, dec):
    from photutils.aperture import CircularAperture, CircularAnnulus, ApertureStats, aperture_photometry
    from photutils.background import Background2D, MedianBackground
    m = rdm.open(os.path.join(HERE, "..", "data", "roman", frame + "_cal.asdf"))
    img = np.asarray(m.data, float); dnu = ((np.asarray(m.dq) & 1) != 0) | ~np.isfinite(img)
    bkg = Background2D(np.where(dnu, np.nan, img), 32, filter_size=3, bkg_estimator=MedianBackground(), mask=dnu)
    sub = np.nan_to_num(img - bkg.background); rms = bkg.background_rms
    x, y = m.meta.wcs.invert(ra, dec); dx, dy = AST[frame]["global_offset_pix"]; x = x + dx; y = y + dy
    ok = np.isfinite(x) & (x > 12) & (x < img.shape[1] - 12) & (y > 12) & (y < img.shape[0] - 12)
    mag = np.full(len(ra), np.nan)
    xy = np.c_[x[ok], y[ok]]
    ap = CircularAperture(xy, 3.0); an = CircularAnnulus(xy, 6, 10)
    f = np.array(aperture_photometry(sub, ap, mask=dnu)["aperture_sum"]) - np.nan_to_num(ApertureStats(sub, an, mask=dnu).median) * ap.area
    ef = np.sqrt(np.array(aperture_photometry(rms ** 2, ap)["aperture_sum"]))
    nb = np.array(aperture_photometry(dnu.astype(float), ap)["aperture_sum"])
    good = (f > 3 * ef) & (nb == 0)
    mag[np.where(ok)[0][good]] = -2.5 * np.log10(f[good]) + ZP[frame]["zp"]
    return mag

# ---- Roman: H-K catalogue per pointing, then union
srcs = []
for p, (fh, fk) in POINT.items():
    H = R(f"photcat_{fh}.csv"); K = R(f"photcat_{fk}.csv")
    kr, kd, km, ksn = arr(K, "ra"), arr(K, "dec"), arr(K, "mag"), arr(K, "snr")
    hr, hd, hm = arr(H, "ra"), arr(H, "dec"), arr(H, "mag")
    t = cKDTree(np.c_[hr * COS, hd]); d, i = t.query(np.c_[kr * COS, kd])
    hk = np.where(d * 3600 < 0.2, hm[i] - km, np.nan)
    pg = poly(fk)
    # forced F158 photometry at F213 positions (fills colours the F158 detection list misses)
    hf = forced_mag(fh, kr, kd)
    hk = np.where(np.isfinite(hk), hk, hf - km)
    for j in range(len(K)):
        if ksn[j] >= 5 and np.isfinite(km[j]) and km[j] >= KSAT:
            srcs.append((kr[j], kd[j], km[j], hk[j], p))
S = np.array([(a, b, c, d) for a, b, c, d, _ in srcs]); P = np.array([s[4] for s in srcs])
# remove duplicates between pointings (keep first)
t = cKDTree(np.c_[S[:, 0] * COS, S[:, 1]]); keep = np.ones(len(S), bool)
for a, b in t.query_pairs(0.25 / 3600):
    if P[a] != P[b]:
        keep[max(a, b)] = False
S = S[keep]
cover = [poly(POINT["0002"][1]), poly(POINT["0003"][1])]
def covered(ra, dec):
    xy = np.c_[ra, dec]
    return hull.contains_points(xy) & (cover[0].contains_points(xy) | cover[1].contains_points(xy))

# area of covered part of the hull (Monte Carlo)
rng = np.random.default_rng(1)
g = np.c_[rng.uniform(83.70, 83.92, 400000), rng.uniform(-5.46, -5.30, 400000)]
box = (0.22 * COS) * 0.16 * 3600
a_hull = hull.contains_points(g).mean() * box; a_cov = covered(g[:, 0], g[:, 1]).mean() * box

def count(ra, dec, K, HK, JK=None):
    inside = covered(ra, dec)
    out = {"n_in": int(inside.sum())}
    AK = np.where(np.isfinite(HK), np.clip(1.78 * (HK - 0.3), 0, None), np.nan)
    if JK is not None:
        AKj = np.clip(0.66 * (JK - 0.9), 0, None)
        out_j = True
    for mk in MK:
        lim = mk + DM
        K0 = K - AK
        n = inside & np.isfinite(K0) & (K0 < lim)
        out[f"MK{mk}"] = int(n.sum())
        # sources without colour that are already brighter than the limit with no dereddening
        out[f"MK{mk}_nocolour_bright"] = int((inside & ~np.isfinite(K0) & (K < lim)).sum())
    out["n_no_colour"] = int((inside & ~np.isfinite(AK)).sum())
    return out

roman_faint = count(S[:, 0], S[:, 1], S[:, 2], S[:, 3])
# hybrid: VISION (K < KSAT, all certainly above 0.08 Msun) + Roman (K >= KSAT)
V0 = [l.rstrip("\n").split("\t") for l in open(os.path.join(HERE, "vision.tsv")) if l.strip() and l.strip()[0].isdigit()]
_f = lambda v: float(v) if v.strip() else np.nan
_vr = np.array([_f(v[0]) for v in V0]); _vd = np.array([_f(v[1]) for v in V0]); _vK = np.array([_f(v[4]) for v in V0])
n_bright = int((covered(_vr, _vd) & (_vK < KSAT)).sum())
roman = dict(faint_part=roman_faint, vision_bright_K_lt_11p5=n_bright,
             **{f"N_star_MK{mk}": n_bright + roman_faint[f"MK{mk}"] for mk in MK},
             **{f"N_star_MK{mk}_incl_nocolour": n_bright + roman_faint[f"MK{mk}"] + roman_faint[f"MK{mk}_nocolour_bright"] for mk in MK})
# ---- VISION over the same area, same H-K method
V = [l.rstrip("\n").split("\t") for l in open(os.path.join(HERE, "vision.tsv")) if l.strip() and l.strip()[0].isdigit()]
f = lambda v: float(v) if v.strip() else np.nan
vr = np.array([f(v[0]) for v in V]); vd = np.array([f(v[1]) for v in V])
vJ = np.array([f(v[2]) for v in V]); vH = np.array([f(v[3]) for v in V]); vK = np.array([f(v[4]) for v in V])
vision_hk = count(vr, vd, vK, vH - vK)
# cross-match: Roman vs VISION individual sources in covered area
inr = covered(S[:, 0], S[:, 1]); inv = covered(vr, vd) & np.isfinite(vK)
tv = cKDTree(np.c_[vr[inv] * COS, vd[inv]]); d, i = tv.query(np.c_[S[inr, 0] * COS, S[inr, 1]])
m = d * 3600 < 0.5
dk = S[inr, 2][m] - vK[inv][i[m]]
res = dict(area_hull_arcmin2=a_hull, area_covered_arcmin2=a_cov,
           roman=roman, vision_same_area_HKmethod=vision_hk,
           match=dict(n_roman=int(inr.sum()), n_vision=int(inv.sum()), n_matched=int(m.sum()),
                      median_K_roman_minus_vision=float(np.median(dk)),
                      vision_K_lt_14_recovered=float(np.mean(np.isin(np.where(inv)[0][vK[inv] < 14],
                                                                          np.where(inv)[0][i[m]])))))
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(HERE, "starcount_results.json"), "w"), indent=1)
