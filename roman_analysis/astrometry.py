"""Measure astrometric precision of Roman WFI Trapezium frames against Gaia DR3.

Usage: .venv/bin/python -I astrometry.py [cal.asdf ...]
Reads ../data/roman/*_cal.asdf and gaia_trap.csv; writes astrometry_results.json
and per-frame star tables (astrometry_<frame>.csv) for the proper-motion step.

Notes
- Most Gaia stars in the Trapezium are flagged SATURATED in the 294 s ramps; the
  level-2 value is still fitted from the unsaturated early resultants, so only
  DO_NOT_USE (bit 1) pixels are masked.
- The pipeline WCS is offset from Gaia by ~0.3 arcsec; an affine (6-parameter)
  refit to Gaia is done per detector, so the reported precision is the residual
  scatter after that refit, split into Gaia and Roman contributions.
"""
import csv, glob, json, os, sys, warnings
import numpy as np
import roman_datamodels as rdm
from astropy.stats import mad_std
from astropy.time import Time
from photutils.centroids import centroid_2dg

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "roman")
MAS = 3.6e6

g = list(csv.DictReader(open(os.path.join(HERE, "gaia_trap.csv"))))
num = lambda r, k: float(r[k]) if r[k] else np.nan
G = {k: np.array([num(r, k) for r in g]) for k in
     ["ra", "dec", "ra_error", "dec_error", "pmra", "pmdec", "pmra_error", "pmdec_error", "parallax",
      "phot_g_mean_mag", "ruwe"]}
SID = np.array([r["source_id"] for r in g])


def gaia_at(epoch_yr):
    dt = epoch_yr - 2016.0
    ra = G["ra"] + np.nan_to_num(G["pmra"]) * dt / MAS / np.cos(np.radians(G["dec"]))
    dec = G["dec"] + np.nan_to_num(G["pmdec"]) * dt / MAS
    e = np.sqrt(0.5 * (G["ra_error"] ** 2 + G["dec_error"] ** 2 +
                       (G["pmra_error"] * dt) ** 2 + (G["pmdec_error"] * dt) ** 2))
    good = np.isfinite(G["pmra"]) & (np.nan_to_num(G["ruwe"], nan=9) < 1.4)
    return ra, dec, e, good


def centroid(img, dnu, x, y, half=5):
    x0, y0 = int(round(x)), int(round(y))
    cut = img[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1]
    msk = dnu[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1]
    if cut.shape != (2 * half + 1,) * 2:
        return np.nan, np.nan, np.nan
    bg = np.nanmedian(np.r_[cut[0], cut[-1], cut[:, 0], cut[:, -1]])
    c = np.where(msk, -np.inf, cut - bg)
    py, px = np.unravel_index(np.argmax(c), c.shape)
    X0, Y0 = x0 - half + px, y0 - half + py
    sub = img[Y0 - 3:Y0 + 4, X0 - 3:X0 + 4]; sm = dnu[Y0 - 3:Y0 + 4, X0 - 3:X0 + 4]
    if sub.shape != (7, 7) or sm[2:5, 2:5].any():
        return np.nan, np.nan, np.nan
    try:
        cx, cy = centroid_2dg(np.nan_to_num(sub - bg), mask=sm)
    except Exception:
        return np.nan, np.nan, np.nan
    if not (1 <= cx <= 5 and 1 <= cy <= 5):
        return np.nan, np.nan, np.nan
    return X0 - 3 + cx, Y0 - 3 + cy, float(np.nanmax(sub) - bg)


def affine_clip(x, y, u, v, n_iter=6):
    A = np.c_[x, y, np.ones_like(x)]
    sel = np.ones(len(x), bool)
    for _ in range(n_iter):
        cu, *_ = np.linalg.lstsq(A[sel], u[sel], rcond=None); cv, *_ = np.linalg.lstsq(A[sel], v[sel], rcond=None)
        ru, rv = u - A @ cu, v - A @ cv
        s = 3.5 * max(mad_std(ru[sel]), mad_std(rv[sel]))
        sel = (np.abs(ru) < s) & (np.abs(rv) < s)
    return ru, rv, sel


results = {}
FILES = sys.argv[1:] or sorted(glob.glob(os.path.join(DATA, "*_cal.asdf")))
for fn in FILES:
    name = os.path.basename(fn).replace("_cal.asdf", "")
    m = rdm.open(fn)
    img = np.asarray(m.data, float); dq = np.asarray(m.dq)
    dnu = ((dq & 1) != 0) | ~np.isfinite(img)
    img = np.where(dnu, np.nan, img)
    wcs = m.meta.wcs
    ex = m.meta.exposure
    t = float(Time(str(ex.start_time)).decimalyear) if "start_time" in ex else 2026.7690
    ra, dec, eg, good = gaia_at(t)
    xg, yg = wcs.invert(ra, dec)
    ny, nx = img.shape
    idx = np.where(np.isfinite(xg) & (xg > 14) & (xg < nx - 15) & (yg > 14) & (yg < ny - 15))[0]
    # global offset from a first pass with a wide box
    first = np.array([centroid(img, dnu, xg[j], yg[j], half=7)[:2] for j in idx])
    dx0 = np.nanmedian(first[:, 0] - xg[idx]); dy0 = np.nanmedian(first[:, 1] - yg[idx])
    cen = np.array([centroid(img, dnu, xg[j] + dx0, yg[j] + dy0, half=2) for j in idx])
    ok = np.isfinite(cen[:, 0]) & (np.hypot(cen[:, 0] - xg[idx] - dx0, cen[:, 1] - yg[idx] - dy0) < 1.5)
    i = idx[ok]; xc, yc, pk = cen[ok, 0], cen[ok, 1], cen[ok, 2]
    rr, dd = wcs(xc, yc)
    cosd = np.cos(np.radians(dec[i]))
    dra = (rr - ra[i]) * cosd * MAS; dde = (dd - dec[i]) * MAS
    raw = dict(n=int(len(i)), median_ra_mas=float(np.median(dra)), median_dec_mas=float(np.median(dde)),
               scatter_ra_mas=float(mad_std(dra)), scatter_dec_mas=float(mad_std(dde)))
    fitset = good[i]
    ru, rv, sel_fit = affine_clip(xc[fitset], yc[fitset], dra[fitset], dde[fitset])
    RU = np.full(len(i), np.nan); RV = np.full(len(i), np.nan); SEL = np.zeros(len(i), bool)
    RU[fitset], RV[fitset], SEL[fitset] = ru, rv, sel_fit
    Gm = G["phot_g_mean_mag"][i]
    bybin = {}
    for lo, hi in [(0, 16), (16, 18), (18, 19.5), (19.5, 21.5)]:
        b = SEL & (Gm >= lo) & (Gm < hi)
        if b.sum() >= 8:
            tot = float(np.sqrt(0.5 * (mad_std(RU[b]) ** 2 + mad_std(RV[b]) ** 2)))
            ge = float(np.median(eg[i][b]))
            bybin[f"G{lo}-{hi}"] = dict(n=int(b.sum()), total_mas=tot, gaia_mas=ge,
                                        roman_mas=float(np.sqrt(max(tot ** 2 - ge ** 2, 0))))
    tot_all = float(np.sqrt(0.5 * (mad_std(RU[SEL]) ** 2 + mad_std(RV[SEL]) ** 2)))
    ge_all = float(np.median(eg[i][SEL]))
    results[name] = dict(epoch=t, filter=str(m.meta.instrument.optical_element), n_gaia_in_frame=int(len(idx)),
                         n_centroided=int(len(i)), global_offset_pix=[float(dx0), float(dy0)],
                         pipeline_wcs_vs_gaia=raw, n_fit=int(SEL.sum()),
                         post_fit_total_mas=tot_all, gaia_contrib_mas=ge_all,
                         roman_single_frame_mas=float(np.sqrt(max(tot_all ** 2 - ge_all ** 2, 0))), by_G=bybin)
    print(name, json.dumps(results[name], indent=1), flush=True)
    with open(os.path.join(HERE, f"astrometry_{name}.csv"), "w") as fo:
        wr = csv.writer(fo); wr.writerow(["source_id", "x", "y", "peak", "ra_roman", "dec_roman", "dra_mas", "ddec_mas",
                                          "res_ra_mas", "res_dec_mas", "used_in_fit", "G"])
        for k in range(len(i)):
            wr.writerow([SID[i[k]], f"{xc[k]:.4f}", f"{yc[k]:.4f}", f"{pk[k]:.1f}", f"{rr[k]:.9f}", f"{dd[k]:.9f}",
                         f"{dra[k]:.2f}", f"{dde[k]:.2f}", f"{RU[k]:.2f}", f"{RV[k]:.2f}", int(SEL[k]), f"{Gm[k]:.3f}"])
out = os.path.join(HERE, "astrometry_results.json")
old = json.load(open(out)) if os.path.exists(out) else {}
old.update(results)
json.dump(old, open(out, "w"), indent=1)
