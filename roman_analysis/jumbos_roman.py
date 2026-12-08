"""Find the Pearson & McCaughrean (2023) JuMBOs in Roman WFI frames: detect components,
measure separations, and save cutouts. Usage: .venv/bin/python -I jumbos_roman.py"""
import glob, json, os, warnings
import numpy as np, roman_datamodels as rdm
from astropy.stats import sigma_clipped_stats
from photutils.detection import DAOStarFinder
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(HERE, "jumbos_pm23.json")))
AST = json.load(open(os.path.join(HERE, "astrometry_results.json")))
D_PC = 390.0
out, cut = [], {}
for fn in sorted(glob.glob(os.path.join(HERE, "..", "data", "roman", "*_cal.asdf"))):
    name = os.path.basename(fn).replace("_cal.asdf", "")
    m = rdm.open(fn); img = np.asarray(m.data, float); dq = np.asarray(m.dq); w = m.meta.wcs
    img = np.where((dq & 1) != 0, np.nan, img)
    filt = str(m.meta.instrument.optical_element)
    for j in J:
        x, y = w.invert(j["ra"], j["dec"])
        if not (np.isfinite(x) and 20 < x < 4067 and 20 < y < 4067):
            continue
        # correct pipeline WCS with the Gaia offset measured for this frame
        dx, dy = AST[name]["global_offset_pix"]
        x0, y0 = int(round(x + dx)), int(round(y + dy))
        c = img[y0 - 15:y0 + 16, x0 - 15:x0 + 16]
        mean, med, std = sigma_clipped_stats(c, sigma=2.5)
        f = DAOStarFinder(fwhm=1.6, threshold=4 * std, sharplo=0.1, roundlo=-0.9, roundhi=0.9, exclude_border=True)
        s = f(np.nan_to_num(c - med), mask=~np.isfinite(c))
        expect = j["sep_au"] / D_PC  # arcsec
        rec = dict(jumbo=j["name"], frame=name, filter=filt, expected_sep_arcsec=expect, n_sources=0)
        if s is not None:
            pix = 0.11
            px = np.array(s["xcentroid"]) - 15; py = np.array(s["ycentroid"]) - 15
            r = np.hypot(px, py) * pix
            near = r < max(1.2, 0.6 * expect + 0.5)
            px, py, fl, pk = px[near], py[near], np.array(s["flux"])[near], np.array(s["peak"])[near]
            rec["n_sources"] = int(near.sum())
            rec["snr_peak"] = [float(v / std) for v in pk]
            if near.sum() >= 2:
                o = np.argsort(-fl)[:2]
                sep = float(np.hypot(*(np.array([px[o[0]] - px[o[1]], py[o[0]] - py[o[1]]]))) * pix)
                rec["roman_sep_arcsec"] = sep
        out.append(rec)
        cut[f"{j['name']}|{name}"] = c
        print(rec, flush=True)
json.dump(out, open(os.path.join(HERE, "jumbos_roman.json"), "w"), indent=1)
np.savez_compressed(os.path.join(HERE, "jumbo_cutouts.npz"), **cut)
