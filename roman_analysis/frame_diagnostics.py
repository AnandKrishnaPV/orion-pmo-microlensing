"""Diagnose the excess astrometric scatter of one F158 exposure: ramp-jump flags on stars.
Usage: python -I frame_diagnostics.py (after astrometry.py). Writes frame_diagnostics.json"""
import csv, glob, json, os
import numpy as np, roman_datamodels as rdm
from astropy.stats import mad_std
from scipy.ndimage import binary_dilation
HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
for fn in sorted(glob.glob(os.path.join(HERE, "..", "data", "roman", "*_cal.asdf"))):
    fr = os.path.basename(fn).replace("_cal.asdf", "")
    m = rdm.open(fn); dq = np.asarray(m.dq); img = np.asarray(m.data, float)
    star = binary_dilation(np.nan_to_num(img) > np.nanpercentile(img, 99.5), iterations=3)
    J = (dq & 4) != 0
    T = [t for t in csv.DictReader(open(os.path.join(HERE, f"astrometry_{fr}.csv"))) if t["used_in_fit"] == "1"]
    nj = np.array([((dq[int(round(float(t["y"]))) - 1:int(round(float(t["y"]))) + 2,
                        int(round(float(t["x"]))) - 1:int(round(float(t["x"]))) + 2] & 4) != 0).sum() for t in T])
    u = np.array([float(t["res_ra_mas"]) for t in T]); v = np.array([float(t["res_dec_mas"]) for t in T])
    s = nj == 0
    out[fr] = dict(jump_frac_on_stars=float(J[star].mean()), jump_frac_off_stars=float(J[~star].mean()),
                   n_fit=len(T), n_jump_core=int((~s).sum()),
                   rms_all_mas=[float(mad_std(u)), float(mad_std(v))],
                   rms_without_jump_stars_mas=[float(mad_std(u[s])), float(mad_std(v[s]))],
                   median_offset_jump_stars_mas=[float(np.median(u[~s])), float(np.median(v[~s]))] if (~s).any() else None)
    print(fr, out[fr])
json.dump(out, open(os.path.join(HERE, "frame_diagnostics.json"), "w"), indent=1)
