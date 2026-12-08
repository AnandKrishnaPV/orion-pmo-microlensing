"""Point-source photometry of Roman WFI frames, calibrated to 2MASS (F158->H, F213->Ks).
Usage: .venv/bin/python -I photcat.py ; writes photcat_<frame>.csv and zeropoints.json"""
import glob, json, os, warnings, csv
import numpy as np, roman_datamodels as rdm
from astropy.stats import sigma_clipped_stats, mad_std
from photutils.detection import DAOStarFinder
from photutils.aperture import CircularAperture, CircularAnnulus, ApertureStats, aperture_photometry
from photutils.background import Background2D, MedianBackground
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
AST = json.load(open(os.path.join(HERE, "astrometry_results.json")))
T = [l.split("\t") for l in open(os.path.join(HERE, "tmass.tsv")) if l[:1].isdigit() or l[:2].strip()[:1].isdigit()]
T = [t for t in T if len(t) >= 8]
def fl(v):
    try: return float(v)
    except: return np.nan
tra = np.array([fl(t[0]) for t in T]); tde = np.array([fl(t[1]) for t in T])
tH = np.array([fl(t[2]) for t in T]); teH = np.array([fl(t[3]) for t in T])
tK = np.array([fl(t[4]) for t in T]); teK = np.array([fl(t[5]) for t in T])
tQ = [t[6].strip() for t in T]; tC = [t[7].strip() for t in T]
ZP = {}
for fn in sorted(glob.glob(os.path.join(HERE, "..", "data", "roman", "*_cal.asdf"))):
    name = os.path.basename(fn).replace("_cal.asdf", "")
    m = rdm.open(fn); img = np.asarray(m.data, float); dq = np.asarray(m.dq); w = m.meta.wcs
    filt = str(m.meta.instrument.optical_element)
    dnu = ((dq & 1) != 0) | ~np.isfinite(img)
    bkg = Background2D(np.where(dnu, np.nan, img), 32, filter_size=3, bkg_estimator=MedianBackground(), mask=dnu)
    sub = img - bkg.background
    rms = bkg.background_rms
    finder = DAOStarFinder(fwhm=1.8, threshold=5.0, sharplo=0.2, sharphi=1.0, roundlo=-0.7, roundhi=0.7, exclude_border=True)
    s = finder(np.nan_to_num(sub / rms), mask=dnu)
    xy = np.c_[s["xcentroid"], s["ycentroid"]]
    ap = CircularAperture(xy, r=3.0); an = CircularAnnulus(xy, 6, 10)
    ph = aperture_photometry(np.nan_to_num(sub), ap, mask=dnu)
    ast = ApertureStats(np.nan_to_num(sub), an, mask=dnu)
    f = np.array(ph["aperture_sum"]) - np.nan_to_num(ast.median) * ap.area
    ef = np.sqrt(np.array(aperture_photometry(rms ** 2, ap)["aperture_sum"]) + np.abs(f) / 294.0)
    nbad = np.array(aperture_photometry(dnu.astype(float), ap)["aperture_sum"])
    # Gaia-tied WCS: pipeline WCS + measured pixel offset
    dx, dy = AST[name]["global_offset_pix"]
    ra, dec = w(xy[:, 0] - dx, xy[:, 1] - dy)
    inst = -2.5 * np.log10(np.where(f > 0, f, np.nan))
    # zeropoint vs 2MASS
    ref, eref = (tH, teH) if filt == "F158" else (tK, teK)
    qi = 1 if filt == "F158" else 2
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[tra * np.cos(np.radians(-5.39)), tde])
    d, k = tree.query(np.c_[ra * np.cos(np.radians(-5.39)), dec])
    match = (d * 3600 < 0.5) & np.isfinite(inst) & (nbad == 0)
    good = match & np.array([tQ[j][qi] == "A" and tC[j][qi] == "0" for j in k]) & (eref[k] < 0.05)
    dm = ref[k][good] - inst[good]
    zp = np.median(dm)
    for _ in range(5):
        sel = np.abs(dm - zp) < 3 * mad_std(dm); zp = np.median(dm[sel])
    mag = inst + zp
    # trend with magnitude (non-linearity / saturation check)
    bins = [(8, 11), (11, 12.5), (12.5, 14), (14, 16)]
    trend = {f"{a}-{b}": [int(((ref[k][good] >= a) & (ref[k][good] < b)).sum()),
                          float(np.median((dm - zp)[(ref[k][good] >= a) & (ref[k][good] < b)])) if ((ref[k][good] >= a) & (ref[k][good] < b)).sum() > 3 else None]
             for a, b in bins}
    ZP[name] = dict(filter=filt, zp=float(zp), n=int(sel.sum()), scatter=float(mad_std(dm[sel])), trend_by_2mass_mag=trend,
                    n_sources=int(len(f)))
    print(name, ZP[name], flush=True)
    with open(os.path.join(HERE, f"photcat_{name}.csv"), "w") as fo:
        wr = csv.writer(fo); wr.writerow(["x", "y", "ra", "dec", "mag", "emag", "snr", "sharp", "round", "nbad"])
        for i in range(len(f)):
            wr.writerow([f"{xy[i,0]:.3f}", f"{xy[i,1]:.3f}", f"{ra[i]:.7f}", f"{dec[i]:.7f}", f"{mag[i]:.4f}",
                         f"{1.0857 * ef[i] / f[i] if f[i] > 0 else np.nan:.4f}", f"{f[i] / ef[i]:.2f}",
                         f"{s['sharpness'][i]:.3f}", f"{s['roundness1'][i]:.3f}", int(nbad[i])])
json.dump(ZP, open(os.path.join(HERE, "zeropoints.json"), "w"), indent=1)
