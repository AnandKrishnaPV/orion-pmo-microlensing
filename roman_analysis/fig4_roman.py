"""Figure 4: first look at the Roman WFI images of the Trapezium.
(a) F213 mosaic of the two WFI16 dithers with the JWST NIRCam footprint and JuMBO positions;
(b) single-exposure astrometric precision against Gaia DR3; (c) stellar census of the
JWST footprint from five methods; (d) JuMBO cutouts.
Usage: python -I fig4_roman.py [outdir]  (needs ../data/roman/*_cal.asdf and outputs of the other scripts)"""
import json, os, sys, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import roman_datamodels as rdm
from astropy.visualization import ImageNormalize, AsinhStretch, PercentileInterval

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "paper", "figures")
DATA = os.path.join(HERE, "..", "data", "roman")
AST = json.load(open(os.path.join(HERE, "astrometry_results.json")))
JUM = {j["name"]: j for j in json.load(open(os.path.join(HERE, "jumbos_pm23.json")))}
JR = json.load(open(os.path.join(HERE, "jumbos_roman.json")))
HULL = np.array(json.load(open(os.path.join(HERE, "jwst_hull.json"))))
RA0, DE0 = 83.8186, -5.3897
COS = np.cos(np.radians(DE0))
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"
C_ORION, C_GREY = "#b2182b", "#888888"
FRAMES = [  # (frame, label, colour, marker)
    ("r0108303005001004007_0002_wfi16_f158", "F158 #1", "#2166ac", "o"),
    ("r0108303005001001002_0002_wfi16_f213", "F213 #1", "#c26a00", "s"),
    ("r0108303005001001002_0003_wfi16_f213", "F213 #2", "#762a83", "^"),
    ("r0108303005001004007_0003_wfi16_f158", "F158 #2 (motion)", C_GREY, "D"),
]


def tangent(ra, dec):  # arcmin offsets, east to the left
    return (ra - RA0) * COS * 60, (dec - DE0) * 60


plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "text.color": INK, "font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(7.2, 7.0))
gs = GridSpec(3, 2, figure=fig, width_ratios=[1.25, 1], height_ratios=[1, 1, 0.62], hspace=0.42, wspace=0.28,
              left=0.07, right=0.985, top=0.965, bottom=0.03)

# ---------------- (a) mosaic ----------------
ax = fig.add_subplot(gs[0:2, 0])
ax.set_facecolor("black")
B = 4
norm = None
for fr in ["r0108303005001001002_0003_wfi16_f213", "r0108303005001001002_0002_wfi16_f213"]:
    m = rdm.open(os.path.join(DATA, fr + "_cal.asdf"))
    img = np.asarray(m.data, float)
    img[(np.asarray(m.dq) & 1) != 0] = np.nan
    n = img.shape[0] // B * B
    blk = np.nanmedian(img[:n, :n].reshape(n // B, B, n // B, B).swapaxes(1, 2).reshape(n // B, n // B, -1), axis=2)
    if norm is None:
        norm = ImageNormalize(blk, interval=PercentileInterval(99.7), stretch=AsinhStretch(0.02))
    yy, xx = np.mgrid[0:n + 1:B, 0:n + 1:B] - 0.5
    dx, dy = AST[fr]["global_offset_pix"]
    ra, de = m.meta.wcs(xx - dx, yy - dy, with_bounding_box=False)
    X, Y = tangent(ra, de)
    ax.pcolormesh(X, Y, np.nan_to_num(blk, nan=np.nanmedian(blk)), cmap="gray", norm=norm, shading="flat",
                  rasterized=True)
hx, hy = tangent(np.r_[HULL[:, 0], HULL[0, 0]], np.r_[HULL[:, 1], HULL[0, 1]])
ax.plot(hx, hy, color="#ffffff", lw=0.9, ls=(0, (4, 2)))
ax.text(hx.min() + 0.1, hy.max() + 0.25, "JWST NIRCam footprint", color="white", fontsize=6.5, ha="right")
det = {}
for r in JR:
    det[r["jumbo"]] = det.get(r["jumbo"], False) or r["n_sources"] >= 1
for name, d in det.items():
    x, y = tangent(JUM[name]["ra"], JUM[name]["dec"])
    ax.plot(x, y, marker="o", ms=6, mfc="none", mec="#ff5a5f" if d else "#9ecae1", mew=1.0 if d else 0.8,
            ls="none")
for name in ["JuMBO 18", "JuMBO 24", "JuMBO 29"]:
    x, y = tangent(JUM[name]["ra"], JUM[name]["dec"])
    ax.annotate(name.replace("JuMBO ", "J"), (x, y), xytext=(5, 5), textcoords="offset points", color="white",
                fontsize=6)
ax.set_xlim(7.2, -8.6); ax.set_ylim(-7.0, 7.2); ax.set_aspect("equal")
ax.set_xlabel(r"$\Delta\alpha\cos\delta$ (arcmin)"); ax.set_ylabel(r"$\Delta\delta$ (arcmin)")
ax.legend(handles=[Line2D([], [], marker="o", mfc="none", mec="#ff5a5f", ls="none", label="JuMBO detected"),
                   Line2D([], [], marker="o", mfc="none", mec="#9ecae1", ls="none", label="JuMBO not detected")],
          loc="lower left", fontsize=6, frameon=True, facecolor="black", edgecolor="none", labelcolor="white")
ax.text(0.97, 0.03, "Roman WFI F213\n8 Oct 2026, 2 × 294 s", transform=ax.transAxes, ha="right", va="bottom",
        color="white", fontsize=6)
ax.set_title("a  Roman WFI16, Trapezium", loc="left", fontweight="bold")

# ---------------- (b) astrometry ----------------
ax = fig.add_subplot(gs[0, 1])
YMAX = 12.0
cent = {"G0-16": 15.0, "G16-18": 17.0, "G18-19.5": 18.75, "G19.5-21.5": 20.5}
gaia = {}
for fr, lab, col, mk in FRAMES:
    bins = AST[fr]["by_G"]
    ks = [k for k in cent if k in bins]
    x = [cent[k] for k in ks]; y = [bins[k]["roman_mas"] for k in ks]
    for k in ks:
        gaia.setdefault(cent[k], []).append(bins[k]["gaia_mas"])
    ok = [v > 0 for v in y]
    x = np.array(x)[ok]; y = np.array(y)[ok]
    if col == C_GREY:
        for xi, yi in zip(x, y):
            if yi > YMAX:
                ax.text(xi + 0.15, YMAX - 0.1, f"{yi:.1f} ↑", fontsize=5.8, color=MUTED, ha="left", va="top")
        y = np.minimum(y, YMAX)
    ax.plot(x, y, color=col, marker=mk, ms=4.5, lw=1.4 if col != C_GREY else 1.0, mec="white", mew=0.6,
            ls="-" if col != C_GREY else (0, (3, 2)), label=lab, zorder=3)
gx = sorted(gaia); gy = [np.median(gaia[g]) for g in gx]
ax.plot(gx, gy, color=INK, lw=0.9, ls=":", label="Gaia DR3", zorder=2)
ax.axhline(2.7, color=MUTED, lw=0.6, ls=(0, (1, 2)))
ax.text(20.95, 2.85, "repeat, $G<18$", ha="right", va="bottom", fontsize=5.8, color=MUTED)
ax.set_xlabel("Gaia $G$ (mag)"); ax.set_ylabel("Roman position error (mas)")
ax.set_xlim(14.5, 21); ax.set_ylim(0, YMAX + 0.3)
ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=5.8, frameon=False, loc="upper left", handlelength=1.8, bbox_to_anchor=(-0.01, 1.03), borderaxespad=0.2)
ax.set_title("b  Single-exposure astrometry", loc="left", fontweight="bold")

# ---------------- (c) stellar census ----------------
ax = fig.add_subplot(gs[1, 1])
rows = [("Gaia members", 449, 449, C_GREY),
        ("Optical", 390, 454, C_GREY),
        ("VISION", 870, 1050, "#2166ac"),
        ("Roman (this work)", 940, 1340, C_ORION),
        ("Catalogue bound", 2550, 2550, C_GREY)]
for i, (lab, lo, hi, col) in enumerate(rows):
    yi = len(rows) - 1 - i
    if hi > lo:
        ax.plot([lo, hi], [yi, yi], color=col, lw=5, solid_capstyle="round")
    else:
        ax.plot([lo], [yi], marker="o", color=col, ms=5)
    txt = f"{lo}" if lo == hi else f"{lo}–{hi}"
    ax.text(hi + 60, yi, txt, va="center", fontsize=6, color=INK)
ax.axvline(900, color=INK, lw=0.8, ls=(0, (3, 2)))
ax.text(940, len(rows) - 0.4, "adopted $N_*$ = 900", fontsize=6, color=INK, va="bottom")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlim(0, 2950); ax.set_ylim(-0.6, len(rows) - 0.1)
ax.set_xlabel(r"Stars above $0.08\,M_\odot$ in the JWST footprint")
ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_title("c  Stellar census of the NIRCam field", loc="left", fontweight="bold")

# ---------------- (d) JuMBO cutouts ----------------
C = np.load(os.path.join(HERE, "jumbo_cutouts.npz"))
picks = [("JuMBO 18", "r0108303005001001002_0002_wfi16_f213"), ("JuMBO 24", "r0108303005001001002_0002_wfi16_f213"),
         ("JuMBO 27", "r0108303005001001002_0002_wfi16_f213"), ("JuMBO 29", "r0108303005001001002_0003_wfi16_f213"),
         ("JuMBO 36", "r0108303005001001002_0003_wfi16_f213"), ("JuMBO 42", "r0108303005001001002_0003_wfi16_f213"),
         ("JuMBO 23", "r0108303005001001002_0002_wfi16_f213"), ("JuMBO 39", "r0108303005001001002_0003_wfi16_f213")]
sub = gs[2, :].subgridspec(1, len(picks), wspace=0.08)
for k, (name, fr) in enumerate(picks):
    a = fig.add_subplot(sub[0, k])
    key = f"{name}|{fr}"
    c = C[key] if key in C.files else None
    if c is None:
        a.axis("off"); continue
    c = c[5:26, 5:26]
    a.imshow(c, origin="lower", cmap="gray_r",
             norm=ImageNormalize(np.nan_to_num(c, nan=np.nanmedian(c)), interval=PercentileInterval(99.5),
                                 stretch=AsinhStretch(0.1)))
    rsep = JUM[name]["sep_au"] / 390.0 / 0.11
    a.add_patch(plt.Circle((10, 10), rsep, fill=False, color=C_ORION, lw=0.7, ls=(0, (2, 1.5))))
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_color(GRID)
    detd = det[name]
    a.set_title(f"{name.replace('JuMBO ', 'J')}  {JUM[name]['sep_au']:.0f} au", fontsize=6.3, pad=2)
    lab = "resolved, 0.36″" if name == "JuMBO 18" else ("detected" if detd else "not detected")
    a.text(0.5, -0.1, lab, transform=a.transAxes, ha="center", va="top",
           fontsize=5.8, color=(C_ORION if name == "JuMBO 18" else INK) if detd else MUTED)
    if k == 0:
        a.plot([2, 2 + 1 / 0.11], [1.5, 1.5], color=INK, lw=1)
        a.text(2 + 0.5 / 0.11, 2.2, "1″", ha="center", fontsize=5.8)
fig.text(0.07, 0.215, "d  JuMBOs in Roman F213 (2.3″ cutouts; dashed circle: JWST separation)",
         fontweight="bold", fontsize=7.5)

os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "fig4_roman_orion.pdf"), dpi=300)
fig.savefig(os.path.join(OUT, "fig4_roman_orion.png"), dpi=200)
print("wrote", OUT)
