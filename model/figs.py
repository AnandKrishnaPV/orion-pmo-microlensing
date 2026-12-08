import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import importlib.util, sys, io, contextlib
import os
D = os.path.dirname(os.path.abspath(__file__)) + "/"
OUT = D + "../figures/"
spec = importlib.util.spec_from_file_location("model", D + "model.py")
m = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(m)
r = json.load(open(D + "results.json"))
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
C = {"orion": "#b2182b", "sumi": "#2166ac", "gould": "#4d9221", "grey": "#666666"}

# ---- Fig 1: abundance comparison, 1-13 MJup per 100 stars ----
fig, ax = plt.subplots(figsize=(4.0, 2.9))
mu = r["microlensing_1_13MJ"]
rows = [
    ("Orion, IR census ($N_*$=900)", 100 * m.orion_ratio(0, 900), (100 * m.orion_ratio(0, 1050), 100 * m.orion_ratio(0, 870)), C["orion"]),
    ("Orion, $N_*$=900, $f_c$=0.55", 100 * m.orion_ratio(0.55, 900), None, "#ef8a62"),
    ("Orion, $N_*$=900, $f_c$=0.65", 100 * m.orion_ratio(0.65, 900), None, "#f4a582"),
    ("Orion floor ($N_*\\leq$2550)", 100 * m.orion_ratio(0, 2550), None, "#d6604d"),
    ("Sumi+23 total (planets+BD tail)", 17.37, None, C["sumi"]),
    ("Gould+22 total", 4.20, None, C["gould"]),
    ("Sumi+23 planets", mu["sumi_planet_1_13_per100"]["p50"], (mu["sumi_planet_1_13_per100"]["p16"], mu["sumi_planet_1_13_per100"]["p84"]), C["sumi"]),
    ("Gould+22 planets", mu["gould_planet_1_13_per100"]["p50"], (mu["gould_planet_1_13_per100"]["p16"], mu["gould_planet_1_13_per100"]["p84"]), C["gould"]),
]
y = np.arange(len(rows))[::-1]
for yi, (lab, v, err, col) in zip(y, rows):
    ax.barh(yi, v, color=col, alpha=0.85 if "planets" not in lab else 0.45, height=0.65)
    if err:
        ax.errorbar(v, yi, xerr=[[v - err[0]], [err[1] - v]], fmt="none", ecolor="k", lw=0.8, capsize=2)
ax.set_yticks(y); ax.set_yticklabels([x[0] for x in rows], fontsize=7)
ax.set_xscale("log"); ax.set_xlim(0.1, 80)
ax.set_xlabel(r"1–13 $M_{\rm Jup}$ objects per 100 stars")
fig.tight_layout(); fig.savefig(OUT + "fig1_abundance.pdf"); fig.savefig(OUT + "fig1_abundance.png", dpi=200)

# ---- Fig 2: mass functions ----
fig, ax = plt.subplots(figsize=(3.5, 3.6))
mj = np.logspace(np.log10(0.3), np.log10(80), 300)
me = mj * m.ME_PER_MJ
sp = np.array([m.sumi_planet_mf(x) for x in me]); ss = np.array([m.sumi_stellar_mf(x) for x in me])
gp = np.array([m.gould_planet_mf(x) for x in me]); gs = np.array([m.gould_stellar_mf(x) for x in me])
ax.plot(mj, 100 * sp, color=C["sumi"], ls="--", label="Sumi+23 planets")
ax.plot(mj, 100 * ss, color=C["sumi"], ls=":", label="Sumi+23 stellar tail")
ax.plot(mj, 100 * (sp + ss), color=C["sumi"], lw=1.6, label="Sumi+23 total")
ax.plot(mj, 100 * gp, color=C["gould"], ls="--", label="Gould+22 planets")
for R, a, lab in [(m.orion_ratio(0, 2550, "0.6-13"), 0.4, "Orion floor"), (m.orion_ratio(0, 900, "0.6-13"), 0.95, r"Orion, IR census $N_*$=900")]:
    lvl = 100 * R / np.log10(13 / 0.6)
    ax.hlines(lvl, 0.6, 13, color=C["orion"], lw=2, alpha=a, label=lab + " (flat)")
ax.axvline(13, color=C["grey"], lw=0.5); ax.axvline(1, color=C["grey"], lw=0.5)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.3, 200)
ax.set_xlabel(r"mass [$M_{\rm Jup}$]"); ax.set_ylabel(r"$dN/d\log M$ per 100 stars")
ax.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.tight_layout(); fig.savefig(OUT + "fig2_massfunctions.pdf"); fig.savefig(OUT + "fig2_massfunctions.png", dpi=200)

# ---- Fig 3: Roman forecast ----
fig, ax = plt.subplots(figsize=(3.5, 2.8))
names = {"A_orion_IR (f_c=0, N*=900)": ("Orion, $N_*$=900", C["orion"]),
         "A2_orion_IR_contam (f_c=0.65, N*=900)": ("Orion, $f_c$=0.65", "#ef8a62"),
         "B_sumi_total (planets+stellar tail)": ("Sumi total", C["sumi"]),
         "D_gould_total": ("Gould total", C["gould"]),
         "C_sumi_planets_only": ("Sumi planets", "#92c5de"),
         "E_gould_planets_only": ("Gould planets", "#b8e186")}
bins = ["1-3MJ", "3-5MJ", "5-13MJ"]
w = 0.13; x = np.arange(3)
for i, (k, (lab, col)) in enumerate(names.items()):
    vals = [r["roman_forecast"][k]["per_bin"][b] for b in bins]
    ax.bar(x + (i - 2.5) * w, vals, w, color=col, label=f'{lab} ({r["roman_forecast"][k]["N_det_1_13MJ"]:.0f})')
    ax.errorbar(x + (i - 2.5) * w, vals, yerr=np.sqrt(vals), fmt="none", ecolor="k", lw=0.5)
ax.set_xticks(x); ax.set_xticklabels([r"1–3 $M_{\rm J}$", r"3–5 $M_{\rm J}$", r"5–13 $M_{\rm J}$"])
ax.set_yscale("log"); ax.set_ylabel("Roman detections (RGES)")
ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper left")
ax.set_ylim(3, 4000)
fig.tight_layout(); fig.savefig(OUT + "fig3_roman.pdf"); fig.savefig(OUT + "fig3_roman.png", dpi=200)
print("ok")
