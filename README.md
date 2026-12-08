# Orion planetary-mass objects vs Galactic microlensing, with a first look at Roman

Code and derived data for:

> Anand Krishna P V, *Galactic microlensing shows that most of Orion's free-floating planetary-mass objects are not planets* (submitted to Nature Astronomy).

## Contents

| Folder | What it does |
|---|---|
| `model/` | Microlensing mass functions (Gould et al. 2022, Sumi et al. 2023, normalised to Yee & Kenyon 2025), the Trapezium PMO abundance, the planetary-fraction limit and contamination, and the Roman Galactic Bulge survey forecast (`model.py`); the figures (`figs.py`); and the stellar-census counts from Gaia DR3, optical catalogues and VISION (`*_counts.json`, `jwst_hull.json`). |
| `roman_analysis/` | Analysis of the Roman WFI commissioning images of the Trapezium (8 Oct 2026): astrometry against Gaia DR3 (`astrometry.py`), 2MASS-calibrated photometry (`photcat.py`), the stellar census of the JWST footprint (`starcount.py`), JuMBO detections (`jumbos_roman.py`) and the diagnosis of the noisy F158 exposure (`frame_diagnostics.py`) and Figure 3 of the paper (`fig4_roman.py`). Outputs (`*.json`, `*.csv`) and the catalogue extracts used (Gaia DR3, 2MASS, VISION) are included. |
| `figures/` | Figures of the paper (`fig4_roman_orion` is the Roman figure). |

## Reproducing

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -I model/model.py && .venv/bin/python -I model/figs.py
./fetch_roman.sh                      # ~850 MB of Roman level-2 images from MAST into data/roman/
cd roman_analysis
../.venv/bin/python -I astrometry.py
../.venv/bin/python -I photcat.py
../.venv/bin/python -I starcount.py
../.venv/bin/python -I jumbos_roman.py
../.venv/bin/python -I frame_diagnostics.py
../.venv/bin/python -I fig4_roman.py ../figures
```

The Roman images are commissioning-stage products (absolute flux calibration not yet applied); see the paper's Methods for caveats.

## Data credits

Gaia DR3 (ESA/DPAC), 2MASS (UMass/IPAC), VISION (Meingast et al. 2016) via VizieR (CDS); JWST programme 1256 footprints and Roman WFI data from MAST (STScI). JuMBO positions from Pearson & McCaughrean (2023), Table 1.

## Licence

Code: MIT (see `LICENSE`). Catalogue extracts remain under the terms of their providers.
