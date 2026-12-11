# QAEI airline impact tool

Quantifies the annual climate and air-quality impact of the **legacy airline**
option of the 2026 QAEI coursework: an Airbus A321neo (2 x PW1100G) flying one
round trip per day between London Heathrow and Boston Logan at an 80% load
factor (QAEI data name `ATLANTIC`).

## Running

```bash
conda activate qaei          # environment from Appendix A of the specification; tested with Python 3.12, pycontrails 0.66.1
python3 main.py path/to/data
```

`path/to/data` is the QAEI input-data folder (it must contain `GC_Output/` and
`QAEI_Contrails/`). A full run takes a few seconds and writes two folders, first
with the basic methods and then with the advanced method:

| File | Contents |
|---|---|
| `numerical.dat` | all numerical results, labelled with units |
| `Fuelburn.png` | annual fuel burned per 1°×1° cell (kg km⁻²), global map + route detail |
| `Ozone.png` | change in surface ozone (pptv) |
| `PM.png` | change in surface PM2.5 (ng m⁻³) |
| `Fuelburn_3D.nc` | the 1°×1°×100 m fuel-burn grid behind `Fuelburn.png` |
| `scenarios.dat` | business-as-usual vs sulphur-free SAF cost-benefit, with SCC and VSL sensitivity |
| `SAF_breakeven.png` | break-even SAF price against the credited life-cycle CO2 cut |
| `Advanced_summary.png` | advanced run only: step-climb flight levels and Monte-Carlo fuel distribution |

## Methods

| Set | Basic method (`Results_Basic/`) | Advanced method (`Results_Advanced/`) |
|---|---|---|
| 1 Emissions | Great circle at FL350, Breguet fuel burn, BFFM2 NOx/nvPM | **Poll–Schumann performance model** (pycontrails, A321neo coefficients): step-climb cruise on RVSM flight levels; per segment, BFFM2 NOx and **MEEM2 nvPM** (Ahrens et al. 2025, ICAO databank via pycontrails); 2000-sample Monte-Carlo uncertainty |
| 2 Composition | Pre-computed GEOS-Chem response, scaled linearly by NOx / 28.1 Gg | same |
| 3 Contrails | Pre-computed pyContrails energy forcing → CO2-eq (Teoh et al. 2020) | same |
| 4 Impact | Log-linear mortality (30+ population), Lee et al. GWP100, SCC and VSL (USD2024) | same |

All inputs and assumptions are in `src/config.py`; the methods and their
sources are described in the report.

## Code layout

```
main.py              runs everything and writes the output files
src/config.py        data cards, constants and assumptions
src/emissions.py     Set 1 basic
src/performance.py   Set 1 advanced (Poll-Schumann, MEEM2, Monte-Carlo)
src/gridding.py      1 deg x 1 deg x 100 m fuel-burn grid
src/composition.py   Set 2
src/contrails.py     Set 3
src/impact.py        Set 4
src/scenarios.py     BAU vs SAF
src/plotting.py      maps (cartopy)
```
