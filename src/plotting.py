"""Output maps, the advanced-method summary and the SAF break-even figure."""

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import cartopy.crs as ccrs

from src import gridding
from src import impact

# Harmless shapely warning for cube faces that cross the dateline.
warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")


def plot_surface_cubed_sphere(grid_path, plot_data, label, out_path, cmap="RdBu_r"):
    """Map a (6, 48, 48) cubed-sphere field and save it (spec Appendix C).

    The colour limits are passed to pcolormesh so that faces split at the
    dateline are coloured too.
    """
    grid_data = xr.open_dataset(grid_path)
    cs_lons = grid_data["lon"].values
    cs_lats = grid_data["lat"].values

    vmax = float(np.nanmax(np.abs(plot_data)))

    f, ax = plt.subplots(1, 1, figsize=(5, 3),
                         subplot_kw={"projection": ccrs.PlateCarree()})

    for i_f in range(6):
        im = ax.pcolormesh(cs_lons[i_f, ...], cs_lats[i_f, ...], plot_data[i_f, ...],
                           cmap=cmap, vmin=-vmax, vmax=vmax,
                           transform=ccrs.PlateCarree())

    ax.set_global()
    ax.coastlines(linewidth=0.5)
    cb = plt.colorbar(im, ax=ax, orientation="horizontal", pad=0.05, shrink=0.9)
    cb.set_label(label, fontsize=12)
    cb.ax.tick_params(labelsize=10)
    cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, symmetric=True))

    f.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(f)
    grid_data.close()


def plot_fuelburn_map(fuel_grid_3d, out_path, title=None):
    """Global map of column fuel burn (kg/km^2) with a zoom on the route."""
    density = gridding.column_density_kg_km2(fuel_grid_3d)
    masked = np.ma.masked_where(density <= 0, density)
    vmax = float(masked.max())
    style = dict(cmap="viridis", vmin=0.0, vmax=vmax, transform=ccrs.PlateCarree())

    f = plt.figure(figsize=(10, 8.2))
    gs = f.add_gridspec(2, 1, height_ratios=[2.0, 1.0], hspace=0.12)

    ax = f.add_subplot(gs[0], projection=ccrs.PlateCarree())
    im = ax.pcolormesh(gridding.LON_EDGES, gridding.LAT_EDGES, masked, **style)
    ax.coastlines(linewidth=0.6)
    ax.set_global()
    ax.set_title(title or "Global (1$\\degree\\times$1$\\degree$ cells)", fontsize=10)

    lat_idx, lon_idx = np.nonzero(density > 0)
    axes = [ax]
    if lat_idx.size:
        pad = 4.0
        extent = [gridding.LON_EDGES[lon_idx.min()] - pad, gridding.LON_EDGES[lon_idx.max() + 1] + pad,
                  gridding.LAT_EDGES[lat_idx.min()] - pad, gridding.LAT_EDGES[lat_idx.max() + 1] + pad]
        zoom = f.add_subplot(gs[1], projection=ccrs.PlateCarree())
        zoom.pcolormesh(gridding.LON_EDGES, gridding.LAT_EDGES, masked, **style)
        zoom.set_extent(extent, crs=ccrs.PlateCarree())
        zoom.coastlines(linewidth=0.6)
        zoom.set_title("Route detail", fontsize=10)
        gl = zoom.gridlines(draw_labels=True, linewidth=0.3, color="grey")
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 7}
        axes.append(zoom)

    cb = f.colorbar(im, ax=axes, orientation="horizontal", pad=0.06, shrink=0.8, aspect=40)
    cb.set_label("Annual fuel burned per 1$\\degree\\times$1$\\degree$ cell (kg km$^{-2}$)")
    f.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(f)


_LEG_COLOURS = {"outbound": "#257de0", "return": "#f47230"}
_REF_GREY = "#666666"


def plot_advanced_summary(set1, basic_set1, uncertainty, out_path):
    """(a) Step-climb flight levels and (b) Monte-Carlo fuel per flight."""
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.0),
                                 gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28})

    dist = set1["distance_km"]
    labels = {"outbound": "LHR$\\rightarrow$BOS (westbound, even FL)",
              "return": "BOS$\\rightarrow$LHR (eastbound, odd FL)"}
    for name, leg in set1["legs"].items():
        fl = leg["alt_ft"][:, 0] / 100.0
        edges = np.linspace(0.0, dist, fl.size + 1)
        ax1.plot(edges, np.append(fl, fl[-1]), drawstyle="steps-post",
                 color=_LEG_COLOURS[name], linewidth=2, label=labels.get(name, name))
    basic_fl = basic_set1["cruise_altitude_m"] / 0.3048 / 100.0
    ax1.axhline(basic_fl, color=_REF_GREY, linewidth=1.2, linestyle="--")
    ax1.text(dist * 0.02, basic_fl + 1.0, f"Basic method: FL{basic_fl:.0f}",
             color="#191919", fontsize=8, va="bottom")
    ax1.set_xlim(0, dist)
    ax1.set_ylim(320, 400)
    ax1.set_yticks(np.arange(320, 401, 20))
    ax1.set_xlabel("Distance from start of cruise (km)")
    ax1.set_ylabel("Flight level (100 ft)")
    ax1.set_title("(a) Cruise flight level, Poll-Schumann step climb", fontsize=10)
    ax1.legend(loc="lower right", fontsize=8, frameon=False)
    ax1.grid(axis="y", linewidth=0.3, color="#cccccc")

    fuel_t = set1["mc"]["fuel_per_flight_kg"] / 1000.0
    counts, _, _ = ax2.hist(fuel_t, bins=40, color=_LEG_COLOURS["outbound"], alpha=0.85,
                            edgecolor="white", linewidth=0.5)
    p5, p95 = uncertainty["fuel_p5"] / 1000.0, uncertainty["fuel_p95"] / 1000.0
    nominal = set1["fuel_per_flight_kg"] / 1000.0
    breguet = basic_set1["fuel_per_flight_kg"] / 1000.0
    top, ylim_top = counts.max() * 1.1, counts.max() * 1.5
    ax2.axvspan(p5, p95, ymax=top / ylim_top, color="#cce3fd", alpha=0.6, zorder=0,
                label=f"5-95% range ({p5:.1f}-{p95:.1f} t)")
    ax2.vlines(nominal, 0, top, color="#191919", linewidth=1.5,
               label=f"Poll-Schumann nominal ({nominal:.2f} t)")
    ax2.vlines(breguet, 0, top, color=_REF_GREY, linewidth=1.5, linestyle="--",
               label=f"Basic Breguet ({breguet:.2f} t)")
    ax2.set_ylim(0, ylim_top)
    ax2.legend(loc="upper left", fontsize=8, frameon=False)
    ax2.set_xlabel("Cruise fuel per flight (t)")
    ax2.set_ylabel(f"Samples (of {fuel_t.size})")
    ax2.set_title("(b) Monte-Carlo fuel burn per flight", fontsize=10)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)
    f.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(f)


def plot_saf_breakeven(sc, out_path):
    """Break-even SAF price against the life-cycle CO2 cut credited (vs 89 g/MJ fossil)."""
    cut = np.linspace(0.0, 1.0, 101)
    fuel = sc["fuel_cost_bau_usd"]
    f, ax = plt.subplots(figsize=(4.6, 2.5))
    for k, colour in ((0.5, "#9ec5f4"), (1.0, "#257de0"), (2.0, "#0b3d7a")):
        price = 1.0 + (k * sc["saving_climate_usd"] + sc["saving_air_usd"]
                       + cut * k * sc["lifecycle_co2_cost_usd"]) / fuel
        ax.plot(cut * 100, price, color=colour, linewidth=2)
        ax.text(101, price[-1], f"SCC ${impact.SCC_USD_PER_T * k:.0f}/t", color="#191919",
                fontsize=8, va="center")
    ax.plot(0, 2.0, "o", color="#191919", markersize=7)
    ax.annotate("Specified SAF", (0, 2.0), xytext=(6, 2.35), fontsize=8,
                arrowprops=dict(arrowstyle="-", color=_REF_GREY, linewidth=0.8))
    hefa = 1.0 - 13.9 / 89.0
    ax.axvline(hefa * 100, color=_REF_GREY, linewidth=1.0, linestyle="--")
    ax.text(hefa * 100 - 1.5, 3.55, "HEFA (used\ncooking oil)", fontsize=8,
            ha="right", va="top", color="#191919")
    ax.text(2, 1.06, "SAF pays off if its price lies below the line", fontsize=8,
            color=_REF_GREY)
    ax.set_xlim(0, 100)
    ax.set_ylim(1.0, 3.6)
    ax.set_xlabel("Life-cycle CO$_2$ cut credited to SAF (% of 89 g/MJ)")
    ax.set_ylabel("Break-even SAF price (x jet fuel)")
    ax.grid(linewidth=0.3, color="#cccccc")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
    f.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(f)
