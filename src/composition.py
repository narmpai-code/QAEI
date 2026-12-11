"""Set 2: ozone and PM2.5 response, scaled from the GEOS-Chem runs by the airline's NOx."""

import os
import numpy as np
import netCDF4 as nc

from src import config

REFERENCE_NOX_GG = config.QAEI_REFERENCE_NOX_GG


def _gc_output_filename(data_name):
    """GC_Output file name, e.g. 'ATLANTIC' -> 'atlantic_data_v2.npz'."""
    return data_name.lower() + "_data_v2.npz"


def compute_composition(data_dir, annual_nox_kg):
    """Global ozone change and population-weighted surface ozone and PM2.5."""
    gc_dir = os.path.join(data_dir, "GC_Output")

    rt = config.route()
    case = np.load(os.path.join(gc_dir, _gc_output_filename(rt["data_name"])))
    base = np.load(os.path.join(gc_dir, "base_data_v2.npz"))

    annual_nox_Gg = annual_nox_kg / 1e6
    scale = annual_nox_Gg / REFERENCE_NOX_GG

    d_o3_mass_kg = (case["mean_global_O3"] - base["mean_global_O3"]).sum() * scale
    global_o3_change_Tg = d_o3_mass_kg / 1e9

    d_o3_sfc_pptv = (case["mean_sfc_O3"] - base["mean_sfc_O3"]) * scale * 1e12
    d_pm_sfc_ngm3 = (case["mean_sfc_PM"] - base["mean_sfc_PM"]) * scale * 1e3

    pop_path = os.path.join(gc_dir, "Population_2015_c48.nc")
    with nc.Dataset(pop_path) as p:
        population = p.variables["pop"][:]
    population = np.squeeze(population)

    total_pop = population.sum()
    o3_exposure_pptv = (population * d_o3_sfc_pptv).sum() / total_pop
    pm_exposure_ngm3 = (population * d_pm_sfc_ngm3).sum() / total_pop

    return {
        "scale_factor":          scale,
        "global_o3_change_Tg":   global_o3_change_Tg,
        "o3_exposure_pptv":      o3_exposure_pptv,
        "pm_exposure_ngm3":      pm_exposure_ngm3,
        "d_o3_sfc_pptv":         d_o3_sfc_pptv,
        "d_pm_sfc_ngm3":         d_pm_sfc_ngm3,
        "grid_path":             os.path.join(gc_dir, "c48_grid.nc4"),
    }
