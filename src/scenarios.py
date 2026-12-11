"""BAU vs sulphur-free SAF: 50% fewer particles, 5% less NOx, twice the fuel price."""

import copy

from src import config
from src import impact


def _saf_impacts(set1, set2, set3, contrail_factor):
    """Set 4 rerun with the SAF changes applied to Sets 1-3."""
    saf = config.SAF
    set1_saf = copy.deepcopy(set1)
    set1_saf["annual_nox_kg"] *= saf["nox_factor"]
    set1_saf["annual_nvpm_number"] *= saf["nvpm_factor"]

    set2_saf = {k: set2[k] * saf["nox_factor"]
                for k in ("global_o3_change_Tg", "o3_exposure_pptv", "pm_exposure_ngm3")}

    set3_saf = dict(set3)
    set3_saf["contrail_co2eq_tonnes"] = set3["contrail_co2eq_tonnes"] * contrail_factor
    return impact.compute_impact(set1_saf, set2_saf, set3_saf)


def compute_scenarios(set1, set2, set3, set4_bau):
    """BAU and SAF costs and the net cost-benefit of switching to SAF."""
    saf = config.SAF
    fuel_price = config.FUEL["price_usd_per_kg"]
    annual_fuel_kg = set1["annual_fuel_kg"]

    fuel_cost_bau = annual_fuel_kg * fuel_price
    fuel_cost_saf = fuel_cost_bau * saf["cost_factor"]
    extra_fuel = fuel_cost_saf - fuel_cost_bau

    contrail_factor = saf["contrail_rf_factor"]
    set4_saf = _saf_impacts(set1, set2, set3, contrail_factor)
    set4_saf_fixed = _saf_impacts(set1, set2, set3, 1.0)

    env_saving = set4_bau["cost_total_usd"] - set4_saf["cost_total_usd"]
    env_saving_fixed = set4_bau["cost_total_usd"] - set4_saf_fixed["cost_total_usd"]
    net_benefit = env_saving - extra_fuel

    fuel_energy_MJ = annual_fuel_kg * config.FUEL["lcv_MJ_kg"]
    lifecycle_co2_cost = (fuel_energy_MJ * config.FUEL["lifecycle_g_co2e_per_MJ"] / 1e6
                          * impact.SCC_USD_PER_T)
    breakeven_lifecycle_cut = (extra_fuel - env_saving) / lifecycle_co2_cost
    breakeven_price_factor = 1.0 + env_saving / fuel_cost_bau

    d = {k: set4_bau[k] - set4_saf[k] for k in
         ("cost_nox_usd", "cost_contrail_usd", "cost_o3_usd", "cost_pm_usd")}
    d_climate = d["cost_nox_usd"] + d["cost_contrail_usd"]
    d_air = d["cost_o3_usd"] + d["cost_pm_usd"]
    valuation = {f"{name} x{k:g}": (k * d_climate + d_air if name == "SCC"
                                     else d_climate + k * d_air) - extra_fuel
                 for name in ("SCC", "VSL") for k in (0.5, 2.0)}

    return {
        "fuel_price_usd_per_kg": fuel_price,
        "contrail_factor":     contrail_factor,
        "fuel_cost_bau_usd":   fuel_cost_bau,
        "fuel_cost_saf_usd":   fuel_cost_saf,
        "set4_saf":            set4_saf,
        "env_cost_bau_usd":    set4_bau["cost_total_usd"],
        "env_cost_saf_usd":    set4_saf["cost_total_usd"],
        "total_bau_usd":       set4_bau["cost_total_usd"] + fuel_cost_bau,
        "total_saf_usd":       set4_saf["cost_total_usd"] + fuel_cost_saf,
        "env_saving_usd":      env_saving,
        "env_saving_contrails_fixed_usd": env_saving_fixed,
        "extra_fuel_cost_usd": extra_fuel,
        "net_benefit_usd":     net_benefit,
        "net_benefit_contrails_fixed_usd": env_saving_fixed - extra_fuel,
        "saf_recommended":     net_benefit > 0,
        "breakeven_lifecycle_co2_cut": breakeven_lifecycle_cut,
        "breakeven_price_factor": breakeven_price_factor,
        "valuation_net_benefit_usd": valuation,
        "breakeven_vsl_factor": (extra_fuel - d_climate) / d_air,
        "saving_climate_usd":  d_climate,
        "saving_air_usd":      d_air,
        "lifecycle_co2_cost_usd": lifecycle_co2_cost,
        "saving_nox_usd":      d["cost_nox_usd"],
        "saving_contrail_usd": d["cost_contrail_usd"],
        "so2_avoided_kg":      annual_fuel_kg * config.FUEL["ei_so2"],
    }
