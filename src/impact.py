"""Set 4: mortalities, CO2-equivalent climate impact and monetary valuation (USD2024)."""

import math
import numpy as np

# Tutorial 4. Both response functions apply to the population aged 30+.
WORLD_POP          = 8.2e9
FRACTION_30PLUS    = 0.65
POP_30PLUS         = WORLD_POP * FRACTION_30PLUS

O3_RESP_RATE       = 490e-6
O3_RR_PER_10PPBV   = 1.14         # Turner et al. (2016)
PM_ALLCAUSE_RATE   = 0.007
PM_RR_PER_UGM3     = 1.01         # US EPA

BETA_O3 = math.log(O3_RR_PER_10PPBV) / 10.0
BETA_PM = math.log(PM_RR_PER_UGM3)

GWP100_NOX     = 34.7        # Lee et al. (2021): 114 per kg N, NO2 mass basis
SCC_USD_PER_T  = 226.0       # USD2024 per t CO2 (US EPA, 2023)

VSL_US_2006_USD   = 7.4e6  # US EPA, USD2006
VSL_INCOME_ELASTICITY = 0.7
REAL_GDP_PER_CAPITA = {  # FRED A939RX0Q048SBEA, chained 2017 USD
    2006: 54993.5,
    2024: 68788.5,
}
GDP_DEFLATOR = {  # FRED A191RD3A086NBEA, 2017 = 100
    2006: 84.071,
    2024: 125.587,
}


def calc_us_vsl(year):
    """US value of a statistical life in USD of the given year (Tutorial 4)."""
    income = (REAL_GDP_PER_CAPITA[year] / REAL_GDP_PER_CAPITA[2006]) ** VSL_INCOME_ELASTICITY
    prices = GDP_DEFLATOR[year] / GDP_DEFLATOR[2006]
    return VSL_US_2006_USD * income * prices


VSL_USD = calc_us_vsl(2024)


def compute_impact(set1, set2, set3):
    """Mortalities, CO2-equivalents and costs from the Set 1-3 results."""
    o3_exposure_ppbv = set2["o3_exposure_pptv"] / 1000.0
    pm_exposure_ugm3 = set2["pm_exposure_ngm3"] / 1000.0

    mort_o3 = POP_30PLUS * O3_RESP_RATE * (math.exp(BETA_O3 * o3_exposure_ppbv) - 1.0)
    mort_pm = POP_30PLUS * PM_ALLCAUSE_RATE * (math.exp(BETA_PM * pm_exposure_ugm3) - 1.0)

    co2_t = set1["annual_co2_kg"] / 1000.0
    nox_t = set1["annual_nox_kg"] / 1000.0
    nox_co2eq_t = GWP100_NOX * nox_t
    contrail_co2eq_t = set3["contrail_co2eq_tonnes"]

    climate_co2nox_t = co2_t + nox_co2eq_t
    climate_total_t = climate_co2nox_t + contrail_co2eq_t

    cost_co2 = co2_t * SCC_USD_PER_T
    cost_nox = nox_co2eq_t * SCC_USD_PER_T
    cost_contrail = contrail_co2eq_t * SCC_USD_PER_T
    cost_climate = cost_co2 + cost_nox + cost_contrail

    cost_o3 = mort_o3 * VSL_USD
    cost_pm = mort_pm * VSL_USD
    cost_air_quality = cost_o3 + cost_pm

    cost_total = cost_climate + cost_air_quality

    return {
        "mortalities_o3":        mort_o3,
        "mortalities_pm":        mort_pm,
        "mortalities_total":     mort_o3 + mort_pm,
        "co2_tonnes":            co2_t,
        "nox_co2eq_tonnes":      nox_co2eq_t,
        "climate_co2nox_tonnes": climate_co2nox_t,
        "climate_total_tonnes":  climate_total_t,
        "cost_co2_usd":          cost_co2,
        "cost_nox_usd":          cost_nox,
        "cost_contrail_usd":     cost_contrail,
        "cost_climate_usd":      cost_climate,
        "cost_o3_usd":           cost_o3,
        "cost_pm_usd":           cost_pm,
        "cost_air_quality_usd":  cost_air_quality,
        "cost_total_usd":        cost_total,
    }


def propagate_samples(set1, set4, annual_co2_kg, annual_nox_kg):
    """Cost and mortalities for Monte-Carlo CO2 and NOx samples (impacts are linear)."""
    co2_ratio = np.asarray(annual_co2_kg) / set1["annual_co2_kg"]
    nox_ratio = np.asarray(annual_nox_kg) / set1["annual_nox_kg"]
    nox_driven = set4["cost_nox_usd"] + set4["cost_o3_usd"] + set4["cost_pm_usd"]
    total = (set4["cost_co2_usd"] * co2_ratio + nox_driven * nox_ratio
             + set4["cost_contrail_usd"])
    mortalities = set4["mortalities_total"] * nox_ratio
    return {"cost_total_usd": total, "mortalities_total": mortalities}
