"""Set 3: contrails, from the pre-computed pyContrails energy forcing."""

import os
import numpy as np

from src import config

EFFICACY       = 0.42        # contrail cirrus ERF/RF (Lee et al. 2021), as in Teoh et al. (2020)
AGWP_CO2_100   = 8.8e-14     # W m^-2 yr per kg CO2
A_EARTH        = 5.1e14
SEC_PER_YEAR   = 365.25 * 24 * 3600

_AGWP_CO2_J_PER_KG = AGWP_CO2_100 * A_EARTH * SEC_PER_YEAR
CO2EQ_KG_PER_JOULE = EFFICACY / _AGWP_CO2_J_PER_KG


def compute_contrails(data_dir):
    """Warming and cooling fractions and the annual contrail CO2-equivalent."""
    contrail_dir = os.path.join(data_dir, "QAEI_Contrails")
    data_name = config.route()["data_name"]
    ops = config.OPERATIONS

    ef_all = []
    distance_km = None
    for month in range(1, 13):
        fname = f"{data_name}_{month:02d}.npz"
        with np.load(os.path.join(contrail_dir, fname)) as f:
            ef_all.append(f["ef"])
            distance_km = float(f["distance_in_km"])
    ef = np.concatenate(ef_all)

    warming_fraction = np.mean(ef > 0.0)
    cooling_fraction = np.mean(ef < 0.0)
    no_contrail_fraction = np.mean(ef == 0.0)

    # Return flights take the simulated outbound forcing (spec, Appendix B).
    mean_ef_J = ef.mean()
    flights_per_year = ops["flights_per_day"] * ops["days_per_year"]
    annual_co2eq_kg = mean_ef_J * flights_per_year * CO2EQ_KG_PER_JOULE

    return {
        "distance_km":             distance_km,
        "n_days":                  len(ef),
        "mean_ef_J":               mean_ef_J,
        "mean_ef_J_per_km":        mean_ef_J / distance_km,
        "warming_fraction_pct":    warming_fraction * 100.0,
        "cooling_fraction_pct":    cooling_fraction * 100.0,
        "no_contrail_fraction_pct": no_contrail_fraction * 100.0,
        "contrail_co2eq_tonnes":   annual_co2eq_kg / 1000.0,
    }
