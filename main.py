"""QAEI airline impact tool.

Usage: python3 main.py path/to/data
"""

import sys
import os
import numpy as np

from src import config
from src import emissions
from src import composition
from src import contrails
from src import impact
from src import performance
from src import scenarios
from src import plotting
from src import gridding

REQUIRED_SUBDIRS = ("GC_Output", "QAEI_Contrails")


def main():
    data_dir = _data_dir_from_args()
    _print_header(data_dir)

    set3 = contrails.compute_contrails(data_dir)

    print("\n### BASIC methods -> Results_Basic/ ###")
    set1_basic = emissions.compute_annual_cruise_emissions()
    basic = run_pipeline(data_dir, "Results_Basic", set1_basic, set3,
                         _basic_fuel_grid(set1_basic))

    print("\n### ADVANCED method -> Results_Advanced/ ###")
    set1_adv = performance.compute_annual_cruise_emissions_ps()
    advanced = run_pipeline(data_dir, "Results_Advanced", set1_adv, set3,
                            _advanced_fuel_grid(set1_adv), basic=basic)

    print("\n### Basic vs advanced comparison ###")
    for label, key, fmt in _COMPARISON_ROWS:
        b, a = _lookup(basic, key), _lookup(advanced, key)
        print(f"  {label:<26}: basic {b:{fmt}} | advanced {a:{fmt}} | {(a - b) / b * 100:+.1f}%")
    unc = advanced["uncertainty"]
    print(f"  Advanced fuel/flight 5-95%: {unc['fuel_p5']:,.0f} - {unc['fuel_p95']:,.0f} kg")
    print(f"  Advanced total cost 5-95% : ${unc['cost_p5'] / 1e6:,.1f}M - ${unc['cost_p95'] / 1e6:,.1f}M")
    print("\nDone.")


def run_pipeline(data_dir, out_dir, set1, set3, fuel_grid, basic=None):
    """Run Sets 2 and 4 for one Set 1 result and write the maps and output files."""
    os.makedirs(out_dir, exist_ok=True)
    print(f"  Set 1: fuel {set1['fuel_per_flight_kg']:,.0f} kg/flight, "
          f"NOx {set1['annual_nox_kg']:.3e} kg/yr")

    set2 = composition.compute_composition(data_dir, set1["annual_nox_kg"])
    print(f"  Set 2: global O3 {set2['global_o3_change_Tg']:.3e} Tg")

    set4 = impact.compute_impact(set1, set2, set3)
    print(f"  Set 4: {set4['mortalities_total']:.2f} deaths/yr, "
          f"total cost ${set4['cost_total_usd'] / 1e6:,.1f}M/yr")

    uncertainty = _uncertainty(set1, set4) if "mc" in set1 else None

    sc = scenarios.compute_scenarios(set1, set2, set3, set4)
    if "mc" in set1:
        sc["env_saving_p5_p95_usd"] = _saf_saving_range(set1, sc)
    print(f"  SAF: env saving ${sc['env_saving_usd'] / 1e6:.2f}M, extra fuel "
          f"${sc['extra_fuel_cost_usd'] / 1e6:.2f}M -> net "
          f"${sc['net_benefit_usd'] / 1e6:+.2f}M/yr "
          f"({'favourable' if sc['saf_recommended'] else 'unfavourable'})")

    plotting.plot_surface_cubed_sphere(
        set2["grid_path"], set2["d_o3_sfc_pptv"],
        "Change in surface ozone (pptv)", os.path.join(out_dir, "Ozone.png"))
    plotting.plot_surface_cubed_sphere(
        set2["grid_path"], set2["d_pm_sfc_ngm3"],
        "Change in surface PM$_{2.5}$ (ng m$^{-3}$)", os.path.join(out_dir, "PM.png"))
    plotting.plot_fuelburn_map(fuel_grid, os.path.join(out_dir, "Fuelburn.png"))
    plotting.plot_saf_breakeven(sc, os.path.join(out_dir, "SAF_breakeven.png"))
    if uncertainty is not None and basic is not None:
        plotting.plot_advanced_summary(set1, basic["set1"], uncertainty,
                                       os.path.join(out_dir, "Advanced_summary.png"))
    gridding.write_netcdf(fuel_grid, os.path.join(out_dir, "Fuelburn_3D.nc"),
                          f"QAEI annual cruise fuel burn, {set1['method']}")

    results = {"set1": set1, "set2": set2, "set3": set3, "set4": set4,
               "scenarios": sc, "uncertainty": uncertainty}
    write_numerical(out_dir, results, basic)
    write_scenarios(out_dir, set1, sc)
    print(f"  -> {out_dir}/: numerical.dat, scenarios.dat, Fuelburn.png, Ozone.png, "
          "PM.png, Fuelburn_3D.nc")
    return results


def _uncertainty(set1, set4):
    """Monte-Carlo percentiles of fuel, NOx, mortalities and cost."""
    mc = set1["mc"]
    prop = impact.propagate_samples(set1, set4, mc["annual_co2_kg"], mc["annual_nox_kg"])
    fuel = mc["fuel_per_flight_kg"]
    pct = lambda x: np.percentile(x, [5, 50, 95])
    f5, f50, f95 = pct(fuel)
    n5, _, n95 = pct(mc["annual_nox_kg"])
    c5, c50, c95 = pct(prop["cost_total_usd"])
    m5, _, m95 = pct(prop["mortalities_total"])
    return {
        "n_samples": mc["n_samples"],
        "fuel_mean": float(fuel.mean()), "fuel_sd": float(fuel.std()),
        "fuel_p5": f5, "fuel_p50": f50, "fuel_p95": f95,
        "nox_p5": n5, "nox_p95": n95,
        "cost_p5": c5, "cost_p50": c50, "cost_p95": c95,
        "mort_p5": m5, "mort_p95": m95,
        "contributions": mc["contributions"],
    }


def _saf_saving_range(set1, sc):
    """Monte-Carlo 5-95% SAF environmental saving (NOx-driven terms scale with NOx)."""
    nox_ratio = set1["mc"]["annual_nox_kg"] / set1["annual_nox_kg"]
    saving = ((sc["saving_air_usd"] + sc["saving_nox_usd"]) * nox_ratio
              + sc["saving_contrail_usd"])
    return np.percentile(saving, [5, 95])


def _route_coords():
    rt = config.route()
    _, lat1, lon1 = config.AIRPORTS[rt["origin"]]
    _, lat2, lon2 = config.AIRPORTS[rt["destination"]]
    return lat1, lon1, lat2, lon2


def _basic_fuel_grid(set1):
    """Fuel spread evenly along the great circle at the basic cruise level."""
    lat1, lon1, lat2, lon2 = _route_coords()
    n = config.ADVANCED["n_segments"]
    legs_per_year = set1["flights_per_year"] / 2.0
    seg_fuel = np.full(n, set1["fuel_per_flight_kg"] / n * legs_per_year)
    seg_alt = np.full(n, set1["cruise_altitude_m"])
    grid = gridding.empty_grid()
    gridding.add_leg(grid, lat1, lon1, lat2, lon2, seg_alt, seg_fuel)
    gridding.add_leg(grid, lat2, lon2, lat1, lon1, seg_alt, seg_fuel)
    return grid


def _advanced_fuel_grid(set1):
    """Each segment's fuel at its own flight level."""
    grid = gridding.empty_grid()
    for leg in set1["legs"].values():
        lat1, lon1, lat2, lon2 = leg["coords"]
        gridding.add_leg(grid, lat1, lon1, lat2, lon2,
                         leg["alt_ft"][:, 0] * emissions.FT_TO_M,
                         leg["fuel_kg"][:, 0] * set1["legs_per_year"])
    return grid


def _line(f, label, value, units=""):
    unit_txt = f"[{units}]" if units else ""
    f.write(f"{label:<36}{unit_txt:<14}: {value}\n")


def write_numerical(out_dir, r, basic=None):
    """Write all results for one run to out_dir/numerical.dat."""
    s1, s2, s3, s4 = r["set1"], r["set2"], r["set3"], r["set4"]
    ac, eng, rt = config.aircraft(), config.engine(), config.route()
    advanced = "mc" in s1

    with open(os.path.join(out_dir, "numerical.dat"), "w") as f:
        f.write(f"QAEI numerical results - {'ADVANCED' if advanced else 'BASIC'} methods\n")
        f.write(f"Method: {s1['method']}\n")
        f.write("=" * 72 + "\n")
        _line(f, "Airline", f"{s1['airline']} ({ac['name']}, {eng['count']} x {eng['name']})")
        _line(f, "Route", f"{rt['origin']} <-> {rt['destination']}, "
                          f"{config.OPERATIONS['flights_per_day']} flights/day, "
                          f"load factor {rt['load_factor']:.0%}")
        _line(f, "Great-circle distance", f"{s1['distance_km']:.1f}", "km")
        _line(f, "Cruise flight time (mean)", f"{s1['flight_time_hr']:.2f}", "hr")
        _line(f, "Flights per year", f"{s1['flights_per_year']:.1f}", "-")
        _line(f, "Cruise altitude (fuel-weighted)", f"{s1['cruise_altitude_m']:.0f}", "m")

        f.write("\n-- Set 1: annual cruise emissions --\n")
        _line(f, "Fuel burn per flight", f"{s1['fuel_per_flight_kg']:.1f}", "kg")
        if advanced:
            for leg, v in s1["fuel_per_leg_kg"].items():
                _line(f, f"  {leg} leg", f"{v:.1f}  ({s1['profiles'][leg]})", "kg")
            _line(f, "Mean cruise L/D (fuel-weighted)", f"{s1['mean_LD']:.2f}", "-")
            _line(f, "Mean overall efficiency", f"{s1['mean_eta']:.4f}", "-")
        _line(f, "Cruise NOx emission index", f"{s1['ei_nox_g_kg']:.3f}", "g/kg")
        _line(f, "Cruise nvPM number EI", f"{s1['ei_nvpm_num_per_kg']:.3e}", "#/kg")
        _line(f, "Cruise nvPM mass EI", f"{s1['ei_nvpm_mass_mg_kg']:.3f}", "mg/kg")
        _line(f, "Total fuel burn", f"{s1['annual_fuel_kg']:.4e}", "kg/yr")
        _line(f, "Total CO2", f"{s1['annual_co2_kg']:.4e}", "kg/yr")
        _line(f, "Total NOx (NO2 mass basis)", f"{s1['annual_nox_kg']:.4e}", "kg/yr")
        _line(f, "Total nvPM number", f"{s1['annual_nvpm_number']:.4e}", "#/yr")
        _line(f, "Total nvPM mass", f"{s1['annual_nvpm_mass_kg']:.2f}", "kg/yr")

        f.write("\n-- Set 2: atmospheric composition --\n")
        _line(f, "Scale factor (NOx / 28.1 Gg)", f"{s2['scale_factor']:.4e}", "-")
        _line(f, "Total change in global ozone", f"{s2['global_o3_change_Tg']:.4e}", "Tg")
        _line(f, "Pop-weighted surface ozone change", f"{s2['o3_exposure_pptv']:.4e}", "pptv")
        _line(f, "Pop-weighted surface PM2.5 change", f"{s2['pm_exposure_ngm3']:.4e}", "ng/m3")

        f.write("\n-- Set 3: contrails --\n")
        _line(f, "Flights with net-warming contrail", f"{s3['warming_fraction_pct']:.1f}", "%")
        _line(f, "Flights with net-cooling contrail", f"{s3['cooling_fraction_pct']:.1f}", "%")
        _line(f, "Flights with no persistent contrail", f"{s3['no_contrail_fraction_pct']:.1f}", "%")
        _line(f, "Mean contrail energy forcing", f"{s3['mean_ef_J']:.4e}", "J/flight")
        _line(f, "Mean contrail energy forcing per km", f"{s3['mean_ef_J_per_km']:.4e}", "J/km")
        _line(f, "Climate impact due to contrails", f"{s3['contrail_co2eq_tonnes']:.1f}", "tCO2eq/yr")

        f.write("\n-- Set 4: impact and valuation --\n")
        _line(f, "Ozone mortalities", f"{s4['mortalities_o3']:.3f}", "deaths/yr")
        _line(f, "PM2.5 mortalities", f"{s4['mortalities_pm']:.3f}", "deaths/yr")
        _line(f, "Total ozone + PM2.5 mortalities", f"{s4['mortalities_total']:.3f}", "deaths/yr")
        _line(f, "Climate impact: CO2", f"{s4['co2_tonnes']:.4e}", "tCO2/yr")
        _line(f, "Climate impact: NOx (GWP100)", f"{s4['nox_co2eq_tonnes']:.4e}", "tCO2eq/yr")
        _line(f, "Climate impact due to CO2 + NOx", f"{s4['climate_co2nox_tonnes']:.4e}", "tCO2eq/yr")
        _line(f, "Climate impact incl. contrails", f"{s4['climate_total_tonnes']:.4e}", "tCO2eq/yr")
        f.write("Monetary value (USD2024 per year):\n")
        _line(f, "  Climate     - CO2", f"{s4['cost_co2_usd']:.4e}", "USD/yr")
        _line(f, "  Climate     - NOx", f"{s4['cost_nox_usd']:.4e}", "USD/yr")
        _line(f, "  Climate     - contrails", f"{s4['cost_contrail_usd']:.4e}", "USD/yr")
        _line(f, "  Climate     - subtotal", f"{s4['cost_climate_usd']:.4e}", "USD/yr")
        _line(f, "  Air quality - ozone", f"{s4['cost_o3_usd']:.4e}", "USD/yr")
        _line(f, "  Air quality - PM2.5", f"{s4['cost_pm_usd']:.4e}", "USD/yr")
        _line(f, "  Air quality - subtotal", f"{s4['cost_air_quality_usd']:.4e}", "USD/yr")
        _line(f, "  TOTAL", f"{s4['cost_total_usd']:.4e}", "USD/yr")

        if advanced:
            u = r["uncertainty"]
            f.write(f"\n-- Uncertainty (Monte-Carlo, {u['n_samples']} samples) --\n")
            _line(f, "Fuel per flight, mean +/- 1 sd",
                  f"{u['fuel_mean']:.0f} +/- {u['fuel_sd']:.0f}", "kg")
            _line(f, "Fuel per flight, 5-50-95%",
                  f"{u['fuel_p5']:.0f} - {u['fuel_p50']:.0f} - {u['fuel_p95']:.0f}", "kg")
            _line(f, "Total NOx, 5-95%", f"{u['nox_p5']:.4e} - {u['nox_p95']:.4e}", "kg/yr")
            _line(f, "Total mortalities, 5-95%",
                  f"{u['mort_p5']:.3f} - {u['mort_p95']:.3f}", "deaths/yr")
            _line(f, "Total cost, 5-50-95%",
                  f"{u['cost_p5']:.4e} - {u['cost_p50']:.4e} - {u['cost_p95']:.4e}", "USD/yr")
            f.write("Share of fuel-burn variance from each input (r^2):\n")
            for name, label in performance.MC_INPUT_LABELS.items():
                _line(f, f"  {label}", f"{u['contributions'][name]:.3f}", "-")

        if basic is not None:
            f.write("\n-- Comparison with the basic method (advanced vs basic) --\n")
            for label, key, fmt in _COMPARISON_ROWS:
                b, a = _lookup(basic, key), _lookup(r, key)
                _line(f, label, f"basic {b:{fmt}} | advanced {a:{fmt}} | {(a - b) / b * 100:+.2f}%")


def write_scenarios(out_dir, set1, sc):
    """Write the BAU vs SAF comparison to out_dir/scenarios.dat."""
    s4 = sc["set4_saf"]
    with open(os.path.join(out_dir, "scenarios.dat"), "w") as f:
        f.write("QAEI scenario comparison: conventional jet fuel (BAU) vs sulphur-free SAF\n")
        f.write(f"Method: {set1['method']}\n")
        f.write("SAF: 50% fewer particles, 5% less NOx, twice the fuel price\n")
        f.write("=" * 72 + "\n")
        _line(f, "Jet fuel price (BAU)", f"{sc['fuel_price_usd_per_kg']:.2f}", "USD/kg")
        _line(f, "Contrail forcing factor with SAF", f"{sc['contrail_factor']:.3f}", "-")
        _line(f, "BAU environmental cost", f"{sc['env_cost_bau_usd']:.4e}", "USD/yr")
        _line(f, "SAF environmental cost", f"{sc['env_cost_saf_usd']:.4e}", "USD/yr")
        _line(f, "  SAF climate - CO2", f"{s4['cost_co2_usd']:.4e}", "USD/yr")
        _line(f, "  SAF climate - NOx", f"{s4['cost_nox_usd']:.4e}", "USD/yr")
        _line(f, "  SAF climate - contrails", f"{s4['cost_contrail_usd']:.4e}", "USD/yr")
        _line(f, "  SAF air quality - ozone", f"{s4['cost_o3_usd']:.4e}", "USD/yr")
        _line(f, "  SAF air quality - PM2.5", f"{s4['cost_pm_usd']:.4e}", "USD/yr")
        _line(f, "  SAF mortalities", f"{s4['mortalities_total']:.3f}", "deaths/yr")
        _line(f, "BAU fuel cost", f"{sc['fuel_cost_bau_usd']:.4e}", "USD/yr")
        _line(f, "SAF fuel cost", f"{sc['fuel_cost_saf_usd']:.4e}", "USD/yr")
        _line(f, "BAU total (environment + fuel)", f"{sc['total_bau_usd']:.4e}", "USD/yr")
        _line(f, "SAF total (environment + fuel)", f"{sc['total_saf_usd']:.4e}", "USD/yr")
        f.write("\n")
        _line(f, "Environmental saving from SAF", f"{sc['env_saving_usd']:.4e}", "USD/yr")
        _line(f, "  (contrails held fixed)", f"{sc['env_saving_contrails_fixed_usd']:.4e}", "USD/yr")
        if "env_saving_p5_p95_usd" in sc:
            lo, hi = sc["env_saving_p5_p95_usd"]
            _line(f, "  (Monte-Carlo 5-95%)", f"{lo:.4e} - {hi:.4e}", "USD/yr")
        _line(f, "Extra fuel cost of SAF", f"{sc['extra_fuel_cost_usd']:.4e}", "USD/yr")
        _line(f, "Net cost-benefit of SAF", f"{sc['net_benefit_usd']:.4e}", "USD/yr")
        _line(f, "  (contrails held fixed)", f"{sc['net_benefit_contrails_fixed_usd']:.4e}", "USD/yr")
        _line(f, "SAF recommended on cost-benefit", f"{sc['saf_recommended']}")
        _line(f, "Break-even lifecycle CO2 cut needed", f"{sc['breakeven_lifecycle_co2_cut'] * 100:.1f}", "%")
        _line(f, "Break-even SAF price (x jet fuel)", f"{sc['breakeven_price_factor']:.3f}", "-")
        _line(f, "Break-even VSL (x base)", f"{sc['breakeven_vsl_factor']:.2f}", "-")
        for label, value in sc["valuation_net_benefit_usd"].items():
            _line(f, f"Net cost-benefit, {label}", f"{value:.4e}", "USD/yr")
        _line(f, "SO2 avoided (not monetised)", f"{sc['so2_avoided_kg']:.4e}", "kg/yr")


_COMPARISON_ROWS = [
    ("Fuel per flight [kg]", ("set1", "fuel_per_flight_kg"), ",.0f"),
    ("Cruise NOx EI [g/kg]", ("set1", "ei_nox_g_kg"), ".3f"),
    ("Cruise nvPM number EI [#/kg]", ("set1", "ei_nvpm_num_per_kg"), ".3e"),
    ("Cruise nvPM mass EI [mg/kg]", ("set1", "ei_nvpm_mass_mg_kg"), ".3f"),
    ("Annual NOx [kg/yr]", ("set1", "annual_nox_kg"), ",.0f"),
    ("Annual CO2 [kg/yr]", ("set1", "annual_co2_kg"), ",.0f"),
    ("Mortalities [deaths/yr]", ("set4", "mortalities_total"), ".3f"),
    ("Total cost [USD/yr]", ("set4", "cost_total_usd"), ",.0f"),
]


def _lookup(results, key):
    return results[key[0]][key[1]]


def _data_dir_from_args():
    if len(sys.argv) < 2:
        print("Usage: python3 main.py path/to/data")
        print("  (the QAEI input-data folder, containing GC_Output and QAEI_Contrails)")
        sys.exit(1)
    data_dir = sys.argv[1]
    if not os.path.isdir(data_dir):
        print(f"ERROR: data folder not found: {data_dir}")
        sys.exit(1)
    missing = [d for d in REQUIRED_SUBDIRS if not os.path.isdir(os.path.join(data_dir, d))]
    if missing:
        print(f"ERROR: {data_dir} is missing the folder(s): {', '.join(missing)}")
        sys.exit(1)
    return data_dir


def _print_header(data_dir):
    ac, eng, rt = config.aircraft(), config.engine(), config.route()
    print("=" * 60)
    print("QAEI airline impact tool")
    print("=" * 60)
    print(f"Airline type : {config.SELECTED_AIRLINE}")
    print(f"Aircraft     : {ac['name']}")
    print(f"Engines      : {eng['count']} x {eng['name']}")
    print(f"Route        : {config.AIRPORTS[rt['origin']][0]} <-> "
          f"{config.AIRPORTS[rt['destination']][0]}")
    print(f"Operations   : {config.OPERATIONS['flights_per_day']} flights/day, "
          f"load factor {rt['load_factor'] * 100:.0f}%")
    print(f"Data folder  : {data_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
