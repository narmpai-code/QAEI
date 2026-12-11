"""Input data and assumptions: Tutorial 1 data cards and the specification."""

SELECTED_AIRLINE = "legacy"  # "budget", "premium" or "legacy"


# (name, latitude, longitude) in decimal degrees
AIRPORTS = {
    "STN": ("London Stansted",     51.8850,   0.2350),
    "BER": ("Berlin Brandenburg",  52.3667,  13.5033),
    "LAX": ("Los Angeles",         33.9425, -118.4081),
    "JMK": ("Mykonos",             37.4350,  25.3481),
    "LHR": ("London Heathrow",     51.4775,  -0.4614),
    "BOS": ("Boston Logan",        42.3631, -71.0064),
}


# Tutorial 1 data cards; cruise_alt_ft (basic method) and ps_type are added.
AIRCRAFT = {
    "budget": {
        "name":            "Boeing 737 MAX 8",
        "mtow_kg":         82_600,
        "fuel_capacity_kg": 20_700,
        "cruise_mach":     0.79,
        "range_km":        6_500,
        "ceiling_ft":      41_000,
        "seats":           178,
        "cruise_LD":       18,
        "wingspan_m":      35.92,
        "cruise_alt_ft":   35_000,
        "ps_type":         "B38M",
    },
    "premium": {
        "name":            "Gulfstream G650ER",
        "mtow_kg":         47_000,
        "fuel_capacity_kg": 21_900,
        "cruise_mach":     0.88,
        "range_km":        13_900,
        "ceiling_ft":      51_000,
        "seats":           19,
        "cruise_LD":       17,
        "wingspan_m":      30.35,
        "cruise_alt_ft":   45_000,
        "ps_type":         None,
    },
    "legacy": {
        "name":            "Airbus A321neo",
        "mtow_kg":         97_000,
        "fuel_capacity_kg": 26_300,
        "cruise_mach":     0.78,
        "range_km":        7_400,
        "ceiling_ft":      40_000,
        "seats":           206,
        "cruise_LD":       20,
        "wingspan_m":      35.80,
        "cruise_alt_ft":   35_000,
        "ps_type":         "A21N",
    },
}


# ICAO databank (Tutorial 1); lists are [take-off, climb-out, approach, idle].
ENGINES = {
    "budget": {
        "name":            "CFM International LEAP-1B",
        "icao_uid":        "01P20CM136",
        "bypass_ratio":    8.3,
        "opr":             40.5,
        "rated_thrust_kN": 124.7,
        "count":           2,
        "fuel_flow_kg_s":  [1.014, 0.826, 0.273, 0.095],
        "nox_ei_g_kg":     [55.26, 23.26, 11.59, 4.59],
        "nvpm_mass_mg_kg": [0.0,   0.0,   3.2,   0.2],
        "nvpm_num_kg":     [2.80e10, 2.62e10, 1.11e14, 2.00e13],
    },
    "premium": {
        "name":            "Rolls-Royce BR725",
        "icao_uid":        "01P11BR016",
        "bypass_ratio":    4.4,
        "opr":             26.2,
        "rated_thrust_kN": 75.7,
        "count":           2,
        "fuel_flow_kg_s":  [0.789, 0.650, 0.221, 0.085],
        "nox_ei_g_kg":     [16.92, 13.32, 7.81, 3.38],
        "nvpm_mass_mg_kg": [216.7, 227.3, 20.8, 22.4],
        "nvpm_num_kg":     [1.13e15, 1.65e15, 1.09e15, 1.34e15],
    },
    "legacy": {
        "name":            "Pratt & Whitney PW1100G",
        "icao_uid":        "01P22PW165",
        "bypass_ratio":    11.6,
        "opr":             38.1,
        "rated_thrust_kN": 147.3,
        "count":           2,
        "fuel_flow_kg_s":  [1.023, 0.839, 0.279, 0.099],
        "nox_ei_g_kg":     [28.88, 22.01, 10.79, 5.74],
        "nvpm_mass_mg_kg": [37.7, 31.4, 0.4, 2.7],
        "nvpm_num_kg":     [3.12e14, 4.01e14, 4.07e13, 3.25e14],
    },
}

BFFM2_INSTALLATION_FACTORS = [1.010, 1.013, 1.020, 1.100]  # DuBois & Paynter (2006)


ROUTES = {
    "budget":  {"origin": "STN", "destination": "BER", "load_factor": 0.99, "data_name": "EUR"},
    "premium": {"origin": "LAX", "destination": "JMK", "load_factor": 0.60, "data_name": "LONG"},
    "legacy":  {"origin": "LHR", "destination": "BOS", "load_factor": 0.80, "data_name": "ATLANTIC"},
}


FUEL = {
    "lcv_MJ_kg":       43.2,
    "ei_co2":          3.16,
    "ei_h2o":          1.24,
    "ei_so2":          1.176e-3,
    "ei_so4":          3.6e-5,
    "passenger_mass_kg": 100,
    "eta_overall":     0.30,
    "price_usd_per_kg": 0.78,  # IATA 2024: USD 99/bbl, 159 L/bbl, 0.80 kg/L
    "lifecycle_g_co2e_per_MJ": 89.0,  # CORSIA fossil jet fuel baseline
}

SAF = {
    "nvpm_factor":  0.50,
    "nox_factor":   0.95,
    "cost_factor":  2.0,
    "contrail_rf_factor": 0.80,  # 50% fewer particles: -20% (Rubin-Zuzic 2025), -21% (Burkhardt 2018)
}


OPERATIONS = {
    "flights_per_day": 2,  # one round trip
    "days_per_year":   365.25,
}

QAEI_REFERENCE_NOX_GG = 28.1  # NOx emission of the GC_Output runs, Gg/yr


ADVANCED = {
    "flight_levels_even": [300, 320, 340, 360, 380],  # westbound
    "flight_levels_odd":  [310, 330, 350, 370, 390],  # eastbound
    "n_segments":          200,
    "engine_deterioration": 0.025,  # pycontrails default
    "mc_samples":          2000,
    "mc_seed":             0,
}

# Monte-Carlo inputs: 1-sigma values, or a uniform range
UNCERTAINTY = {
    "mach_sd":          0.01,
    "isa_dev_sd_K":     5.0,
    "oew_sd_frac":      0.03,
    "pax_mass_sd_kg":   5.0,
    "deterioration_range": (0.0, 0.05),
    "model_sd_frac":    0.05,  # Poll & Schumann (2021): fuel-flow error within 5%
}


def aircraft():
    """Aircraft data card for the selected airline."""
    return AIRCRAFT[SELECTED_AIRLINE]


def engine():
    """Engine data card for the selected airline."""
    return ENGINES[SELECTED_AIRLINE]


def route():
    """Route of the selected airline."""
    return ROUTES[SELECTED_AIRLINE]
