"""Set 1, basic method: great-circle mission, Breguet fuel burn and BFFM2 emission indices."""

import math
import numpy as np

from src import config


R_EARTH_KM   = 6371.0
G0           = 9.80665
R_AIR        = 287.05
GAMMA_AIR    = 1.4
T_SEA_LEVEL  = 288.15
P_SEA_LEVEL  = 101325.0
FT_TO_M      = 0.3048


def great_circle_distance_km(lat1, lon1, lat2, lon2):
    """Great-circle distance (km) by the spherical law of cosines."""
    f1, f2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)

    central_angle = math.acos(
        math.sin(f1) * math.sin(f2)
        + math.cos(f1) * math.cos(f2) * math.cos(dlon)
    )
    return R_EARTH_KM * central_angle


def isa_conditions(altitude_m):
    """ISA temperature (K) and pressure (Pa) at altitude_m, valid to 20 km."""
    h = np.asarray(altitude_m, dtype=float)
    T_trop = T_SEA_LEVEL - 0.0065 * np.minimum(h, 11000.0)
    p_trop = P_SEA_LEVEL * (T_trop / T_SEA_LEVEL) ** (G0 / (R_AIR * 0.0065))
    p_11km = 22632.1
    p_strat = p_11km * np.exp(-G0 * (h - 11000.0) / (R_AIR * 216.65))
    T = np.where(h <= 11000.0, T_trop, 216.65)
    p = np.where(h <= 11000.0, p_trop, p_strat)
    if T.ndim == 0:
        return float(T), float(p)
    return T, p


def cruise_mission():
    """Distance, cruise conditions, airspeed and flight time of the basic mission."""
    ac = config.aircraft()
    rt = config.route()

    _, lat1, lon1 = config.AIRPORTS[rt["origin"]]
    _, lat2, lon2 = config.AIRPORTS[rt["destination"]]

    distance_km = great_circle_distance_km(lat1, lon1, lat2, lon2)

    cruise_altitude_m = ac["cruise_alt_ft"] * FT_TO_M
    T, p = isa_conditions(cruise_altitude_m)

    speed_of_sound = math.sqrt(GAMMA_AIR * R_AIR * T)
    true_airspeed = ac["cruise_mach"] * speed_of_sound

    flight_time_s = (distance_km * 1000.0) / true_airspeed

    return {
        "distance_km":       distance_km,
        "cruise_altitude_m": cruise_altitude_m,
        "temperature_K":     T,
        "pressure_Pa":       p,
        "mach":              ac["cruise_mach"],
        "true_airspeed_ms":  true_airspeed,
        "flight_time_s":     flight_time_s,
    }


def aircraft_masses():
    """OEW (MTOW - max payload - max fuel), payload and landing mass, kg."""
    ac = config.aircraft()
    rt = config.route()
    pax_kg = config.FUEL["passenger_mass_kg"]

    max_payload_kg = pax_kg * ac["seats"]
    oew_kg = ac["mtow_kg"] - max_payload_kg - ac["fuel_capacity_kg"]
    payload_kg = pax_kg * ac["seats"] * rt["load_factor"]
    return {
        "oew_kg":          oew_kg,
        "payload_kg":      payload_kg,
        "landing_mass_kg": oew_kg + payload_kg,
    }


def cruise_fuel_kg(distance_km):
    """Cruise fuel per flight (kg) from the Breguet range equation."""
    ac = config.aircraft()
    fuel = config.FUEL

    landing_mass_kg = aircraft_masses()["landing_mass_kg"]

    lcv_J_kg = fuel["lcv_MJ_kg"] * 1e6
    C = G0 / (ac["cruise_LD"] * lcv_J_kg * fuel["eta_overall"])

    distance_m = distance_km * 1000.0
    fuel_kg = landing_mass_kg * (math.exp(C * distance_m) - 1.0)
    return fuel_kg


def _loglog_interp(fuel_flows, values, query_flow):
    """Log-log interpolation (linear if any value is zero), clamped at the ends."""
    fuel_flows = np.asarray(fuel_flows, dtype=float)
    values = np.asarray(values, dtype=float)
    order = np.argsort(fuel_flows)
    x, y = fuel_flows[order], values[order]
    q = np.asarray(query_flow, dtype=float)
    if np.all(y > 0.0):
        return 10.0 ** np.interp(np.log10(q), np.log10(x), np.log10(y))
    return np.interp(q, x, y)


def bffm2_emission_indices(fuel_flow_per_engine, T, p, mach, humidity=0.0):
    """BFFM2 cruise EIs: NOx (g/kg), nvPM number (#/kg) and mass (mg/kg)."""
    eng = config.engine()

    theta = np.asarray(T, dtype=float) / T_SEA_LEVEL
    delta = np.asarray(p, dtype=float) / P_SEA_LEVEL

    ff_ref = (np.asarray(eng["fuel_flow_kg_s"])
              * np.asarray(config.BFFM2_INSTALLATION_FACTORS))

    ff_sl = (np.asarray(fuel_flow_per_engine, dtype=float) / delta
             * theta ** 3.8 * np.exp(0.2 * np.asarray(mach, dtype=float) ** 2))

    ei_nox_sl = _loglog_interp(ff_ref, eng["nox_ei_g_kg"], ff_sl)
    ei_num_sl = _loglog_interp(ff_ref, eng["nvpm_num_kg"], ff_sl)
    ei_mass_sl = _loglog_interp(ff_ref, eng["nvpm_mass_mg_kg"], ff_sl)

    H = -19.0 * (humidity - 0.0063)
    ei_nox = ei_nox_sl * np.sqrt(delta ** 1.02 / theta ** 3.3) * np.exp(H)

    # nvPM: sea-level EIs, no altitude correction (basic method)
    return ei_nox, ei_num_sl, ei_mass_sl


def bffm2_cruise_indices(mission, humidity=0.0, fuel_per_flight=None):
    """Cruise emission indices for the basic single-segment mission."""
    eng = config.engine()

    if fuel_per_flight is None:
        fuel_per_flight = cruise_fuel_kg(mission["distance_km"])
    total_fuel_flow = fuel_per_flight / mission["flight_time_s"]
    fuel_flow_per_engine = total_fuel_flow / eng["count"]

    ei_nox, ei_num, ei_mass = bffm2_emission_indices(
        fuel_flow_per_engine, mission["temperature_K"], mission["pressure_Pa"],
        mission["mach"], humidity)

    return {
        "fuel_per_flight_kg":   fuel_per_flight,
        "fuel_flow_per_engine": fuel_flow_per_engine,
        "ei_nox_g_kg":          float(ei_nox),
        "ei_nvpm_num_per_kg":   float(ei_num),
        "ei_nvpm_mass_mg_kg":   float(ei_mass),
    }


def compute_annual_cruise_emissions():
    """Annual cruise fuel, CO2, NOx and nvPM (basic method)."""
    fuel = config.FUEL
    ops = config.OPERATIONS

    mission = cruise_mission()
    idx = bffm2_cruise_indices(mission)

    fuel_per_flight = idx["fuel_per_flight_kg"]
    co2_per_flight = fuel["ei_co2"] * fuel_per_flight
    nox_per_flight = (idx["ei_nox_g_kg"] / 1000.0) * fuel_per_flight
    nvpm_per_flight = idx["ei_nvpm_num_per_kg"] * fuel_per_flight
    nvpm_mass_per_flight = idx["ei_nvpm_mass_mg_kg"] * 1e-6 * fuel_per_flight

    flights_per_year = ops["flights_per_day"] * ops["days_per_year"]

    results = {
        "method":             "BASIC (great circle, Breguet, BFFM2)",
        "airline":            config.SELECTED_AIRLINE,
        "distance_km":        mission["distance_km"],
        "flight_time_hr":     mission["flight_time_s"] / 3600.0,
        "flights_per_year":   flights_per_year,
        "cruise_altitude_m":  mission["cruise_altitude_m"],
        "ei_nox_g_kg":        idx["ei_nox_g_kg"],
        "ei_nvpm_num_per_kg": idx["ei_nvpm_num_per_kg"],
        "ei_nvpm_mass_mg_kg": idx["ei_nvpm_mass_mg_kg"],
        "fuel_per_flight_kg": fuel_per_flight,
        "nox_per_flight_kg":  nox_per_flight,
        "annual_fuel_kg":     fuel_per_flight * flights_per_year,
        "annual_co2_kg":      co2_per_flight * flights_per_year,
        "annual_nox_kg":      nox_per_flight * flights_per_year,
        "annual_nvpm_number": nvpm_per_flight * flights_per_year,
        "annual_nvpm_mass_kg": nvpm_mass_per_flight * flights_per_year,
    }
    return results
