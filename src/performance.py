"""Set 1, advanced method: Poll-Schumann step-climb cruise (pycontrails),
per-segment BFFM2 NOx and MEEM2 nvPM, and Monte-Carlo uncertainty.
"""

import math
import numpy as np

from src import config
from src import emissions

G0 = emissions.G0
GAMMA_AIR = emissions.GAMMA_AIR
R_AIR = emissions.R_AIR
FT_TO_M = emissions.FT_TO_M


def _load_ps_model():
    """PS model and ICAO aircraft type for the selected airline."""
    try:
        from pycontrails.models.ps_model import PSFlight
    except ImportError as exc:
        raise ImportError(
            "The advanced method needs the 'pycontrails' package, which is part "
            "of the conda environment in Appendix A of the specification "
            "(conda install -c conda-forge pycontrails).") from exc

    ps_type = config.aircraft()["ps_type"]
    if ps_type is None:
        raise ValueError(f"{config.aircraft()['name']} is not in the "
                         "Poll-Schumann aircraft database.")
    return PSFlight(), ps_type


def _load_meem():
    """MEEM2 nvPM profiles for the selected engine (ICAO EEDB in pycontrails)."""
    from pycontrails.core.fuel import JetA
    from pycontrails.models.emissions import nvpm
    from pycontrails.models.emissions.emissions import load_edb_nvpm_database

    e = load_edb_nvpm_database()[config.engine()["icao_uid"]]
    common = dict(combustor=e.combustor, hydrogen_content=JetA().hydrogen_content,
                  ff_7=e.ff_7, ff_30=e.ff_30, ff_85=e.ff_85, ff_100=e.ff_100)
    mass = nvpm.nvpm_mass_emission_profiles_meem(
        **common,
        nvpm_ei_m_7=e.nvpm_ei_m_7, nvpm_ei_m_30=e.nvpm_ei_m_30,
        nvpm_ei_m_85=e.nvpm_ei_m_85, nvpm_ei_m_100=e.nvpm_ei_m_100,
        fifth_data_point_mass=e.nvpm_ei_m_use_max,
        nvpm_ei_m_30_no_sl=e.nvpm_ei_m_no_sl_30, nvpm_ei_m_85_no_sl=e.nvpm_ei_m_no_sl_85,
        nvpm_ei_m_max_no_sl=e.nvpm_ei_m_no_sl_max)
    number = nvpm.nvpm_number_emission_profiles_meem(
        **common,
        nvpm_ei_n_7=e.nvpm_ei_n_7, nvpm_ei_n_30=e.nvpm_ei_n_30,
        nvpm_ei_n_85=e.nvpm_ei_n_85, nvpm_ei_n_100=e.nvpm_ei_n_100,
        fifth_data_point_number=e.nvpm_ei_n_use_max,
        nvpm_ei_n_30_no_sl=e.nvpm_ei_n_no_sl_30, nvpm_ei_n_85_no_sl=e.nvpm_ei_n_no_sl_85,
        nvpm_ei_n_max_no_sl=e.nvpm_ei_n_no_sl_max)
    return {"mass": mass, "number": number, "ff_7": e.ff_7, "ff_100": e.ff_100,
            "estimate": nvpm.estimate_nvpm_meem}


def _initial_course_deg(lat1, lon1, lat2, lon2):
    """Initial great-circle course, degrees clockwise from true north."""
    f1, f2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(f2)
    y = math.cos(f1) * math.sin(f2) - math.sin(f1) * math.cos(f2) * math.cos(dl)
    return math.degrees(math.atan2(x, y)) % 360.0


def flight_levels_for(lat1, lon1, lat2, lon2):
    """RVSM semicircular rule: odd levels eastbound, even westbound."""
    adv = config.ADVANCED
    eastbound = _initial_course_deg(lat1, lon1, lat2, lon2) < 180.0
    return adv["flight_levels_odd"] if eastbound else adv["flight_levels_even"]


def fly_leg(ps, ps_type, levels_fl, distance_m, landing_mass, mach, isa_dev_K,
            deterioration, model_factor, n_seg):
    """Fly one cruise leg for S samples, marching back from the landing mass.

    Returns per-segment arrays of shape (n_seg, S), in flight order.
    """
    S = len(landing_mass)
    levels_ft = np.sort(np.asarray(levels_fl, dtype=float)) * 100.0
    L = len(levels_ft)

    T_isa, p_lev = emissions.isa_conditions(levels_ft * FT_TO_M)
    T = T_isa[None, :] + isa_dev_K[:, None]
    V = mach[:, None] * np.sqrt(GAMMA_AIR * R_AIR * T)

    alt_flat = np.broadcast_to(levels_ft, (S, L)).ravel()
    det_flat = np.repeat(deterioration, L)
    q_fuel = config.FUEL["lcv_MJ_kg"] * 1e6
    ds = distance_m / n_seg
    rows = np.arange(S)

    names = ("fuel_kg", "time_s", "alt_ft", "ff_kg_s", "tas_ms", "T_K",
             "p_Pa", "mass_kg", "LD", "eta")
    out = {k: np.empty((n_seg, S)) for k in names}

    mass = np.asarray(landing_mass, dtype=float).copy()
    level_idx = np.full(S, L - 1)

    for k in range(n_seg - 1, -1, -1):
        perf = ps.calculate_aircraft_performance(
            aircraft_type=ps_type,
            altitude_ft=alt_flat,
            air_temperature=T.ravel(),
            time=None,
            true_airspeed=V.ravel(),
            aircraft_mass=np.repeat(mass, L),
            engine_efficiency=None, fuel_flow=None, thrust=None,
            q_fuel=q_fuel,
            correct_fuel_flow=True,
            engine_deterioration_factor=det_flat,
        )
        ff = perf.fuel_flow.reshape(S, L) * model_factor[:, None]
        thrust = perf.thrust.reshape(S, L)
        eta = perf.engine_efficiency.reshape(S, L) / model_factor[:, None]

        # Backwards in time: hold or step down only, i.e. climb-only cruise.
        fuel_per_m = ff / V
        allowed = np.arange(L)[None, :] <= level_idx[:, None]
        fuel_per_m = np.where(allowed & np.isfinite(fuel_per_m), fuel_per_m, np.inf)
        level_idx = np.argmin(fuel_per_m, axis=1)
        if not np.all(np.isfinite(fuel_per_m[rows, level_idx])):
            raise RuntimeError("Poll-Schumann model found no feasible flight level.")

        ff_k = ff[rows, level_idx]
        V_k = V[rows, level_idx]
        dt = ds / V_k
        d_fuel = ff_k * dt

        out["fuel_kg"][k] = d_fuel
        out["time_s"][k] = dt
        out["alt_ft"][k] = levels_ft[level_idx]
        out["ff_kg_s"][k] = ff_k
        out["tas_ms"][k] = V_k
        out["T_K"][k] = T[rows, level_idx]
        out["p_Pa"][k] = p_lev[level_idx]
        out["mass_kg"][k] = mass + 0.5 * d_fuel
        out["LD"][k] = mass * G0 / thrust[rows, level_idx]
        out["eta"][k] = eta[rows, level_idx]

        mass = mass + d_fuel
    return out


def leg_emissions(seg, mach, meem):
    """Per-segment NOx (BFFM2) and nvPM (MEEM2) for a flown leg."""
    ff_engine = seg["ff_kg_s"] / config.engine()["count"]
    ei_nox, _, _ = emissions.bffm2_emission_indices(
        ff_engine, seg["T_K"], seg["p_Pa"], mach[None, :])
    ei_mass, ei_num = meem["estimate"](
        meem["mass"], meem["number"], ff_engine, seg["tas_ms"], seg["p_Pa"], seg["T_K"],
        meem["ff_7"], meem["ff_100"])
    return {
        "nox_kg":       seg["fuel_kg"] * ei_nox / 1000.0,
        "nvpm_number":  seg["fuel_kg"] * ei_num,
        "nvpm_mass_kg": seg["fuel_kg"] * ei_mass,
    }


def _profile_summary(alt_ft, n_seg, distance_km):
    """Step-climb profile as text, e.g. 'FL340 (0 km) -> FL360 (1820 km)'."""
    parts, prev = [], None
    for k, a in enumerate(alt_ft):
        if a != prev:
            parts.append(f"FL{int(round(a / 100))} ({k / n_seg * distance_km:.0f} km)")
            prev = a
    return " -> ".join(parts)


def _mission_inputs(S, rng=None):
    """Nominal inputs (rng=None) or S Monte-Carlo samples."""
    ac = config.aircraft()
    rt = config.route()
    unc = config.UNCERTAINTY
    m = emissions.aircraft_masses()
    pax_nominal = config.FUEL["passenger_mass_kg"]

    if rng is None:
        mach = np.full(S, ac["cruise_mach"])
        isa_dev = np.zeros(S)
        oew = np.full(S, m["oew_kg"])
        pax = np.full(S, float(pax_nominal))
        det = np.full(S, config.ADVANCED["engine_deterioration"])
        model = np.ones(S)
    else:
        mach = rng.normal(ac["cruise_mach"], unc["mach_sd"], S)
        isa_dev = rng.normal(0.0, unc["isa_dev_sd_K"], S)
        oew = m["oew_kg"] * rng.normal(1.0, unc["oew_sd_frac"], S)
        pax = rng.normal(pax_nominal, unc["pax_mass_sd_kg"], S)
        det = rng.uniform(*unc["deterioration_range"], S)
        model = np.clip(rng.normal(1.0, unc["model_sd_frac"], S), 0.7, 1.3)

    landing = oew + pax * ac["seats"] * rt["load_factor"]
    return {"mach": mach, "isa_dev": isa_dev, "landing": landing,
            "oew": oew, "pax": pax, "det": det, "model": model}


MC_INPUT_LABELS = {
    "mach":    "Cruise Mach number",
    "isa_dev": "Temperature deviation from ISA",
    "oew":     "Operating empty weight",
    "pax":     "Passenger + baggage mass",
    "det":     "Engine deterioration",
    "model":   "PS model-form error",
}


def variance_contributions(inputs, output):
    """Share of the output variance explained by each input (r^2)."""
    return {name: float(np.corrcoef(inputs[name], output)[0, 1] ** 2)
            for name in MC_INPUT_LABELS}


def _fly_round_trip(ps, ps_type, meem, inputs, n_seg):
    """Fly the outbound and return legs."""
    rt = config.route()
    _, lat1, lon1 = config.AIRPORTS[rt["origin"]]
    _, lat2, lon2 = config.AIRPORTS[rt["destination"]]
    distance_m = emissions.great_circle_distance_km(lat1, lon1, lat2, lon2) * 1000.0

    legs = {}
    for name, (a1, o1, a2, o2) in {"outbound": (lat1, lon1, lat2, lon2),
                                   "return":   (lat2, lon2, lat1, lon1)}.items():
        levels = flight_levels_for(a1, o1, a2, o2)
        seg = fly_leg(ps, ps_type, levels, distance_m, inputs["landing"],
                      inputs["mach"], inputs["isa_dev"], inputs["det"],
                      inputs["model"], n_seg)
        seg.update(leg_emissions(seg, inputs["mach"], meem))
        seg["coords"] = (a1, o1, a2, o2)
        legs[name] = seg
    return legs, distance_m / 1000.0


def compute_annual_cruise_emissions_ps():
    """Advanced Set 1: annual emissions, flight profiles and Monte-Carlo samples."""
    ps, ps_type = _load_ps_model()
    meem = _load_meem()
    adv = config.ADVANCED
    ops = config.OPERATIONS
    fuel = config.FUEL
    n_seg = adv["n_segments"]

    flights_per_year = ops["flights_per_day"] * ops["days_per_year"]
    legs_per_year = flights_per_year / 2.0

    legs, distance_km = _fly_round_trip(ps, ps_type, meem, _mission_inputs(1), n_seg)

    def leg_total(key):
        return {n: float(l[key].sum()) for n, l in legs.items()}

    fuel_leg = leg_total("fuel_kg")
    nox_leg = leg_total("nox_kg")
    num_leg = leg_total("nvpm_number")
    mass_leg = leg_total("nvpm_mass_kg")
    time_leg = leg_total("time_s")

    fuel_rt = sum(fuel_leg.values())
    nox_rt = sum(nox_leg.values())

    def fuel_weighted(key):
        num = sum(float((l[key] * l["fuel_kg"]).sum()) for l in legs.values())
        return num / fuel_rt

    profiles = {n: _profile_summary(l["alt_ft"][:, 0], n_seg, distance_km)
                for n, l in legs.items()}

    rng = np.random.default_rng(adv["mc_seed"])
    S = adv["mc_samples"]
    inputs_mc = _mission_inputs(S, rng)
    legs_mc, _ = _fly_round_trip(ps, ps_type, meem, inputs_mc, n_seg)
    fuel_mc = sum(l["fuel_kg"].sum(axis=0) for l in legs_mc.values())
    nox_mc = sum(l["nox_kg"].sum(axis=0) for l in legs_mc.values())
    mc = {
        "n_samples":          S,
        "inputs":             inputs_mc,
        "fuel_per_flight_kg": fuel_mc / 2.0,
        "annual_fuel_kg":     fuel_mc * legs_per_year,
        "annual_co2_kg":      fuel["ei_co2"] * fuel_mc * legs_per_year,
        "annual_nox_kg":      nox_mc * legs_per_year,
        "contributions":      variance_contributions(inputs_mc, fuel_mc),
    }

    return {
        "method":             "ADVANCED (Poll-Schumann step-climb cruise; BFFM2 NOx, MEEM2 nvPM per segment)",
        "airline":            config.SELECTED_AIRLINE,
        "distance_km":        distance_km,
        "flight_time_hr":     sum(time_leg.values()) / 2.0 / 3600.0,
        "flights_per_year":   flights_per_year,
        "cruise_altitude_m":  fuel_weighted("alt_ft") * FT_TO_M,
        "ei_nox_g_kg":        nox_rt / fuel_rt * 1000.0,
        "ei_nvpm_num_per_kg": sum(num_leg.values()) / fuel_rt,
        "ei_nvpm_mass_mg_kg": sum(mass_leg.values()) / fuel_rt * 1e6,
        "fuel_per_flight_kg": fuel_rt / 2.0,
        "nox_per_flight_kg":  nox_rt / 2.0,
        "annual_fuel_kg":     fuel_rt * legs_per_year,
        "annual_co2_kg":      fuel["ei_co2"] * fuel_rt * legs_per_year,
        "annual_nox_kg":      nox_rt * legs_per_year,
        "annual_nvpm_number": sum(num_leg.values()) * legs_per_year,
        "annual_nvpm_mass_kg": sum(mass_leg.values()) * legs_per_year,
        "fuel_per_leg_kg":    fuel_leg,
        "profiles":           profiles,
        "mean_LD":            fuel_weighted("LD"),
        "mean_eta":           fuel_weighted("eta"),
        "takeoff_mass_kg":    {n: float(l["mass_kg"][0, 0] + 0.5 * l["fuel_kg"][0, 0])
                               for n, l in legs.items()},
        "legs":               legs,
        "legs_per_year":      legs_per_year,
        "mc":                 mc,
    }
