"""Fuel burn on the 1 deg x 1 deg x 100 m grid (Tutorial 2)."""

import numpy as np
import netCDF4 as nc

R_EARTH_KM = 6371.0
DLAT = DLON = 1.0
DZ_M = 100.0
TOP_M = 15000.0

LON_EDGES = np.arange(-180.0, 180.0 + DLON, DLON)
LAT_EDGES = np.arange(-90.0, 90.0 + DLAT, DLAT)
ALT_EDGES = np.arange(0.0, TOP_M + DZ_M, DZ_M)


def great_circle_points(lat1, lon1, lat2, lon2, fractions):
    """Lat/lon (deg) of points at the given fractions along a great circle."""
    f1, l1 = np.radians(lat1), np.radians(lon1)
    f2, l2 = np.radians(lat2), np.radians(lon2)
    d = np.arccos(np.sin(f1) * np.sin(f2) + np.cos(f1) * np.cos(f2) * np.cos(l2 - l1))
    s = np.asarray(fractions, dtype=float)
    A = np.sin((1.0 - s) * d) / np.sin(d)
    B = np.sin(s * d) / np.sin(d)
    x = A * np.cos(f1) * np.cos(l1) + B * np.cos(f2) * np.cos(l2)
    y = A * np.cos(f1) * np.sin(l1) + B * np.cos(f2) * np.sin(l2)
    z = A * np.sin(f1) + B * np.sin(f2)
    lats = np.degrees(np.arctan2(z, np.hypot(x, y)))
    lons = np.degrees(np.arctan2(y, x))
    return lats, lons


def empty_grid():
    """Zero fuel array of shape (altitude, latitude, longitude)."""
    return np.zeros((len(ALT_EDGES) - 1, len(LAT_EDGES) - 1, len(LON_EDGES) - 1))


def add_leg(grid, lat1, lon1, lat2, lon2, seg_alt_m, seg_fuel_kg, points_per_seg=10):
    """Add a leg's per-segment fuel (in flight order) to the grid in place."""
    seg_alt_m = np.asarray(seg_alt_m, dtype=float)
    seg_fuel_kg = np.asarray(seg_fuel_kg, dtype=float)
    n_seg = len(seg_fuel_kg)

    n_pts = n_seg * points_per_seg
    fractions = (np.arange(n_pts) + 0.5) / n_pts
    lats, lons = great_circle_points(lat1, lon1, lat2, lon2, fractions)
    alts = np.repeat(seg_alt_m, points_per_seg)
    fuel = np.repeat(seg_fuel_kg / points_per_seg, points_per_seg)

    binned, _ = np.histogramdd(np.column_stack([alts, lats, lons]),
                               bins=[ALT_EDGES, LAT_EDGES, LON_EDGES], weights=fuel)
    grid += binned
    return grid


def cell_area_km2():
    """Area (km^2) of a 1 x 1 deg cell in each latitude band."""
    lat_lo = np.radians(LAT_EDGES[:-1])
    lat_hi = np.radians(LAT_EDGES[1:])
    return R_EARTH_KM ** 2 * np.radians(DLON) * (np.sin(lat_hi) - np.sin(lat_lo))


def column_density_kg_km2(grid):
    """Column fuel burn per unit area (kg/km^2), shape (lat, lon)."""
    return grid.sum(axis=0) / cell_area_km2()[:, None]


def write_netcdf(grid, path, description):
    """Save the 3-D annual fuel-burn grid as netCDF."""
    with nc.Dataset(path, "w") as ds:
        ds.description = description
        ds.createDimension("alt", grid.shape[0])
        ds.createDimension("lat", grid.shape[1])
        ds.createDimension("lon", grid.shape[2])

        v = ds.createVariable("alt", "f8", ("alt",))
        v[:] = 0.5 * (ALT_EDGES[:-1] + ALT_EDGES[1:])
        v.units, v.long_name = "m", "altitude of cell centre (pressure altitude)"
        v = ds.createVariable("lat", "f8", ("lat",))
        v[:] = 0.5 * (LAT_EDGES[:-1] + LAT_EDGES[1:])
        v.units = "degrees_north"
        v = ds.createVariable("lon", "f8", ("lon",))
        v[:] = 0.5 * (LON_EDGES[:-1] + LON_EDGES[1:])
        v.units = "degrees_east"

        v = ds.createVariable("fuel_burn", "f8", ("alt", "lat", "lon"), zlib=True)
        v[:] = grid
        v.units, v.long_name = "kg/yr", "annual cruise fuel burned in each cell"
