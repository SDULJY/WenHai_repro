"""Shared ocean-grid helpers and masked statistics for the WenHai evaluation.

All statistics are computed from float64 sums over a common valid mask.  The
weighted sums are area-weighted with cos(latitude); the unweighted sums are
kept as a sensitivity/paper-style comparison.
"""
import numpy as np
import xarray as xr

import config


# --------------------------------------------------------------------------- #
# Grid / file helpers
# --------------------------------------------------------------------------- #
def load_sample_grid():
    with xr.open_dataset(config.INIT_PATH) as ds:
        depth = ds.depth.values.astype(np.float64)
        lat = ds.latitude.values.astype(np.float64)
        lon = ds.longitude.values.astype(np.float64)
    return depth, lat, lon


def load_mask():
    with xr.open_dataset(config.MASK_PATH) as ds:
        return ds.mask.values.astype(bool)


def load_norm_ranges():
    return (
        np.load(config.MIN_NORM_PATH).astype(np.float64),
        np.load(config.MAX_NORM_PATH).astype(np.float64),
    )


def cos_lat_weights(lat):
    return np.cos(np.deg2rad(lat)).astype(np.float64)


def row_area_km2(lat):
    """Spherical cell area per latitude row, in km^2."""
    earth_r = 6371.0088
    lat = np.asarray(lat, dtype=np.float64)
    if lat.size > 1:
        dlat = np.abs(np.diff(lat)).mean()
    else:
        dlat = 1.0
    edges = np.empty(lat.size + 1)
    edges[1:-1] = 0.5 * (lat[:-1] + lat[1:])
    edges[0] = lat[0] - 0.5 * dlat
    edges[-1] = lat[-1] + 0.5 * dlat
    edges = np.clip(edges, -90.0, 90.0)
    dlon_rad = np.deg2rad(abs(lon_step_deg()))
    return earth_r ** 2 * dlon_rad * (np.sin(np.deg2rad(edges[1:])) - np.sin(np.deg2rad(edges[:-1])))


_LON_STEP = None


def lon_step_deg():
    global _LON_STEP
    if _LON_STEP is None:
        _, _, lon = load_sample_grid()
        _LON_STEP = float(np.diff(lon).mean()) if lon.size > 1 else 1.0
    return _LON_STEP


def _find_depth_coord(ds):
    for name in ("depth", "elevation", "lev", "z"):
        if name in ds.coords or name in ds.variables:
            return name
    raise ValueError(f"no depth coordinate found; coords={list(ds.coords)} vars={list(ds.data_vars)}")


def normalize_coordinates(ds, sample_depth=None, sample_lat=None, sample_lon=None,
                          depth_tol=1e-3, horiz_tol=1e-4):
    """Return a dataset with positive ascending depth, ascending lon/lat on the sample grid.

    Longitude 0..360 is converted to -180..180 and sorted.  No data values are
    interpolated: the raw grid must match the sample grid within ``horiz_tol``.
    """
    if sample_depth is None or sample_lat is None or sample_lon is None:
        sample_depth, sample_lat, sample_lon = load_sample_grid()

    out = ds.copy()
    dname = _find_depth_coord(out)
    depth = np.asarray(out[dname].values, dtype=np.float64)
    if np.nanmedian(depth) < 0:
        depth = -depth
    order = np.argsort(depth)
    depth = depth[order]
    out = out.isel({dname: order})
    if dname != "depth":
        out = out.rename({dname: "depth"})
    out = out.assign_coords(depth=depth)

    lon = np.asarray(out.longitude.values, dtype=np.float64)
    if lon.max() > 180.0:
        lon = ((lon + 180.0) % 360.0) - 180.0
        order = np.argsort(lon)
        lon = lon[order]
        out = out.isel(longitude=order)
    elif not np.all(np.diff(lon) > 0):
        order = np.argsort(lon)
        lon = lon[order]
        out = out.isel(longitude=order)
    out = out.assign_coords(longitude=lon)

    lat = np.asarray(out.latitude.values, dtype=np.float64)
    if not np.all(np.diff(lat) > 0):
        order = np.argsort(lat)
        lat = lat[order]
        out = out.isel(latitude=order)
    out = out.assign_coords(latitude=lat)

    # Select the 23 sample depths by nearest match and verify uniqueness.
    src_depth = out.depth.values.astype(np.float64)
    idx = np.array([int(np.argmin(np.abs(src_depth - t))) for t in sample_depth])
    found = src_depth[idx]
    max_depth_err = float(np.max(np.abs(found - sample_depth)))
    if max_depth_err > depth_tol:
        raise ValueError(f"depth match error {max_depth_err} m exceeds {depth_tol} m")
    if np.unique(idx).size != idx.size:
        raise ValueError("depth match is not unique")
    out = out.isel(depth=idx).assign_coords(depth=sample_depth.astype(np.float32))

    # Horizontal selection; verify the raw grid is the sample grid.
    raw_lat = np.asarray(out.latitude.values, dtype=np.float64)
    raw_lon = np.asarray(out.longitude.values, dtype=np.float64)
    lat_err = float(np.max(np.abs(raw_lat - sample_lat))) if raw_lat.size == sample_lat.size else np.inf
    lon_err = float(np.max(np.abs(raw_lon - sample_lon))) if raw_lon.size == sample_lon.size else np.inf
    if lat_err > horiz_tol or lon_err > horiz_tol:
        out = out.sel(latitude=sample_lat, longitude=sample_lon, method="nearest",
                      tolerance=horiz_tol)
        raw_lat = np.asarray(out.latitude.values, dtype=np.float64)
        raw_lon = np.asarray(out.longitude.values, dtype=np.float64)
        lat_err = float(np.max(np.abs(raw_lat - sample_lat)))
        lon_err = float(np.max(np.abs(raw_lon - sample_lon)))
        if lat_err > horiz_tol or lon_err > horiz_tol:
            raise ValueError(f"horizontal grid mismatch: lat {lat_err}, lon {lon_err}")
    out = out.assign_coords(
        latitude=sample_lat.astype(np.float32),
        longitude=sample_lon.astype(np.float32),
    )
    out.attrs["whao_depth_match_max_m"] = max_depth_err
    out.attrs["whao_lat_match_max_deg"] = lat_err
    out.attrs["whao_lon_match_max_deg"] = lon_err
    return out


def coordinate_report(ds):
    lon = np.asarray(ds.longitude.values, dtype=np.float64)
    lat = np.asarray(ds.latitude.values, dtype=np.float64)
    depth = np.asarray(ds.depth.values, dtype=np.float64)
    dlon = np.diff(lon)
    return {
        "longitude": {
            "first": float(lon[0]), "last": float(lon[-1]), "n": int(lon.size),
            "ascending": bool(np.all(dlon > 0)),
            "duplicates": int(lon.size - np.unique(lon).size),
            "step_min": float(dlon.min()) if dlon.size else None,
            "step_max": float(dlon.max()) if dlon.size else None,
        },
        "latitude": {
            "first": float(lat[0]), "last": float(lat[-1]), "n": int(lat.size),
            "ascending": bool(np.all(np.diff(lat) > 0)),
            "duplicates": int(lat.size - np.unique(lat).size),
        },
        "depth": {
            "first": float(depth[0]), "last": float(depth[-1]), "n": int(depth.size),
            "ascending": bool(np.all(np.diff(depth) > 0)),
        },
    }


def time_report(ds):
    t = np.asarray(ds.time.values)
    return {
        "values": [str(v) for v in t.ravel()],
        "n": int(t.size),
        "dtype": str(t.dtype),
    }


# --------------------------------------------------------------------------- #
# Masked statistics
# --------------------------------------------------------------------------- #
_SUM_KEYS = (
    "n", "W", "we2", "we", "wabs", "e2", "esum", "abssum", "wt", "wt2",
    "n_in", "n_out", "W_in", "W_out", "we2_in", "we2_out", "we_in", "we_out",
    "wabs_in", "wabs_out", "area_km2",
)


def empty_sums():
    return {k: 0.0 for k in _SUM_KEYS}


def add_sums(a, b):
    for k in _SUM_KEYS:
        a[k] += b[k]
    return a


def masked_sums(pred, truth, valid, coslat, row_area=None, norm_min=None, norm_max=None):
    """Compute all weighted/unweighted sums for one 2-D field.

    ``valid`` must already exclude non-finite model/truth values.  ``norm_min``
    and ``norm_max`` are used only to split the range diagnostics; they do not
    change the main sums.
    """
    valid = np.asarray(valid, dtype=bool)
    n = int(valid.sum())
    out = empty_sums()
    out["n"] = n
    if n == 0:
        return out

    w = coslat[:, None] * valid
    out["W"] = float(w.sum())
    if row_area is not None:
        out["area_km2"] = float((row_area[:, None] * valid).sum())

    e = np.zeros(pred.shape, dtype=np.float64)
    np.subtract(pred, truth, out=e, where=valid)

    we = w * e
    we2 = we * e
    wabs = w * np.abs(e)
    out["we2"] = float(we2.sum())
    out["we"] = float(we.sum())
    out["wabs"] = float(wabs.sum())

    e_valid = e[valid]
    out["e2"] = float((e_valid * e_valid).sum())
    out["esum"] = float(e_valid.sum())
    out["abssum"] = float(np.abs(e_valid).sum())

    t_valid = truth[valid].astype(np.float64, copy=False)
    w_valid = w[valid]
    wt = w_valid * t_valid
    out["wt"] = float(wt.sum())
    out["wt2"] = float((wt * t_valid).sum())

    if norm_min is not None and norm_max is not None:
        outside = valid & ((truth < norm_min) | (truth > norm_max))
        out["n_out"] = int(outside.sum())
        out["n_in"] = n - out["n_out"]
        if out["n_out"]:
            win = w * (~outside)
            wout = w * outside
            out["W_in"] = float(win.sum())
            out["W_out"] = float(wout.sum())
            out["we2_in"] = float((win * e * e).sum())
            out["we2_out"] = float((wout * e * e).sum())
            out["we_in"] = float((win * e).sum())
            out["we_out"] = float((wout * e).sum())
            out["wabs_in"] = float((win * np.abs(e)).sum())
            out["wabs_out"] = float((wout * np.abs(e)).sum())
        else:
            out["W_in"] = out["W"]
            out["we2_in"] = out["we2"]
            out["we_in"] = out["we"]
            out["wabs_in"] = out["wabs"]
    return out


def sums_to_metrics(s):
    """Convert raw sums to RMSE/bias/MAE/NRMSE; NaN for empty/zero denominators."""
    m = {
        "n_cells": int(s["n"]),
        "weight_sum": float(s["W"]),
        "area_km2": float(s["area_km2"]),
        "rmse_area": np.nan,
        "bias_area": np.nan,
        "mae_area": np.nan,
        "nrmse_area": np.nan,
        "rmse_simple": np.nan,
        "bias_simple": np.nan,
        "mae_simple": np.nan,
        "truth_std_area": np.nan,
    }
    if s["W"] > 0:
        rmse = float(np.sqrt(s["we2"] / s["W"]))
        bias = float(s["we"] / s["W"])
        mae = float(s["wabs"] / s["W"])
        tmean = s["wt"] / s["W"]
        tvar = max(s["wt2"] / s["W"] - tmean * tmean, 0.0)
        tstd = float(np.sqrt(tvar))
        m.update(
            rmse_area=rmse,
            bias_area=bias,
            mae_area=mae,
            truth_std_area=tstd,
            nrmse_area=(rmse / tstd if tstd > 1e-12 else np.nan),
        )
    if s["n"] > 0:
        m["rmse_simple"] = float(np.sqrt(s["e2"] / s["n"]))
        m["bias_simple"] = float(s["esum"] / s["n"])
        m["mae_simple"] = float(s["abssum"] / s["n"])
    return m


def range_metrics(s):
    m = {"n_inside": int(s["n_in"]), "n_outside": int(s["n_out"]),
         "frac_outside": (s["n_out"] / s["n"] if s["n"] else np.nan),
         "rmse_inside": np.nan, "bias_inside": np.nan,
         "rmse_outside": np.nan, "bias_outside": np.nan,
         "rmse_all": np.nan, "rmse_excluding_outside": np.nan}
    if s["W"] > 0:
        m["rmse_all"] = float(np.sqrt(s["we2"] / s["W"]))
    if s["W_in"] > 0:
        m["rmse_inside"] = float(np.sqrt(s["we2_in"] / s["W_in"]))
        m["bias_inside"] = float(s["we_in"] / s["W_in"])
        m["rmse_excluding_outside"] = m["rmse_inside"]
    if s["W_out"] > 0:
        m["rmse_outside"] = float(np.sqrt(s["we2_out"] / s["W_out"]))
        m["bias_outside"] = float(s["we_out"] / s["W_out"])
    return m


def skill_score(rmse_model, rmse_persist):
    if not np.isfinite(rmse_model) or not np.isfinite(rmse_persist) or rmse_persist <= 1e-12:
        return np.nan
    return float(1.0 - rmse_model / rmse_persist)
