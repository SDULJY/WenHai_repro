"""Unit tests for the masked ocean statistics and coordinate normalization."""
import numpy as np
import xarray as xr

import ocean_eval as oe


def approx(a, b, tol=1e-12):
    assert abs(a - b) <= tol, (a, b)


def test_constant_bias():
    lat = np.array([-60.0, -20.0, 20.0, 60.0])
    truth = np.ones((4, 5), dtype=np.float32)
    pred = truth + 2.0
    valid = np.ones_like(truth, dtype=bool)
    s = oe.masked_sums(pred, truth, valid, oe.cos_lat_weights(lat))
    m = oe.sums_to_metrics(s)
    approx(m["bias_area"], 2.0)
    approx(m["mae_area"], 2.0)
    approx(m["rmse_area"], 2.0)
    approx(m["bias_simple"], 2.0)
    approx(m["rmse_simple"], 2.0)
    assert m["n_cells"] == 20
    # truth is constant -> NRMSE undefined
    assert np.isnan(m["nrmse_area"])


def test_zero_error():
    rng = np.random.default_rng(0)
    truth = rng.normal(size=(3, 4))
    valid = np.ones_like(truth, dtype=bool)
    s = oe.masked_sums(truth, truth, valid, np.ones(3))
    m = oe.sums_to_metrics(s)
    approx(m["rmse_area"], 0.0)
    approx(m["bias_area"], 0.0)
    approx(m["mae_area"], 0.0)


def test_empty_mask():
    truth = np.ones((3, 4))
    pred = np.ones((3, 4))
    valid = np.zeros((3, 4), dtype=bool)
    s = oe.masked_sums(pred, truth, valid, np.ones(3))
    m = oe.sums_to_metrics(s)
    assert m["n_cells"] == 0
    for k in ("rmse_area", "bias_area", "mae_area", "rmse_simple"):
        assert np.isnan(m[k]), k


def test_nan_outside_mask_ignored():
    truth = np.array([[1.0, 2.0], [3.0, 4.0]])
    pred = np.array([[1.5, np.nan], [np.nan, 5.0]])
    valid = np.array([[True, False], [False, True]])
    s = oe.masked_sums(pred, truth, valid, np.array([1.0, 1.0]))
    m = oe.sums_to_metrics(s)
    assert m["n_cells"] == 2
    approx(m["bias_area"], 0.75)
    approx(m["rmse_area"], np.sqrt((0.25 + 1.0) / 2))


def test_pss_identity():
    rng = np.random.default_rng(1)
    truth = rng.normal(size=(3, 4))
    model = rng.normal(size=(3, 4))
    persist = model.copy()
    valid = np.ones_like(truth, dtype=bool)
    sm = oe.sums_to_metrics(oe.masked_sums(model, truth, valid, np.ones(3)))
    sp = oe.sums_to_metrics(oe.masked_sums(persist, truth, valid, np.ones(3)))
    approx(oe.skill_score(sm["rmse_area"], sp["rmse_area"]), 0.0)


def test_3d_aggregation():
    rng = np.random.default_rng(2)
    truth = rng.normal(size=(2, 3, 4))
    model = rng.normal(size=(2, 3, 4))
    valid = np.ones_like(truth, dtype=bool)
    coslat = np.ones(3)
    agg = oe.empty_sums()
    for k in range(2):
        oe.add_sums(agg, oe.masked_sums(model[k], truth[k], valid[k], coslat))
    m = oe.sums_to_metrics(agg)
    manual = np.sqrt(np.mean((model.astype(np.float64) - truth) ** 2))
    approx(m["rmse_area"], manual)
    approx(m["rmse_simple"], manual)


def test_range_split():
    truth = np.array([[0.5, 2.0], [0.5, -1.0]])
    pred = np.array([[0.5, 1.0], [0.5, -1.0]])
    valid = np.ones_like(truth, dtype=bool)
    s = oe.masked_sums(pred, truth, valid, np.ones(2), norm_min=0.0, norm_max=1.0)
    m = oe.range_metrics(s)
    assert m["n_inside"] == 2
    assert m["n_outside"] == 2
    approx(m["rmse_inside"], 0.0)
    approx(m["rmse_outside"], np.sqrt((1.0 + 0.0) / 2))
    approx(m["rmse_all"], np.sqrt(1.0 / 4))


def test_normalize_coordinates():
    # Synthetic raw grid: 0..360 longitude descending, negative descending elevation.
    np.random.seed(3)
    lat_raw = np.array([60.0, 20.0, -20.0, -60.0])
    lon_raw = np.array([300.0, 240.0, 180.0, 120.0, 60.0, 0.0])
    elev_raw = np.array([-100.0, -50.0, -10.0, -1.0])
    data = np.random.rand(1, 4, 4, 6).astype(np.float32)
    ds = xr.Dataset(
        {"thetao": (("time", "elevation", "latitude", "longitude"), data)},
        coords={"time": [np.datetime64("2019-01-01")], "elevation": elev_raw,
                "latitude": lat_raw, "longitude": lon_raw},
    )
    sample_depth = np.array([1.0, 10.0, 50.0, 100.0])
    sample_lat = np.array([-60.0, -20.0, 20.0, 60.0])
    sample_lon = np.array([-180.0, -120.0, -60.0, 0.0, 60.0, 120.0])
    out = oe.normalize_coordinates(ds, sample_depth, sample_lat, sample_lon)
    assert np.array_equal(out.depth.values, sample_depth.astype(np.float32))
    assert np.array_equal(out.latitude.values, sample_lat.astype(np.float32))
    assert np.array_equal(out.longitude.values, sample_lon.astype(np.float32))
    # Data should be reordered, not interpolated: compare one known raw point.
    # raw thetao at time0, elev=-1 (shallowest), lat=60, lon=0 -> normalized
    # depth=1 (new index 0), lat=60 (new index 3), lon=0 (new index 3).
    assert out.thetao.values[0, 0, 3, 3] == data[0, 3, 0, 5]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"ALL {len(tests)} TESTS PASSED")
