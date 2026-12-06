"""Offline tests for masking, compositing and neighborhood statistics."""

import numpy as np
import pandas as pd
import pytest

from backend.geo import analysis, landsat
from backend.geo.landsat import Scene


def test_dn_to_celsius_matches_usgs_formula():
    dn = np.array([0, 44000, 50000], dtype=np.uint16)
    c = landsat.dn_to_celsius(dn)
    assert np.isnan(c[0])  # 0 = no data
    assert c[1] == pytest.approx(44000 * 0.00341802 + 149.0 - 273.15, abs=1e-3)
    assert c[2] == pytest.approx(50000 * 0.00341802 + 149.0 - 273.15, abs=1e-3)


def test_qa_mask_flags_cloud_shadow_fill_and_water():
    qa = np.array([21824, 22280, 23888, 1, 21952], dtype=np.uint16)
    # 21824 clear land, 22280 cloud (bit 3), 23888 cloud shadow (bit 4), 1 fill, 21952 water
    bad, water = landsat.qa_masks(qa)
    assert list(bad) == [False, True, True, True, False]
    assert list(water) == [False, False, False, False, True]


def test_ndvi_range_and_nan():
    red = np.array([0.1, 0.2, np.nan], dtype=np.float32)
    nir = np.array([0.5, 0.2, 0.3], dtype=np.float32)
    nd = landsat.compute_ndvi(red, nir)
    assert nd[0] == pytest.approx(0.6667, abs=1e-3)
    assert nd[1] == pytest.approx(0.0)
    assert np.isnan(nd[2])


def _scene(sid, lst, ndvi=None, water=None):
    return Scene(scene_id=sid, acquired="2025-07-01", cloud_cover=5.0, platform="landsat-9",
                 lst_c=np.asarray(lst, dtype=np.float32),
                 ndvi=np.asarray(ndvi if ndvi is not None else np.zeros_like(lst),
                                 dtype=np.float32),
                 water=np.asarray(water if water is not None
                                  else np.zeros(np.shape(lst), bool)),
                 transform=(30, 0, 0, 0, -30, 0), crs="EPSG:32618")


def test_composite_ignores_clouds():
    a = _scene("a", [[30, np.nan], [40, 50]])
    b = _scene("b", [[32, 36], [np.nan, 54]])
    comp = analysis.composite([a, b])
    assert comp.lst_c[0, 0] == pytest.approx(31)
    assert comp.lst_c[0, 1] == pytest.approx(36)  # only scene b was clear
    assert comp.lst_c[1, 0] == pytest.approx(40)
    assert comp.n_obs.tolist() == [[2, 1], [1, 2]]
    assert len(comp.scenes) == 2


def test_composite_rejects_mismatched_grids():
    with pytest.raises(ValueError):
        analysis.composite([_scene("a", np.zeros((2, 2))), _scene("b", np.zeros((3, 3)))])


def _table():
    # 3 neighborhoods on a 4x4 grid; label 0 = outside city; one water pixel in "B"
    labels = np.array([[1, 1, 2, 2],
                       [1, 1, 2, 2],
                       [3, 3, 0, 0],
                       [3, 3, 0, 0]])
    lst = np.array([[40, 42, 30, 30],
                    [41, 43, 31, np.nan],
                    [35, 35, 99, 99],
                    [35, 35, 99, 99]], dtype=np.float32)
    ndvi = np.array([[0.1, 0.1, 0.6, 0.6],
                     [0.1, 0.1, 0.6, 0.6],
                     [0.3, 0.3, 0, 0],
                     [0.3, 0.3, 0, 0]], dtype=np.float32)
    water = np.zeros((4, 4), bool)
    water[0, 3] = True
    return analysis.zonal_table(lst, ndvi, water, labels, ("A", "B", "C"),
                                ("D1", "D2", "D1"))


def test_zonal_table_ranks_and_anomalies():
    df = _table()
    assert df["neighborhood"].tolist() == ["A", "C", "B"]
    a = df.set_index("neighborhood")
    assert a.loc["A", "mean_c"] == pytest.approx(41.5)
    assert a.loc["B", "mean_c"] == pytest.approx(30.5)  # water and NaN excluded
    assert a.loc["B", "valid_fraction"] == pytest.approx(2 / 3)
    city = np.mean([40, 42, 41, 43, 30, 31, 35, 35, 35, 35])  # outside-city 99s excluded
    assert df.attrs["city_mean_c"] == pytest.approx(city)
    assert a.loc["A", "anomaly_c"] == pytest.approx(41.5 - city)
    assert df["rank"].tolist() == [1, 2, 3]


def test_heat_vegetation_correlation_is_negative_when_green_is_cool():
    df = pd.DataFrame({"mean_c": [40, 38, 35, 33, 30, 29],
                       "mean_ndvi": [0.1, 0.15, 0.3, 0.35, 0.5, 0.6]})
    assert analysis.heat_vegetation_correlation(df) < -0.9


def test_compare_tables_relative_change_removes_citywide_shift():
    a = _table()
    b = a.copy()
    b["mean_c"] = b["mean_c"] + 5  # whole city 5 C hotter on the later dates
    b.loc[b["neighborhood"] == "B", "mean_c"] += 2  # B warmed 2 C more than the rest
    b.attrs = dict(a.attrs)
    b.attrs["city_mean_c"] = a.attrs["city_mean_c"] + 5
    ch = analysis.compare_tables(a, b).set_index("neighborhood")
    assert ch.loc["A", "change_c"] == pytest.approx(5)
    assert ch.loc["A", "relative_change_c"] == pytest.approx(0)
    assert ch.loc["B", "relative_change_c"] == pytest.approx(2)


def test_units():
    assert analysis.to_units(30.0, "F") == 86.0
    assert analysis.to_units(2.0, "F", delta=True) == 3.6
    assert analysis.to_units(30.04, "C") == 30.0
    assert analysis.to_units(float("nan"), "C") is None
