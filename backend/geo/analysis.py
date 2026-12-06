"""Turn cloud-masked scenes into neighborhood-level heat statistics.

Pure numpy/pandas on top of a label raster, so it can be tested without
downloading imagery.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from backend import config
from backend.geo.landsat import Scene


def c_to_f(c):
    return c * 9.0 / 5.0 + 32.0


def delta_c_to_f(d):
    return d * 9.0 / 5.0


@dataclass
class Composite:
    """Per-pixel mean over several scenes for one period."""

    lst_c: np.ndarray
    ndvi: np.ndarray
    water: np.ndarray
    n_obs: np.ndarray  # clear observations per pixel
    transform: tuple
    crs: str
    scenes: list[dict] = field(default_factory=list)

    @property
    def shape(self):
        return self.lst_c.shape


def composite(scenes: list[Scene]) -> Composite:
    """Average scenes pixel-wise, ignoring cloud-masked (NaN) pixels."""
    if not scenes:
        raise ValueError("No scenes to composite")
    shapes = {s.lst_c.shape for s in scenes}
    if len(shapes) != 1:
        raise ValueError(f"Scenes are on different grids: {shapes}")
    lst = np.stack([s.lst_c for s in scenes])
    ndvi = np.stack([s.ndvi for s in scenes])
    n_obs = np.isfinite(lst).sum(axis=0).astype(np.int16)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels (always cloudy)
        lst_mean = np.nanmean(lst, axis=0)
        ndvi_mean = np.nanmean(ndvi, axis=0)
    water = np.any(np.stack([s.water for s in scenes]), axis=0)
    meta = [{"scene_id": s.scene_id, "date": s.acquired,
             "cloud_cover_pct": round(s.cloud_cover, 1), "platform": s.platform,
             "clear_sky_pct_of_city_grid": round(100 * s.valid_fraction, 1)}
            for s in scenes]
    return Composite(lst_c=lst_mean.astype(np.float32), ndvi=ndvi_mean.astype(np.float32),
                     water=water, n_obs=n_obs, transform=scenes[0].transform,
                     crs=scenes[0].crs, scenes=meta)


# --------------------------------------------------------------------------
# Neighborhood label raster
# --------------------------------------------------------------------------
@lru_cache(maxsize=4)
def label_raster(shape: tuple, transform: tuple, crs: str) -> tuple[np.ndarray, tuple]:
    """Rasterize neighborhoods onto the grid. 0 = outside the city; i+1 = neighborhood i."""
    from affine import Affine
    from rasterio.features import rasterize

    from backend.geo.neighborhoods import load_neighborhoods

    gdf = load_neighborhoods().to_crs(crs)
    shapes = ((geom, i + 1) for i, geom in enumerate(gdf.geometry))
    labels = rasterize(shapes, out_shape=shape, transform=Affine(*transform[:6]),
                       fill=0, dtype="int32")
    return labels, tuple(gdf["name"]), tuple(gdf["district"])


def zonal_table(lst_c: np.ndarray, ndvi: np.ndarray, water: np.ndarray, labels: np.ndarray,
                names: tuple, districts: tuple) -> pd.DataFrame:
    """Per-neighborhood statistics over land (non-water) pixels.

    Columns: neighborhood, district, mean_c, p90_c, max_c, mean_ndvi,
    valid_fraction, n_pixels, anomaly_c (vs. citywide land mean), rank.
    """
    # One pass over the pixels with bincount instead of one mask per neighborhood
    lab, v, nd = labels.ravel(), lst_c.ravel(), ndvi.ravel()
    land = (lab > 0) & ~water.ravel()
    ok = land & np.isfinite(v)
    ok_nd = land & np.isfinite(nd)
    size = len(names) + 1
    n_total = np.bincount(lab[land], minlength=size)
    n_ok = np.bincount(lab[ok], minlength=size)
    sum_t = np.bincount(lab[ok], weights=v[ok].astype(np.float64), minlength=size)
    n_nd = np.bincount(lab[ok_nd], minlength=size)
    sum_nd = np.bincount(lab[ok_nd], weights=nd[ok_nd].astype(np.float64), minlength=size)
    city_mean = float(v[ok].mean()) if ok.any() else np.nan

    # Values sorted by neighborhood, for the per-neighborhood max and 90th percentile
    order = np.argsort(lab[ok], kind="stable")
    sorted_lab, sorted_v = lab[ok][order], v[ok][order]
    starts = np.searchsorted(sorted_lab, np.arange(size), side="left")
    ends = np.searchsorted(sorted_lab, np.arange(size), side="right")

    rows = []
    for i, (name, dist) in enumerate(zip(names, districts), start=1):
        if n_total[i] == 0:
            continue
        vals = sorted_v[starts[i]:ends[i]]
        rows.append({
            "neighborhood": name,
            "district": dist,
            "mean_c": float(sum_t[i] / n_ok[i]) if n_ok[i] else np.nan,
            "p90_c": float(np.percentile(vals, 90)) if vals.size else np.nan,
            "max_c": float(vals.max()) if vals.size else np.nan,
            "mean_ndvi": float(sum_nd[i] / n_nd[i]) if n_nd[i] else np.nan,
            "valid_fraction": float(n_ok[i] / n_total[i]),
            "n_pixels": int(n_total[i]),
        })
    df = pd.DataFrame(rows)
    df["anomaly_c"] = df["mean_c"] - city_mean
    df["low_coverage"] = df["valid_fraction"] < config.MIN_VALID_FRACTION
    df = df.sort_values("mean_c", ascending=False, na_position="last").reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df.attrs["city_mean_c"] = city_mean
    df.attrs["n_neighborhoods"] = len(df)
    return df


def neighborhood_stats(comp: Composite) -> pd.DataFrame:
    labels, names, districts = label_raster(comp.shape, comp.transform, comp.crs)
    return zonal_table(comp.lst_c, comp.ndvi, comp.water, labels, names, districts)


def heat_vegetation_correlation(df: pd.DataFrame) -> float | None:
    """Pearson r between neighborhood mean temperature and mean NDVI."""
    d = df[["mean_c", "mean_ndvi"]].dropna()
    if len(d) < 5:
        return None
    return float(np.corrcoef(d["mean_c"], d["mean_ndvi"])[0, 1])


def compare_tables(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Change from period A to period B per neighborhood (positive = warmer in B)."""
    m = a[["neighborhood", "district", "mean_c", "mean_ndvi", "rank"]].merge(
        b[["neighborhood", "mean_c", "mean_ndvi", "rank"]], on="neighborhood",
        suffixes=("_a", "_b"))
    m["change_c"] = m["mean_c_b"] - m["mean_c_a"]
    m["ndvi_change"] = m["mean_ndvi_b"] - m["mean_ndvi_a"]
    m["rank_change"] = m["rank_a"] - m["rank_b"]  # positive = moved up (hotter rank)
    # Relative change removes the day-to-day weather difference between periods
    m["relative_change_c"] = (m["mean_c_b"] - b.attrs["city_mean_c"]) \
        - (m["mean_c_a"] - a.attrs["city_mean_c"])
    m = m.sort_values("change_c", ascending=False).reset_index(drop=True)
    m.attrs["city_change_c"] = b.attrs["city_mean_c"] - a.attrs["city_mean_c"]
    return m


def to_units(c: float, units: str, delta: bool = False) -> float:
    """Convert a Celsius value (or difference) to the user's units, rounded."""
    if c is None or (isinstance(c, float) and np.isnan(c)):
        return None
    if units.upper().startswith("F"):
        return round(delta_c_to_f(c) if delta else c_to_f(c), 1)
    return round(c, 1)
