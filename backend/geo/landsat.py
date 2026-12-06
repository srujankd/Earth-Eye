"""Landsat Collection 2 Level-2 access via Microsoft Planetary Computer.

Every scene is loaded onto the same 30 m UTM grid covering Philadelphia, so
scenes can be averaged pixel by pixel. Loaded scenes are cached as .npz files
in data/cache/scenes/ so repeated questions (and the live demo) do not
re-download imagery.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import numpy as np

from backend import config

# QA_PIXEL bit flags (Landsat Collection 2)
QA_FILL = 1 << 0
QA_DILATED_CLOUD = 1 << 1
QA_CIRRUS = 1 << 2
QA_CLOUD = 1 << 3
QA_CLOUD_SHADOW = 1 << 4
QA_SNOW = 1 << 5
QA_WATER = 1 << 7
QA_BAD = QA_FILL | QA_DILATED_CLOUD | QA_CIRRUS | QA_CLOUD | QA_CLOUD_SHADOW | QA_SNOW

# Defaults from the STAC raster:bands metadata; overridden per item when present
ST_SCALE, ST_OFFSET = 0.00341802, 149.0
SR_SCALE, SR_OFFSET = 0.0000275, -0.2


@dataclass
class Scene:
    """One cloud-masked Landsat scene on the Philadelphia grid."""

    scene_id: str
    acquired: str  # ISO date
    cloud_cover: float
    platform: str
    lst_c: np.ndarray  # land surface temperature, deg C, NaN where invalid
    ndvi: np.ndarray  # vegetation index, NaN where invalid
    water: np.ndarray  # bool, water pixels
    transform: tuple  # affine (a, b, c, d, e, f)
    crs: str

    @property
    def valid_fraction(self) -> float:
        return float(np.isfinite(self.lst_c).mean())


# --------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def city_geobox():
    """The fixed 30 m UTM grid that every scene is resampled onto."""
    from odc.geo.geobox import GeoBox
    from odc.geo.geom import BoundingBox

    bb = BoundingBox(*config.PHILLY_BBOX, crs="EPSG:4326").to_crs(config.UTM_CRS)
    return GeoBox.from_bbox(bb, crs=config.UTM_CRS, resolution=config.RESOLUTION_M)


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------
def _catalog():
    import planetary_computer
    import pystac_client

    return pystac_client.Client.open(config.STAC_URL,
                                     modifier=planetary_computer.sign_inplace)


def _coverage(item) -> float:
    """Fraction of the city bounding box covered by the scene footprint."""
    from shapely.geometry import box, shape

    city = box(*config.PHILLY_BBOX)
    return float(shape(item.geometry).intersection(city).area / city.area)


def validate_dates(start_date: str, end_date: str) -> tuple[date, date]:
    s, e = date.fromisoformat(start_date), date.fromisoformat(end_date)
    if e < s:
        raise ValueError(f"end_date {end_date} is before start_date {start_date}")
    if e.year < config.FIRST_YEAR:
        raise ValueError(f"Landsat 8/9 thermal data starts in {config.FIRST_YEAR}; "
                         f"requested period ends {end_date}")
    return s, e


def search_items(start_date: str, end_date: str, max_cloud: float = config.DEFAULT_MAX_CLOUD,
                 months: list[int] | None = None):
    """STAC items over Philadelphia, clearest first, footprint covering the city."""
    validate_dates(start_date, end_date)
    search = _catalog().search(
        collections=[config.COLLECTION],
        bbox=config.PHILLY_BBOX,
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": max_cloud}, "platform": {"in": config.PLATFORMS}},
        max_items=500,
    )
    items = [it for it in search.items() if _coverage(it) >= config.MIN_SCENE_COVERAGE]
    if months:
        items = [it for it in items if it.datetime.month in months]
    items.sort(key=lambda it: it.properties.get("eo:cloud_cover", 100))
    return items


def item_summary(item) -> dict:
    return {
        "scene_id": item.id,
        "date": item.datetime.date().isoformat(),
        "cloud_cover_pct": round(float(item.properties.get("eo:cloud_cover", -1)), 1),
        "platform": item.properties.get("platform"),
    }


# --------------------------------------------------------------------------
# Loading + caching
# --------------------------------------------------------------------------
def _scale_offset(item, asset: str, default: tuple[float, float]) -> tuple[float, float]:
    bands = item.assets[asset].extra_fields.get("raster:bands") or [{}]
    return float(bands[0].get("scale", default[0])), float(bands[0].get("offset", default[1]))


def qa_masks(qa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (bad, water) boolean masks from a QA_PIXEL array."""
    qa = qa.astype(np.uint16)
    return (qa & QA_BAD) != 0, (qa & QA_WATER) != 0


def dn_to_celsius(dn: np.ndarray, scale: float = ST_SCALE, offset: float = ST_OFFSET) -> np.ndarray:
    """Landsat C2 surface temperature digital number -> degrees Celsius (0 = no data)."""
    out = dn.astype(np.float32) * scale + offset - 273.15
    out[dn == 0] = np.nan
    return out


def reflectance(dn: np.ndarray, scale: float = SR_SCALE, offset: float = SR_OFFSET) -> np.ndarray:
    out = dn.astype(np.float32) * scale + offset
    out[dn == 0] = np.nan
    return out


def compute_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
    ndvi[~np.isfinite(ndvi)] = np.nan
    return np.clip(ndvi, -1, 1)


def _cache_path(scene_id: str):
    return config.SCENE_CACHE_DIR / f"{scene_id}.npz"


def _from_cache(scene_id: str) -> Scene | None:
    p = _cache_path(scene_id)
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return Scene(lst_c=z["lst_c"], ndvi=z["ndvi"], water=z["water"],
                 transform=tuple(meta.pop("transform")), **meta)


def _to_cache(scene: Scene) -> None:
    meta = {"scene_id": scene.scene_id, "acquired": scene.acquired,
            "cloud_cover": scene.cloud_cover, "platform": scene.platform,
            "crs": scene.crs, "transform": list(scene.transform)}
    np.savez_compressed(_cache_path(scene.scene_id), lst_c=scene.lst_c, ndvi=scene.ndvi,
                        water=scene.water, meta=json.dumps(meta))


def load_scene(item) -> Scene:
    """Download (or read from cache) one scene, cloud-masked, on the city grid."""
    cached = _from_cache(item.id)
    if cached is not None:
        return cached

    import odc.stac

    gb = city_geobox()
    ds = odc.stac.load([item], bands=["lwir11", "qa_pixel", "red", "nir08"],
                       geobox=gb, resampling="nearest", groupby="solar_day")
    qa = ds["qa_pixel"].values[0]
    bad, water = qa_masks(qa)

    st_s, st_o = _scale_offset(item, "lwir11", (ST_SCALE, ST_OFFSET))
    sr_s, sr_o = _scale_offset(item, "red", (SR_SCALE, SR_OFFSET))
    lst = dn_to_celsius(ds["lwir11"].values[0], st_s, st_o)
    red = reflectance(ds["red"].values[0], sr_s, sr_o)
    nir = reflectance(ds["nir08"].values[0], sr_s, sr_o)
    ndvi = compute_ndvi(red, nir)
    lst[bad] = np.nan
    ndvi[bad] = np.nan

    a = gb.affine
    scene = Scene(scene_id=item.id, acquired=item.datetime.date().isoformat(),
                  cloud_cover=float(item.properties.get("eo:cloud_cover", -1)),
                  platform=item.properties.get("platform", ""),
                  lst_c=lst.astype(np.float32), ndvi=ndvi.astype(np.float32), water=water,
                  transform=(a.a, a.b, a.c, a.d, a.e, a.f), crs=str(gb.crs))
    _to_cache(scene)
    return scene


def load_period(start_date: str, end_date: str, max_cloud: float = config.DEFAULT_MAX_CLOUD,
                months: list[int] | None = None,
                max_scenes: int = config.MAX_SCENES_PER_PERIOD) -> list[Scene]:
    """Load the clearest scenes for a period (at most `max_scenes`)."""
    items = search_items(start_date, end_date, max_cloud, months)[:max_scenes]
    return [load_scene(it) for it in items]
