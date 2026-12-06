"""Render surface-temperature and change maps as PNG files."""

from __future__ import annotations

import hashlib
import threading

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backend import config  # noqa: E402
from backend.geo.analysis import Composite, c_to_f, delta_c_to_f  # noqa: E402
from backend.geo.neighborhoods import load_neighborhoods  # noqa: E402

# pyplot is not thread-safe and the agent may run tools in parallel
_PLOT_LOCK = threading.Lock()


def _extent(transform: tuple, shape: tuple) -> list[float]:
    a, _, c, _, e, f = transform[:6]
    h, w = shape
    return [c, c + a * w, f + e * h, f]


def _key(*parts) -> str:
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:12]


def _base_axes(title: str):
    fig, ax = plt.subplots(figsize=(8, 8.6), dpi=110)
    ax.set_title(title, fontsize=12, loc="left")
    ax.set_axis_off()
    return fig, ax


def _draw_boundaries(ax, crs: str, highlight: list[str] | None = None):
    gdf = load_neighborhoods().to_crs(crs)
    gdf.boundary.plot(ax=ax, color="white", linewidth=0.35, alpha=0.7)
    if highlight:
        sel = gdf[gdf["name"].isin(highlight)]
        sel.boundary.plot(ax=ax, color="black", linewidth=1.4)
    return gdf


_OFFSETS_M = [(0, 0), (0, 1300), (0, -1300), (0, 2600), (0, -2600), (3500, 0), (-3500, 0),
              (3500, 1300), (-3500, -1300)]


def _label(ax, gdf, names: list[str], color: str = "black", placed: list | None = None):
    """Label neighborhoods, nudging labels apart (with a leader line) when they collide."""
    placed = [] if placed is None else placed
    sub = gdf[gdf["name"].isin(names)]
    for _, row in sub.iterrows():
        p = row.geometry.representative_point()
        half_w = 160 * len(row["name"])  # approx. label half-width in metres at this scale
        for dx, dy in _OFFSETS_M:
            x, y = p.x + dx, p.y + dy
            if all(abs(x - px) > half_w + pw or abs(y - py) > 1100 for px, py, pw in placed):
                break
        placed.append((x, y, half_w))
        ax.annotate(row["name"], (p.x, p.y), xytext=(x, y), textcoords="data", fontsize=7,
                    ha="center", va="center", color=color,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
                    arrowprops=None if (x, y) == (p.x, p.y) else
                    dict(arrowstyle="-", color="white", lw=0.6))
    return placed


def render_heat_map(*args, **kwargs) -> str:
    with _PLOT_LOCK:
        return _render_heat_map(*args, **kwargs)


def _render_heat_map(comp: Composite, stats: pd.DataFrame, units: str, title: str,
                    highlight: list[str] | None = None, label_top: int = 5) -> str:
    """Surface-temperature map with neighborhood outlines; returns the PNG path."""
    path = config.MAPS_DIR / f"heat_{_key(title, units, comp.scenes, highlight)}.png"
    from backend.geo.analysis import label_raster

    labels, _, _ = label_raster(comp.shape, comp.transform, comp.crs)
    data = comp.lst_c.copy()
    data[comp.water | (labels == 0)] = np.nan  # show the city only
    if units.upper().startswith("F"):
        data, unit_label = c_to_f(data), "°F"
    else:
        unit_label = "°C"
    vmin, vmax = np.nanpercentile(data, [2, 98])

    fig, ax = _base_axes(title)
    im = ax.imshow(data, extent=_extent(comp.transform, comp.shape), cmap="inferno",
                   vmin=vmin, vmax=vmax, interpolation="nearest")
    gdf = _draw_boundaries(ax, comp.crs, highlight)
    hottest = stats.dropna(subset=["mean_c"]).head(label_top)["neighborhood"].tolist()
    coolest = stats.dropna(subset=["mean_c"]).tail(3)["neighborhood"].tolist()
    placed = _label(ax, gdf, hottest)
    _label(ax, gdf, coolest, color="#1f4e79", placed=placed)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01)
    cb.set_label(f"Land surface temperature ({unit_label})")
    dates = ", ".join(s["date"] for s in comp.scenes)
    fig.text(0.01, 0.01, f"Landsat 8/9 Collection 2 surface temperature, mean of: {dates}. "
             "Water and cloud masked.", fontsize=7, color="#444")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def render_change_map(*args, **kwargs) -> str:
    with _PLOT_LOCK:
        return _render_change_map(*args, **kwargs)


def _render_change_map(comp_a: Composite, comp_b: Composite, change: pd.DataFrame,
                      units: str, title: str, highlight: list[str] | None = None) -> str:
    """Neighborhood choropleth of temperature change relative to the citywide change."""
    path = config.MAPS_DIR / f"change_{_key(title, units, comp_a.scenes, comp_b.scenes)}.png"
    gdf = load_neighborhoods().to_crs(comp_b.crs).merge(
        change[["neighborhood", "relative_change_c"]], left_on="name",
        right_on="neighborhood", how="left")
    vals = gdf["relative_change_c"]
    if units.upper().startswith("F"):
        vals, unit_label = delta_c_to_f(vals), "°F"
    else:
        unit_label = "°C"
    gdf["plot_val"] = vals
    lim = float(np.nanmax(np.abs(vals))) or 1.0

    fig, ax = _base_axes(title)
    gdf.plot(column="plot_val", ax=ax, cmap="RdBu_r", vmin=-lim, vmax=lim, legend=True,
             legend_kwds={"label": f"Change vs. citywide change ({unit_label})",
                          "fraction": 0.035, "pad": 0.01},
             edgecolor="white", linewidth=0.3, missing_kwds={"color": "lightgrey"})
    if highlight:
        gdf[gdf["name"].isin(highlight)].boundary.plot(ax=ax, color="black", linewidth=1.4)
    movers = change.head(3)["neighborhood"].tolist() + change.tail(3)["neighborhood"].tolist()
    _label(ax, gdf, movers)
    fig.text(0.01, 0.01, "Red = warmed more than the city overall; blue = warmed less "
             "(or cooled). Landsat 8/9 surface temperature.", fontsize=7, color="#444")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)
