"""Tools the LLM agent can call (tool / function calling).

Each tool returns compact JSON text for the model. Tools that produce a map or
table also register an "artifact" on the ToolContext so the front end can show
the exact numbers the model saw.
"""

from __future__ import annotations

import json
import pickle
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from langchain_core.tools import tool

from backend import config
from backend.geo import analysis, heatmap, landsat
from backend.geo.neighborhoods import resolve_area, resolve_many

SUMMER = [6, 7, 8]

# Analyses are cached for the life of the process (the Streamlit server), so a
# follow-up question about the same period answers instantly.
_PERIOD_CACHE: dict[tuple, tuple[analysis.Composite, pd.DataFrame]] = {}
_LOAD_LOCK = threading.Lock()  # the agent may call tools in parallel


@dataclass
class ToolContext:
    """Per-turn state shared by the tools."""

    units: str = "F"
    artifacts: list[dict] = field(default_factory=list)
    tool_log: list[dict] = field(default_factory=list)
    sources: dict = field(default_factory=dict)  # chunk id -> knowledge hit with its [S#] tag

    def tag(self, hit: dict) -> dict:
        """Give a retrieved chunk a stable [S#] citation tag for this turn."""
        if hit["id"] not in self.sources:
            self.sources[hit["id"]] = {**hit, "tag": f"S{len(self.sources) + 1}"}
        return self.sources[hit["id"]]

    @property
    def unit_label(self) -> str:
        return "°F" if self.units.upper().startswith("F") else "°C"


def _period(start_date: str, end_date: str, max_cloud: float, summer_only: bool):
    key = (start_date, end_date, float(max_cloud), bool(summer_only))
    with _LOAD_LOCK:
        return _period_locked(key, start_date, end_date, max_cloud, summer_only)


def _period_locked(key, start_date, end_date, max_cloud, summer_only):
    """Composite + neighborhood table for a period: memory -> disk cache -> compute."""
    if key in _PERIOD_CACHE:
        return _PERIOD_CACHE[key]
    disk = config.PERIOD_CACHE_DIR / (f"{start_date}_{end_date}_cloud{int(max_cloud)}_"
                                      f"{'summer' if summer_only else 'all'}.pkl")
    if disk.exists():
        with open(disk, "rb") as fh:
            _PERIOD_CACHE[key] = pickle.load(fh)
        return _PERIOD_CACHE[key]
    months = SUMMER if summer_only else None
    scenes = landsat.load_period(start_date, end_date, max_cloud, months)
    if not scenes:
        raise LookupError(
            f"No clear Landsat 8/9 scenes over Philadelphia between {start_date} and "
            f"{end_date} (cloud < {max_cloud}%, summer_only={summer_only}). "
            "Try a wider date range or a higher max_cloud_cover.")
    comp = analysis.composite(scenes)
    _PERIOD_CACHE[key] = (comp, analysis.neighborhood_stats(comp))
    with open(disk, "wb") as fh:
        pickle.dump(_PERIOD_CACHE[key], fh)
    return _PERIOD_CACHE[key]


def _row(r: pd.Series, units: str) -> dict:
    return {
        "rank": int(r["rank"]),
        "neighborhood": r["neighborhood"],
        "district": r["district"],
        "mean_temp": analysis.to_units(r["mean_c"], units),
        "hottest_10pct_temp": analysis.to_units(r["p90_c"], units),
        "vs_city_avg": analysis.to_units(r["anomaly_c"], units, delta=True),
        "vegetation_ndvi": None if pd.isna(r["mean_ndvi"]) else round(float(r["mean_ndvi"]), 2),
        "clear_sky_coverage_pct": round(100 * float(r["valid_fraction"])),
        **({"warning": "low clear-sky coverage; treat as uncertain"}
           if r.get("low_coverage") else {}),
    }


def _table_for_ui(df: pd.DataFrame, units: str) -> list[dict]:
    return [_row(r, units) for _, r in df.iterrows()]


def _error(msg: str) -> str:
    return json.dumps({"error": msg})


def build_tools(ctx: ToolContext, retriever=None) -> list:
    """Create the tool functions bound to this turn's context."""

    def logged(name: str, args: dict, fn):
        t0 = time.time()
        try:
            out = fn()
        except Exception as exc:  # surfaced to the model so it can recover
            out = _error(f"{type(exc).__name__}: {exc}")
        ctx.tool_log.append({"tool": name, "args": args, "seconds": round(time.time() - t0, 1),
                             "result_preview": out[:1500]})
        return out

    @tool
    def find_neighborhoods(area: str) -> str:
        """Translate a place description into official Philadelphia neighborhood names.

        Use this when the user names an area that may not be an exact neighborhood,
        e.g. "North Philly", "Center City", "Fishtown", "West Philadelphia" or a
        planning district. Returns the matching neighborhood names.

        Args:
            area: Place description typed by the user.
        """
        def run():
            r = resolve_area(area)
            names = r["neighborhoods"]
            out = {k: v for k, v in r.items() if k != "neighborhoods"}
            out["count"] = len(names)
            out["neighborhoods"] = names if len(names) <= 40 else names[:40] + ["..."]
            return json.dumps(out)
        return logged("find_neighborhoods", {"area": area}, run)

    @tool
    def find_landsat_scenes(start_date: str, end_date: str, max_cloud_cover: float = 20.0,
                            summer_only: bool = True) -> str:
        """List clear Landsat 8/9 thermal scenes covering Philadelphia in a date range.

        Use this to check what satellite data exists before analyzing, or when the
        user asks about data availability. Data starts in 2013.

        Args:
            start_date: First date, YYYY-MM-DD.
            end_date: Last date, YYYY-MM-DD.
            max_cloud_cover: Maximum scene cloud cover in percent (default 20).
            summer_only: Keep only June-August scenes (default true).
        """
        def run():
            items = landsat.search_items(start_date, end_date, max_cloud_cover,
                                         SUMMER if summer_only else None)
            return json.dumps({"count": len(items),
                               "scenes": [landsat.item_summary(i) for i in items[:25]]})
        return logged("find_landsat_scenes", {"start_date": start_date, "end_date": end_date,
                                              "max_cloud_cover": max_cloud_cover,
                                              "summer_only": summer_only}, run)

    @tool
    def analyze_neighborhood_heat(start_date: str, end_date: str,
                                  areas: Optional[list[str]] = None, top_n: int = 10,
                                  summer_only: bool = True,
                                  max_cloud_cover: float = 20.0) -> str:
        """Measure land surface temperature for every Philadelphia neighborhood.

        Averages the clearest Landsat scenes in the period, then ranks all 159
        neighborhoods by mean surface temperature. Also returns vegetation (NDVI)
        and how each area compares with the citywide average. Produces a heat map
        for the report. This is the ONLY source of temperature numbers.

        Args:
            start_date: First date, YYYY-MM-DD (e.g. 2025-06-01 for summer 2025).
            end_date: Last date, YYYY-MM-DD (e.g. 2025-08-31).
            areas: Optional places to focus on (neighborhoods, districts or
                regions such as "North Philly"). Empty = whole city.
            top_n: How many of the hottest neighborhoods to list (default 10).
            summer_only: Use only June-August scenes (default true).
            max_cloud_cover: Maximum scene cloud cover in percent (default 20).
        """
        args = {"start_date": start_date, "end_date": end_date, "areas": areas or [],
                "top_n": top_n, "summer_only": summer_only, "max_cloud_cover": max_cloud_cover}

        def run():
            comp, df = _period(start_date, end_date, max_cloud_cover, summer_only)
            focus, matches = resolve_many(areas)
            u = ctx.units
            hottest = df.dropna(subset=["mean_c"]).head(int(top_n))
            coolest = df.dropna(subset=["mean_c"]).tail(5).iloc[::-1]
            result = {
                "units": ctx.unit_label,
                "period": {"start": start_date, "end": end_date, "summer_only": summer_only},
                "scenes_used": comp.scenes,
                "citywide_mean_temp": analysis.to_units(df.attrs["city_mean_c"], u),
                "neighborhoods_ranked": int(df.attrs["n_neighborhoods"]),
                "hottest": [_row(r, u) for _, r in hottest.iterrows()],
                "coolest": [_row(r, u) for _, r in coolest.iterrows()],
                "heat_vs_vegetation_correlation_r":
                    None if (r := analysis.heat_vegetation_correlation(df)) is None
                    else round(r, 2),
            }
            if areas:
                sel = df[df["neighborhood"].isin(focus)]
                result["focus_area_matches"] = matches
                result["focus_neighborhoods"] = [_row(r, u) for _, r in sel.iterrows()]
                if len(sel):
                    result["focus_area_mean_temp"] = analysis.to_units(
                        float(np.average(sel["mean_c"].dropna(),
                                         weights=sel.dropna(subset=["mean_c"])["n_pixels"])), u)
            by_district = (df.groupby("district")["mean_c"].mean().sort_values(ascending=False))
            result["planning_districts_hottest_first"] = [
                {"district": d, "mean_temp": analysis.to_units(v, u)}
                for d, v in by_district.items()]

            title = (f"Land surface temperature, {start_date} to {end_date}"
                     + (" (summer scenes)" if summer_only else ""))
            path = heatmap.render_heat_map(comp, df, u, title, highlight=focus or None)
            ctx.artifacts.append({
                "kind": "heat_map", "title": title, "path": path, "units": ctx.unit_label,
                "params": args, "scenes": comp.scenes,
                "city_mean": result["citywide_mean_temp"],
                "table": _table_for_ui(df, u), "focus": focus,
                "correlation_r": result["heat_vs_vegetation_correlation_r"],
            })
            return json.dumps(result)
        return logged("analyze_neighborhood_heat", args, run)

    @tool
    def compare_time_periods(period_a_start: str, period_a_end: str, period_b_start: str,
                             period_b_end: str, areas: Optional[list[str]] = None,
                             top_n: int = 8, summer_only: bool = True,
                             max_cloud_cover: float = 20.0) -> str:
        """Compare neighborhood surface temperatures between two periods.

        Use for questions like "compare 2015 vs 2025" or "has it gotten hotter".
        Reports the citywide change and which neighborhoods warmed more or less
        than the city overall (relative change removes day-to-day weather
        differences between the scene dates). Produces a change map.

        Args:
            period_a_start: Earlier period start, YYYY-MM-DD.
            period_a_end: Earlier period end, YYYY-MM-DD.
            period_b_start: Later period start, YYYY-MM-DD.
            period_b_end: Later period end, YYYY-MM-DD.
            areas: Optional places to focus on. Empty = whole city.
            top_n: How many biggest relative warmers/coolers to list (default 8).
            summer_only: Use only June-August scenes (default true).
            max_cloud_cover: Maximum scene cloud cover in percent (default 20).
        """
        args = {"period_a": [period_a_start, period_a_end],
                "period_b": [period_b_start, period_b_end], "areas": areas or [],
                "top_n": top_n, "summer_only": summer_only, "max_cloud_cover": max_cloud_cover}

        def run():
            comp_a, df_a = _period(period_a_start, period_a_end, max_cloud_cover, summer_only)
            comp_b, df_b = _period(period_b_start, period_b_end, max_cloud_cover, summer_only)
            ch = analysis.compare_tables(df_a, df_b)
            focus, matches = resolve_many(areas)
            u = ctx.units

            def crow(r):
                return {"neighborhood": r["neighborhood"], "district": r["district"],
                        "temp_a": analysis.to_units(r["mean_c_a"], u),
                        "temp_b": analysis.to_units(r["mean_c_b"], u),
                        "change": analysis.to_units(r["change_c"], u, delta=True),
                        "change_vs_city": analysis.to_units(r["relative_change_c"], u,
                                                            delta=True),
                        "rank_a": int(r["rank_a"]), "rank_b": int(r["rank_b"]),
                        "ndvi_change": None if pd.isna(r["ndvi_change"])
                        else round(float(r["ndvi_change"]), 3)}

            rel = ch.sort_values("relative_change_c", ascending=False)
            result = {
                "units": ctx.unit_label,
                "period_a": {"start": period_a_start, "end": period_a_end,
                             "scenes": comp_a.scenes,
                             "citywide_mean_temp": analysis.to_units(df_a.attrs["city_mean_c"], u)},
                "period_b": {"start": period_b_start, "end": period_b_end,
                             "scenes": comp_b.scenes,
                             "citywide_mean_temp": analysis.to_units(df_b.attrs["city_mean_c"], u)},
                "citywide_change": analysis.to_units(ch.attrs["city_change_c"], u, delta=True),
                "note": ("Citywide change mostly reflects the weather on the scene dates. "
                         "Use change_vs_city to judge which neighborhoods truly warmed "
                         "relative to the rest of the city."),
                "warmed_most_vs_city": [crow(r) for _, r in rel.head(int(top_n)).iterrows()],
                "warmed_least_vs_city": [crow(r) for _, r in
                                         rel.tail(int(top_n)).iloc[::-1].iterrows()],
            }
            if areas:
                result["focus_area_matches"] = matches
                result["focus_neighborhoods"] = [
                    crow(r) for _, r in ch[ch["neighborhood"].isin(focus)].iterrows()]
            title = (f"Change in surface temperature vs. city: {period_a_start[:4]}"
                     f" to {period_b_start[:4]}")
            path = heatmap.render_change_map(comp_a, comp_b, ch, u, title,
                                             highlight=focus or None)
            ctx.artifacts.append({
                "kind": "change_map", "title": title, "path": path, "units": ctx.unit_label,
                "params": args, "scenes": comp_a.scenes + comp_b.scenes,
                "citywide_change": result["citywide_change"],
                "table": [crow(r) for _, r in rel.iterrows()], "focus": focus,
            })
            return json.dumps(result)
        return logged("compare_time_periods", args, run)

    @tool
    def search_heat_knowledge(query: str) -> str:
        """Search the Earth Eye knowledge base (EPA, CDC, NWS, USGS, City of
        Philadelphia documents) for background on urban heat, health risks,
        cooling strategies and how satellite surface temperature works.

        Use when you need to explain WHY an area is hot, what to do about it, or a
        limitation of the data. Cite results by their [S#] tag.

        Args:
            query: What to look up, in plain language.
        """
        def run():
            if retriever is None:
                return _error("Knowledge base not built. Run: python -m backend.rag.ingest")
            hits = [ctx.tag(h) for h in retriever.search(query, k=4)]
            return json.dumps({"results": [
                {"tag": f"[{h['tag']}]", "source": h["title"], "url": h["url"],
                 "text": h["text"]} for h in hits]})
        return logged("search_heat_knowledge", {"query": query}, run)

    return [find_neighborhoods, find_landsat_scenes, analyze_neighborhood_heat,
            compare_time_periods, search_heat_knowledge]
