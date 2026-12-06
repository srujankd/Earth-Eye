"""Philadelphia neighborhood boundaries, planning districts and name matching."""

import difflib
import json
from functools import lru_cache

import geopandas as gpd

from backend import config


@lru_cache(maxsize=1)
def load_neighborhoods() -> gpd.GeoDataFrame:
    """Return the 159 OpenDataPhilly neighborhoods with a `district` column."""
    gdf = gpd.read_file(config.NEIGHBORHOODS_PATH)
    gdf = gdf.rename(columns={"LISTNAME": "name"})[["name", "geometry"]]
    districts = json.loads(config.DISTRICTS_PATH.read_text())["neighborhood_to_district"]
    gdf["district"] = gdf["name"].map(districts).fillna("Unknown")
    return gdf.sort_values("name").reset_index(drop=True)


def all_names() -> list[str]:
    return load_neighborhoods()["name"].tolist()


def all_districts() -> list[str]:
    return sorted(load_neighborhoods()["district"].unique().tolist())


# Everyday names for parts of the city -> official planning districts.
REGION_ALIASES = {
    "center city": ["Central"],
    "central": ["Central"],
    "north philly": ["North", "Lower North", "Upper North"],
    "north philadelphia": ["North", "Lower North", "Upper North"],
    "south philly": ["South", "Lower South"],
    "south philadelphia": ["South", "Lower South"],
    "west philly": ["West", "University Southwest", "West Park"],
    "west philadelphia": ["West", "University Southwest", "West Park"],
    "southwest philly": ["Lower Southwest", "University Southwest"],
    "northeast philly": ["Lower Northeast", "Central Northeast", "North Delaware",
                         "Lower Far Northeast", "Upper Far Northeast"],
    "northeast philadelphia": ["Lower Northeast", "Central Northeast", "North Delaware",
                               "Lower Far Northeast", "Upper Far Northeast"],
    "the northeast": ["Lower Northeast", "Central Northeast", "North Delaware",
                      "Lower Far Northeast", "Upper Far Northeast"],
    "northwest philly": ["Lower Northwest", "Upper Northwest"],
    "northwest philadelphia": ["Lower Northwest", "Upper Northwest"],
    "river wards": ["River Wards"],
    "kensington": ["River Wards", "Lower North"],
    "university city": ["University Southwest"],
}


# Well-known places -> the neighborhood(s) they sit in.
LANDMARKS = {
    "temple": ["North Central"], "temple university": ["North Central"],
    "penn": ["University City"], "upenn": ["University City"], "drexel": ["Powelton"],
    "fairmount park": ["East Park", "West Park"], "south street": ["Queen Village"],
    "city hall": ["Center City East", "Logan Square"], "the navy yard": ["Navy Yard"],
    "the airport": ["Airport"], "fdr park": ["Packer Park", "Stadium District"],
}


def resolve_area(query: str) -> dict:
    """Turn free text ("North Philly", "Fishtown", "Lower North") into neighborhoods.

    Returns a dict with the matched neighborhood names, how they were matched,
    and suggestions when nothing matched.
    """
    gdf = load_neighborhoods()
    q = (query or "").strip().lower()
    if q in {"", "all", "philadelphia", "philly", "citywide", "city", "the city", "whole city"}:
        return {"query": query, "match_type": "citywide", "neighborhoods": all_names()}

    if q in REGION_ALIASES:
        dists = REGION_ALIASES[q]
        names = gdf[gdf["district"].isin(dists)]["name"].tolist()
        return {"query": query, "match_type": "region", "districts": dists,
                "neighborhoods": names}

    if q in LANDMARKS:
        return {"query": query, "match_type": "landmark", "neighborhoods": LANDMARKS[q]}

    district_lookup = {d.lower(): d for d in all_districts()}
    if q in district_lookup or q.removesuffix(" district") in district_lookup:
        d = district_lookup.get(q) or district_lookup[q.removesuffix(" district")]
        names = gdf[gdf["district"] == d]["name"].tolist()
        return {"query": query, "match_type": "planning_district", "districts": [d],
                "neighborhoods": names}

    name_lookup = {n.lower(): n for n in all_names()}
    if q in name_lookup:
        return {"query": query, "match_type": "neighborhood",
                "neighborhoods": [name_lookup[q]]}

    contains = [n for n in all_names() if q in n.lower()]
    if contains:
        return {"query": query, "match_type": "partial_name", "neighborhoods": contains}

    close = difflib.get_close_matches(q, list(name_lookup), n=5, cutoff=0.6)
    if close:
        return {"query": query, "match_type": "fuzzy",
                "neighborhoods": [name_lookup[c] for c in close]}

    return {"query": query, "match_type": "none", "neighborhoods": [],
            "suggestions": difflib.get_close_matches(q, list(name_lookup), n=5, cutoff=0.3)
            + sorted(REGION_ALIASES)[:6]}


def resolve_many(areas: list[str] | None) -> tuple[list[str], list[dict]]:
    """Resolve several area strings; returns (unique neighborhood names, match details)."""
    if not areas:
        return [], []
    names, details = [], []
    for a in areas:
        r = resolve_area(a)
        details.append({k: v for k, v in r.items() if k != "neighborhoods"}
                       | {"count": len(r["neighborhoods"])})
        for n in r["neighborhoods"]:
            if n not in names:
                names.append(n)
    return names, details
