"""Central configuration: paths, model names and study-area constants."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# --- LLM -------------------------------------------------------------------
# flash-lite answers in ~10 s; gemini-3.5-flash is richer but took ~100 s per turn in testing
GEMINI_MODEL = os.getenv("EARTH_EYE_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EARTH_EYE_EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = 768
# Gemini 3.x models are tuned for the default temperature of 1.0
LLM_TEMPERATURE = float(os.getenv("EARTH_EYE_TEMPERATURE", "1.0"))
# Gemini 3.x reasoning depth: "low" answers much faster and is enough for tool use
THINKING_LEVEL = os.getenv("EARTH_EYE_THINKING", "low")
# Used automatically when the main model is overloaded (503) or rate-limited (429)
FALLBACK_MODEL = os.getenv("EARTH_EYE_FALLBACK_MODEL", "gemini-3.1-flash-lite")

# --- Paths -----------------------------------------------------------------
DATA_DIR = ROOT / "data"
NEIGHBORHOODS_PATH = DATA_DIR / "neighborhoods" / "philadelphia-neighborhoods.geojson"
DISTRICTS_PATH = DATA_DIR / "neighborhoods" / "planning_districts.json"
RAG_SOURCES_PATH = DATA_DIR / "rag_sources.json"
RAG_DOCS_DIR = DATA_DIR / "rag_docs"
CHROMA_DIR = DATA_DIR / "chroma"
CACHE_DIR = DATA_DIR / "cache"
SCENE_CACHE_DIR = CACHE_DIR / "scenes"
PERIOD_CACHE_DIR = CACHE_DIR / "periods"  # finished composites + neighborhood tables
OUTPUT_DIR = DATA_DIR / "outputs"
MAPS_DIR = OUTPUT_DIR / "maps"
DB_PATH = DATA_DIR / "earth_eye.db"

for _d in (SCENE_CACHE_DIR, PERIOD_CACHE_DIR, MAPS_DIR, RAG_DOCS_DIR, CHROMA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Satellite data ----------------------------------------------------------
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "landsat-c2-l2"
PLATFORMS = ["landsat-8", "landsat-9"]  # thermal band lwir11; archive starts 2013
FIRST_YEAR = 2013

# City of Philadelphia extent (lon/lat), from the neighborhood boundaries
PHILLY_BBOX = (-75.2803, 39.8670, -74.9557, 40.1380)
UTM_CRS = "EPSG:32618"  # native CRS of Landsat path/row 014/032
RESOLUTION_M = 30

DEFAULT_MAX_CLOUD = 20.0
MAX_SCENES_PER_PERIOD = 6  # clearest scenes averaged per period
MIN_SCENE_COVERAGE = 0.95  # fraction of the city bbox a scene footprint must cover
MIN_VALID_FRACTION = 0.3  # neighborhoods with less clear-sky coverage are flagged
