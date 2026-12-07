# Earth Eye 🛰️

**Personalized urban-heat analyst for Philadelphia, built on Landsat thermal satellite data.**

CIS 4626 Introduction to Deep Learning and Large Language Models · Final Project
Team member: Srujan Damaraju
Domain: Custom (urban heat / Earth observation)

Ask a plain-English question such as *"Which neighborhoods near me get hottest in summer?"*.
Earth Eye measures land surface temperature for all 159 Philadelphia neighborhoods from
Landsat 8/9 imagery, explains the pattern using a knowledge base of EPA, CDC, NWS, USGS and
City of Philadelphia documents, and writes a report tuned to who you are: a resident gets
practical cooling advice in plain words, a city planner gets prioritized intervention
targets with statistics. Follow-up requests ("compare with 2015", "explain it more simply",
"focus on North Philly") refine the report while keeping the conversation's context.

---

## How it meets the four required components

| Requirement | Where | What it does |
|---|---|---|
| **1. Front end** | `frontend/` | Streamlit app. **Profile panel** (role, area, technical level, main concern, units) saved to SQLite and reloaded on start. **Request box** (multi-line, character and token estimate). **Report screen** with summary, metrics, heat map, ranked table, chart, findings, recommendations, caveats and sources. |
| **2. Prompt engineering** | `prompts/` | `system_prompt.md` = role + expertise + rules, filled from the profile (role, level and concern each switch in their own guidance). User prompt built every turn by chaining `EarthEyePromptTemplate`, a subclass of the course `PromptTemplate`: retrieved knowledge, profile, constraints, a private step-by-step plan (chain of thought), refinement note, JSON output format. A few-shot example report is included. |
| **3. Advanced techniques** | `backend/` | **Tool calling (Option B)** inside a **LangChain ReAct agent (Option C)**: Gemini 3.5 Flash-Lite decides when to call 5 tools (`find_neighborhoods`, `find_landsat_scenes`, `analyze_neighborhood_heat`, `compare_time_periods`, `search_heat_knowledge`). **RAG (Option A)**: Gemini embeddings + Chroma; top passages are injected into every prompt with `[S#]` citation tags, and the agent can search for more. |
| **4. Iterative refinement** | `backend/agent.py`, `backend/store.py` | Each follow-up is sent with the full session history (earlier requests and JSON reports). The UI shows versioned panels (v1 initial, v2+ refinements with "what changed"). Sessions are stored in SQLite and can be reopened. |

---

## Architecture

```mermaid
flowchart TD
    U[User] --> FE["Streamlit front end<br/>profile panel · request box · report screen"]
    FE -- profile + request --> PE["Prompt layer<br/>system prompt from profile<br/>EarthEyePromptTemplate user prompt"]
    FE <-- save / load --> DB[(SQLite<br/>profiles · sessions · turns)]
    PE -- retrieval query --> RAG["RAG retriever<br/>Gemini embeddings + Chroma"]
    RAG -- "[S#] passages" --> PE
    PE --> AG["LangChain agent (ReAct loop)<br/>Gemini 3.5 Flash-Lite"]
    AG <-- tool calls --> T["Tools<br/>find_neighborhoods · find_landsat_scenes<br/>analyze_neighborhood_heat · compare_time_periods<br/>search_heat_knowledge"]
    T <--> PC["Microsoft Planetary Computer<br/>Landsat C2 L2 STAC"]
    T --> MAP["Heat / change maps<br/>neighborhood tables"]
    AG -- JSON report --> V["Pydantic validation +<br/>grounding check"]
    V --> FE
    MAP --> FE
    FE -- follow-up + history --> PE
```

**Data pipeline inside `analyze_neighborhood_heat`:** STAC search (Landsat 8/9, cloud < 20%,
June–August, footprint covers the city) → load the clearest scenes onto one fixed 30 m UTM grid
→ convert the thermal band to °C (`DN × 0.00341802 + 149.0 − 273.15`) → mask cloud, shadow,
cirrus, snow and fill using QA_PIXEL, exclude water → average scenes per pixel → rasterize the
159 neighborhoods → per-neighborhood mean, 90th percentile, max, NDVI, difference from the
citywide mean → rank, map and return compact JSON to the model.

**Caching:** downloaded scenes (`data/cache/scenes/`) and finished period analyses (`data/cache/periods/`) are reused, so repeat questions skip the satellite download. Delete `data/cache/` to force a refresh.

**Guardrails:** temperatures come only from tool output; every number in the report's ranked
areas is checked against the tool tables (✅ / ⚠️ shown in the UI); surface temperature is never
described as air temperature; low clear-sky coverage is flagged; malformed JSON gets one
repair attempt, then a safe fallback.

---

## Repository layout

```
earth-eye/
├── frontend/            Streamlit UI (app.py, components.py)
├── backend/             API / logic
│   ├── agent.py         one turn: retrieve → prompts → agent → report
│   ├── tools.py         the 5 LangChain tools
│   ├── report.py        JSON report schema, parsing, grounding check
│   ├── store.py         SQLite persistence
│   ├── config.py        paths, models, study area
│   ├── geo/             Landsat access, analysis, maps, neighborhoods
│   └── rag/             embeddings, ingest (download/chunk/index), retriever
├── prompts/             prompt_template.py (course base class), earth_eye_prompts.py,
│                        system_prompt.md
├── data/                neighborhoods + planning districts, rag_sources.json, rag_docs/
├── scripts/             prefetch_scenes.py (warm the satellite cache), check_models.py,
│                        run_eval.py (evaluation run), mac_*.command (macOS launchers)
├── tests/               offline tests (no API key or network needed)
├── requirements.txt
└── .env.example
```

---

## Setup (macOS / Linux, Python 3.11+)

1. **Clone and enter the repo**
   ```bash
   git clone <repo-url> earth-eye && cd earth-eye
   ```
2. **Create an environment and install dependencies** (either option)
   ```bash
   # with uv
   uv venv --python 3.11 && source .venv/bin/activate && uv pip install -r requirements.txt
   # or with pip
   python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
   ```
3. **Add your Gemini API key** (free at https://aistudio.google.com/app/apikey)
   ```bash
   cp .env.example .env      # then edit .env: GOOGLE_API_KEY=...
   ```
   `.env` is git-ignored; the key is never committed.
4. **Build the knowledge base** (downloads 14 public pages, chunks, embeds, indexes; ~1 min)
   ```bash
   python -m backend.rag.ingest
   ```
5. **Optional: pre-download satellite scenes** so the first answers are instant (~1–3 min per summer)
   ```bash
   python -m scripts.prefetch_scenes --years 2015 2025 2026
   ```
6. **Run the app**
   ```bash
   streamlit run frontend/app.py
   ```
   Open http://localhost:8501, fill in and save a profile in the sidebar, then ask a question.

**Tests** (offline; use synthetic rasters and a scripted fake LLM): `python -m pytest`

**Check which Gemini models your key can use:** `python -m scripts.check_models`

**Evaluation run** (3 profiles × initial request + follow-up, live API; saves prompts, tool calls and reports to `data/outputs/eval/`): `python -m scripts.run_eval`

On macOS the same steps can be started by double-clicking `scripts/mac_setup.command`, `scripts/mac_run_app.command` and `scripts/mac_run_eval.command`.

### Environment variables

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GOOGLE_API_KEY` | yes | – | Gemini chat + embeddings |
| `EARTH_EYE_MODEL` | no | `gemini-3.5-flash-lite` | chat model (about 5 s per answer; `gemini-3.5-flash` is richer but much slower) |
| `EARTH_EYE_EMBED_MODEL` | no | `gemini-embedding-001` | embedding model |
| `EARTH_EYE_TEMPERATURE` | no | `1.0` | chat temperature (Gemini 3.x default) |
| `EARTH_EYE_THINKING` | no | `low` | Gemini 3.x thinking level (`low` is fastest) |
| `EARTH_EYE_FALLBACK_MODEL` | no | `gemini-3.1-flash-lite` | used automatically if the main model is overloaded (503) or rate-limited (429) |

No key is needed for the satellite data (Planetary Computer STAC is open).

---

## Data sources

- **Landsat 8/9 Collection 2 Level-2 surface temperature and reflectance**, USGS, via
  [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/landsat-c2-l2) (public domain).
- **Philadelphia neighborhoods**: [OpenDataPhilly / Azavea open-geo-data](https://github.com/opendataphilly/open-geo-data).
- **Planning districts**: City of Philadelphia Planning Districts (OpenDataPhilly); each
  neighborhood assigned by its centroid (`data/neighborhoods/planning_districts.json`).
- **Knowledge base**: pages listed in `data/rag_sources.json` (U.S. EPA Heat Island program,
  CDC, NOAA National Weather Service, USGS, City of Philadelphia).
- **Course code**: `prompts/prompt_template.py` is the CIS 4626 `PromptTemplate` class, unchanged.

## Limitations

- Landsat measures **surface** temperature around 10:40 a.m. on clear days, not air temperature
  or the heat index.
- Values depend on surface emissivity and on the weather of each scene date; comparisons
  between neighborhoods and periods are more reliable than absolute values.
- Thermal data starts in 2013 (Landsat 8); each summer has only a few cloud-free scenes.
- Philadelphia only, at neighborhood level.
