"""The structured report the LLM must return, plus parsing and a grounding check."""

from __future__ import annotations

import json
import re
from typing import Optional

from pydantic import BaseModel, Field, ValidationError


class KeyNumber(BaseModel):
    label: str
    value: str = Field(description="Number with units, copied from tool output")


class RankedArea(BaseModel):
    neighborhood: str
    mean_temp: Optional[float] = Field(None, description="Copied exactly from tool output")
    vs_city_avg: Optional[float] = Field(None, description="Copied exactly from tool output")
    note: str = ""


class EarthEyeReport(BaseModel):
    title: str
    summary: str
    key_numbers: list[KeyNumber] = []
    ranked_areas: list[RankedArea] = []
    findings: list[str] = []
    recommendations: list[str] = []
    caveats: list[str] = []
    sources: list[str] = []
    data_used: str = ""
    change_from_previous: Optional[str] = None
    follow_up_suggestions: list[str] = []


def schema_text() -> str:
    """Compact JSON skeleton shown to the model in the system prompt."""
    return json.dumps({
        "title": "short report title",
        "summary": "2-4 sentence direct answer",
        "key_numbers": [{"label": "...", "value": "number with units"}],
        "ranked_areas": [{"neighborhood": "...", "mean_temp": 0.0, "vs_city_avg": 0.0,
                          "note": "why it matters to this user"}],
        "findings": ["..."],
        "recommendations": ["..."],
        "caveats": ["..."],
        "sources": ["[S1] Title"],
        "data_used": "Landsat scenes and dates used",
        "change_from_previous": None,
        "follow_up_suggestions": ["..."],
    }, indent=1)


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of model text (handles ```json fences)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found")
    return json.loads(text[start:end + 1])


def parse_report(text: str) -> EarthEyeReport:
    return EarthEyeReport.model_validate(extract_json(text))


def fallback_report(text: str, reason: str) -> EarthEyeReport:
    return EarthEyeReport(title="Earth Eye response", summary=text.strip()[:4000],
                          caveats=[f"The response could not be formatted as a report ({reason})."])


def grounding_check(report: EarthEyeReport, artifacts: list[dict], tol: float = 0.15) -> list[dict]:
    """Compare every number in ranked_areas against the tool tables.

    Returns one row per ranked area with status "verified", "mismatch" or
    "not in tool output" so the UI (and the evaluation) can flag hallucinations.
    """
    lookup: dict[str, dict] = {}
    for art in reversed(artifacts):  # the latest analysis wins
        for row in art.get("table", []):
            if "mean_temp" not in row:  # comparison table
                row = {**row, "mean_temp": row.get("temp_b"),
                       "vs_city_avg": row.get("change_vs_city")}
            lookup.setdefault(row["neighborhood"].lower(), row)
    checks = []
    for area in report.ranked_areas:
        row = lookup.get(area.neighborhood.lower())
        if row is None:
            checks.append({"neighborhood": area.neighborhood, "status": "not in tool output"})
            continue
        problems = []
        for field_name, tool_key in (("mean_temp", "mean_temp"), ("vs_city_avg", "vs_city_avg")):
            claimed = getattr(area, field_name)
            actual = row.get(tool_key)
            if claimed is None or actual is None:
                continue
            if abs(float(claimed) - float(actual)) > tol:
                problems.append(f"{field_name}: report {claimed} vs data {actual}")
        checks.append({"neighborhood": area.neighborhood,
                       "status": "mismatch" if problems else "verified",
                       "detail": "; ".join(problems)})
    return checks


__all__ = ["EarthEyeReport", "RankedArea", "KeyNumber", "schema_text", "parse_report",
           "fallback_report", "grounding_check", "extract_json", "ValidationError"]
