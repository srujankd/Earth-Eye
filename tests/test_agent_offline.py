"""End-to-end agent test with a scripted fake LLM and synthetic satellite scenes.

Checks the wiring that the live app depends on: system prompt in, tool call
executed, artifact registered, JSON report parsed, numbers grounded, and the
second turn sees the first turn as history.
"""

import json

import numpy as np
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from backend import tools
from backend.agent import EarthEyeAgent
from backend.geo import landsat
from backend.geo.landsat import Scene


SEEN: list = []  # messages the fake model received, per call


class ScriptedLLM(BaseChatModel):
    """Calls analyze_neighborhood_heat once, then writes a report from its output."""

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        SEEN.append(messages)
        last = messages[-1]
        if isinstance(last, HumanMessage):
            msg = AIMessage(content="", tool_calls=[{
                "name": "analyze_neighborhood_heat", "id": "call_1",
                "args": {"start_date": "2025-06-01", "end_date": "2025-08-31",
                         "areas": ["North Philly"], "top_n": 3}}])
        else:
            assert isinstance(last, ToolMessage)
            data = json.loads(last.content)
            top = data["hottest"][0]
            msg = AIMessage(content=json.dumps({
                "title": "Hottest areas", "summary": f"{top['neighborhood']} is hottest.",
                "key_numbers": [{"label": "City average",
                                 "value": f"{data['citywide_mean_temp']}{data['units']}"}],
                "ranked_areas": [{"neighborhood": top["neighborhood"],
                                  "mean_temp": top["mean_temp"],
                                  "vs_city_avg": top["vs_city_avg"], "note": "hot"}],
                "findings": ["f"], "recommendations": ["r [S1]"], "caveats": ["c"],
                "sources": ["[S1] Trees"], "data_used": "synthetic",
                "change_from_previous": None, "follow_up_suggestions": ["simpler"]}))
        return ChatResult(generations=[ChatGeneration(message=msg)])


class FakeRetriever:
    def search(self, query, k=4):
        return [{"id": "trees::0", "title": "Trees", "publisher": "EPA", "url": "u",
                 "text": "Trees cool neighborhoods.", "distance": 0.2}]


@pytest.fixture
def synthetic_scenes(monkeypatch, tmp_path):
    from backend import config

    monkeypatch.setattr(config, "MAPS_DIR", tmp_path)  # keep test maps out of data/outputs
    monkeypatch.setattr(config, "PERIOD_CACHE_DIR", tmp_path)  # never cache synthetic data
    gb = landsat.city_geobox()
    h, w = gb.shape.y, gb.shape.x
    yy, xx = np.mgrid[0:h, 0:w]
    a = gb.affine
    transform = (a.a, a.b, a.c, a.d, a.e, a.f)

    def make(sid, offset):
        lst = (30 + 8 * (1 - yy / h) + offset).astype(np.float32)  # hotter to the north
        return Scene(scene_id=sid, acquired="2025-07-0" + sid[-1], cloud_cover=3.0,
                     platform="landsat-9", lst_c=lst,
                     ndvi=(0.6 - 0.4 * (1 - yy / h)).astype(np.float32),
                     water=np.zeros((h, w), bool), transform=transform, crs=str(gb.crs))

    monkeypatch.setattr(landsat, "load_period",
                        lambda *a, **k: [make("s1", 0), make("s2", 1)])
    tools._PERIOD_CACHE.clear()


def test_two_turn_session(synthetic_scenes):
    agent = EarthEyeAgent(llm=ScriptedLLM(), retriever=FakeRetriever())
    profile = {"role": "Resident", "technical_level": "Beginner", "units": "Fahrenheit (°F)",
               "area": "North Philly", "main_concern": "Health and safety"}

    t1 = agent.run_turn("Which neighborhoods are hottest?", profile)
    assert t1.error is None, t1.error
    assert t1.version == 1
    assert isinstance(SEEN[0][0], SystemMessage)
    assert "Role: Resident" in SEEN[0][0].content
    assert [c["tool"] for c in t1.tool_calls] == ["analyze_neighborhood_heat"]
    assert t1.artifacts and t1.artifacts[0]["kind"] == "heat_map"
    assert t1.artifacts[0]["table"][0]["mean_temp"] > t1.artifacts[0]["table"][-1]["mean_temp"]
    assert t1.report.ranked_areas[0].mean_temp == t1.artifacts[0]["table"][0]["mean_temp"]
    assert t1.grounding[0]["status"] == "verified"
    assert t1.knowledge[0]["tag"] == "S1" and "[S1] Trees (EPA)" in t1.user_prompt
    assert "°F" in t1.report.key_numbers[0].value

    SEEN.clear()
    t2 = agent.run_turn("Explain it more simply", profile, previous=[t1])
    assert t2.version == 2
    first_call = SEEN[0]
    # system + previous request + previous report + new request
    assert len(first_call) == 4
    assert "Which neighborhoods are hottest?" in first_call[1].content
    assert "follow-up version 2" in first_call[3].content
    assert t2.to_dict()["report"]["title"] == "Hottest areas"


def test_tool_errors_are_returned_to_the_model(monkeypatch, tmp_path):
    from backend import config

    monkeypatch.setattr(config, "PERIOD_CACHE_DIR", tmp_path)

    def boom(*a, **k):
        raise LookupError("No clear Landsat scenes")
    monkeypatch.setattr(landsat, "load_period", boom)
    tools._PERIOD_CACHE.clear()
    ctx = tools.ToolContext(units="C")
    analyze = {t.name: t for t in tools.build_tools(ctx)}["analyze_neighborhood_heat"]
    out = json.loads(analyze.invoke({"start_date": "2025-06-01", "end_date": "2025-08-31"}))
    assert "No clear Landsat scenes" in out["error"]
    assert ctx.tool_log[0]["tool"] == "analyze_neighborhood_heat"


def test_bad_dates_rejected():
    with pytest.raises(ValueError):
        landsat.validate_dates("2010-06-01", "2010-08-31")
    with pytest.raises(ValueError):
        landsat.validate_dates("2025-08-31", "2025-06-01")


class OverloadedLLM(ScriptedLLM):
    """Always fails the way Gemini does under high demand."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")


def test_falls_back_when_main_model_is_overloaded(synthetic_scenes):
    agent = EarthEyeAgent(llm=OverloadedLLM(), fallback_llm=ScriptedLLM(),
                          retriever=FakeRetriever())
    steps = []
    t = agent.run_turn("Which neighborhoods are hottest?", {"units": "Celsius (°C)"},
                       on_step=steps.append)
    assert t.error is None
    assert any("busy" in s and "retrying with" in s for s in steps)
    assert t.report.title == "Hottest areas" and t.artifacts
    assert t.knowledge[0]["tag"] == "S1"  # tags restart cleanly on the retry
