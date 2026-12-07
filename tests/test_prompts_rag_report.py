"""Offline tests for the prompt layer, RAG chunking/retrieval and report parsing."""

import json
from datetime import date

import pytest

from backend.rag.ingest import chunk_text, html_to_text, read_document
from backend.report import EarthEyeReport, grounding_check, parse_report
from prompts.earth_eye_prompts import (EarthEyePromptTemplate, build_system_prompt,
                                       build_user_prompt, default_period)
from prompts.prompt_template import PromptTemplate

PLANNER = {"name": "Dana", "role": "City planner", "area": "North Philly",
           "technical_level": "Expert", "main_concern": "Planning and policy",
           "units": "Celsius (°C)"}
RESIDENT = {"role": "Resident", "area": "Hunting Park", "technical_level": "Beginner",
            "main_concern": "Health and safety", "units": "Fahrenheit (°F)"}


def test_system_prompt_references_profile_fields():
    sp = build_system_prompt(PLANNER, today=date(2026, 12, 2))
    for needle in ["Role: City planner", "Area of interest: North Philly",
                   "Technical level: Expert", "Main concern: Planning and policy",
                   "Temperature units: °C", "2026-06-01 to 2026-08-31",
                   "tree planting", "emissivity", '"ranked_areas"']:
        assert needle in sp
    assert "{" in sp and "{role}" not in sp  # schema braces kept, placeholders filled


def test_profiles_change_the_system_prompt():
    a = build_system_prompt(PLANNER)
    b = build_system_prompt(RESIDENT)
    assert a != b
    assert "Plain words and short sentences" in b and "Plain words" not in a
    assert "°F" in b


def test_default_period_is_last_complete_summer():
    assert default_period(date(2026, 12, 2)) == ("2026-06-01", "2026-08-31")
    assert default_period(date(2026, 7, 1)) == ("2025-06-01", "2025-08-31")


def test_subclass_keeps_type_and_escapes_braces():
    p = EarthEyePromptTemplate('Q: "{q}"').with_context('json {"a": 1}').with_plan()
    assert isinstance(p, EarthEyePromptTemplate) and isinstance(p, PromptTemplate)
    out = p.full_prompt(q="hi")
    assert 'json {"a": 1}' in out and 'Q: "hi"' in out


def test_user_prompt_contains_request_profile_knowledge_and_refinement():
    hits = [{"tag": "S1", "title": "Trees", "publisher": "EPA", "text": "Trees cool {streets}"}]
    up = build_user_prompt("Make it simpler", RESIDENT, hits, version=2,
                           previous_request="Which areas are hottest?")
    assert 'User request: "Make it simpler"' in up
    assert "[S1] Trees (EPA)" in up and "Trees cool {streets}" in up
    assert "Role: Resident" in up and "Units: °F" in up
    assert "follow-up version 2" in up and "Which areas are hottest?" in up
    assert "work through these steps privately" in up


def test_html_to_text_keeps_main_and_drops_nav():
    html = ("<html><body><nav>Menu</nav><main><h2>Causes</h2><p>Dark roofs absorb heat.</p>"
            "<ul><li>Trees shade</li></ul><script>x()</script></main><footer>F</footer>"
            "</body></html>")
    t = html_to_text(html)
    assert "## Causes" in t and "Dark roofs absorb heat." in t and "- Trees shade" in t
    assert "Menu" not in t and "x()" not in t


def test_chunking_overlap_and_headings():
    text = "## Intro\n" + "\n".join(f"Sentence number {i} about urban heat islands." * 3
                                    for i in range(40))
    chunks = chunk_text(text, size=500, overlap=100)
    assert len(chunks) > 5
    assert all(len(c) <= 700 for c in chunks)
    assert chunks[1].startswith("[Intro]")  # heading carried into later chunks


def test_read_document_parses_header(tmp_path):
    p = tmp_path / "doc.txt"
    p.write_text("TITLE: Cool Roofs\nPUBLISHER: EPA\nURL: https://x\n\nBody text here.")
    d = read_document(p)
    assert d == {"title": "Cool Roofs", "url": "https://x", "publisher": "EPA",
                 "text": "Body text here."}


class FakeEmbedder:
    """Bag-of-words embedder so retrieval can be tested without the API."""
    vocab = ["tree", "roof", "pavement", "health", "satellite", "emissivity"]

    def _v(self, t):
        t = t.lower()
        return [float(t.count(w)) + 0.01 for w in self.vocab]

    def embed_documents(self, texts):
        return [self._v(t) for t in texts]

    def embed_query(self, text):
        return self._v(text)


def test_index_and_retrieve(tmp_path, monkeypatch):
    from backend import config
    from backend.rag import ingest
    from backend.rag.retriever import KnowledgeRetriever

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "trees.txt").write_text("TITLE: Trees\nPUBLISHER: EPA\nURL: u1\n\n"
                                    + "Tree canopy and tree shade cool streets. " * 10)
    (docs / "roofs.txt").write_text("TITLE: Roofs\nPUBLISHER: EPA\nURL: u2\n\n"
                                    + "A cool roof reflects sunlight; roof coatings. " * 10)
    src = tmp_path / "sources.json"
    src.write_text(json.dumps({"sources": []}))
    monkeypatch.setattr(config, "RAG_DOCS_DIR", docs)
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")
    n = ingest.build_index(embedder=FakeEmbedder(), sources_path=src)
    assert n >= 2
    r = KnowledgeRetriever(embedder=FakeEmbedder(), collection=ingest.get_collection())
    hits = r.search("which tree helps", k=2, max_distance=1.0)
    assert hits[0]["title"] == "Trees" and hits[0]["url"] == "u1"


def test_parse_report_handles_fences_and_grounding():
    raw = "```json\n" + json.dumps({
        "title": "t", "summary": "s",
        "ranked_areas": [{"neighborhood": "Hunting Park", "mean_temp": 104.1,
                          "vs_city_avg": 6.1},
                         {"neighborhood": "Fairhill", "mean_temp": 99.0},
                         {"neighborhood": "Atlantis", "mean_temp": 120.0}]}) + "\n```"
    rep = parse_report(raw)
    assert isinstance(rep, EarthEyeReport)
    arts = [{"table": [{"neighborhood": "Hunting Park", "mean_temp": 104.1, "vs_city_avg": 6.1},
                       {"neighborhood": "Fairhill", "mean_temp": 103.2, "vs_city_avg": 5.2}]}]
    checks = {c["neighborhood"]: c["status"] for c in grounding_check(rep, arts)}
    assert checks == {"Hunting Park": "verified", "Fairhill": "mismatch",
                      "Atlantis": "not in tool output"}


def test_parse_report_rejects_non_json():
    with pytest.raises(Exception):
        parse_report("no json here")


def test_follow_up_carries_previous_dates_and_default_period():
    from prompts.earth_eye_prompts import describe_analysis

    arts = [{"kind": "heat_map", "params": {"start_date": "2026-06-01",
                                            "end_date": "2026-08-31", "areas": ["Hunting Park"]}}]
    prev = describe_analysis(arts)
    assert prev == "analyze_neighborhood_heat 2026-06-01 to 2026-08-31, areas=['Hunting Park']"
    up = build_user_prompt("simpler", RESIDENT, [], version=2, previous_request="q",
                           previous_analysis=prev, today=date(2026, 12, 2))
    assert "The previous version analyzed: analyze_neighborhood_heat 2026-06-01" in up
    assert "Use the same dates and settings" in up
    assert "analyze 2026-06-01 to 2026-08-31, the most recent complete summer" in up
