"""Evaluation run: 3 different user profiles, each with an initial request and a
follow-up, against the live Gemini API and real Landsat data.

    python -m scripts.run_eval

Writes every prompt, tool call and report to data/outputs/eval/ (JSON per case)
plus summary.md, for the Evaluation and Iterative Refinement report sections.
"""

import json
import time

from backend import config
from backend.agent import EarthEyeAgent
from backend.rag.retriever import try_load_retriever

CASES = [
    {
        "id": "resident_beginner",
        "profile": {"name": "Test resident", "role": "Resident", "area": "Hunting Park",
                    "technical_level": "Beginner", "main_concern": "Health and safety",
                    "units": "Fahrenheit (°F)"},
        "turns": ["How hot does my neighborhood get in summer compared with the rest of "
                  "the city?",
                  "Explain it more simply and tell me which nearby neighborhoods stay cooler."],
    },
    {
        "id": "planner_expert",
        "profile": {"name": "Test planner", "role": "City planner", "area": "North Philly",
                    "technical_level": "Expert", "main_concern": "Planning and policy",
                    "units": "Celsius (°C)"},
        "turns": ["Which North Philly neighborhoods should we prioritize for tree planting "
                  "based on summer 2025 surface heat?",
                  "Compare with summer 2015. Which of those warmed the most relative to the "
                  "city?"],
    },
    {
        "id": "journalist_intermediate",
        "profile": {"name": "Test journalist", "role": "Journalist", "area": "Citywide",
                    "technical_level": "Intermediate",
                    "main_concern": "Environmental justice", "units": "Fahrenheit (°F)"},
        "turns": ["Which Philadelphia neighborhoods ran hottest last summer, and how big is "
                  "the gap between the hottest and coolest?",
                  "Focus only on South Philly."],
    },
]


def main():
    out = config.OUTPUT_DIR / "eval"
    out.mkdir(parents=True, exist_ok=True)
    agent = EarthEyeAgent(retriever=try_load_retriever())
    print(f"Knowledge base: {agent.retriever.size if agent.retriever else 0} chunks")
    rows = []
    for case in CASES:
        history = []
        for request in case["turns"]:
            print(f"\n[{case['id']}] v{len(history) + 1}: {request}")
            t = agent.run_turn(request, case["profile"], previous=history,
                               on_step=lambda s: print("   ", s))
            history.append(t)
            g = [c["status"] for c in t.grounding]
            rows.append({
                "case": case["id"], "version": t.version, "seconds": t.seconds,
                "tools": ", ".join(c["tool"] for c in t.tool_calls) or "-",
                "verified": g.count("verified"),
                "flagged": len(g) - g.count("verified"),
                "sources": len(t.report.sources), "error": t.error or "",
                "title": t.report.title,
            })
            print(f"    -> {t.report.title} | {t.seconds}s | tools: {rows[-1]['tools']} | "
                  f"grounding {rows[-1]['verified']} ok / {rows[-1]['flagged']} flagged"
                  + (f" | ERROR {t.error}" if t.error else ""))
            print(f"    summary: {t.report.summary}")
            time.sleep(2)
        (out / f"{case['id']}.json").write_text(json.dumps(
            {"profile": case["profile"], "turns": [t.to_dict() for t in history]},
            indent=1, default=str, ensure_ascii=False))

    lines = ["| case | v | seconds | tools called | numbers verified | flagged | "
             "sources cited | error |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['case']} | {r['version']} | {r['seconds']} | {r['tools']} | "
              f"{r['verified']} | {r['flagged']} | {r['sources']} | {r['error']} |"
              for r in rows]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
