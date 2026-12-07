"""Earth Eye prompt engineering layer.

* System prompt: role + expertise + rules, personalized from the saved profile.
* User prompt: built every turn by chaining methods on EarthEyePromptTemplate,
  a subclass of the course PromptTemplate (prompt_template.py, unchanged).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from backend.report import schema_text
from prompts.prompt_template import PromptTemplate

PROMPTS_DIR = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# Profile options and how each one changes the answer
# --------------------------------------------------------------------------
ROLES = {
    "Resident": "Practical, street-level advice: where it is hottest and coolest near "
                "them, how to stay safe, and low-cost ways to keep a home cooler.",
    "City planner": "Prioritize places for action (high heat plus low vegetation), "
                    "quantify differences, and connect findings to interventions such as "
                    "tree planting, cool roofs and cool pavements.",
    "Student": "Teach as well as answer: explain how the satellite measurement and the "
               "neighborhood averages are computed and why the pattern appears.",
    "Home buyer or renter": "Compare neighborhoods for summer livability (heat, tree "
                            "cover, cooling costs). Stay neutral; this is not real-estate "
                            "advice.",
    "Journalist": "Lead with verifiable facts and exact figures, state caveats and data "
                  "sources clearly, and suggest angles without speculating.",
    "Public health worker": "Focus on where heat exposure is highest, who is most at risk, "
                            "signs of heat illness, and targeting outreach and cooling "
                            "resources.",
}
LEVELS = {
    "Beginner": "Plain words and short sentences. Explain any technical term the first "
                "time (e.g. 'surface temperature = how hot roofs and pavement get'). "
                "Skip statistics like correlation coefficients.",
    "Intermediate": "Some technical terms with a one-line definition; include the key "
                    "numbers and a short note on method.",
    "Expert": "Use technical vocabulary (LST, NDVI, emissivity, QA cloud masking, "
              "composite), include method details and statistics such as the "
              "heat-vegetation correlation r.",
}
CONCERNS = {
    "Health and safety": "Emphasize heat-health risks and protective actions.",
    "Planning and policy": "Emphasize where to intervene first and which interventions fit.",
    "Housing and cost of living": "Emphasize livability, cooling costs and tree cover.",
    "Environmental justice": "Emphasize differences between neighborhoods and who bears "
                             "the most heat.",
    "Learning and curiosity": "Emphasize clear explanations and interesting patterns.",
}
UNITS = {"Fahrenheit (°F)": "°F", "Celsius (°C)": "°C"}

DEFAULT_PROFILE = {
    "name": "",
    "role": "Resident",
    "area": "Citywide",
    "technical_level": "Beginner",
    "main_concern": "Health and safety",
    "units": "Fahrenheit (°F)",
}

# One worked example of the expected output (few-shot). Numbers are invented.
FEW_SHOT_EXAMPLE = {
    "title": "Hottest neighborhoods near you this summer",
    "summary": "On clear summer mornings, Hunting Park's roofs and streets were about "
               "6°F hotter than the city average, among the hottest in North Philly. "
               "Areas with more trees, like Fairmount Park's edges, stayed much cooler.",
    "key_numbers": [{"label": "City average surface temperature", "value": "98.0°F"},
                    {"label": "Hunting Park vs. city average", "value": "+6.1°F"}],
    "ranked_areas": [{"neighborhood": "Hunting Park", "mean_temp": 104.1,
                      "vs_city_avg": 6.1, "note": "Your area; one of the hottest in the city"}],
    "findings": ["Hunting Park ranked 7th hottest of 159 neighborhoods (104.1°F).",
                 "Greener neighborhoods were cooler: vegetation and heat moved in opposite "
                 "directions across the city."],
    "recommendations": ["On heat-emergency days, go to an air-conditioned public space [S2].",
                        "Shade from street trees lowers surface temperatures [S1]."],
    "caveats": ["These are ground and roof temperatures at about 10:40 a.m., not the air "
                "temperature you feel in the afternoon."],
    "sources": ["[S1] Using Trees and Vegetation to Reduce Heat Islands",
                "[S2] Heat health emergency"],
    "data_used": "Landsat 8/9 scenes from 2025-06-02, 2025-07-04 and 2025-07-28",
    "change_from_previous": None,
    "follow_up_suggestions": ["Compare with summer 2015", "Explain it more simply",
                              "Show only North Philly"],
}


def units_label(profile: dict) -> str:
    return UNITS.get(profile.get("units", ""), "°F")


def units_code(profile: dict) -> str:
    return "C" if units_label(profile) == "°C" else "F"


def default_period(today: date | None = None) -> tuple[str, str]:
    """Most recent complete summer (June-August)."""
    today = today or date.today()
    year = today.year if today.month >= 9 else today.year - 1
    return f"{year}-06-01", f"{year}-08-31"


def _esc(text: str) -> str:
    """Escape braces so literal text survives PromptTemplate.full_prompt()."""
    return str(text).replace("{", "{{").replace("}", "}}")


# --------------------------------------------------------------------------
# PromptTemplate subclass
# --------------------------------------------------------------------------
class EarthEyePromptTemplate(PromptTemplate):
    """Course PromptTemplate with Earth Eye-specific chainable steps.

    The base class returns plain PromptTemplate objects and formats with
    str.format(); this subclass keeps its own type through the chain and escapes
    any braces in inserted text (JSON, retrieved passages) so formatting never
    breaks.
    """

    def _new(self, template: str) -> "EarthEyePromptTemplate":
        return EarthEyePromptTemplate(template, **self.default_params)

    # Base-class methods, re-typed and brace-safe
    def with_role(self, role: str) -> "EarthEyePromptTemplate":
        return self._new(f"You are {_esc(role)}.\n\n{self.template}")

    def with_context(self, context: str) -> "EarthEyePromptTemplate":
        return self._new(f"Context: {_esc(context)}\n\n{self.template}")

    def with_output_format(self, format_spec: str) -> "EarthEyePromptTemplate":
        return self._new(f"{self.template}\n\nProvide your response in the following "
                         f"format:\n{_esc(format_spec)}")

    def with_constraints(self, constraints: list[str]) -> "EarthEyePromptTemplate":
        lines = "\n".join(f"- {_esc(c)}" for c in constraints)
        return self._new(f"{self.template}\n\nConstraints:\n{lines}")

    # Earth Eye additions
    def with_profile(self, profile: dict) -> "EarthEyePromptTemplate":
        """Restate the profile fields that matter for this request."""
        p = {**DEFAULT_PROFILE, **profile}
        block = (f"<user_profile>\nRole: {p['role']} | Technical level: "
                 f"{p['technical_level']} | Main concern: {p['main_concern']} | "
                 f"Area of interest: {p['area']} | Units: {units_label(p)}\n</user_profile>")
        return self._new(f"{_esc(block)}\n\n{self.template}")

    def with_knowledge(self, hits: list[dict]) -> "EarthEyePromptTemplate":
        """Inject retrieved knowledge-base passages (RAG), each with a citation tag."""
        if not hits:
            block = ("<knowledge>\nNo knowledge passages were retrieved for this request. "
                     "Call search_heat_knowledge if you need background.\n</knowledge>")
        else:
            parts = [f"[{h['tag']}] {h['title']} ({h['publisher']})\n{h['text']}"
                     for h in hits]
            block = "<knowledge>\n" + "\n\n".join(parts) + "\n</knowledge>"
        return self._new(f"{_esc(block)}\n\n{self.template}")

    def with_refinement(self, version: int, previous_request: str,
                        previous_analysis: str = "") -> "EarthEyePromptTemplate":
        """Mark a follow-up so the model edits the previous report instead of restarting."""
        note = (f"This is follow-up version {version}. The previous request was: "
                f"\"{previous_request}\". Keep everything the user did not ask to change, "
                "apply the change they asked for, and fill change_from_previous.")
        if previous_analysis:
            note += (f" The previous version analyzed: {previous_analysis}. Use the same "
                     "dates and settings unless the user asks to change them.")
        return self._new(f"{self.template}\n\n{_esc(note)}")

    def with_plan(self) -> "EarthEyePromptTemplate":
        """Chain-of-thought instruction that keeps the final output pure JSON."""
        steps = ("Before answering, work through these steps privately: "
                 "(1) decide the dates and places the question needs; "
                 "(2) call the tools for the numbers; "
                 "(3) compare the result with the city average and with vegetation; "
                 "(4) pick the knowledge passages that explain the pattern; "
                 "(5) tailor the wording to the user's role and technical level. "
                 "Output only the final JSON report.")
        return self._new(f"{self.template}\n\n{steps}")


# --------------------------------------------------------------------------
# Builders used by the agent
# --------------------------------------------------------------------------
def build_system_prompt(profile: dict, today: date | None = None) -> str:
    p = {**DEFAULT_PROFILE, **profile}
    start, end = default_period(today)
    template = EarthEyePromptTemplate((PROMPTS_DIR / "system_prompt.md").read_text())
    return template.full_prompt(
        name=p["name"] or "not given",
        role=p["role"],
        area=p["area"] or "Citywide",
        technical_level=p["technical_level"],
        main_concern=p["main_concern"],
        units_label=units_label(p),
        role_guidance=ROLES.get(p["role"], ROLES["Resident"]),
        level_guidance=LEVELS.get(p["technical_level"], LEVELS["Beginner"]),
        concern_guidance=CONCERNS.get(p["main_concern"], CONCERNS["Health and safety"]),
        default_start=start,
        default_end=end,
        schema=schema_text(),
        example=json.dumps(FEW_SHOT_EXAMPLE, indent=1, ensure_ascii=False),
    )


def describe_analysis(artifacts: list[dict]) -> str:
    """One-line summary of the analyses behind a report (dates, areas), for follow-ups."""
    parts = []
    for a in artifacts:
        p = a.get("params", {})
        if a.get("kind") == "heat_map":
            parts.append(f"analyze_neighborhood_heat {p.get('start_date')} to "
                         f"{p.get('end_date')}, areas={p.get('areas') or 'citywide'}")
        elif a.get("kind") == "change_map":
            pa, pb = p.get("period_a", ["?", "?"]), p.get("period_b", ["?", "?"])
            parts.append(f"compare_time_periods {pa[0]}..{pa[1]} vs {pb[0]}..{pb[1]}, "
                         f"areas={p.get('areas') or 'citywide'}")
    return "; ".join(parts)


def build_user_prompt(request: str, profile: dict, knowledge: list[dict], version: int = 1,
                      previous_request: str | None = None, previous_analysis: str = "",
                      today: date | None = None) -> str:
    start, end = default_period(today)
    prompt = (EarthEyePromptTemplate('User request: "{request}"')
              .with_knowledge(knowledge)
              .with_profile(profile))
    if version > 1 and previous_request:
        prompt = prompt.with_refinement(version, previous_request, previous_analysis)
    prompt = (prompt
              .with_constraints([
                  f"If no dates are given (and none were used before), analyze {start} to "
                  f"{end}, the most recent complete summer.",
                  f"Report temperatures in {units_label(profile)}.",
                  "Use numbers only from this conversation's tool results.",
                  "Cite knowledge passages with their [S#] tags.",
              ])
              .with_plan()
              .with_output_format("One JSON object following the schema in your "
                                  "instructions."))
    return prompt.full_prompt(request=request.strip())


def retrieval_query(request: str, profile: dict) -> str:
    """Query sent to the knowledge base: the request plus the user's concern."""
    p = {**DEFAULT_PROFILE, **profile}
    return f"{request.strip()} (urban heat; {p['main_concern'].lower()}; {p['role'].lower()})"
