"""One Earth Eye turn: retrieve -> build prompts -> tool-calling agent -> report.

Uses LangChain's create_agent (a ReAct-style tool loop) with Gemini through
ChatGoogleGenerativeAI, the pattern from the course LangChain/LangGraph demo.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import asdict, dataclass, field

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from backend import config
from backend.report import (EarthEyeReport, extract_json, fallback_report, grounding_check,
                            parse_report)
from backend.tools import ToolContext, build_tools
from prompts.earth_eye_prompts import (build_system_prompt, build_user_prompt,
                                       describe_analysis, retrieval_query, units_code)


# Gemini "lite" models ignore temperature; langchain warns on every call
warnings.filterwarnings("ignore", message=".*uses fixed sampling defaults.*")


@dataclass
class TurnResult:
    version: int
    request: str
    report: EarthEyeReport
    system_prompt: str
    user_prompt: str
    knowledge: list[dict]
    tool_calls: list[dict]
    artifacts: list[dict]
    grounding: list[dict]
    raw_output: str
    seconds: float
    usage: dict = field(default_factory=dict)
    error: str | None = None
    model: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["report"] = self.report.model_dump()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TurnResult":
        d = dict(d)
        d["report"] = EarthEyeReport.model_validate(d["report"])
        return cls(**d)


def make_llm(model: str | None = None, temperature: float = config.LLM_TEMPERATURE):
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = model or config.GEMINI_MODEL
    extra = {"thinking_level": config.THINKING_LEVEL} if model.startswith("gemini-3") else {}
    return ChatGoogleGenerativeAI(model=model, temperature=temperature, max_retries=2,
                                  timeout=90, **extra)


def _is_capacity_error(exc: Exception) -> bool:
    """Overloaded (503) or rate-limited (429): worth retrying on the fallback model."""
    text = f"{type(exc).__name__} {exc}".upper()
    return any(k in text for k in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED",
                                   "OVERLOADED", "HIGH DEMAND"))


def _text(msg) -> str:
    """Plain text of a message whose content may be a list of parts."""
    if isinstance(msg.content, str):
        return msg.content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in msg.content)


def _model_name(llm) -> str:
    return str(getattr(llm, "model", "") or getattr(llm, "model_name", "") or
               type(llm).__name__).removeprefix("models/")


def history_messages(turns: list[TurnResult]) -> list:
    """Conversation memory: each past request (as sent) and the JSON report returned."""
    msgs = []
    for t in turns:
        msgs.append(HumanMessage(t.user_prompt))
        msgs.append(AIMessage(json.dumps(t.report.model_dump(), ensure_ascii=False)))
    return msgs


class EarthEyeAgent:
    def __init__(self, llm=None, retriever=None, fallback_llm=None):
        self.llm = llm or make_llm()
        self.retriever = retriever
        self._fallback = fallback_llm
        self._own_models = llm is None

    @property
    def fallback_llm(self):
        if self._fallback is None and self._own_models and config.FALLBACK_MODEL:
            self._fallback = make_llm(config.FALLBACK_MODEL)
        return self._fallback

    def run_turn(self, request: str, profile: dict, previous: list[TurnResult] | None = None,
                 on_step=None) -> TurnResult:
        """Answer one request (initial or follow-up). `on_step(str)` reports progress."""
        previous = previous or []
        version = len(previous) + 1
        step = on_step or (lambda s: None)
        t0 = time.time()

        # 1) RAG: retrieve knowledge passages for this request
        hits: list[dict] = []
        if self.retriever is not None:
            step("Searching the knowledge base")
            try:
                hits = self.retriever.search(retrieval_query(request, profile), k=4)
            except Exception as exc:
                step(f"Knowledge search failed: {exc}")

        # 2) + 3) prompts and the tool-calling agent; fall back to the second model
        # once if the main one is overloaded or rate-limited
        attempt = self._attempt(self.llm, request, profile, previous, version, hits, step)
        if attempt["error_obj"] is not None and _is_capacity_error(attempt["error_obj"]) \
                and self.fallback_llm is not None:
            step(f"{_model_name(self.llm)} is busy ({str(attempt['error_obj'])[:160]}); "
                 f"retrying with {_model_name(self.fallback_llm)}")
            attempt = self._attempt(self.fallback_llm, request, profile, previous, version,
                                    hits, step)

        ctx, new_msgs, llm = attempt["ctx"], attempt["messages"], attempt["llm"]
        tool_calls = self._trace(new_msgs, ctx)
        final = next((m for m in reversed(new_msgs)
                      if isinstance(m, AIMessage) and not m.tool_calls), None)
        raw = _text(final) if final is not None else ""

        # 4) Structured report (one repair attempt if the JSON is malformed)
        report = self._to_report(raw, attempt["error"], llm)
        return TurnResult(version=version, request=request, report=report,
                          system_prompt=attempt["system_prompt"],
                          user_prompt=attempt["user_prompt"],
                          knowledge=list(ctx.sources.values()), tool_calls=tool_calls,
                          artifacts=ctx.artifacts,
                          grounding=grounding_check(report, ctx.artifacts),
                          raw_output=raw, seconds=round(time.time() - t0, 1),
                          usage=self._usage(new_msgs), error=attempt["error"],
                          model=_model_name(llm))

    def _attempt(self, llm, request, profile, previous, version, hits, step) -> dict:
        from langchain.agents import create_agent

        ctx = ToolContext(units=units_code(profile))
        knowledge = [ctx.tag(h) for h in hits]  # [S1], [S2] ... citation tags
        system_prompt = build_system_prompt(profile)
        last_analysis = next((describe_analysis(t.artifacts) for t in reversed(previous)
                              if t.artifacts), "")
        user_prompt = build_user_prompt(request, profile, knowledge, version,
                                        previous[-1].request if previous else None,
                                        last_analysis)
        agent = create_agent(llm, build_tools(ctx, self.retriever),
                             system_prompt=system_prompt)
        step(f"Asking {_model_name(llm)} (it decides which tools to call)")
        error, error_obj, new_msgs = None, None, []
        try:
            state = agent.invoke({"messages": history_messages(previous)
                                  + [HumanMessage(user_prompt)]},
                                 config={"recursion_limit": 24})
            new_msgs = state["messages"][len(previous) * 2 + 1:]
        except Exception as exc:
            error, error_obj = f"{type(exc).__name__}: {exc}", exc
        return {"ctx": ctx, "messages": new_msgs, "llm": llm, "error": error,
                "error_obj": error_obj, "system_prompt": system_prompt,
                "user_prompt": user_prompt}

    # ------------------------------------------------------------------
    def _to_report(self, raw: str, error: str | None, llm=None) -> EarthEyeReport:
        if error and not raw:
            return fallback_report("Sorry, the analysis failed before a report was produced.",
                                   error)
        try:
            return parse_report(raw)
        except Exception as first:
            try:
                fix = (llm or self.llm).invoke(
                    "Rewrite the following as ONE valid JSON object with exactly these keys: "
                    "title, summary, key_numbers, ranked_areas, findings, recommendations, "
                    "caveats, sources, data_used, change_from_previous, "
                    "follow_up_suggestions. Keep every number unchanged. Output JSON only."
                    f"\n\n{raw}")
                return EarthEyeReport.model_validate(extract_json(_text(fix)))
            except Exception:
                return fallback_report(raw, f"invalid JSON: {first}")

    @staticmethod
    def _trace(msgs: list, ctx: ToolContext) -> list[dict]:
        """Ordered tool calls: what the model asked for and what came back."""
        calls, by_id = [], {}
        for m in msgs:
            if isinstance(m, AIMessage):
                for tc in m.tool_calls:
                    entry = {"tool": tc["name"], "args": tc["args"], "result": None}
                    by_id[tc["id"]] = entry
                    calls.append(entry)
            elif isinstance(m, ToolMessage) and m.tool_call_id in by_id:
                by_id[m.tool_call_id]["result"] = _text(m)[:3000]
        if len(ctx.tool_log) == len(calls):
            for entry, log in zip(calls, ctx.tool_log):
                if log["tool"] == entry["tool"]:
                    entry["seconds"] = log["seconds"]
        return calls

    @staticmethod
    def _usage(msgs: list) -> dict:
        tot = {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0}
        for m in msgs:
            u = getattr(m, "usage_metadata", None)
            if isinstance(m, AIMessage) and u:
                tot["input_tokens"] += u.get("input_tokens", 0)
                tot["output_tokens"] += u.get("output_tokens", 0)
                tot["llm_calls"] += 1
        return tot
