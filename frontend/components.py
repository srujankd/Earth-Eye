"""Rendering helpers for the Earth Eye Streamlit UI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from backend.agent import TurnResult

STATUS_ICON = {"verified": "✅ matches data", "mismatch": "⚠️ differs from data",
               "not in tool output": "⚠️ not in data"}


def token_estimate(text: str) -> int:
    """Rough token count (about 4 characters per token for English)."""
    return max(1, round(len(text) / 4)) if text else 0


def char_token_caption(text: str, limit: int) -> None:
    st.caption(f"{len(text):,} / {limit:,} characters · about {token_estimate(text):,} tokens")


def _table_df(rows: list[dict], focus: list[str] | None) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if focus:
        df["in your area"] = df["neighborhood"].isin(focus)
    return df


def top10_chart(df: pd.DataFrame, units: str, city_mean: float | None):
    """Horizontal bars, hottest first, axis zoomed to the data, city average marked."""
    import altair as alt

    top = df.dropna(subset=["mean_temp"]).head(10)[["neighborhood", "mean_temp"]]
    lo = min(top["mean_temp"].min(), city_mean if city_mean is not None else 1e9)
    domain = [float(lo) - 1.5, float(top["mean_temp"].max()) + 0.5]
    bars = alt.Chart(top).mark_bar(color="#e4572e").encode(
        x=alt.X("mean_temp:Q", title=f"mean surface temperature ({units})",
                scale=alt.Scale(domain=domain, clamp=True)),
        y=alt.Y("neighborhood:N", sort="-x", title=None,
                axis=alt.Axis(labelOverlap=False, labelLimit=220)),
        tooltip=["neighborhood", alt.Tooltip("mean_temp:Q", title=f"mean ({units})")])
    layers = [bars]
    if city_mean is not None:
        rule = alt.Chart(pd.DataFrame({"city": [city_mean]})).mark_rule(
            color="#999", strokeDash=[4, 3]).encode(x="city:Q")
        label = alt.Chart(pd.DataFrame({"city": [city_mean], "t": [f"city avg {city_mean}"]})
                          ).mark_text(align="left", dx=4, dy=-6, color="#999").encode(
            x="city:Q", y=alt.value(0), text="t:N")
        layers += [rule, label]
    return alt.layer(*layers).properties(height=34 * len(top))


def render_artifact(art: dict, key: str) -> None:
    if Path(art["path"]).exists():
        st.image(art["path"], width="stretch")
    scenes = ", ".join(s["date"] for s in art.get("scenes", []))
    st.caption(f"Scenes averaged: {scenes}")
    df = _table_df(art.get("table", []), art.get("focus"))
    if df.empty:
        return
    u = art["units"]
    if art["kind"] == "heat_map":
        st.markdown(f"**Neighborhood ranking** · citywide average {art.get('city_mean')}{u}"
                    + (f" · heat vs. vegetation r = {art['correlation_r']}"
                       if art.get("correlation_r") is not None else ""))
        view = df.rename(columns={"mean_temp": f"mean ({u})",
                                  "hottest_10pct_temp": f"hottest 10% ({u})",
                                  "vs_city_avg": f"vs. city ({u})",
                                  "vegetation_ndvi": "vegetation (NDVI)",
                                  "clear_sky_coverage_pct": "clear-sky %"})
        if art.get("focus"):
            view = pd.concat([view[view["in your area"]], view[~view["in your area"]]])
        st.dataframe(view.drop(columns=[c for c in ["warning"] if c in view], errors="ignore"),
                     hide_index=True, width="stretch", height=320)
        st.markdown("**Top 10 hottest neighborhoods**")
        st.altair_chart(top10_chart(df, u, art.get("city_mean")), width="stretch")
    else:
        st.markdown(f"**Change by neighborhood** · citywide change "
                    f"{art.get('citywide_change'):+}{u}")
        view = df.rename(columns={"temp_a": f"earlier ({u})", "temp_b": f"later ({u})",
                                  "change": f"change ({u})",
                                  "change_vs_city": f"change vs. city ({u})"})
        st.dataframe(view, hide_index=True, width="stretch", height=320)
    st.download_button("Download table (CSV)", df.to_csv(index=False).encode(),
                       file_name=f"earth_eye_{art['kind']}.csv", mime="text/csv",
                       key=f"dl_{key}")


def render_report(t: TurnResult, key: str) -> None:
    r = t.report
    if t.error:
        st.error(f"Something went wrong: {t.error}")
    st.subheader(r.title)
    if t.version > 1 and r.change_from_previous:
        st.caption(f"What changed from v{t.version - 1}: {r.change_from_previous}")
    st.info(r.summary)

    if r.key_numbers:
        cols = st.columns(len(r.key_numbers[:4]))
        for c, kn in zip(cols, r.key_numbers[:4]):
            c.metric(kn.label, kn.value)

    tabs = st.tabs(["Map & data", "Findings & advice", "Sources", "Behind the scenes"])
    with tabs[0]:
        if not t.artifacts:
            st.write("No new map for this version (the answer reused earlier results).")
        for i, art in enumerate(t.artifacts):
            st.markdown(f"##### {art['title']}")
            render_artifact(art, f"{key}_{i}")
    with tabs[1]:
        if r.ranked_areas:
            checks = {c["neighborhood"]: c for c in t.grounding}
            st.markdown("**Neighborhoods in this answer**")
            st.dataframe(pd.DataFrame([{
                "neighborhood": a.neighborhood, "mean temp": a.mean_temp,
                "vs. city avg": a.vs_city_avg, "why it matters": a.note,
                "number check": STATUS_ICON.get(checks.get(a.neighborhood, {}).get("status"),
                                                "–"),
            } for a in r.ranked_areas]), hide_index=True, width="stretch")
        if r.findings:
            st.markdown("**What the data shows**")
            st.markdown("\n".join(f"- {f}" for f in r.findings))
        if r.recommendations:
            st.markdown("**What you can do**")
            st.markdown("\n".join(f"- {x}" for x in r.recommendations))
        if r.caveats:
            st.markdown("**Keep in mind**")
            st.warning("\n".join(f"- {c}" for c in r.caveats))
        if r.data_used:
            st.caption(f"Data used: {r.data_used}")
    with tabs[2]:
        if r.sources:
            st.markdown("**Cited in this report**")
            st.markdown("\n".join(f"- {s}" for s in r.sources))
        if t.knowledge:
            st.markdown("**Knowledge passages retrieved (RAG)**")
            for h in t.knowledge:
                with st.expander(f"[{h['tag']}] {h['title']} · {h.get('publisher', '')}"
                                 f" · distance {h.get('distance', '–')}"):
                    st.write(h["text"])
                    if h.get("url"):
                        st.markdown(f"[Open source]({h['url']})")
        else:
            st.write("No knowledge passages were used.")
    with tabs[3]:
        u = t.usage or {}
        st.caption(f"{t.model or 'model'} · {t.seconds}s · {u.get('llm_calls', 0)} LLM calls · "
                   f"{u.get('input_tokens', 0):,} input / {u.get('output_tokens', 0):,} "
                   "output tokens")
        st.markdown("**Tool calls chosen by the model**")
        if not t.tool_calls:
            st.write("None this turn.")
        for i, tc in enumerate(t.tool_calls, 1):
            with st.expander(f"{i}. {tc['tool']}  ({tc.get('seconds', '?')}s)"):
                st.markdown("Arguments")
                st.code(json.dumps(tc["args"], indent=1), language="json")
                st.markdown("Result (first 3,000 characters)")
                st.code(tc.get("result") or "", language="json")
        with st.expander("System prompt"):
            st.code(t.system_prompt, language="markdown")
        with st.expander("User prompt (built for this turn)"):
            st.code(t.user_prompt, language="markdown")
        with st.expander("Raw model output"):
            st.code(t.raw_output, language="json")
