"""Earth Eye: Streamlit front end.

Run from the repo root:  streamlit run frontend/app.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from backend import config, store  # noqa: E402
from backend.agent import EarthEyeAgent, TurnResult  # noqa: E402
from backend.geo.neighborhoods import REGION_ALIASES, all_districts, all_names  # noqa: E402
from frontend.components import char_token_caption, render_report  # noqa: E402
from prompts.earth_eye_prompts import (CONCERNS, DEFAULT_PROFILE, LEVELS, ROLES,  # noqa: E402
                                       UNITS)

REQUEST_LIMIT = 1500
EXAMPLES = [
    "Which neighborhoods ran hottest last summer?",
    "How hot does my area get compared with the rest of the city?",
    "Compare summer 2015 with summer 2025. Which areas warmed the most?",
]

st.set_page_config(page_title="Earth Eye", page_icon="🛰️", layout="wide")


# --------------------------------------------------------------------------
# Shared resources
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the knowledge base ...")
def get_agent() -> EarthEyeAgent:
    from backend.rag.retriever import try_load_retriever

    return EarthEyeAgent(retriever=try_load_retriever())


@st.cache_data
def area_options() -> list[str]:
    regions = sorted({k.title() for k in REGION_ALIASES})
    return ["Citywide"] + regions + all_districts() + all_names()


def init_state():
    ss = st.session_state
    if "initialized" in ss:
        return
    ss.initialized = True
    ss.turns = []
    ss.session_id = None
    saved = store.list_profiles()
    ss.profile_choice = saved[0] if saved else "New profile"
    load_profile_into_widgets(ss.profile_choice)


def load_profile_into_widgets(choice: str):
    p = dict(DEFAULT_PROFILE)
    if choice != "New profile":
        p.update(store.load_profile(choice) or {})
        p["name"] = p.get("name") or choice
    for k, v in p.items():
        st.session_state[f"pf_{k}"] = v


def current_profile() -> dict:
    return {k: st.session_state.get(f"pf_{k}", v) for k, v in DEFAULT_PROFILE.items()}


def run(request: str):
    request = request.strip()
    if not request:
        st.warning("Type a question first.")
        return
    ss = st.session_state
    profile = current_profile()
    if ss.session_id is None:
        ss.session_id = store.new_session(profile.get("name") or "unsaved", profile, request)
    with st.status("Earth Eye is working ...", expanded=True) as status:
        result = get_agent().run_turn(request, profile, previous=ss.turns,
                                      on_step=lambda s: status.write(s))
        for tc in result.tool_calls:
            status.write(f"Called `{tc['tool']}`")
        status.update(label=f"Done in {result.seconds}s", state="complete", expanded=False)
    ss.turns.append(result)
    store.add_turn(ss.session_id, result.version, request, result.to_dict())


def _delete_profile():
    store.delete_profile(st.session_state.profile_choice)
    st.session_state.profile_choice = "New profile"
    load_profile_into_widgets("New profile")


def _open_session(sid: int):
    ss_ = st.session_state
    ss_.turns = [TurnResult.from_dict(d) for d in store.load_turns(sid)]
    ss_.session_id = sid
    _, prof = store.session_profile(sid)
    for k, v in {**DEFAULT_PROFILE, **prof}.items():
        ss_[f"pf_{k}"] = v


# --------------------------------------------------------------------------
# Sidebar: profile panel
# --------------------------------------------------------------------------
init_state()
ss = st.session_state

with st.sidebar:
    st.header("Your profile")
    st.caption("Saved on this computer and reloaded next time. Every answer is "
               "personalized from these fields.")
    saved = store.list_profiles()
    choices = saved + ["New profile"]
    choice = st.selectbox("Saved profiles", choices,
                          index=choices.index(ss.profile_choice)
                          if ss.profile_choice in choices else len(choices) - 1)
    if choice != ss.profile_choice:
        ss.profile_choice = choice
        load_profile_into_widgets(choice)
        st.rerun()

    st.text_input("Profile name", key="pf_name", placeholder="e.g. Sarge")
    st.selectbox("Role", list(ROLES), key="pf_role")
    st.selectbox("Area of interest", area_options(), key="pf_area",
                 accept_new_options=True,
                 help="A neighborhood, planning district, part of the city, or Citywide")
    st.radio("Technical level", list(LEVELS), key="pf_technical_level", horizontal=True)
    st.selectbox("Main concern", list(CONCERNS), key="pf_main_concern")
    st.radio("Units", list(UNITS), key="pf_units", horizontal=True)

    c1, c2 = st.columns(2)
    if c1.button("Save profile", type="primary", width="stretch"):
        name = (ss.pf_name or "").strip()
        if not name:
            st.error("Give the profile a name to save it.")
        else:
            store.save_profile(name, current_profile())
            ss.profile_choice = name
            st.toast(f"Saved profile '{name}'")
            st.rerun()
    if ss.profile_choice != "New profile":
        c2.button("Delete", width="stretch", on_click=_delete_profile)

    st.divider()
    retr = get_agent().retriever
    if retr is not None:
        st.caption(f"📚 Knowledge base: {retr.size} passages indexed")
    else:
        st.warning("Knowledge base not built yet. Run `python -m backend.rag.ingest`.")
    st.caption(f"Model: {config.GEMINI_MODEL}")

    past = store.list_sessions()
    if past:
        st.divider()
        st.markdown("**Past sessions**")
        labels = {f"#{s['id']} · {s['title'][:40]} ({s['n']} versions)": s["id"] for s in past}
        pick = st.selectbox("Reopen a session", ["–"] + list(labels), key="reopen")
        if pick != "–":
            st.button("Open", width="stretch", on_click=_open_session,
                      args=(labels[pick],))


# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------
st.title("🛰️ Earth Eye")
st.caption("Philadelphia's summer heat, measured from space by Landsat 8 and 9, "
           "and explained for you.")

def _set(key: str, value: str):
    st.session_state[key] = value


def _submit(source_key: str):
    st.session_state.pending = st.session_state.get(source_key, "")
    st.session_state[source_key] = ""


def _new_analysis():
    st.session_state.update(turns=[], session_id=None, request="", followup="")


for _k in ("request", "followup", "pending"):
    ss.setdefault(_k, "")

if ss.pending:  # a request was submitted on the previous run
    pending, ss.pending = ss.pending, ""
    run(pending)
    st.rerun()

if not ss.turns:
    st.text_area("What do you want to know?", key="request", height=130,
                 max_chars=REQUEST_LIMIT,
                 placeholder="e.g. Which neighborhoods near me get the hottest in summer?")
    char_token_caption(ss.request, REQUEST_LIMIT)
    ex_cols = st.columns(len(EXAMPLES))
    for i, (col, ex) in enumerate(zip(ex_cols, EXAMPLES)):
        col.button(ex, width="stretch", key=f"ex_{i}", on_click=_set,
                   args=("request", ex))
    st.button("Analyze", type="primary", on_click=_submit, args=("request",))
else:
    top_l, top_r = st.columns([4, 1])
    top_l.markdown(f"**Session #{ss.session_id}** · {len(ss.turns)} version(s)")
    top_r.button("New analysis", width="stretch", on_click=_new_analysis)

    for t in ss.turns:
        latest = t is ss.turns[-1]
        label = ("v1 · Initial report" if t.version == 1
                 else f"v{t.version} · Refinement: \"{t.request}\"")
        if latest:
            st.markdown(f"### {label}")
            render_report(t, key=f"v{t.version}")
        else:
            with st.expander(label, expanded=False):
                st.caption(f"Request: {t.request}")
                render_report(t, key=f"v{t.version}")

    st.divider()
    st.markdown("#### Refine this report")
    st.text_area("Follow-up request", key="followup", height=90, max_chars=REQUEST_LIMIT,
                 placeholder='e.g. "Compare with summer 2015" or "Explain it more simply"')
    char_token_caption(ss.followup, REQUEST_LIMIT)
    sugg = ss.turns[-1].report.follow_up_suggestions[:3]
    if sugg:
        s_cols = st.columns(len(sugg))
        for i, (col, sg) in enumerate(zip(s_cols, sugg)):
            col.button(sg, width="stretch", key=f"sugg_{len(ss.turns)}_{i}",
                       on_click=_set, args=("followup", sg))
    st.button("Refine", type="primary", on_click=_submit, args=("followup",))
