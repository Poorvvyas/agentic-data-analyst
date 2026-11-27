"""Streamlit interface: chat, answer, table, chart, step log, approvals, session history."""
from __future__ import annotations

import pandas as pd
import plotly.io as pio
import streamlit as st

from src.agent.graph import Analyst
from src.data import datasets
from src.memory import db

st.set_page_config(page_title="Agentic Data Analyst", page_icon="📊", layout="wide")


@st.cache_resource
def get_analyst() -> Analyst | None:
    db.init_db()
    # Auto-seed datasets on cloud deploy if not all 11 registered
    current_count = len(datasets.list_datasets())
    if current_count < 11:
        try:
            from scripts import generate_sample_data, seed_datasets
            generate_sample_data.main()
            seed_datasets.main()
        except Exception:
            pass
    try:
        return Analyst()
    except Exception as exc:
        return None


analyst = get_analyst()
ss = st.session_state
ss.setdefault("session_id", None)
ss.setdefault("turns", [])       # [{role, text, table, chart_json, run_id, status}]
ss.setdefault("pending", None)   # approval request waiting for a human


def new_session() -> None:
    ss.session_id, ss.turns, ss.pending = None, [], None


def load_session(session_id: str) -> None:
    ss.session_id, ss.pending = session_id, None
    ss.turns = [{"role": m["role"], "text": m["text"]} for m in db.get_messages(session_id)]


def handle(res: dict) -> None:
    ss.session_id = res["session_id"]
    if res["status"] == "awaiting_approval":
        ss.pending = res
        return
    ss.pending = None
    ss.turns.append({
        "role": "assistant", "text": res["answer"], "table": res.get("table"),
        "chart_json": res.get("chart_json"), "run_id": res.get("run_id"), "status": res["status"],
        "meta": f"{res.get('steps', 0)} tool calls · {res.get('retries', 0)} retries · ~${res.get('spend_usd', 0)}",
    })


# ---- sidebar ------------------------------------------------------------------
with st.sidebar:
    st.header("Session")
    st.button("➕ New session", on_click=new_session, use_container_width=True)
    names = [d["name"] for d in datasets.list_datasets()]
    choice = st.selectbox("Dataset", ["(let the agent choose)"] + names)
    st.subheader("History")
    for s in db.list_sessions():
        label = f"{s['title']}  ·  {s['start_time']}"
        if st.button(label, key=f"sess-{s['session_id']}", use_container_width=True):
            load_session(s["session_id"])
            st.rerun()
    if not names:
        st.info("No datasets registered yet. Run `python scripts/seed_datasets.py`.")

# ---- main ---------------------------------------------------------------------
st.title("📊 Agentic Data Analyst")
st.caption("Ask a question about your data in plain English. The agent plans, runs PySpark/SQL, checks the result and explains it.")

# Quick starter questions
STARTER_PROMPTS = [
    "🔥 Which AI GPU model has the highest out-of-memory crash rate in ai_gpu_clusters?",
    "⚡ Compare average charging speed by EV model in ev_fleet_telemetry with a chart",
    "🛡️ What are the top 3 cyber threat vectors with the longest dwell time?",
    "💰 Which engineering team has the highest cloud cost and idle waste in saas_cloud_costs?",
    "🪙 Which blockchain has the highest 24h trading volume in crypto_defi_markets?",
    "🎬 What is the average viewer completion rate by genre in streaming_content_engagement?",
]

if not ss.turns:
    st.markdown("##### 💡 Try an example question:")
    cols = st.columns(len(STARTER_PROMPTS))
    for col, starter in zip(cols, STARTER_PROMPTS):
        clean_text = starter.split(" ", 1)[1]
        if col.button(starter, key=f"starter-{clean_text}", use_container_width=True):
            ss.turns.append({"role": "user", "text": clean_text})
            with st.spinner("Planning, running and checking..."):
                res = analyst.ask(clean_text, session_id=ss.session_id, dataset=None if choice.startswith("(") else choice)
            handle(res)
            st.rerun()

if analyst is None:
    st.error("⚠️ **LLM API Key missing or invalid.**")
    st.markdown("""
To run queries, configure your API key in `agentic-data-analyst/.env`:
```env
LLM_PROVIDER=gemini
GOOGLE_API_KEY=your_gemini_api_key_here
```
*(Get a free key from [Google AI Studio](https://aistudio.google.com/app/apikey)).*

Once added, restart the app or reload the page!
""")

for turn in ss.turns:
    with st.chat_message(turn["role"]):
        st.markdown(turn["text"])
        if turn.get("chart_json"):
            st.plotly_chart(pio.from_json(turn["chart_json"]), use_container_width=True)
        if turn.get("table"):
            st.dataframe(pd.DataFrame(turn["table"]), use_container_width=True, hide_index=True)
        if turn.get("meta"):
            st.caption(turn["meta"])
        if turn.get("run_id"):
            with st.expander("Steps the agent took"):
                for i, step in enumerate(db.get_steps(turn["run_id"]), 1):
                    st.markdown(f"**{i}. `{step['tool']}`** · {step['time']}")
                    st.code(step["input"], language="json")
                    st.caption("Result")
                    st.code(step["result"][:1500], language="json")

# Approval gate: shown whenever the agent wants to change data.
if ss.pending:
    p = ss.pending["pending"]
    with st.chat_message("assistant"):
        st.warning("The agent wants to run an action that changes data. Review it before continuing.")
        st.write("**Why it needs approval:** " + "; ".join(p["reasons"]))
        st.code(p["args"].get("code") or p["args"].get("query") or str(p["args"]))
        yes, no = st.columns(2)
        if yes.button("✅ Approve", use_container_width=True):
            with st.spinner("Running approved action..."):
                handle(analyst.approve(ss.session_id, True))
            st.rerun()
        if no.button("🚫 Reject", use_container_width=True):
            handle(analyst.approve(ss.session_id, False))
            st.rerun()

prompt = st.chat_input("e.g. Which region had the biggest drop in sales last quarter?", disabled=bool(ss.pending or analyst is None))
if prompt and analyst is not None:
    ss.turns.append({"role": "user", "text": prompt})
    with st.spinner("Planning, running and checking..."):
        res = analyst.ask(
            prompt,
            session_id=ss.session_id,
            dataset=None if choice.startswith("(") else choice,
        )
    handle(res)
    st.rerun()
