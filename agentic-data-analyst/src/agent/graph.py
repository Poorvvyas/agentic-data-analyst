"""LangGraph workflow: understand -> plan -> select tool -> approval gate -> act -> check -> answer -> save.

Retries are capped by MAX_RETRIES and total tool calls by MAX_STEPS. State is
checkpointed to SQLite per session, so a run can pause for human approval and resume.
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.agent import guards, prompts
from src.config import settings
from src.data import datasets
from src.llm import complete, get_llm
from src.memory import db, vector
from src.monitoring import tracing
from src.tools import chart_tool, registry
from src.tools.file_tool import describe_dataset

TERMINAL = {"complete", "failed", "step_limit", "rejected"}


class AgentState(TypedDict, total=False):
    # inputs
    session_id: str
    question: str
    dataset: str | None
    auto_approve: bool
    # working memory
    run_id: str
    goal: str
    needs_chart: bool
    context: str
    plan: list[str]
    step_idx: int
    tool_call: dict
    last_result: dict
    results: list[dict]
    feedback: str
    retries: int
    steps: int
    # outputs
    status: str          # running | complete | failed | step_limit | rejected
    error: str
    answer: str
    table: list[dict]
    chart_json: str | None


def parse_json(text: str) -> dict | None:
    """Pull the first JSON object out of a model reply (handles ``` fences and chatter)."""
    text = re.sub(r"```(?:json)?", "", text or "")
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    break
        start = text.find("{", start + 1)
    return None


def _compact(result: dict, rows: int = 20) -> str:
    """Small, sanitised summary of a result for prompts."""
    view = {k: v for k, v in result.items() if k not in {"figure_json", "png_base64"}}
    if isinstance(view.get("rows"), list):
        view["rows"] = view["rows"][:rows]
    return guards.wrap_untrusted(json.dumps(view, default=str))


class Analyst:
    def __init__(self, llm=None, checkpointer=None):
        db.init_db()
        self.llm = llm or get_llm()
        self.spend = guards.SpendRegistry()
        if checkpointer is None:
            Path(settings.checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(settings.checkpoint_path, check_same_thread=False)
            checkpointer = SqliteSaver(conn)
        self.graph = self._build(checkpointer)

    # ------------------------------------------------------------------ helpers
    def _ask_llm(self, system: str, user: str, state: AgentState) -> str:
        tracker = self.spend.for_session(state["session_id"])
        return complete(self.llm, system, user, tracker=tracker)

    # -------------------------------------------------------------------- nodes
    def understand_goal(self, state: AgentState) -> dict:
        question = state["question"]
        run_id = db.start_run(state["session_id"], question)
        base = {
            "run_id": run_id, "results": [], "plan": [], "step_idx": 0, "steps": 0, "retries": 0,
            "feedback": "", "status": "running", "error": "", "answer": "", "table": [],
            "chart_json": None, "tool_call": {}, "last_result": {},
        }
        try:
            # Vector search first: find the right dataset and columns, plus similar past queries.
            hits = vector.search(question, k=6)
            known = datasets.list_datasets()
            names = [d["name"] for d in known]
            recent = db.recent_messages(state["session_id"], 6)[:-1]  # exclude the new question
            hit_text = "\n".join(f"- {h['text']}" for h in hits if h["meta"].get("kind") != "query")
            past = "\n".join(
                f"- Q: {h['text']}\n  code: {h['meta'].get('code', '')[:400]}" for h in hits if h["meta"].get("kind") == "query"
            )
            convo = "\n".join(f"{m['role']}: {m['text'][:300]}" for m in recent)
            user = (
                f"Registered datasets: {names}\n\nRelevant knowledge:\n{hit_text or '(none)'}\n\n"
                f"Conversation so far:\n{convo or '(new session)'}\n\nUser question: {question}"
            )
            parsed = parse_json(self._ask_llm(prompts.UNDERSTAND, user, state)) or {}
            dataset = state.get("dataset") or parsed.get("dataset")
            if dataset not in names:
                return {**base, "status": "failed",
                        "error": f"I could not match your question to a registered dataset. Known datasets: {names}."}
            info = describe_dataset(dataset)
            context = (
                f"Dataset: {dataset}\nLocation: {info.get('location')}\nDescription: {info.get('description')}\n"
                f"Schema: {json.dumps(info.get('schema'))}\nSample rows: {json.dumps(info.get('rows'), default=str)}"
            )
            if past:
                context += f"\n\nSimilar past queries that worked:\n{past}"
            db.log_step(run_id, "describe_dataset", {"name": dataset}, {"ok": info.get("ok"), "columns": len(info.get("schema", []))})
            return {**base, "dataset": dataset, "goal": parsed.get("goal") or question,
                    "needs_chart": bool(parsed.get("needs_chart", True)), "context": guards.sanitise_output(context, 5000)}
        except guards.SpendLimitExceeded as exc:
            return {**base, "status": "failed", "error": str(exc)}

    def make_plan(self, state: AgentState) -> dict:
        try:
            user = f"Goal: {state['goal']}\n\n{state['context']}"
            parsed = parse_json(self._ask_llm(prompts.PLAN, user, state)) or {}
            steps = [str(s) for s in parsed.get("steps", []) if str(s).strip()][:5]
            return {"plan": steps or [state["goal"]]}
        except guards.SpendLimitExceeded as exc:
            return {"status": "failed", "error": str(exc)}

    def select_tool(self, state: AgentState) -> dict:
        step = state["plan"][state["step_idx"]]
        done = "\n".join(
            f"Step {i + 1} ({r['tool']}): {_compact(r['result'], 8)}" for i, r in enumerate(state.get("results", []))
        )
        user = (
            f"Goal: {state['goal']}\n\n{state['context']}\n\nPlan: {state['plan']}\n"
            f"Current step ({state['step_idx'] + 1}/{len(state['plan'])}): {step}\n\n"
            f"Results so far:\n{done or '(none)'}\n\n"
            f"Feedback on the previous attempt: {state.get('feedback') or '(none)'}"
        )
        system = prompts.SELECT_TOOL.format(tools=registry.describe_tools())
        try:
            parsed = parse_json(self._ask_llm(system, user, state))
        except guards.SpendLimitExceeded as exc:
            return {"status": "failed", "error": str(exc)}
        if not parsed or "tool" not in parsed:
            return {"tool_call": {"tool": None, "args": {}, "error": "Reply was not valid JSON with a 'tool' key."}}
        args = parsed.get("args") or {}
        if parsed["tool"] == "run_pyspark":
            args.setdefault("dataset", state.get("dataset"))
        return {"tool_call": {"tool": parsed["tool"], "args": args}}

    def approval_gate(self, state: AgentState) -> dict:
        """Reading and analysing is automatic. Writing or deleting needs a human yes."""
        call = state["tool_call"]
        if state.get("status") in TERMINAL or call.get("error"):
            return {}
        verdict = guards.check_tool_call(call.get("tool"), call.get("args", {}))
        if not verdict.allowed:
            return {"tool_call": {**call, "blocked": "; ".join(verdict.reasons)}}
        if verdict.needs_approval:
            if state.get("auto_approve") or settings.auto_approve:
                return {"tool_call": {**call, "approved_write": True}}
            decision = interrupt({"tool": call["tool"], "args": call["args"], "reasons": verdict.reasons})
            if not decision:
                return {"status": "rejected", "error": "You declined the action that would change data."}
            return {"tool_call": {**call, "approved_write": True}}
        return {}

    def act(self, state: AgentState) -> dict:
        call = state["tool_call"]
        if call.get("error"):
            result = {"ok": False, "error": call["error"]}
        elif call.get("blocked"):
            result = {"ok": False, "error": "Blocked by the safety filter: " + call["blocked"]}
        else:
            args = dict(call.get("args", {}))
            if call.get("tool") == "run_sql" and call.get("approved_write"):
                args["allow_write"] = True
            result = registry.run_tool(call.get("tool"), args)
        db.log_step(state["run_id"], call.get("tool") or "invalid", call.get("args", {}), _log_view(result))
        return {"last_result": result, "steps": state.get("steps", 0) + 1}

    def check_result(self, state: AgentState) -> dict:
        result, call = state["last_result"], state["tool_call"]
        issues = guards.sanity_check(result)
        steps, retries = state["steps"], state["retries"]
        if issues:
            retries += 1
            if retries > settings.max_retries:
                return {"retries": retries, "status": "failed",
                        "error": f"Gave up after {settings.max_retries} retries. Last problem: {issues[0]}"}
            if steps >= settings.max_steps:
                return {"retries": retries, "status": "step_limit", "error": f"Reached the limit of {settings.max_steps} steps."}
            return {"retries": retries, "feedback": "; ".join(issues)}
        results = state.get("results", []) + [{"tool": call.get("tool"), "args": call.get("args", {}), "result": result}]
        idx = state["step_idx"] + 1
        update: dict[str, Any] = {"results": results, "step_idx": idx, "feedback": ""}
        if idx >= len(state["plan"]):
            update["status"] = "complete"
        elif steps >= settings.max_steps:
            update.update(status="step_limit", error=f"Reached the limit of {settings.max_steps} steps.")
        return update

    def prepare_answer(self, state: AgentState) -> dict:
        status = state.get("status", "failed")
        results = state.get("results", [])
        table_src = next((r["result"] for r in reversed(results) if r["result"].get("rows") and r["tool"] != "describe_dataset"), None)
        table = (table_src or {}).get("rows", [])[:200]
        if status != "complete" or not results:
            tried = f" What I did get: {_compact(results[-1]['result'], 5)[:600]}" if results else ""
            reason = state.get("error") or "The analysis did not finish."
            return {"answer": f"I could not complete this analysis. {reason}{tried if status != 'rejected' else ''}", "table": table, "chart_json": None}
        user = (
            f"User question: {state['question']}\nGoal: {state['goal']}\nPlan: {state['plan']}\n\n"
            + "\n".join(f"Result of {r['tool']}: {_compact(r['result'], 30)}" for r in results if r["tool"] != "describe_dataset")
        )
        try:
            parsed = parse_json(self._ask_llm(prompts.ANSWER, user, state)) or {}
        except guards.SpendLimitExceeded as exc:
            return {"answer": f"The analysis ran but I hit the spend limit before writing it up. {exc}", "table": table, "chart_json": None}
        answer = parsed.get("answer") or "The analysis finished, but I could not write an explanation."
        chart_json = None
        spec = parsed.get("chart")
        if spec and state.get("needs_chart", True) and table:
            chart = chart_tool.make_chart(table, spec)
            chart_json = chart.get("figure_json")
        return {"answer": guards.sanitise_output(answer, 4000), "table": table, "chart_json": chart_json}

    def save_record(self, state: AgentState) -> dict:
        status = state.get("status", "failed")
        db.finish_run(state["run_id"], status, state.get("retries", 0))
        db.add_message(state["session_id"], "assistant", state.get("answer", ""))
        if status == "complete":  # remember what worked, for similar future questions
            last = next((r for r in reversed(state["results"]) if r["tool"] in {"run_pyspark", "run_sql"}), None)
            if last:
                code = last["args"].get("code") or last["args"].get("query", "")
                vector.add_query_note(state["question"], state.get("dataset") or "", last["tool"], code)
        return {}

    # ------------------------------------------------------------------ routing
    @staticmethod
    def _stop_or(next_node: str):
        return lambda state: "prepare_answer" if state.get("status") in TERMINAL else next_node

    @staticmethod
    def _after_gate(state: AgentState) -> str:
        return "prepare_answer" if state.get("status") in TERMINAL else "act"

    @staticmethod
    def _after_check(state: AgentState) -> str:
        return "prepare_answer" if state.get("status") in TERMINAL else "select_tool"

    def _build(self, checkpointer):
        g = StateGraph(AgentState)
        g.add_node("understand_goal", self.understand_goal)
        g.add_node("plan", self.make_plan)
        g.add_node("select_tool", self.select_tool)
        g.add_node("approval_gate", self.approval_gate)
        g.add_node("act", self.act)
        g.add_node("check_result", self.check_result)
        g.add_node("prepare_answer", self.prepare_answer)
        g.add_node("save_record", self.save_record)

        g.add_edge(START, "understand_goal")
        g.add_conditional_edges("understand_goal", self._stop_or("plan"), ["plan", "prepare_answer"])
        g.add_conditional_edges("plan", self._stop_or("select_tool"), ["select_tool", "prepare_answer"])
        g.add_conditional_edges("select_tool", self._stop_or("approval_gate"), ["approval_gate", "prepare_answer"])
        g.add_conditional_edges("approval_gate", self._after_gate, ["act", "prepare_answer"])
        g.add_edge("act", "check_result")
        g.add_conditional_edges("check_result", self._after_check, ["select_tool", "prepare_answer"])
        g.add_edge("prepare_answer", "save_record")
        g.add_edge("save_record", END)
        return g.compile(checkpointer=checkpointer)

    # --------------------------------------------------------------- public API
    def _config(self, session_id: str) -> dict:
        return {"configurable": {"thread_id": session_id}, "callbacks": tracing.get_callbacks(), "recursion_limit": 200}

    def ask(self, question: str, session_id: str | None = None, dataset: str | None = None,
            auto_approve: bool | None = None) -> dict:
        """Run one question. Returns a result dict; status may be 'awaiting_approval'."""
        session_id = db.ensure_session(session_id)
        db.add_message(session_id, "user", question)
        init: AgentState = {
            "session_id": session_id, "question": question, "dataset": dataset,
            "auto_approve": bool(auto_approve) if auto_approve is not None else settings.auto_approve,
        }
        return self._finish(self.graph.invoke(init, self._config(session_id)), session_id)

    def approve(self, session_id: str, approved: bool) -> dict:
        """Resume a run that paused at the approval gate."""
        return self._finish(self.graph.invoke(Command(resume=approved), self._config(session_id)), session_id)

    def _finish(self, out: dict, session_id: str) -> dict:
        if out.get("__interrupt__"):
            return {"status": "awaiting_approval", "session_id": session_id, "pending": out["__interrupt__"][0].value}
        return {
            "status": out.get("status", "failed"),
            "session_id": session_id,
            "run_id": out.get("run_id"),
            "answer": out.get("answer", ""),
            "table": out.get("table", []),
            "chart_json": out.get("chart_json"),
            "retries": out.get("retries", 0),
            "steps": out.get("steps", 0),
            "spend_usd": round(self.spend.for_session(session_id).cost, 4),
        }


def _log_view(result: dict) -> dict:
    """Keep step-log entries readable: drop big blobs, trim rows."""
    view = {k: v for k, v in result.items() if k not in {"figure_json", "png_base64"}}
    if isinstance(view.get("rows"), list):
        view["rows"] = view["rows"][:10]
    return view
