# Architecture

## Layers

| Layer | Purpose | Code |
|---|---|---|
| Interface | Ask questions, see answers, tables, charts, steps | `app.py` (Streamlit) |
| Agent | Plan, decide, retry, ask for approval | `src/agent/` (LangGraph + LLM from `src/llm.py`) |
| Tools | Actions the agent can take | `src/tools/` (PySpark, SQL, chart, file reader; also served over MCP) |
| Data | Where datasets live and are queried | `src/data/` (S3, Glue, Athena; local files for development) |
| Memory and logs | Progress, history, searchable notes | `src/memory/` (SQLite/PostgreSQL + Chroma), `src/monitoring/` (Langfuse) |

## One question, step by step

```
START
  |
understand_goal   vector search first -> pick dataset, load schema + sample rows
  |
plan              1-5 small steps
  |
select_tool  <--------------------------+
  |                                      |
approval_gate     writes/deletes pause   |  retry (error or failed sanity check)
  |               here for a human       |  or next plan step
act               run the tool, log it   |
  |                                      |
check_result -----------------------------+
  |   (done, rejected, retries or steps exhausted)
prepare_answer    explanation + chart
  |
save_record       task run, message, reusable query note
  |
END
```

## Safeguards

- `MAX_STEPS` caps tool calls per question; `MAX_RETRIES` caps failed attempts.
- `guards.check_python` / `check_sql`: hard-block OS access, `eval`/`exec`, dunder tricks; writes and DROP/DELETE require approval.
- Generated code runs in a restricted namespace (allow-listed imports and builtins) with a timeout.
- `guards.sanity_check` flags empty results, mostly-null columns, NaN/inf, huge magnitudes, negative counts.
- All tool output is sanitised and wrapped in `<tool_output>` tags; prompts say it is data, not instructions.
- `SpendTracker` stops a session at `SPEND_LIMIT_USD`; successful queries are stored and reused.

## Storage

SQLite tables (`src/memory/db.py`): `sessions`, `messages`, `task_runs`, `step_log`, `datasets`.
Chroma collection `knowledge`: dataset and column descriptions, plus past useful queries.
LangGraph checkpoints: `data/checkpoints.sqlite`, keyed by session id.
