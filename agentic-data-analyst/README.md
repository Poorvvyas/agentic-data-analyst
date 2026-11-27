# Agentic AI Data Analyst

An autonomous assistant for big data analysis. A user asks a question in plain English
("Which region had the biggest drop in sales last quarter?"). The agent plans the steps,
writes and runs PySpark (or Athena SQL) on the data, checks the result, retries if it looks
wrong, and replies with an answer, a chart and a short explanation. Every step is logged.

Capstone project. Team: Gurshan Singh (leader), Poorv Vyas, Harpreet Singh, Anshul Khushwaha.

> Status: code written to the project plan; not yet run end to end. Expect to fix small issues on first run.

## Architecture

| Layer | Purpose | Main component |
|---|---|---|
| Interface | Where the user asks questions and sees results | Streamlit (`app.py`) |
| Agent | Plans, decides and manages the cycle of steps | LangGraph + LLM (`src/agent/`, `src/llm.py`) |
| Tools | The actions the agent can take | PySpark runner, SQL (Athena) tool, chart tool, file reader, MCP server (`src/tools/`) |
| Data | Where datasets live and are processed | AWS S3, Glue, Athena (`src/data/`); local files for development |
| Memory and logs | Progress, history, searchable notes | SQLite/PostgreSQL, Chroma, Langfuse (`src/memory/`, `src/monitoring/`) |

See [docs/architecture.md](docs/architecture.md) for the step-by-step flow.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then fill in your keys
```

PySpark needs Java 11 or 17 installed. For `s3://` paths in PySpark, Spark downloads `hadoop-aws`
on first start when `S3_BUCKET` is set; AWS credentials come from the normal AWS credential chain.

### Environment variables

| Variable | Meaning |
|---|---|
| `LLM_PROVIDER` | `anthropic` (default, model `claude-sonnet-5-5`), `gemini`, or `ollama` for local testing |
| `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY` | Provider keys. Ollama needs `OLLAMA_BASE_URL` / `OLLAMA_MODEL` instead |
| `AWS_REGION`, `S3_BUCKET`, `ATHENA_DATABASE`, `ATHENA_WORKGROUP`, `ATHENA_OUTPUT_LOCATION` | AWS data layer. Leave blank to use local files only |
| `DATABASE_URL` | SQLite by default; set a `postgresql+psycopg2://...` URL to switch (install `psycopg2-binary`) |
| `MAX_STEPS`, `MAX_RETRIES` | Caps on tool calls and failed attempts per question |
| `MAX_RESULT_ROWS`, `CODE_TIMEOUT_SECONDS` | Result size and run-time limits for generated code |
| `SPEND_LIMIT_USD`, `PRICE_INPUT_PER_MTOK`, `PRICE_OUTPUT_PER_MTOK` | Per-session spend cap and the prices used to estimate it |
| `AUTO_APPROVE` | `false` by default. When `true`, writes run without asking (do not use in the UI) |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | Optional tracing; no-op when blank |

## Run

```bash
python scripts/generate_sample_data.py     # synthetic sales, air_quality, transport data
python scripts/seed_datasets.py            # register them (SQLite + Chroma)
streamlit run app.py                       # open the web interface
```

To use your own data, call `register_dataset(name, location, description)` from `src/data/datasets.py`
(location is a local path or an `s3://` URI to a CSV or Parquet file). Good descriptions help the agent
find the right dataset.

### Evaluate

```bash
python scripts/run_eval.py                 # 10 fixed questions with known answers; prints accuracy
```

### MCP server

```bash
python -m src.tools.mcp_server             # stdio; exposes list_datasets, describe_dataset, run_pyspark, run_sql, make_chart
```
The MCP server is read-only: it refuses any code that would write data.

## How a question is handled

1. Understand the goal (vector search first to find the dataset and columns).
2. Plan 1-5 small steps.
3. Pick a tool for the current step.
4. Approval gate: reading is automatic; writing or deleting waits for the user.
5. Run the tool and log the step.
6. Check the result (errors, empty, NaN, odd magnitudes). Retry with feedback, up to `MAX_RETRIES`.
7. Write the answer and chart, then save the run, the message and the query for reuse.

## Safeguards

| Concern | What the code does |
|---|---|
| Wrong or invented answers | Sanity checks on every result, a fixed evaluation set, and the full step log in the UI |
| Stuck in a loop | `MAX_STEPS` and `MAX_RETRIES` |
| Harmful generated code | Safety filter, restricted namespace, timeout, approval for any write or delete |
| Instructions hidden in data | Tool output is sanitised, wrapped in tags and treated as untrusted in every prompt |
| Unexpected API cost | Per-session spend limit; successful queries stored and reused |

## Plan (12 weeks)

| Phase | Weeks | Work |
|---|---|---|
| 1. Foundation | 1-2 | Python, API access, AWS; simple agent with one tool |
| 2. Core agent | 3-4 | LangGraph plan/act/check cycle with two or three tools |
| 3. Big data tools | 5-7 | PySpark, S3, Glue, Athena; databases and memory |
| 4. Testing | 8-9 | Monitoring; fixed test questions with known answers; accuracy |
| 5. Interface | 10-11 | Streamlit app connected to the agent |
| 6. Final delivery | 12 | Final testing, report, presentation |

## Layout

```
app.py                     Streamlit UI
src/config.py              settings from .env
src/llm.py                 Claude / Gemini / Ollama factory
src/agent/                 graph.py (LangGraph), prompts.py, guards.py
src/tools/                 pyspark_tool, sql_tool, chart_tool, file_tool, registry, mcp_server
src/data/                  aws.py (S3/Glue/Athena), datasets.py (registry)
src/memory/                db.py (SQLAlchemy), vector.py (Chroma)
src/monitoring/tracing.py  optional Langfuse
scripts/                   generate_sample_data, seed_datasets, run_eval
tests/eval_questions.json  10 questions with expected answers
docs/architecture.md
```

## Limits

Structured CSV/Parquet data only (no images, audio or streaming). The agent produces analysis for a person
to read and verify; it does not make decisions on the user's behalf.
