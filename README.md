# Multi-Agent Ops Platform

[![CI](https://github.com/itsnikhile/multi-agent-ops-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/itsnikhile/multi-agent-ops-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-orange)
![MCP](https://img.shields.io/badge/MCP-tools-purple)

A supervisor agent plans a business task, specialist workers run in parallel, a reviewer checks the evidence, and a human approves any write. It runs offline with no API key, and every number in this README comes from a real seeded run.

Built by Nikhil E, AI and Data Engineer.

![How it works](docs/assets/how-it-works.gif)

## What This Project Does

You give it a task like "Prepare an operations report on the refund policy and revenue by segment". The supervisor breaks that into a task graph with dependencies. The research worker searches the sample operations documents with hybrid retrieval, the data worker runs read only SQL on a sample SQLite database, and those two run in parallel because neither depends on the other. The analysis worker then compares segments, flags an outlier order, and verifies that its totals add up. The writer drafts the report from worker evidence only, and the reviewer scores each worker, sends thin research back for one wider search, and blocks any claim whose source is not in the evidence.

If the task asks for a write, like creating a follow up ticket or saving the report, the graph pauses at a human approval interrupt. Nothing is written until a human approves, and declining writes nothing. Worker failures retry once and stay visible in the result. Each run writes a structured trace with a span per agent, token estimates, and a cost estimate.

Honest labels: the default model is a deterministic fake that builds output only from retrieved passages and tool results, and the dense retrieval side uses a hashing embedding, not a semantic model. That is what makes the whole project reproducible offline. Real providers and a real embedding model plug in behind the same interfaces.

## Highlights

- Supervisor planning with a task graph, dependencies, and parallel fan out for independent workers
- Specialist workers with evidence: research with citations, data with read only SQL, analysis that verifies its own math
- Reviewer agent that scores worker output, retries weak research once, and blocks unsupported claims
- Human in the loop: ticket creation and report saving pause at a graph interrupt and only run after approval
- Worker failure and retry, with a labeled failure injection switch used in the demo, tests, and notebook
- Checkpointer memory across turns, so follow ups can refer to the last report
- Guardrails on input, retrieved text, and output: injection detection and PII redaction
- Hybrid retrieval: BM25 plus dense vectors fused with reciprocal rank fusion
- MCP server exposing search, SQL, and planning tools. Write actions stay behind the approval gate on purpose
- Eval harness scoring routing, worker accuracy, citations, refusal, and guardrails, with a CI gate
- Structured traces with per agent spans, token estimates, and cost estimates
- Proof notebook that runs the whole flow top to bottom with outputs saved

![Review and retry loop](docs/assets/review-retry.gif)

## Architecture

```text
task
  -> input guardrail (injection check)
  -> supervisor (task graph with dependencies)
  -> research worker (hybrid BM25 + dense, cited evidence)  \
  -> data worker (read only SQL guard)                        } parallel
  -> analysis worker (segment share, outlier check, math verification)
  -> writer (report from worker evidence only)
  -> reviewer (scores, one retry for weak research, blocks unsupported claims)
  -> human approval interrupt -> create ticket or save report (only if asked)
  -> output guardrail (PII redaction)
  -> trace written (per agent spans, tokens, estimated cost)
```

FastAPI serves `/ask`, `/ask/stream` (server sent events), `/resume` for approvals, and `/health`. The MCP server exposes `search_documents_tool`, `query_database_tool`, `plan_task_tool`, and `platform_stats` over stdio.

## Quick Start

No API key needed. The default fake model runs everything offline.

```bash
git clone https://github.com/itsnikhile/multi-agent-ops-platform.git
cd multi-agent-ops-platform
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
python -m multi_agent_ops_platform.cli demo
```

Run the eval gate:

```bash
python -m multi_agent_ops_platform.cli eval
```

Start the API or the MCP server:

```bash
uvicorn multi_agent_ops_platform.api:app --reload
python -m multi_agent_ops_platform.mcp_server
```

Or with Docker:

```bash
docker compose up --build
```

## Demo

Real output from `python -m multi_agent_ops_platform.cli demo`, trimmed for length. Timing varies per run.

```text
Task: Prepare an operations report on the refund policy and revenue by segment
Plan: research -> data -> analysis -> writer -> reviewer
  supervisor planned 5 steps
  data worker finished on attempt 1
  research worker finished on attempt 1
  analysis worker finished on attempt 1
  writer drafted from worker evidence
  reviewer verdict: retry_research
  reviewer sent research back for a wider search
  research worker finished on attempt 1
  analysis worker finished on attempt 1
  writer drafted from worker evidence
  reviewer verdict: pass
What the documents say:
- Customers can request a full refund within 30 days of purchase. [refund-policy]
- Annual plans cancelled in the first 30 days receive a full refund. [refund-policy]

What the data shows:
- Revenue by segment: enterprise 10990.00 from 6 orders, midmarket 7986.00 from 4 orders. Total 18976.00. [database]

Analysis:
- The enterprise segment brings in 57.9 percent of revenue (10990.00 of 18976.00). Segment totals add up to the stated total: True. Order 9 at 4495.00 is more than double the median order of 1548.50, worth a look. [database]
Citations: ['database', 'refund-policy']

Worker failure and retry (injected, labeled):
Data worker attempts: 2, failures: ['Injected failure in data worker (demo switch)']
Report still produced: True

Human approval flow:
Status: awaiting_approval, pending: {'action': 'create_ticket', 'title': 'refund review', 'message': 'Approve create_ticket?'}
After approval: {'ticket_id': 1, 'title': 'refund review', 'status': 'open', 'action': 'create_ticket'}
```

## Proof Notebook

[notebooks/multi_agent_ops_platform.ipynb](notebooks/multi_agent_ops_platform.ipynb) runs the package top to bottom: corpus load, the supervisor plan, a full multi-agent run with per agent trace, worker failure and retry, the reviewer sending research back, the approval pause, resume, and decline paths, guardrail blocks, PII redaction, memory, and the eval suite with a chart. Outputs are saved in the notebook, so the results are visible without running anything. Rebuild it with `python scripts/build_notebook.py`.

## Evaluation

The golden dataset in `data/golden.jsonl` has 29 tasks: 12 research questions, 6 data questions, 4 combined tasks, 2 approval tasks, 3 out of scope tasks that should be refused, and 2 injection attempts that should be blocked. Routing checks that the supervisor picked the right workers. The offline judge checks expected content in the report. A hosted LLM judge can implement the same interface.

Real scores from the current run:

```text
Eval scores
  tasks:            29
  passed:           28 (96.5%)
  routing rate:     100.0%
  worker rate:      95.5%
  citation rate:    100.0%
  refusal rate:     100.0%
  guardrail rate:   100.0%
  gate:             PASS
  failures:         combined-4
```

One task fails today, and the failure is printed instead of hidden. CI runs this gate on every push and fails below the thresholds in `evals.py`.

## Project Structure

```text
data/
  docs/                 sample operations corpus, 9 documents
  golden.jsonl          29 eval tasks with expected workers and sources
notebooks/
  multi_agent_ops_platform.ipynb   executed proof notebook
src/multi_agent_ops_platform/
  orchestrator.py       supervisor graph, parallel workers, approval, memory
  workers.py            research, data, and analysis workers
  reviewer.py           worker scoring, retry verdict, claim blocking
  retrieval.py          BM25 plus hashing embeddings, RRF fusion
  tools.py              document search, SQL guard, approved writes
  guardrails.py         injection detection, PII redaction
  model.py              fake extractive model, report schema
  evals.py              golden dataset runner and CI gate
  tracing.py            per agent traces with cost estimates
  api.py                FastAPI app with streaming
  mcp_server.py         MCP read tools over stdio
  cli.py                demo, eval, and ask commands
tests/                  23 tests
scripts/                GIF and notebook builders
```

## Tech Stack

Python 3.11 and 3.12, LangGraph, FastAPI, MCP Python SDK, Pydantic, SQLite, pytest, Docker, GitHub Actions.

Config lives in `.env.example`. `MODEL_PROVIDER=fake` is the default and the only provider exercised in tests and CI. Claude, OpenAI, and Bedrock are config placeholders that need API keys and a provider client. They are not tested here, and the code says so when selected. Cost estimates use a stated price assumption of 3 dollars per million input tokens and 15 dollars per million output tokens. The fake model itself costs nothing.

## Testing and CI

```bash
python -m pytest tests/ -q
python -m multi_agent_ops_platform.cli eval
python -m multi_agent_ops_platform.cli demo
```

23 tests cover the supervisor plan and dependencies, parallel workers, analysis math verification, the reviewer retry and claim blocking, worker failure recovery, approval interrupt, resume, and decline, memory across turns, guardrails, the SQL guard, the eval gate passing and failing, API endpoints including streaming and resume, and MCP tool listing. CI runs tests, the eval gate, and the demo on Python 3.11 and 3.12, and builds the Docker image.

## Roadmap

- Real embedding model and pgvector behind the retrieval interface
- Hosted model providers (Claude, OpenAI, Bedrock) behind the same worker interfaces
- LLM judge option in the eval harness, calibrated against the deterministic checks
- Trace export to an OpenTelemetry collector
- A2A style handoff so workers can run as separate services

## License

MIT. See [LICENSE](LICENSE).
