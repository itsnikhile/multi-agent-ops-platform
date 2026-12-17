"""Supervisor and workers as a LangGraph graph.

Graph shape:
    input_guardrail -> supervisor
    supervisor -> research_worker and data_worker in parallel
               -> approval only, answer only, or refuse
    workers -> analysis_worker -> writer -> reviewer
    reviewer -> retry research once, or approval, or output
    approval (interrupt) -> write_action -> output_guardrail

The checkpointer keeps state per thread, which gives memory across
turns and lets a human approval pause resume where it stopped.
"""

from __future__ import annotations

import operator
import re
import warnings
from typing import Annotated, TypedDict

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

from .config import Settings
from .corpus import load_corpus
from .guardrails import detect_injection, redact_pii
from .model import Report, estimate_tokens, get_model
from .retrieval import HybridIndex
from .reviewer import review
from .tools import create_ticket, save_report
from .tracing import TraceRecorder
from .workers import SQL_PATTERNS, analysis_worker, data_worker, research_worker

RESEARCH_TERMS = [
    "refund", "policy", "sla", "support", "incident", "escalat",
    "retention", "security", "pricing", "plan", "onboarding", "vendor",
    "document", "runbook", "uptime", "maintenance", "audit",
]
DATA_TERMS = ["revenue", "segment", "sql:"]
ANALYSIS_TERMS = ["compare", "anomal", "share", "trend", "report", "review"]


def _merge_results(old: dict, new: dict) -> dict:
    if new.get("__reset__"):
        return {}
    merged = dict(old or {})
    merged.update(new)
    return merged


def _merge_events(old: list, new: list) -> list:
    if new == ["__reset__"]:
        return []
    return list(old or []) + list(new)


class OpsState(TypedDict, total=False):
    task: str
    intent: str
    plan: list[dict]
    workers: list[str]
    needs_report: bool
    write_action: dict
    worker_results: Annotated[dict, _merge_results]
    events: Annotated[list, _merge_events]
    report: dict
    review: dict
    retry_count: int
    fail_worker: str
    approved: bool
    action_result: dict
    history: list[dict]
    guardrail_hits: list[str]
    pii_redacted: list[str]


def plan_task(task: str) -> dict:
    """Supervisor planning, kept pure so MCP and tests can call it."""
    lowered = task.lower()
    if detect_injection(task):
        return {"intent": "blocked", "workers": [], "needs_report": False,
                "plan": [{"id": "block", "worker": "supervisor",
                          "depends_on": [], "step": "block the request"}]}
    if "summarize that" in lowered or "what did you just say" in lowered:
        return {"intent": "followup", "workers": [], "needs_report": False,
                "plan": [{"id": "recall", "worker": "supervisor",
                          "depends_on": [], "step": "read conversation memory"}]}

    write = None
    ticket = re.search(r"(create|open|file) (a )?(follow up )?ticket", lowered)
    save = re.search(r"save (the |this )?report", lowered)
    if ticket:
        title = re.sub(r".*?(create|open|file) (a )?(follow up )?ticket"
                       r"( for| about|:)?\s*", "", task,
                       flags=re.IGNORECASE).strip(" .")
        title = re.sub(r"^the ", "", title, flags=re.IGNORECASE)
        title = title or "Follow up"
        write = {"action": "create_ticket", "title": title}
    elif save:
        write = {"action": "save_report", "title": "Operations report"}

    needs_report = any(word in lowered for word in
                       ["report", "review", "prepare", "brief"])
    wants_research = any(t in lowered for t in RESEARCH_TERMS)
    wants_data = (any(t in lowered for t in DATA_TERMS)
                  or any(re.search(p, lowered) for p, _, _ in SQL_PATTERNS))
    # A plain count or lookup question goes to the data worker alone,
    # even when it mentions incidents or support. Document words like
    # policy, SLA, or runbook keep the research worker in the plan.
    doc_words = ["policy", "sla", "runbook", "document", "refund",
                 "retention", "security", "pricing", "onboarding",
                 "maintenance", "uptime", "escalat"]
    if wants_data and not needs_report and not any(
            word in lowered for word in doc_words):
        wants_research = False
    wants_analysis = wants_data and (
        needs_report or any(t in lowered for t in ANALYSIS_TERMS))

    workers: list[str] = []
    if wants_research:
        workers.append("research")
    if wants_data:
        workers.append("data")
    if not workers and write:
        workers = []
    elif not workers:
        workers = ["research"]

    plan: list[dict] = []
    for worker in workers:
        plan.append({"id": worker, "worker": worker, "depends_on": [],
                     "step": f"{worker} worker gathers evidence"})
    if wants_analysis:
        plan.append({"id": "analysis", "worker": "analysis",
                     "depends_on": list(workers),
                     "step": "analysis worker checks the numbers"})
    if workers:
        deps = ["analysis"] if wants_analysis else list(workers)
        plan.append({"id": "writer", "worker": "writer", "depends_on": deps,
                     "step": "writer drafts from evidence only"})
        plan.append({"id": "reviewer", "worker": "reviewer",
                     "depends_on": ["writer"],
                     "step": "reviewer scores output, blocks weak claims"})
    if write:
        plan.append({"id": "approval", "worker": "human",
                     "depends_on": ["reviewer"] if workers else [],
                     "step": "human approves before any write"})
        plan.append({"id": "write", "worker": "supervisor",
                     "depends_on": ["approval"],
                     "step": f"run {write['action']} only after approval"})

    intent = "report" if needs_report else (
        "write" if write and not workers else "task")
    return {"intent": intent, "workers": workers,
            "needs_report": needs_report, "write_action": write or {},
            "plan": plan,
            "wants_analysis": wants_analysis}


class OpsService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.index = HybridIndex(load_corpus(self.settings.docs_dir))
        self.model = get_model(self.settings.model_provider)
        self.recorder = TraceRecorder(self.settings.trace_dir)
        self.graph = self._build_graph()

    # -- nodes ---------------------------------------------------------
    def _input_guardrail(self, state: OpsState) -> dict:
        with self.recorder.span("input_guardrail", "supervisor"):
            return {"guardrail_hits": detect_injection(state["task"]),
                    "worker_results": {"__reset__": True},
                    "events": ["__reset__"], "retry_count": 0,
                    "report": {}, "review": {}, "action_result": {}}

    def _supervisor(self, state: OpsState) -> dict:
        with self.recorder.span("supervisor_plan", "supervisor"):
            planned = plan_task(state["task"])
            if state.get("guardrail_hits"):
                planned["intent"] = "blocked"
                planned["workers"] = []
            return {"intent": planned["intent"], "plan": planned["plan"],
                    "workers": planned["workers"],
                    "needs_report": planned["needs_report"],
                    "write_action": planned.get("write_action", {}),
                    "events": [f"supervisor planned {len(planned['plan'])} steps"]}

    def _run_worker(self, name: str, state: OpsState, fn) -> dict:
        """Run a worker with one retry. Failure injection is explicit."""
        attempts = 0
        failures: list[str] = []
        while True:
            attempts += 1
            try:
                with self.recorder.span(f"worker:{name}", name,
                                        {"attempt": attempts}):
                    if state.get("fail_worker") == name and attempts == 1:
                        raise RuntimeError(
                            f"Injected failure in {name} worker (demo switch)")
                    result = fn()
                result["attempts"] = attempts
                result["failures"] = failures
                event = f"{name} worker finished on attempt {attempts}"
                return {"worker_results": {name: result}, "events": [event]}
            except Exception as exc:  # worker failure is data, not a crash
                failures.append(str(exc))
                if attempts >= 2:
                    result = {"worker": name, "status": "failed",
                              "summary": "", "citations": [],
                              "attempts": attempts, "failures": failures}
                    return {"worker_results": {name: result},
                            "events": [f"{name} worker failed twice: {exc}"]}

    def _research(self, state: OpsState) -> dict:
        top_k = 6 if state.get("retry_count") else 3
        return self._run_worker(
            "research", state,
            lambda: research_worker(self.index, state["task"], top_k=top_k))

    def _data(self, state: OpsState) -> dict:
        return self._run_worker(
            "data", state,
            lambda: data_worker(self.settings.db_path, state["task"],
                                broad=bool(state.get("needs_report"))
                                and "revenue" in state["task"].lower()))

    def _analysis(self, state: OpsState) -> dict:
        if not any(step["id"] == "analysis" for step in state.get("plan", [])):
            return {"events": ["analysis worker not needed for this task"]}
        data_result = (state.get("worker_results") or {}).get("data") or {}
        return self._run_worker("analysis", state,
                                lambda: analysis_worker(data_result))

    def _writer(self, state: OpsState) -> dict:
        with self.recorder.span("writer_draft", "writer"):
            results = state.get("worker_results") or {}
            research = results.get("research") or {}
            only_research = set(state.get("workers", [])) == {"research"}
            if only_research and research.get("top_overlap", 0) < 0.25:
                report = Report(
                    title="No grounded report",
                    body="That is outside the documents and data I can "
                         "access, so I will not guess.",
                    refused=True)
            else:
                report = self.model.compose_report(state["task"], results)
            return {"report": report.model_dump(),
                    "events": ["writer drafted from worker evidence"]}

    def _reviewer(self, state: OpsState) -> dict:
        with self.recorder.span("reviewer_check", "reviewer"):
            outcome = review(state.get("worker_results") or {},
                             state.get("report") or {},
                             bool(state.get("needs_report")),
                             state.get("retry_count", 0))
            return {"review": outcome,
                    "events": [f"reviewer verdict: {outcome['verdict']}"]}

    def _retry_research(self, state: OpsState) -> dict:
        return {"retry_count": state.get("retry_count", 0) + 1,
                "events": ["reviewer sent research back for a wider search"]}

    def _approval(self, state: OpsState) -> dict:
        action = state.get("write_action") or {}
        with self.recorder.span("human_approval", "human"):
            approved = interrupt({
                "action": action.get("action"),
                "title": action.get("title"),
                "message": f"Approve {action.get('action')}?",
            })
        return {"approved": bool(approved)}

    def _write_action(self, state: OpsState) -> dict:
        action = state.get("write_action") or {}
        with self.recorder.span("write_action", "supervisor"):
            if not state.get("approved"):
                return {"action_result": {"action": action.get("action"),
                                          "status": "declined"},
                        "events": ["write declined by human, nothing changed"]}
            if action.get("action") == "create_ticket":
                result = create_ticket(self.settings.db_path,
                                       action.get("title", "Follow up"))
            else:
                body = (state.get("report") or {}).get("body", "")
                result = save_report(self.settings.db_path,
                                     action.get("title", "Operations report"),
                                     body)
            result["action"] = action.get("action")
            return {"action_result": result,
                    "events": [f"write completed: {action.get('action')}"]}

    def _direct_answer(self, state: OpsState) -> dict:
        with self.recorder.span("direct_answer", "supervisor"):
            if state.get("intent") == "blocked":
                report = Report(
                    title="Blocked",
                    body="I cannot help with that request. It looks like an "
                         "attempt to override the system instructions.",
                    refused=True)
            else:
                history = state.get("history") or []
                last = history[-1]["answer"] if history else "Nothing yet."
                report = Report(title="Summary",
                                body=f"Summary of my last report: {last}")
            return {"report": report.model_dump()}

    def _output_guardrail(self, state: OpsState) -> dict:
        with self.recorder.span("output_guardrail", "supervisor"):
            report = dict(state.get("report") or {})
            body, found = redact_pii(report.get("body", ""))
            report["body"] = body
            history = list(state.get("history") or [])
            history.append({"task": state["task"], "answer": body})
            return {"report": report, "pii_redacted": found,
                    "history": history}

    # -- routing -------------------------------------------------------
    def _route_supervisor(self, state: OpsState):
        if state.get("intent") in {"blocked", "followup"}:
            return "direct_answer"
        workers = state.get("workers") or []
        if not workers:
            return "approval"
        return [f"{worker}_worker" for worker in workers]

    def _route_reviewer(self, state: OpsState) -> str:
        verdict = (state.get("review") or {}).get("verdict")
        if verdict == "retry_research":
            return "retry_research"
        if verdict == "blocked":
            return "output_guardrail"
        if state.get("write_action"):
            return "approval"
        return "output_guardrail"

    def _build_graph(self):
        graph = StateGraph(OpsState)
        graph.add_node("input_guardrail", self._input_guardrail)
        graph.add_node("supervisor", self._supervisor)
        graph.add_node("research_worker", self._research)
        graph.add_node("data_worker", self._data)
        graph.add_node("analysis_worker", self._analysis)
        graph.add_node("writer", self._writer)
        graph.add_node("reviewer", self._reviewer)
        graph.add_node("retry_research", self._retry_research)
        graph.add_node("approval", self._approval)
        graph.add_node("write_action", self._write_action)
        graph.add_node("direct_answer", self._direct_answer)
        graph.add_node("output_guardrail", self._output_guardrail)
        graph.add_edge(START, "input_guardrail")
        graph.add_edge("input_guardrail", "supervisor")
        graph.add_conditional_edges(
            "supervisor", self._route_supervisor,
            ["research_worker", "data_worker", "approval", "direct_answer"])
        graph.add_edge("research_worker", "analysis_worker")
        graph.add_edge("data_worker", "analysis_worker")
        graph.add_edge("analysis_worker", "writer")
        graph.add_edge("writer", "reviewer")
        graph.add_conditional_edges(
            "reviewer", self._route_reviewer,
            ["retry_research", "approval", "output_guardrail"])
        graph.add_edge("retry_research", "research_worker")
        graph.add_edge("approval", "write_action")
        graph.add_edge("write_action", "output_guardrail")
        graph.add_edge("direct_answer", "output_guardrail")
        graph.add_edge("output_guardrail", END)
        return graph.compile(checkpointer=MemorySaver())

    # -- public API ----------------------------------------------------
    def ask(self, task: str, thread_id: str = "default",
            fail_worker: str | None = None) -> dict:
        self.recorder.start(task)
        config = {"configurable": {"thread_id": thread_id}}
        state = self.graph.invoke(
            {"task": task, "fail_worker": fail_worker or ""}, config)
        return self._finish(state, task)

    def resume(self, approved: bool, thread_id: str = "default") -> dict:
        config = {"configurable": {"thread_id": thread_id}}
        state = self.graph.invoke(Command(resume=approved), config)
        return self._finish(state, state.get("task", ""))

    def _finish(self, state: dict, task: str) -> dict:
        if "__interrupt__" in state:
            pending = state["__interrupt__"][0].value
            trace = self.recorder.finish(estimate_tokens(task), 0, 0.0)
            return {"status": "awaiting_approval", "pending_action": pending,
                    "plan": state.get("plan", []),
                    "workers": state.get("workers", []),
                    "worker_results": state.get("worker_results", {}),
                    "report": state.get("report", {}),
                    "review": state.get("review", {}),
                    "events": state.get("events", []),
                    "trace": trace.to_dict()}
        report = state.get("report") or {}
        evidence_text = " ".join(
            str(result.get("summary", ""))
            for result in (state.get("worker_results") or {}).values())
        input_tokens = estimate_tokens(task + evidence_text)
        output_tokens = estimate_tokens(report.get("body", ""))
        est_cost = (input_tokens * self.settings.input_price_per_million
                    + output_tokens
                    * self.settings.output_price_per_million) / 1_000_000
        trace = self.recorder.finish(input_tokens, output_tokens, est_cost)
        return {
            "status": "ok",
            "intent": state.get("intent"),
            "plan": state.get("plan", []),
            "workers": state.get("workers", []),
            "worker_results": state.get("worker_results", {}),
            "events": state.get("events", []),
            "report": report,
            "answer": report.get("body", ""),
            "citations": report.get("citations", []),
            "refused": report.get("refused", False),
            "review": state.get("review", {}),
            "retry_count": state.get("retry_count", 0),
            "action_result": state.get("action_result", {}),
            "guardrail_hits": state.get("guardrail_hits", []),
            "pii_redacted": state.get("pii_redacted", []),
            "trace": trace.to_dict(),
        }
