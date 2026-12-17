"""FastAPI app: ask, streaming ask, approval resume, health."""

from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .orchestrator import OpsService

app = FastAPI(title="Multi-Agent Ops Platform")
_service: OpsService | None = None


def service() -> OpsService:
    global _service
    if _service is None:
        _service = OpsService()
    return _service


class AskRequest(BaseModel):
    task: str
    thread_id: str = "default"
    fail_worker: str | None = None


class ResumeRequest(BaseModel):
    approved: bool
    thread_id: str = "default"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    return service().ask(request.task, thread_id=request.thread_id,
                         fail_worker=request.fail_worker)


@app.post("/resume")
def resume(request: ResumeRequest) -> dict:
    return service().resume(request.approved, thread_id=request.thread_id)


@app.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    result = service().ask(request.task, thread_id=request.thread_id,
                           fail_worker=request.fail_worker)

    def events():
        yield f"event: plan\ndata: {json.dumps(result.get('plan', []))}\n\n"
        for event in result.get("events", []):
            yield f"event: worker\ndata: {json.dumps(event)}\n\n"
        for word in result.get("answer", "").split(" "):
            yield f"event: token\ndata: {json.dumps(word + ' ')}\n\n"
        yield ("event: done\ndata: "
               f"{json.dumps({'citations': result.get('citations', []), 'status': result.get('status')})}\n\n")

    return StreamingResponse(events(), media_type="text/event-stream")
