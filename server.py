"""
PolyLLM REST Server
--------------------
OpenAI-compatible HTTP gateway over all your free LLM providers.
Any language or framework that speaks the OpenAI protocol works out of the box.

Start:
    python server.py

Then call it exactly like the OpenAI API:

    Python:
        import openai
        client = openai.OpenAI(base_url="http://localhost:8000/v1", api_key="any")
        res = client.chat.completions.create(model="auto", messages=[...])

    JavaScript:
        import OpenAI from "openai";
        const ai = new OpenAI({ baseURL: "http://localhost:8000/v1", apiKey: "any" });
        const res = await ai.chat.completions.create({ model: "auto", messages: [...] });

Dashboard:
    Open http://localhost:8000 in your browser — live routing decisions, provider
    health, and a full chat interface.
"""

import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from polyai import PolyAI

app = FastAPI(
    title="PolyLLM Gateway",
    description="One API. All your free LLM providers. Zero cost.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global state ──────────────────────────────────────────────────────────
ai_client: Optional[PolyAI] = None
routing_log: deque = deque(maxlen=30)          # last 30 routing decisions
request_counter: int = 0


@app.on_event("startup")
def startup():
    global ai_client
    ai_client = PolyAI.from_env()
    providers = ai_client.available_providers()
    print(f"\n  PolyLLM Gateway started")
    print(f"  Providers ({len(providers)}): {', '.join(sorted(providers))}")
    print(f"  Dashboard: http://localhost:8000\n")


# ── Request / Response models ──────────────────────────────────────────────

class Message(BaseModel):
    role: str
    content: Any
    tool_calls: Optional[list] = None
    tool_call_id: Optional[str] = None


class ChatRequest(BaseModel):
    model: str = "auto"
    messages: list[Message]
    tools: Optional[list] = None
    max_tokens: Optional[int] = 1024
    prefer: Optional[str] = "auto"       # PolyLLM extension: "speed" | "quality" | "auto"
    temperature: Optional[float] = None
    stream: Optional[bool] = False


# ── Routes ────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard():
    """Serve the live routing dashboard."""
    html = Path(__file__).parent / "dashboard" / "index.html"
    if html.exists():
        return HTMLResponse(content=html.read_text(encoding="utf-8"))
    return HTMLResponse(content="<p>Dashboard not found. Run from project root.</p>")


@app.post("/v1/chat/completions")
def chat_completions(request: ChatRequest):
    global request_counter
    if ai_client is None:
        raise HTTPException(status_code=503, detail="PolyAI not initialised")

    msgs = [m.model_dump(exclude_none=True) for m in request.messages]
    kwargs: dict[str, Any] = {}
    if request.temperature is not None:
        kwargs["temperature"] = request.temperature

    # Snapshot routing decision BEFORE the call (shows what the router chose)
    from polyai.tokenizer import estimate_tokens
    token_count = estimate_tokens(msgs) + (request.max_tokens or 1024)
    pre_decision = None
    try:
        pre_decision = ai_client._router.pick(
            token_count=token_count,
            has_tools=bool(request.tools),
            prefer=request.prefer or "auto",
        )
    except Exception:
        pass

    t_start = time.time()
    try:
        response = ai_client.chat(
            messages=msgs,
            tools=request.tools,
            prefer=request.prefer or "auto",
            max_tokens=request.max_tokens or 1024,
            **kwargs,
        )
    except Exception as e:
        raise HTTPException(status_code=429, detail=str(e))

    elapsed = round(time.time() - t_start, 2)
    request_counter += 1

    # Log the routing decision for the dashboard
    user_msg = next((m["content"] for m in msgs if m.get("role") == "user"), "")
    routing_log.appendleft({
        "id":             uuid.uuid4().hex[:8],
        "seq":            request_counter,
        "timestamp":      time.time(),
        "provider":       response.provider,
        "model":          response.model,
        "input_tokens":   response.input_tokens,
        "output_tokens":  response.output_tokens,
        "total_tokens":   response.total_tokens,
        "elapsed_s":      elapsed,
        "wait_seconds":   round(pre_decision.wait_seconds, 2) if pre_decision else 0,
        "routing_reason": pre_decision.reason if pre_decision else "unknown",
        "request_preview": (user_msg[:80] + "…") if len(user_msg) > 80 else user_msg,
        "prefer":         request.prefer or "auto",
        "has_tools":      bool(request.tools),
        "token_count":    token_count,
    })

    # OpenAI-compatible response
    message: dict[str, Any] = {"role": "assistant", "content": response.content}
    if response.tool_calls:
        message["tool_calls"] = [
            {
                "id":       tc.id,
                "type":     "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in response.tool_calls
        ]

    return {
        "id":      f"chatcmpl-{uuid.uuid4().hex}",
        "object":  "chat.completion",
        "created": int(time.time()),
        "model":   response.model,
        "choices": [
            {
                "index":        0,
                "message":      message,
                "finish_reason": response.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens":     response.input_tokens,
            "completion_tokens": response.output_tokens,
            "total_tokens":      response.total_tokens,
        },
        "x_polyai_provider": response.provider,
        "x_polyai_elapsed":  elapsed,
    }


@app.get("/v1/routing-log")
def get_routing_log():
    """PolyLLM extension: recent routing decisions for the dashboard."""
    return {"decisions": list(routing_log)}


@app.get("/v1/status")
def status():
    """PolyLLM extension: per-provider usage stats and capacity."""
    if ai_client is None:
        raise HTTPException(status_code=503, detail="PolyAI not initialised")

    usage = ai_client.status()
    providers = {}
    for name in ai_client.available_providers():
        p = ai_client._providers[name]
        pstatus = usage.get(name, {})
        remaining = pstatus.get("remaining", {})
        lims = p.limits
        providers[name] = {
            "model":          p.default_model,
            "context_window": p.context_window,
            "speed_tps":      p.speed_tps,
            "tool_quality":   p.tool_quality,
            "supports_tools": p.supports_tools,
            "limits": {
                "rpm": lims.rpm,   "tpm": lims.tpm,
                "rpd": lims.rpd,   "tpd": lims.tpd,
            },
            "remaining": remaining,
            "resets_in":  pstatus.get("resets_in", {}),
        }

    return {
        "providers":       providers,
        "total_providers": len(providers),
        "requests_served": request_counter,
    }


@app.get("/v1/models")
def list_models():
    """OpenAI-compatible model list endpoint."""
    models = []
    if ai_client:
        for name, p in ai_client._providers.items():
            models.append({
                "id":      name,
                "object":  "model",
                "created": int(time.time()),
                "owned_by": name.split("_")[0],
            })
    return {"object": "list", "data": models}


@app.get("/health")
def health():
    providers = ai_client.available_providers() if ai_client else []
    return {"status": "ok", "providers": len(providers)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
