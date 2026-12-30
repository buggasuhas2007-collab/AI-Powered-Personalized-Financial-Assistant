import os
from dotenv import load_dotenv
load_dotenv()

from langfuse.langchain import CallbackHandler
import json
from fastapi.responses import StreamingResponse

import time
import logging
from typing import Dict, Any
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import db
from agent import finance_bot, ALPHA_VANTAGE_API_KEY

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Initialize SQLite tables automatically when the server starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    logger.info("SQLite database initialized.")
    yield


app = FastAPI(title="FinAdvise API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory state for active session metadata and Alpha Vantage caching
sessions: Dict[str, Dict[str, Any]] = {}
stock_cache: Dict[str, Dict[str, Any]] = {}
CACHE_TTL = 300  # 5 minutes (protects Alpha Vantage 5 calls/min limit)


class ChatRequest(BaseModel):
    session_id: str = "default"
    message: str


class HITLRequest(BaseModel):
    session_id: str = "default"
    approved: bool


def get_session(session_id: str) -> Dict[str, Any]:
    if session_id not in sessions:
        sessions[session_id] = {
            "short_term_memory": {},
            "long_term_memory": {},
            "pending_hitl": None,
        }
    return sessions[session_id]


@app.post("/api/chat")
async def chat(req: ChatRequest):
    session = get_session(req.session_id)
    recent_messages = db.get_recent_messages(req.session_id, limit=6)
    db.add_message(req.session_id, "user", req.message)

    state = {
        "session_id": req.session_id,
        "user_input": req.message,
        "intent": None,
        "data": None,
        "user_profile": db.get_profile(req.session_id),
        "short_term_memory": session["short_term_memory"],
        "long_term_memory": session["long_term_memory"],
        "recent_messages": recent_messages,
        "hitl_flag": False,
    }

    # Build Langfuse callback handler for this request (if keys are configured)
    callbacks = []
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        callbacks.append(CallbackHandler())

    config = {
        "callbacks": callbacks,
        "metadata": {
            "langfuse_session_id": req.session_id,
            "langfuse_tags": ["finadvise", "langgraph"],
        },
    }

    final_state = await finance_bot.ainvoke(state, config=config)
    reply = final_state["data"]["response"]

    # Update session memories and save assistant reply to SQLite
    session["short_term_memory"] = final_state.get("short_term_memory", {})
    session["long_term_memory"] = final_state.get("long_term_memory", {})
    db.add_message(req.session_id, "assistant", reply)

    hitl_flag = bool(final_state.get("hitl_flag", False))
    if hitl_flag:
        session["pending_hitl"] = req.message

    return {
        "reply": reply,
        "intent": final_state.get("intent", "unknown"),
        "requires_hitl": hitl_flag,
        "user_profile": db.get_profile(req.session_id),
        "expenses": db.get_expenses(req.session_id),
        "budget": db.get_budget_summary(req.session_id),
    }

@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    session = get_session(req.session_id)
    recent_messages = db.get_recent_messages(req.session_id, limit=6)
    db.add_message(req.session_id, "user", req.message)

    state = {
        "session_id": req.session_id,
        "user_input": req.message,
        "intent": None,
        "data": None,
        "user_profile": db.get_profile(req.session_id),
        "short_term_memory": session["short_term_memory"],
        "long_term_memory": session["long_term_memory"],
        "recent_messages": recent_messages,
        "hitl_flag": False,
    }

    callbacks = []
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        callbacks.append(CallbackHandler())

    config = {
        "callbacks": callbacks,
        "metadata": {
            "langfuse_session_id": req.session_id,
            "langfuse_tags": ["finadvise", "langgraph", "stream"],
        },
    }

    async def event_generator():
        full_reply = ""
        final_intent = "unknown"
        hitl_flag = False

        try:
            async for event in finance_bot.astream_events(state, config=config, version="v2"):
                kind = event["event"]

                # Stream LLM tokens as they arrive from Groq
                if kind == "on_chat_model_stream":
                    chunk = event["data"].get("chunk")
                    if chunk and getattr(chunk, "content", None):
                        token = chunk.content
                        full_reply += token
                        yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

                # Capture final graph state once execution completes
                elif kind == "on_chain_end" and event.get("name") == "LangGraph":
                    output = event["data"].get("output") or {}
                    final_intent = output.get("intent", "unknown")
                    hitl_flag = bool(output.get("hitl_flag", False))

                    # Fallback if a node returned a non-streamed reply (e.g., cached/DB response)
                    if not full_reply and output.get("data", {}).get("response"):
                        full_reply = output["data"]["response"]
                        yield f"data: {json.dumps({'type': 'token', 'content': full_reply})}\n\n"

                    session["short_term_memory"] = output.get("short_term_memory", {})
                    session["long_term_memory"] = output.get("long_term_memory", {})
                    if hitl_flag:
                        session["pending_hitl"] = req.message

            if full_reply:
                db.add_message(req.session_id, "assistant", full_reply)

            meta = {
                "type": "done",
                "intent": final_intent,
                "requires_hitl": hitl_flag,
                "user_profile": db.get_profile(req.session_id),
                "expenses": db.get_expenses(req.session_id),
                "budget": db.get_budget_summary(req.session_id),
            }
            yield f"data: {json.dumps(meta)}\n\n"

        except Exception as e:
            logger.exception("Streaming error")
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )

@app.post("/api/hitl/resolve")
async def resolve_hitl(req: HITLRequest):
    session = get_session(req.session_id)
    query = session.pop("pending_hitl", None)
    if not query:
        raise HTTPException(status_code=400, detail="No pending high-risk query.")

    if req.approved:
        msg = f'Reviewer approved follow-up for: "{query}". Please consult a licensed advisor before executing.'
    else:
        msg = f'Action cancelled for: "{query}". No high-risk changes were made.'

    db.add_message(req.session_id, "assistant", msg)
    return {"reply": msg}


@app.get("/api/profile/{session_id}")
def get_profile_endpoint(session_id: str):
    return db.get_profile(session_id)


@app.get("/api/expenses/{session_id}")
def get_expenses_endpoint(session_id: str):
    return {
        "expenses": db.get_expenses(session_id),
        "budget": db.get_budget_summary(session_id),
    }


@app.get("/api/stock/{symbol}")
async def get_stock(symbol: str):
    sym = symbol.upper().strip()
    now = time.time()

    if sym in stock_cache and now - stock_cache[sym]["ts"] < CACHE_TTL:
        cached = stock_cache[sym]["data"]
        age_sec = int(now - stock_cache[sym]["ts"])
        return {**cached, "cached": True, "cache_age_sec": age_sec}

    url = (
        f"https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={sym}&apikey={ALPHA_VANTAGE_API_KEY}"
    )
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            payload = resp.json()
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Alpha Vantage request failed: {e}")

    quote = payload.get("Global Quote", {})
    if not quote or "05. price" not in quote:
        raise HTTPException(
            status_code=404,
            detail=f"No quote found for {sym} (or Alpha Vantage rate limit reached).",
        )

    data = {
        "symbol": sym,
        "price": round(float(quote["05. price"]), 2),
        "change_percent": quote.get("10. change percent", "0%"),
    }
    stock_cache[sym] = {"data": data, "ts": now}
    return {**data, "cached": False, "cache_age_sec": 0}


# Serve HTML/CSS/JS frontend from ../frontend
@app.get("/")
def root():
    return {"status": "ok", "docs": "/docs"}