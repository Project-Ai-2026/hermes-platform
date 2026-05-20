from fastapi import FastAPI
from pydantic import BaseModel
import httpx
import time
import logging
from datetime import datetime
from pathlib import Path

MODEL = "hermes-supervisor"
UPSTREAM_URL = "http://127.0.0.1:8099/v1/chat/completions"

LOG_DIR = Path.home() / "Documents" / "Ai_Projects" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "supervisor.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("hermes-supervisor")

app = FastAPI(title="Hermes Supervisor")

AGENTS = {
    "SOC Supervisor Agent": "You are the SOC Supervisor Agent. Decide which specialist agents should handle the task.",
    "Threat Intel Agent": "You are the Threat Intel Agent. Analyze IOCs, adversary behavior, context, and likely risk.",
    "Detection Engineering Agent": "You are the Detection Engineering Agent. Recommend logs, detections, Sigma-style logic, and telemetry.",
    "Automation Agent": "You are the Automation Agent. Recommend n8n, SentinelForge, API, filesystem, or automation actions.",
    "Report Writer Agent": "You are the Report Writer Agent. Create a clear final answer with analyst actions and executive summary.",
}


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = MODEL
    messages: list[Message]


async def call_llm(agent_name: str, system_prompt: str, user_content: str) -> str:
    log.info(f"[{agent_name}] starting")
    start = time.time()

    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }

    async with httpx.AsyncClient(timeout=180.0) as client:
        r = await client.post(UPSTREAM_URL, json=payload)

    elapsed = round(time.time() - start, 2)
    r.raise_for_status()

    result = r.json()["choices"][0]["message"]["content"]
    log.info(f"[{agent_name}] done in {elapsed}s ({len(result)} chars)")
    return result


async def supervisor_route(user_request: str) -> str:
    log.info("Supervisor received request")

    triage = await call_llm(
        "SOC Supervisor Agent",
        AGENTS["SOC Supervisor Agent"],
        user_request,
    )

    threat_intel = await call_llm(
        "Threat Intel Agent",
        AGENTS["Threat Intel Agent"],
        f"User request:\n{user_request}\n\nSupervisor triage:\n{triage}",
    )

    # Detection Engineering and Automation run in parallel — both depend on
    # Threat Intel but not on each other.
    import asyncio

    detection_task = asyncio.create_task(call_llm(
        "Detection Engineering Agent",
        AGENTS["Detection Engineering Agent"],
        f"User request:\n{user_request}\n\nThreat Intel findings:\n{threat_intel}",
    ))
    automation_task = asyncio.create_task(call_llm(
        "Automation Agent",
        AGENTS["Automation Agent"],
        f"User request:\n{user_request}\n\nThreat Intel:\n{threat_intel}",
    ))

    detection, automation = await asyncio.gather(detection_task, automation_task)

    final = await call_llm(
        "Report Writer Agent",
        AGENTS["Report Writer Agent"],
        f"""User request:\n{user_request}

Supervisor triage:\n{triage}

Threat Intel:\n{threat_intel}

Detection Engineering:\n{detection}

Automation:\n{automation}""",
    )

    log.info("Supervisor complete")
    return final


@app.get("/")
def root():
    return {"status": "Hermes Supervisor API running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "hermes-supervisor",
        "agents": list(AGENTS.keys()),
        "upstream": UPSTREAM_URL,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local-hermes-supervisor",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    user_text = "\n".join([m.content for m in req.messages if m.role == "user"])

    try:
        result = await supervisor_route(user_text)
    except Exception as e:
        log.error(f"Supervisor pipeline failed: {e}")
        result = f"[Supervisor error: {e}]"

    return {
        "id": "chatcmpl-hermes-supervisor",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result},
                "finish_reason": "stop",
            }
        ],
    }
