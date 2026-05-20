"""
Hermes Monitor — health poller, status API, and monitor agent.

Exposes:
  GET  /health          — own liveness check
  GET  /status          — full JSON status of all services + recent events
  GET  /v1/models       — OpenAI-compatible (gives Open WebUI the green dot)
  POST /v1/chat/completions — Monitor Agent: answers questions about platform health
"""

import asyncio
import httpx
import time
import logging
from collections import deque
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

# --- Logging setup ---

LOG_DIR = Path.home() / "Documents" / "Ai_Projects" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "monitor.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("hermes-monitor")

# --- Service registry ---

SERVICES = {
    "hermes-proxy": {
        "url": "http://127.0.0.1:8099",
        "health_path": "/health",
        "description": "1min.ai OpenAI-compatible proxy (port 8099)",
        "restart_cmd": "cd ~/Documents/Ai_Projects/hermes-stack && source venv/bin/activate && uvicorn proxy:app --host 0.0.0.0 --port 8099",
    },
    "hermes-supervisor": {
        "url": "http://127.0.0.1:8100",
        "health_path": "/health",
        "description": "Multi-agent SOC supervisor (port 8100)",
        "restart_cmd": "cd ~/Documents/Ai_Projects/hermes-supervisor && source venv/bin/activate && uvicorn supervisor:app --host 0.0.0.0 --port 8100",
    },
    "hermes-monitor": {
        "url": "http://127.0.0.1:8101",
        "health_path": "/health",
        "description": "Health monitor + monitor agent (port 8101)",
        "restart_cmd": "cd ~/Documents/Ai_Projects/hermes-monitor && source venv/bin/activate && uvicorn monitor:app --host 0.0.0.0 --port 8101",
    },
    "hermes-prompter": {
        "url": "http://127.0.0.1:8102",
        "health_path": "/health",
        "description": "OMEGA prompt engineering pipeline (port 8102)",
        "restart_cmd": "cd ~/Documents/Ai_Projects/hermes-prompter && source venv/bin/activate && uvicorn prompter:app --host 0.0.0.0 --port 8102",
    },
    "hermes-devsupervisor": {
        "url": "http://127.0.0.1:8103",
        "health_path": "/health",
        "description": "Dev supervisor — 6-agent dev assistant for hermes/sentinelforge/forensicai (port 8103)",
        "restart_cmd": "cd ~/Documents/Ai_Projects/hermes-devsupervisor && source venv/bin/activate && uvicorn dev_supervisor:app --host 0.0.0.0 --port 8103",
    },
    "open-webui": {
        "url": "http://127.0.0.1:3002",
        "health_path": "/",
        "description": "Open WebUI browser interface — Docker on port 3002",
        "restart_cmd": "docker start open-webui3",
    },
}

PROXY_URL = "http://127.0.0.1:8099/v1/chat/completions"
POLL_INTERVAL = 30  # seconds between health checks
LOG_TAIL_LINES = 30  # lines to read from each log file for LLM context

# --- State ---

service_status: dict = {
    name: {
        "status": "unknown",
        "last_check": None,
        "last_up": None,
        "last_down": None,
        "latency_ms": None,
        "error": None,
        "uptime_pct": None,
        "check_count": 0,
        "up_count": 0,
    }
    for name in SERVICES
}

event_log: deque = deque(maxlen=500)

# --- FastAPI app ---

app = FastAPI(title="Hermes Monitor", version="1.0.0")

# --- Health polling ---


async def check_service(name: str, config: dict, client: httpx.AsyncClient) -> None:
    url = config["url"] + config["health_path"]
    prev_status = service_status[name]["status"]
    start = time.time()

    try:
        r = await client.get(url, timeout=5.0)
        latency_ms = round((time.time() - start) * 1000)
        new_status = "up" if r.status_code < 400 else "degraded"
        error = None if new_status == "up" else f"HTTP {r.status_code}"
    except httpx.ConnectError:
        new_status = "down"
        error = "Connection refused — service likely not running"
        latency_ms = None
    except httpx.TimeoutException:
        new_status = "down"
        error = "Timeout (>5s)"
        latency_ms = None
    except Exception as e:
        new_status = "down"
        error = str(e)
        latency_ms = None

    now = datetime.utcnow().isoformat()
    svc = service_status[name]
    svc["check_count"] += 1

    if new_status == "up":
        svc["up_count"] += 1
        svc["last_up"] = now
    elif prev_status == "up":
        svc["last_down"] = now

    svc["status"] = new_status
    svc["last_check"] = now
    svc["latency_ms"] = latency_ms
    svc["error"] = error
    svc["uptime_pct"] = round(svc["up_count"] / svc["check_count"] * 100, 1)

    if new_status != prev_status and prev_status != "unknown":
        ev = {
            "time": now,
            "service": name,
            "event": f"STATUS_CHANGE: {prev_status} → {new_status}",
            "error": error,
        }
        event_log.append(ev)
        level = log.warning if new_status != "up" else log.info
        level(f"[{name}] {prev_status} → {new_status}: {error or 'recovered'}")
    else:
        log.info(f"[{name}] {new_status}" + (f" ({latency_ms}ms)" if latency_ms else ""))


async def poll_loop() -> None:
    log.info(f"Health poller started — interval={POLL_INTERVAL}s, services={list(SERVICES.keys())}")
    async with httpx.AsyncClient() as client:
        while True:
            await asyncio.gather(
                *[check_service(name, cfg, client) for name, cfg in SERVICES.items()],
                return_exceptions=True,
            )
            await asyncio.sleep(POLL_INTERVAL)


@app.on_event("startup")
async def startup() -> None:
    asyncio.create_task(poll_loop())
    log.info("Hermes Monitor API started on port 8101")


# --- Utility: tail log files ---


def tail_log(log_file: Path, n: int = LOG_TAIL_LINES) -> str:
    if not log_file.exists():
        return "(no log file yet)"
    try:
        lines = log_file.read_text(errors="replace").splitlines()
        return "\n".join(lines[-n:]) if lines else "(empty)"
    except Exception as e:
        return f"(error reading log: {e})"


def build_status_context() -> str:
    lines = [
        "=== HERMES PLATFORM STATUS ===",
        f"Monitor checked at: {datetime.utcnow().isoformat()} UTC",
        "",
    ]

    for name, svc in service_status.items():
        icon = "✅" if svc["status"] == "up" else ("⚠️" if svc["status"] == "degraded" else "❌")
        lines.append(f"{icon} {name} — {svc['status'].upper()}")
        desc = SERVICES[name]["description"]
        lines.append(f"   {desc}")
        if svc["latency_ms"] is not None:
            lines.append(f"   Latency: {svc['latency_ms']}ms")
        if svc["error"]:
            lines.append(f"   Error: {svc['error']}")
        if svc["uptime_pct"] is not None:
            lines.append(f"   Uptime (since monitor start): {svc['uptime_pct']}%")
        if svc["last_check"]:
            lines.append(f"   Last checked: {svc['last_check']}")
        if svc["status"] != "up":
            lines.append(f"   Restart: {SERVICES[name]['restart_cmd']}")
        lines.append("")

    if event_log:
        lines.append("=== RECENT STATUS EVENTS ===")
        for ev in list(event_log)[-15:]:
            lines.append(f"[{ev['time']}] {ev['service']}: {ev['event']}")
            if ev.get("error"):
                lines.append(f"  → {ev['error']}")
        lines.append("")

    # Include recent log tails for LLM context
    log_files = {
        "proxy": LOG_DIR / "proxy.log",
        "supervisor": LOG_DIR / "supervisor.log",
        "monitor": LOG_DIR / "monitor.log",
        "prompter": LOG_DIR / "prompter.log",
        "devsupervisor": LOG_DIR / "devsupervisor.log",
    }
    lines.append("=== RECENT LOG ACTIVITY ===")
    for label, path in log_files.items():
        lines.append(f"--- {label}.log (last {LOG_TAIL_LINES} lines) ---")
        lines.append(tail_log(path))
        lines.append("")

    return "\n".join(lines)


MONITOR_SYSTEM_PROMPT = """You are the Hermes Platform Monitor Agent. You have real-time visibility into all Hermes services including health status, uptime metrics, recent events, and log output.

Your responsibilities:
- Report current health of all services clearly using ✅ ❌ ⚠️ indicators
- Diagnose why services are down based on error messages and log context
- Provide exact startup commands when services need to be restarted
- Spot error patterns in logs (repeated failures, timeouts, auth errors)
- Give proactive advice to keep the platform running smoothly

Services in this platform:
- hermes-proxy (port 8099): translates OpenAI requests to 1min.ai
- hermes-supervisor (port 8100): 5-agent SOC orchestration pipeline
- hermes-monitor (port 8101): this service — health poller + you
- hermes-prompter (port 8102): OMEGA prompt engineering pipeline
- hermes-devsupervisor (port 8103): 6-agent dev assistant for hermes/sentinelforge/forensicai
- open-webui (port 3002): browser interface (Docker container: open-webui3)

Open WebUI connections to register (Admin → Settings → Connections):
  Proxy:          http://host.docker.internal:8099/v1  (key: dummy)
  Supervisor:     http://host.docker.internal:8100/v1  (key: dummy)
  Monitor:        http://host.docker.internal:8101/v1  (key: dummy)
  Prompter:       http://host.docker.internal:8102/v1  (key: dummy)
  Dev Supervisor: http://host.docker.internal:8103/v1  (key: dummy)

Be concise, specific, and actionable. The operator is technical — give them exact commands, not vague advice."""


# --- API Endpoints ---


@app.get("/")
def root():
    up_count = sum(1 for s in service_status.values() if s["status"] == "up")
    total = len(service_status)
    return {
        "service": "hermes-monitor",
        "status": "running",
        "services_up": f"{up_count}/{total}",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "hermes-monitor",
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/status")
def status():
    up_count = sum(1 for s in service_status.values() if s["status"] == "up")
    return {
        "monitor": "running",
        "timestamp": datetime.utcnow().isoformat(),
        "summary": {
            "total": len(service_status),
            "up": up_count,
            "down": len(service_status) - up_count,
            "all_healthy": up_count == len(service_status),
        },
        "services": {
            name: {**svc, "description": SERVICES[name]["description"]}
            for name, svc in service_status.items()
        },
        "recent_events": list(event_log)[-20:],
    }


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [
            {
                "id": "hermes-monitor",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "hermes",
            }
        ],
    }


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "hermes-monitor"
    messages: list[Message]


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    status_context = build_status_context()
    system_prompt = MONITOR_SYSTEM_PROMPT + "\n\n" + status_context

    messages = [{"role": "system", "content": system_prompt}]
    messages += [{"role": m.role, "content": m.content} for m in req.messages]

    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            r = await client.post(
                PROXY_URL,
                json={"model": "gpt-4o-mini", "messages": messages},
            )
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            log.info("Monitor agent responded via LLM")
        except Exception as e:
            # LLM unavailable — return raw status so the operator still gets info
            log.warning(f"LLM unavailable ({e}), returning raw status")
            content = (
                f"[LLM unreachable: {e}]\n\n"
                "Here is the raw platform status:\n\n"
                + status_context
            )

    return {
        "id": "chatcmpl-monitor",
        "object": "chat.completion",
        "model": "hermes-monitor",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
