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
import subprocess
import time
import logging
from collections import deque
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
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


@app.post("/restart/{service_name}")
async def restart_service(service_name: str):
    if service_name not in SERVICES:
        raise HTTPException(status_code=404, detail=f"Unknown service: {service_name}")
    if service_name == "hermes-monitor":
        raise HTTPException(status_code=400, detail="Cannot restart the monitor itself via API")

    cmd = SERVICES[service_name]["restart_cmd"]
    log.info(f"Restart requested for {service_name}: {cmd}")

    try:
        subprocess.Popen(
            f"nohup bash -c '{cmd} &' > /dev/null 2>&1",
            shell=True,
            close_fds=True,
        )
        ev = {
            "time": datetime.utcnow().isoformat(),
            "service": service_name,
            "event": "RESTART_REQUESTED via API",
            "error": None,
        }
        event_log.append(ev)
        return {"status": "restart_initiated", "service": service_name, "cmd": cmd}
    except Exception as e:
        log.error(f"Restart failed for {service_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Hermes Platform Dashboard</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: #0d1117; color: #e6edf3; min-height: 100vh; }
  header { background: #161b22; border-bottom: 1px solid #30363d; padding: 16px 24px; display: flex; align-items: center; justify-content: space-between; }
  header h1 { font-size: 1.2rem; font-weight: 600; letter-spacing: .5px; }
  #last-update { font-size: .75rem; color: #8b949e; }
  #summary { display: flex; gap: 12px; padding: 16px 24px; }
  .pill { padding: 6px 16px; border-radius: 20px; font-size: .8rem; font-weight: 600; }
  .pill-green { background: #1a3a1a; color: #3fb950; border: 1px solid #3fb950; }
  .pill-red   { background: #3a1a1a; color: #f85149; border: 1px solid #f85149; }
  .pill-grey  { background: #21262d; color: #8b949e; border: 1px solid #30363d; }
  #services { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 16px; padding: 0 24px 24px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; transition: border-color .2s; }
  .card.up    { border-left: 3px solid #3fb950; }
  .card.down  { border-left: 3px solid #f85149; }
  .card.degraded { border-left: 3px solid #d29922; }
  .card.unknown  { border-left: 3px solid #8b949e; }
  .card-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }
  .svc-name { font-weight: 600; font-size: .95rem; }
  .badge { padding: 2px 10px; border-radius: 12px; font-size: .7rem; font-weight: 700; text-transform: uppercase; }
  .badge-up      { background: #1a3a1a; color: #3fb950; }
  .badge-down    { background: #3a1a1a; color: #f85149; }
  .badge-degraded{ background: #3a2a00; color: #d29922; }
  .badge-unknown { background: #21262d; color: #8b949e; }
  .card-meta { font-size: .75rem; color: #8b949e; line-height: 1.8; }
  .card-meta span { color: #e6edf3; }
  .card-error { margin-top: 8px; font-size: .75rem; color: #f85149; background: #3a1a1a; padding: 6px 8px; border-radius: 4px; word-break: break-word; }
  .btn-restart { margin-top: 12px; width: 100%; padding: 7px; background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; font-size: .8rem; cursor: pointer; transition: background .15s; }
  .btn-restart:hover { background: #30363d; }
  .btn-restart:disabled { opacity: .5; cursor: not-allowed; }
  #events { margin: 0 24px 24px; background: #161b22; border: 1px solid #30363d; border-radius: 8px; }
  #events h2 { font-size: .85rem; font-weight: 600; padding: 12px 16px; border-bottom: 1px solid #30363d; color: #8b949e; text-transform: uppercase; letter-spacing: .5px; }
  #event-list { max-height: 220px; overflow-y: auto; }
  .ev { padding: 7px 16px; font-size: .75rem; border-bottom: 1px solid #21262d; display: flex; gap: 12px; }
  .ev:last-child { border-bottom: none; }
  .ev-time { color: #8b949e; white-space: nowrap; }
  .ev-svc  { color: #58a6ff; min-width: 160px; }
  .ev-msg  { color: #e6edf3; }
  .ev-err  { color: #f85149; }
  #no-events { padding: 16px; font-size: .8rem; color: #8b949e; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
  .dot-up { background: #3fb950; box-shadow: 0 0 6px #3fb950; }
  .dot-down { background: #f85149; box-shadow: 0 0 6px #f85149; animation: pulse 1.5s infinite; }
  .dot-degraded { background: #d29922; }
  .dot-unknown { background: #8b949e; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }
</style>
</head>
<body>
<header>
  <h1>⬡ Hermes Platform</h1>
  <span id="last-update">Loading...</span>
</header>
<div id="summary"></div>
<div id="services"></div>
<div id="events">
  <h2>Recent Events</h2>
  <div id="event-list"><div id="no-events">No events yet.</div></div>
</div>

<script>
const BASE = 'http://127.0.0.1:8101';

function badge(status) {
  return `<span class="badge badge-${status}">${status}</span>`;
}
function dot(status) {
  return `<span class="dot dot-${status}"></span>`;
}
function fmt(iso) {
  if (!iso) return '—';
  return new Date(iso + 'Z').toLocaleTimeString();
}

async function restart(name, btn) {
  btn.disabled = true;
  btn.textContent = 'Restarting…';
  try {
    const r = await fetch(`${BASE}/restart/${name}`, {method:'POST'});
    const d = await r.json();
    btn.textContent = r.ok ? 'Restart sent ✓' : `Error: ${d.detail}`;
  } catch(e) {
    btn.textContent = 'Failed — see console';
  }
  setTimeout(() => { btn.disabled = false; btn.textContent = 'Restart'; }, 5000);
}

async function refresh() {
  try {
    const r = await fetch(`${BASE}/status`);
    const d = await r.json();

    document.getElementById('last-update').textContent =
      'Updated ' + new Date().toLocaleTimeString();

    // Summary pills
    const s = d.summary;
    document.getElementById('summary').innerHTML =
      `<span class="pill pill-green">${s.up} UP</span>` +
      (s.down > 0 ? `<span class="pill pill-red">${s.down} DOWN</span>` : '') +
      `<span class="pill pill-grey">${s.total} Total</span>`;

    // Service cards
    const svcs = document.getElementById('services');
    svcs.innerHTML = '';
    for (const [name, svc] of Object.entries(d.services)) {
      const st = svc.status;
      const canRestart = name !== 'hermes-monitor';
      svcs.innerHTML += `
        <div class="card ${st}">
          <div class="card-header">
            <span class="svc-name">${dot(st)}${name}</span>
            ${badge(st)}
          </div>
          <div class="card-meta">
            ${svc.description}<br>
            Latency: <span>${svc.latency_ms != null ? svc.latency_ms+'ms' : '—'}</span> &nbsp;
            Uptime: <span>${svc.uptime_pct != null ? svc.uptime_pct+'%' : '—'}</span><br>
            Last check: <span>${fmt(svc.last_check)}</span>
            ${svc.last_down ? `&nbsp; Last down: <span>${fmt(svc.last_down)}</span>` : ''}
          </div>
          ${svc.error ? `<div class="card-error">${svc.error}</div>` : ''}
          ${canRestart && st !== 'up' ? `<button class="btn-restart" onclick="restart('${name}',this)">Restart</button>` : ''}
        </div>`;
    }

    // Events
    const evList = document.getElementById('event-list');
    if (d.recent_events && d.recent_events.length) {
      evList.innerHTML = [...d.recent_events].reverse().map(ev =>
        `<div class="ev">
          <span class="ev-time">${fmt(ev.time)}</span>
          <span class="ev-svc">${ev.service}</span>
          <span class="ev-msg">${ev.event}</span>
          ${ev.error ? `<span class="ev-err">${ev.error}</span>` : ''}
        </div>`
      ).join('');
    } else {
      evList.innerHTML = '<div id="no-events">No events yet.</div>';
    }
  } catch(e) {
    document.getElementById('last-update').textContent = 'Connection lost — retrying…';
  }
}

refresh();
setInterval(refresh, 10000);
</script>
</body>
</html>"""


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return HTMLResponse(content=DASHBOARD_HTML)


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
