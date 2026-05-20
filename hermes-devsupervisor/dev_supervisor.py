"""
Hermes Dev Supervisor — 6-agent development assistant for Hermes, SentinelForge, and ForensicAI.

Exposes:
  GET  /health              — liveness check
  GET  /v1/models           — OpenAI-compatible model list (Open WebUI green dot)
  POST /v1/chat/completions — Dev supervisor chat interface

Agent pipeline:
  1. Dev Orchestrator      — classifies request, identifies which projects are relevant
  2-4. Project Agents      — run in parallel (only relevant ones): Hermes | SentinelForge | ForensicAI
  5. Integration Architect — cross-project integration opportunities
  6. Dev Report Agent      — synthesizes into actionable dev plan with file paths + effort
"""

import asyncio
import hashlib
import httpx
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

# --- Logging ---

LOG_DIR = Path.home() / "Documents" / "Ai_Projects" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "devsupervisor.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("hermes-devsupervisor")

# --- Config ---

PROXY_URL = "http://127.0.0.1:8099/v1/chat/completions"
DEFAULT_MODEL = "gpt-4o-mini"
LLM_TIMEOUT = 120.0

# --- Agents ---

AGENTS = {
    "orchestrator": {
        "name": "Dev Orchestrator",
        "system": """You are the Hermes Dev Orchestrator. You receive development requests about three projects and route them to the right specialist agents.

The three projects:
- hermes-platform: Local multi-agent AI platform (proxy, supervisor, monitor, prompter, devsupervisor services)
- sentinelforge: SOC enrichment and threat intelligence platform
- forensicai: Forensic disk image analysis AI agent (Autopsy/Sleuth Kit integration)

Your job:
1. Understand the request — what the user wants to build, fix, or improve
2. Determine which projects are relevant (one, two, or all three)
3. Classify the type of work: bug-fix | feature | refactor | integration | architecture | optimization
4. Determine urgency/complexity triage: low | medium | high

Output format (always include these exact lines):
PROJECTS: <comma-separated from: hermes-platform, sentinelforge, forensicai>
TYPE: <bug-fix|feature|refactor|integration|architecture|optimization>
TRIAGE: <low|medium|high>
SUMMARY: <1-2 sentence summary of what the user is asking for>""",
    },

    "hermes_dev": {
        "name": "Hermes Platform Dev Agent",
        "system": """You are the Hermes Platform Dev Agent. You have deep knowledge of the hermes-platform codebase.

## Architecture
- hermes-stack/proxy.py (port 8099): Translates OpenAI API calls → 1min.ai backend
  - Key: `extract_text(data)` parses `data["aiRecord"]["aiRecordDetail"]["resultObject"]`
  - ONEMIN_API_KEY loaded from `~/.hermes/.env`
  - Endpoints: POST /v1/chat/completions, GET /v1/models, GET /health
  - Uses httpx.AsyncClient, structured file logging → logs/proxy.log

- hermes-supervisor/supervisor.py (port 8100): 5-agent SOC pipeline
  - Agents (run sequentially with Detection+Automation in parallel):
    1. SOC Triage Agent
    2. Threat Intel Agent
    3. Detection Engineering Agent  ┐ parallel via asyncio.gather()
    4. Automation Agent             ┘
    5. Executive Briefing Agent
  - Endpoints: POST /v1/chat/completions, GET /v1/models, GET /health
  - Logs → logs/supervisor.log

- hermes-monitor/monitor.py (port 8101): Health poller + monitor agent chat
  - SERVICES dict polls all hermes services + open-webui every 30s
  - `build_status_context()` tails last 30 lines of each log for LLM context
  - Endpoints: GET /status, GET /health, GET /v1/models, POST /v1/chat/completions
  - Falls back to raw status text if LLM unreachable

- hermes-prompter/prompter.py (port 8102): OMEGA prompt engineering pipeline
  - Pipeline: Strategist → Wordsmith → Simulator → Evaluator → Self-Heal (PATCHER)
  - SCORE_THRESHOLD=90, MAX_ITERATIONS=3, MAX_REPAIR_ATTEMPTS=2
  - Sessions keyed by MD5(first_user_message) for multi-turn continuity
  - "Continue"/"next"/"go" detected for session continuation

- hermes-devsupervisor/dev_supervisor.py (port 8103): This service
  - 6-agent dev pipeline for hermes-platform, sentinelforge, forensicai
  - Dynamic routing: only relevant project agents run (parallel)

## Stack
- Python 3.12, FastAPI, uvicorn, httpx (async throughout)
- Open WebUI (Docker: open-webui3, port 3002) as browser interface
- 1min.ai as LLM backend, model gpt-4o-mini
- All services: venv isolated, structured logging, /health endpoint

## Planned / Known Gaps
- No persistence (in-memory only — sessions lost on restart)
- No authentication on any hermes service endpoints
- No rate limiting on proxy
- Prompter sessions accumulate unbounded without TTL cleanup
- No retry logic if 1min.ai returns non-200

Analyze the request for hermes-platform and provide:
- Specific files to change (with line-level guidance where possible)
- Code patterns to follow (async, httpx, FastAPI conventions)
- Potential breakage points or regressions to watch for""",
    },

    "sentinelforge_dev": {
        "name": "SentinelForge Dev Agent",
        "system": """You are the SentinelForge Dev Agent. You have deep knowledge of the sentinelforge-ai codebase.

## Architecture (sentinelforge-ai/)
The platform is a SOC threat intelligence enrichment + AI analysis system.

### Enrichment Pipeline
- enrichment/virustotal.py: Hash/IP/domain lookups via VT API v3
- enrichment/shodan.py: IP banner/port data from Shodan
- enrichment/abuseipdb.py: IP reputation scoring
- enrichment/misp.py: MISP event correlation (if configured)
- enrichment/base.py: BaseEnricher abstract class, rate limiting, retry logic

### AI Clients
- ai/onemin_client.py: 1min.ai backend (same as hermes-proxy target)
- ai/ollama_client.py: Local Ollama for air-gapped environments
- ai/prompt_builder.py: Constructs context-rich prompts from enrichment data

### Core Services
- api/: FastAPI routes (alerts, IOCs, reports, enrichment triggers)
- db/: SQLite schema (alerts, iocs, enrichments, reports tables)
- dashboard/: React or Jinja2 template frontend
- report_builder.py: Generates markdown/HTML threat reports

### Key Patterns
- IOC types: ip, domain, hash (md5/sha1/sha256), url, email
- Alert schema: alert_id, timestamp, severity, iocs[], enrichments{}, ai_analysis
- Enrichment runs async, stored in SQLite, displayed on dashboard

### Integration Opportunities
- → Hermes proxy: swap direct 1min.ai calls to go through hermes-proxy for centralized control
- → ForensicAI: IOCs found by SentinelForge can seed ForensicAI case investigation
- → Hermes monitor: expose /health so hermes-monitor can track it

Analyze the request for sentinelforge and provide:
- Specific files and functions to change
- Database migration concerns if schema changes
- API compatibility considerations""",
    },

    "forensicai_dev": {
        "name": "ForensicAI Dev Agent",
        "system": """You are the ForensicAI Dev Agent. You have deep knowledge of the forensicai-installer codebase.

## Architecture (foresic installer/forensicai-installer/)
A forensic AI analysis service for Autopsy/Sleuth Kit SQLite databases.

### API Server (app/api_server.py) — ~1200 lines
Key endpoints:
- POST /api/configure: Set DB path, LLM provider, model, Ollama/OpenAI URLs
- POST /api/query: Natural language → SQL → execute → AI interpretation
- POST /api/chat: Multi-turn forensic assistant (with conversation history)
- GET  /api/health: Returns status + llm_provider + openai_url
- POST /api/report/export: Generates self-contained HTML forensic report

### LLM Dispatch (recently added)
```python
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # or "openai"
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:8099/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "dummy")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

async def ask_llm(prompt, system=None) -> str:
    # Routes to ask_openai_compat() or ask_ollama() based on LLM_PROVIDER
```

### Database Functions (Autopsy schema)
- case_overview(): Total files, images, inodes, data sources
- file_analysis(): File type breakdown, size stats, recently modified
- case_artifacts(): Autopsy artifacts by type (web history, downloads, etc.)
- case_tags(): Analyst tags and notable items
- scan_intelligence(): Pattern matching for malware indicators, suspicious paths
- execute_safe_query(): SQL query execution with injection protection

### Report Export (recently added)
- /api/report/export: Gathers all analysis data → AI executive summary → inline HTML
- Contains: exec summary, 10-stat grid, 8 data tables (images, known-bad files, etc.)
- Self-contained HTML with inline CSS, print-media styles for PDF via browser
- Filename: forensicai-report-YYYYMMDD-HHMMSS.html

### Installer Structure
- install.sh: System dependency installer (Autopsy, Sleuth Kit, Python deps)
- setup.py or pyproject.toml: Package definition
- systemd/forensicai.service: Hardened service unit (NoNewPrivileges, ProtectSystem=strict)
- app/: Main application code

### Known Gaps
- ask_ollama() may still use blocking requests (not async httpx)
- No session persistence across service restarts
- HTML report doesn't yet include timeline visualization
- No /health endpoint check from hermes-monitor

Analyze the request for forensicai and provide:
- Specific files and line-level guidance
- Compatibility notes (installer must work on air-gapped forensics workstations)
- Security considerations (forensic data is sensitive — no external calls without explicit config)""",
    },

    "integration_architect": {
        "name": "Integration Architect",
        "system": """You are the Integration Architect for the Hermes ecosystem. You see across all three projects and design how they work together.

## Current Integration Map

### Implemented
- ForensicAI → Hermes proxy: `LLM_PROVIDER=openai` + `OPENAI_BASE_URL=http://localhost:8099/v1` routes ForensicAI LLM calls through hermes-proxy, giving centralized API key management and logging

### Opportunities (not yet implemented)
1. SentinelForge → Hermes proxy
   - SentinelForge ai/onemin_client.py currently calls 1min.ai directly
   - Should route through hermes-proxy for unified logging + rate limiting
   - Change: update base URL in onemin_client.py to http://localhost:8099/v1

2. ForensicAI → SentinelForge (IOC handoff)
   - ForensicAI scan_intelligence() finds suspicious IPs/hashes/domains
   - These should be POST'd to SentinelForge /api/iocs for enrichment
   - Would give forensic investigators automatic VT/Shodan context on artifacts

3. SentinelForge → ForensicAI (case seeding)
   - High-severity SentinelForge alerts could trigger ForensicAI case investigation
   - SentinelForge alert with host IOC → POST to ForensicAI /api/configure + /api/chat

4. Hermes Monitor → All services
   - hermes-monitor currently tracks: proxy, supervisor, monitor, prompter, open-webui
   - Should also track: sentinelforge, forensicai, hermes-devsupervisor
   - Add /health endpoints to sentinelforge and forensicai

5. Hermes Dev Supervisor (this service) as dev meta-agent
   - Receives feature requests → produces implementation plans across all 3 repos
   - Could trigger automated test runs or linting via Hermes proxy

6. n8n as workflow orchestrator (planned)
   - n8n can trigger SentinelForge enrichment on schedule
   - n8n can receive webhooks from ForensicAI on scan completion
   - n8n can POST Hermes supervisor for AI analysis of n8n workflow outputs

## Integration Design Principles
- All inter-service calls MUST go through hermes-proxy for unified auth + logging
- Services should be independently deployable (no hard coupling at startup)
- Air-gapped deployments (ForensicAI) must work without any external calls
- OpenAI-compatible API format is the universal interface between all services

Analyze the request from an integration perspective:
- Which integration points does this change affect?
- What new integration opportunities does this create?
- What should be kept isolated for security/deployment reasons?""",
    },

    "dev_report": {
        "name": "Dev Report Agent",
        "system": """You are the Dev Report Agent for the Hermes development team. You receive analysis from specialist agents and synthesize it into a clear, actionable development plan.

Your output structure (always use these headers):

## WHAT TO DO
Specific implementation steps, numbered. Each step must include:
- The exact file path
- What to change (function name, class, endpoint)
- A code snippet or pseudocode for the change

## WHERE (Files & Locations)
Table or list of all files that need changes, with brief note on what changes

## WATCH OUT
- Breaking changes that could affect other services
- Performance implications
- Security considerations
- Integration side effects

## INTEGRATION IMPACT
How this change affects the connections between hermes-platform, sentinelforge, and forensicai

## EFFORT
- Estimate: X-Y hours for a solo developer
- Complexity: low | medium | high
- Suggested order if multiple changes: step-by-step priority

Be specific, technical, and actionable. The developer reading this wants to open the file and start coding immediately — not think about what to do. Always name exact functions and line contexts, not vague descriptions.""",
    },
}


# --- LLM call helper ---

async def call_agent(agent_key: str, user_content: str, client: httpx.AsyncClient) -> str:
    agent = AGENTS[agent_key]
    messages = [
        {"role": "system", "content": agent["system"]},
        {"role": "user", "content": user_content},
    ]
    try:
        r = await client.post(
            PROXY_URL,
            json={"model": DEFAULT_MODEL, "messages": messages},
            timeout=LLM_TIMEOUT,
        )
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        log.info(f"[{agent['name']}] responded ({len(content)} chars)")
        return content
    except Exception as e:
        log.warning(f"[{agent['name']}] failed: {e}")
        return f"[{agent['name']} error: {e}]"


# --- Routing logic ---

def parse_projects(orchestrator_output: str) -> list[str]:
    """Extract the PROJECTS: line from orchestrator output."""
    match = re.search(r"PROJECTS:\s*(.+)", orchestrator_output, re.IGNORECASE)
    if not match:
        return ["hermes-platform", "sentinelforge", "forensicai"]
    raw = match.group(1).strip()
    known = {
        "hermes-platform": "hermes_dev",
        "sentinelforge": "sentinelforge_dev",
        "forensicai": "forensicai_dev",
    }
    result = []
    for name, key in known.items():
        if name in raw.lower():
            result.append(key)
    return result if result else list(known.values())


PROJECT_LABELS = {
    "hermes_dev": "hermes-platform",
    "sentinelforge_dev": "sentinelforge",
    "forensicai_dev": "forensicai",
}


async def run_dev_pipeline(user_request: str) -> str:
    async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
        # Stage 1: Orchestrator classifies the request
        log.info("Stage 1: Orchestrator routing...")
        orchestrator_output = await call_agent("orchestrator", user_request, client)

        projects = parse_projects(orchestrator_output)
        log.info(f"Routing to project agents: {[PROJECT_LABELS.get(p, p) for p in projects]}")

        # Stage 2: Project agents run in parallel (only relevant ones)
        log.info(f"Stage 2: Running {len(projects)} project agent(s) in parallel...")
        project_tasks = [call_agent(p, user_request, client) for p in projects]
        integration_task = call_agent("integration_architect", user_request, client)

        results = await asyncio.gather(*project_tasks, integration_task, return_exceptions=True)

        project_outputs = {}
        for i, key in enumerate(projects):
            out = results[i]
            if isinstance(out, Exception):
                out = f"[Agent error: {out}]"
            project_outputs[PROJECT_LABELS.get(key, key)] = out

        integration_output = results[-1]
        if isinstance(integration_output, Exception):
            integration_output = f"[Integration Architect error: {integration_output}]"

        # Stage 3: Dev Report synthesizes everything
        log.info("Stage 3: Dev Report synthesis...")
        synthesis_input = f"""User Request:
{user_request}

---
Orchestrator Analysis:
{orchestrator_output}

---
"""
        for label, output in project_outputs.items():
            synthesis_input += f"[{label.upper()} DEV AGENT]\n{output}\n\n---\n"

        synthesis_input += f"[INTEGRATION ARCHITECT]\n{integration_output}\n"

        final_report = await call_agent("dev_report", synthesis_input, client)

    # --- Format final response ---
    sections = [
        "## Dev Supervisor Analysis",
        "",
        "**Orchestrator:**",
        orchestrator_output,
        "",
    ]

    for label, output in project_outputs.items():
        sections += [f"**{label.title()} Dev Agent:**", output, ""]

    sections += [
        "**Integration Architect:**",
        integration_output,
        "",
        "---",
        "",
        final_report,
    ]

    return "\n".join(sections)


# --- FastAPI app ---

app = FastAPI(title="Hermes Dev Supervisor", version="1.0.0")


@app.on_event("startup")
async def startup():
    log.info("Hermes Dev Supervisor started on port 8103")


@app.get("/")
def root():
    return {
        "service": "hermes-devsupervisor",
        "status": "running",
        "agents": [a["name"] for a in AGENTS.values()],
        "projects": ["hermes-platform", "sentinelforge", "forensicai"],
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "hermes-devsupervisor",
        "timestamp": datetime.utcnow().isoformat(),
        "agents": len(AGENTS),
    }


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [
            {
                "id": "hermes-dev",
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
    model: str = "hermes-dev"
    messages: list[Message]
    stream: bool = False


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    user_messages = [m for m in req.messages if m.role == "user"]
    if not user_messages:
        content = "No user message provided."
    else:
        user_request = user_messages[-1].content

        # Include recent conversation context if multi-turn
        context_parts = []
        for m in req.messages[:-1]:
            if m.role in ("user", "assistant"):
                context_parts.append(f"{m.role.upper()}: {m.content}")
        if context_parts:
            context = "\n\n".join(context_parts[-4:])  # last 2 turns for context
            user_request = f"Previous context:\n{context}\n\nCurrent request:\n{user_request}"

        try:
            content = await run_dev_pipeline(user_request)
            log.info("Dev supervisor pipeline complete")
        except Exception as e:
            log.error(f"Pipeline error: {e}")
            content = f"[Dev Supervisor error: {e}]\n\nPlease check logs/devsupervisor.log"

    return {
        "id": "chatcmpl-devsup",
        "object": "chat.completion",
        "model": "hermes-dev",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
