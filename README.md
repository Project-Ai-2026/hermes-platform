# Hermes Platform

A local multi-agent SOC (Security Operations Center) platform built on FastAPI, powered by GPT-4o-mini via 1min.ai, with an Open WebUI browser interface and real-time health monitoring.

---

## Architecture

```
Browser
   ↓
Open WebUI  (port 3002 — Docker)
   ↓
Hermes Supervisor  (port 8100)  ◄──── Hermes Monitor  (port 8101)
   ↓                                         ↑
SOC Agent Pipeline                    polls /health every 30s
   ↓
1min.ai Proxy  (port 8099)
   ↓
GPT-4o-mini via 1min.ai
```

### Services

| Service | Port | File | Purpose |
|---|---|---|---|
| `hermes-proxy` | 8099 | `hermes-stack/proxy.py` | OpenAI-compatible proxy → 1min.ai |
| `hermes-supervisor` | 8100 | `hermes-supervisor/supervisor.py` | 5-agent SOC orchestration pipeline |
| `hermes-monitor` | 8101 | `hermes-monitor/monitor.py` | Health poller + monitor agent |
| Open WebUI | 3002 | Docker (`open-webui3`) | Browser chat interface |

---

## Agent Pipeline

Each user request passes through five specialized agents. Detection Engineering and Automation run in parallel after Threat Intel completes.

```
SOC Supervisor Agent
        ↓
Threat Intel Agent
        ↓
Detection Engineering ──┐  (parallel)
Automation Agent ───────┘
        ↓
Report Writer Agent
```

| Agent | Role |
|---|---|
| SOC Supervisor | Triages the request and routes to specialist agents |
| Threat Intel | Analyzes IOCs, adversary behavior, and risk context |
| Detection Engineering | Recommends detections, Sigma-style logic, telemetry |
| Automation | Suggests n8n, SentinelForge, API, and filesystem actions |
| Report Writer | Produces analyst action plan and executive summary |

---

## Quick Start

### 1. Prerequisites

- Python 3.12+
- Docker (for Open WebUI)
- A [1min.ai](https://1min.ai) API key

### 2. Environment

Create `~/.hermes/.env`:

```env
ONEMIN_API_KEY=your_key_here
ONEMIN_MODEL=gpt-4o-mini
```

### 3. Set up virtual environments

Each service has its own venv. For the proxy and supervisor, create venvs and install dependencies:

```bash
# Proxy
cd hermes-stack && python3 -m venv venv && source venv/bin/activate
pip install fastapi uvicorn httpx python-dotenv

# Supervisor
cd ../hermes-supervisor && python3 -m venv venv && source venv/bin/activate
pip install fastapi uvicorn httpx

# Monitor (has a setup script)
cd ../hermes-monitor && bash setup.sh
```

### 4. Start Open WebUI

```bash
docker run -d \
  --name open-webui3 \
  -p 3002:8080 \
  --add-host=host.docker.internal:host-gateway \
  -v open-webui:/app/backend/data \
  --restart always \
  ghcr.io/open-webui/open-webui:main
```

### 5. Start all Hermes services

```bash
bash start-hermes.sh
```

Services start in background and log to `logs/`.

### 6. Configure Open WebUI connections

In Open WebUI → **Admin Panel → Settings → Connections**, add:

| Name | API Base URL | API Key |
|---|---|---|
| Hermes Proxy | `http://host.docker.internal:8099/v1` | `dummy` |
| Hermes Supervisor | `http://host.docker.internal:8100/v1` | `dummy` |
| Hermes Monitor | `http://host.docker.internal:8101/v1` | `dummy` |

Each connection shows a **green dot** when its service is running, **red** when down.

---

## Monitor Agent

The monitor service (`hermes-monitor`) polls all services every 30 seconds and exposes a chat endpoint. Select **hermes-monitor** as the model in Open WebUI and ask it anything about the platform:

- *"What is the current platform status?"*
- *"Is anything down?"*
- *"What errors happened in the last hour?"*
- *"How do I restart the supervisor?"*

The monitor agent reads live status data and recent log output before calling the LLM. If the LLM is unreachable, it returns raw status text directly so you always get an answer.

### Status API

```bash
curl http://127.0.0.1:8101/status | python3 -m json.tool
```

---

## Health Endpoints

```bash
curl http://127.0.0.1:8099/health   # proxy
curl http://127.0.0.1:8100/health   # supervisor
curl http://127.0.0.1:8101/health   # monitor
```

---

## Logs

All services write to `logs/` in the project root:

```
logs/
├── proxy.log
├── supervisor.log
└── monitor.log
```

```bash
tail -f logs/monitor.log
```

---

## Stop All Services

```bash
pkill -f 'uvicorn (proxy|supervisor|monitor)'
```

---

## Planned Integrations

- VirusTotal — real IOC reputation lookups
- Shodan — host/port intelligence
- WHOIS — domain attribution
- URLHaus — malicious URL database
- MISP — threat intelligence sharing
- Sigma rule generation
- YARA rule generation
- ELK / Zeek tooling
- n8n workflow automation
- SentinelForge integration
- Vector memory / RAG for persistent context
- Coding agents with approval workflows
- SSE streaming for faster perceived response times

---

## Project Structure

```
hermes-platform/
├── hermes-stack/
│   └── proxy.py              # 1min.ai OpenAI-compatible proxy
├── hermes-supervisor/
│   └── supervisor.py         # Multi-agent SOC pipeline
├── hermes-monitor/
│   ├── monitor.py            # Health poller + monitor agent
│   ├── requirements.txt
│   └── setup.sh              # One-time venv setup
├── logs/                     # Runtime logs (gitignored)
├── start-hermes.sh           # Launch all services
├── hermes_multiagent_build_log.txt  # Full session build log
└── .gitignore
```
