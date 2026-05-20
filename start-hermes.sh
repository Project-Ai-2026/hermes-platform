#!/bin/bash
# Hermes Platform — start all services in background with logging
# Usage: ./start-hermes.sh
# Stop all: pkill -f "uvicorn (proxy|supervisor|monitor)"

BASE="$HOME/Documents/Ai_Projects"
LOG="$BASE/logs"
mkdir -p "$LOG"

start_service() {
    local name=$1
    local dir=$2
    local module=$3
    local port=$4

    if lsof -ti tcp:"$port" > /dev/null 2>&1; then
        echo "[$name] already running on port $port — skipping"
        return
    fi

    echo "[$name] starting on port $port..."
    (
        cd "$BASE/$dir"
        source venv/bin/activate
        uvicorn "$module":app \
            --host 0.0.0.0 \
            --port "$port" \
            --log-level info \
            >> "$LOG/$name.log" 2>&1
    ) &
    disown
    sleep 1

    if lsof -ti tcp:"$port" > /dev/null 2>&1; then
        echo "[$name] ✅ up on port $port"
    else
        echo "[$name] ❌ failed to start — check $LOG/$name.log"
    fi
}

echo "=============================="
echo "  Starting Hermes Platform"
echo "=============================="

start_service "proxy"      "hermes-stack"      "proxy"      8099
start_service "supervisor" "hermes-supervisor" "supervisor" 8100
start_service "monitor"    "hermes-monitor"    "monitor"    8101
start_service "prompter"      "hermes-prompter"      "prompter"      8102
start_service "devsupervisor" "hermes-devsupervisor" "dev_supervisor" 8103

echo ""
echo "Services:"
echo "  Proxy:          http://127.0.0.1:8099"
echo "  Supervisor:     http://127.0.0.1:8100"
echo "  Monitor:        http://127.0.0.1:8101"
echo "  Prompter:       http://127.0.0.1:8102"
echo "  Dev Supervisor: http://127.0.0.1:8103"
echo "  Open WebUI:     http://localhost:3002"
echo ""
echo "Status:  curl http://127.0.0.1:8101/status | python3 -m json.tool"
echo "Logs:    tail -f $LOG/monitor.log"
echo "Stop:    pkill -f 'uvicorn (proxy|supervisor|monitor|prompter|dev_supervisor)'"
