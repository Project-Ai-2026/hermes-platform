from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
import os
import httpx
import time
import logging
from datetime import datetime
from pathlib import Path

load_dotenv(os.path.expanduser("~/.hermes/.env"))

API_KEY = os.getenv("ONEMIN_API_KEY")
MODEL = os.getenv("ONEMIN_MODEL", "gpt-4o-mini")

LOG_DIR = Path.home() / "Documents" / "Ai_Projects" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "proxy.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("hermes-proxy")

app = FastAPI(title="Hermes 1min.ai Proxy")


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = MODEL
    messages: list[Message]


def extract_text(data):
    result_object = (
        data.get("aiRecord", {})
        .get("aiRecordDetail", {})
        .get("resultObject")
    )

    if isinstance(result_object, list) and result_object:
        return "\n".join(str(item) for item in result_object)

    if isinstance(result_object, str) and result_object.strip():
        return result_object

    return str(data)


@app.get("/")
def root():
    return {"status": "Hermes 1min.ai proxy running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "hermes-proxy",
        "model": MODEL,
        "api_key_set": bool(API_KEY),
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "1min.ai",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    if not API_KEY:
        log.error("Missing ONEMIN_API_KEY")
        return {"error": "Missing ONEMIN_API_KEY in ~/.hermes/.env"}

    prompt = "\n".join([f"{m.role}: {m.content}" for m in req.messages])

    payload = {
        "type": "UNIFY_CHAT_WITH_AI",
        "model": MODEL,
        "promptObject": {"prompt": prompt},
    }

    headers = {
        "API-KEY": API_KEY,
        "Content-Type": "application/json",
    }

    start = time.time()
    log.info(f"Forwarding request to 1min.ai (model={MODEL}, messages={len(req.messages)})")

    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            response = await client.post(
                "https://api.1min.ai/api/chat-with-ai",
                json=payload,
                headers=headers,
            )
        except Exception as e:
            log.error(f"1min.ai request failed: {e}")
            return {"error": str(e)}

    elapsed = round(time.time() - start, 2)

    try:
        data = response.json()
    except Exception:
        data = {"status_code": response.status_code, "text": response.text}

    if response.status_code >= 400:
        log.error(f"1min.ai returned {response.status_code} after {elapsed}s")
        return {
            "error": True,
            "status_code": response.status_code,
            "raw_1min_response": data,
        }

    text = extract_text(data)
    log.info(f"Response received in {elapsed}s ({len(text)} chars)")

    return {
        "id": "chatcmpl-1min",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
    }
