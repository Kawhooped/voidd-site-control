import os
import json
import time
import urllib.request
import urllib.error
from typing import Any, Callable, Dict, List, Optional

CLAUDE_API_URL = "https://api.anthropic.com/v1/messages"


def _headers(api_key: str) -> Dict[str, str]:
    return {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }


def claude_chat(prompt: str, model: str = "claude-sonnet-4-6", max_tokens: int = 1024,
                system_prompt: str = "", api_key: Optional[str] = None) -> str:
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is required")

    body: Dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system_prompt:
        body["system"] = system_prompt

    data = json.dumps(body).encode()
    req = urllib.request.Request(CLAUDE_API_URL, data=data, headers=_headers(api_key), method="POST")

    with urllib.request.urlopen(req) as res:
        result = json.loads(res.read().decode())
    return result["content"][0]["text"]


def claude_with_tools(prompt: str, tools: List[Dict], model: str = "claude-sonnet-4-6",
                      max_tokens: int = 2048, api_key: Optional[str] = None) -> Dict:
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is required")

    body = {
        "model": model,
        "max_tokens": max_tokens,
        "tools": tools,
        "messages": [{"role": "user", "content": prompt}],
    }

    data = json.dumps(body).encode()
    req = urllib.request.Request(CLAUDE_API_URL, data=data, headers=_headers(api_key), method="POST")

    with urllib.request.urlopen(req) as res:
        return json.loads(res.read().decode())


def retry_with_backoff(fn: Callable, max_retries: int = 4, base_delay: float = 0.5) -> Any:
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == max_retries:
                raise
            time.sleep(base_delay * (2 ** attempt))


class Conversation:
    def __init__(self, model: str = "claude-sonnet-4-6", max_tokens: int = 1024,
                 api_key: Optional[str] = None):
        self.model = model
        self.max_tokens = max_tokens
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.messages: List[Dict] = []

    def add(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

    def history(self) -> List[Dict]:
        return list(self.messages)

    def send(self, user_message: str) -> str:
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY is required")
        self.messages.append({"role": "user", "content": user_message})

        body = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self.messages,
        }

        data = json.dumps(body).encode()
        req = urllib.request.Request(
            CLAUDE_API_URL, data=data, headers=_headers(self.api_key), method="POST"
        )

        with urllib.request.urlopen(req) as res:
            result = json.loads(res.read().decode())

        reply = result["content"][0]["text"]
        self.messages.append({"role": "assistant", "content": reply})
        return reply
