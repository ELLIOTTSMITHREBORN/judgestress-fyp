"""OpenAI-compatible chat endpoint, including local Ollama and vLLM."""
import os

import httpx

HOSTED_OPENAI = "https://api.openai.com/v1"


def default_endpoint(provider: str) -> str:
    if provider == "ollama":
        base = os.getenv("OLLAMA_HOST") or "http://localhost:11434"
        return base.rstrip("/") + "/v1"
    if provider == "openai":
        return (os.getenv("OPENAI_BASE_URL") or HOSTED_OPENAI).rstrip("/")
    raise ValueError("Expected ollama or openai")


class ChatJudge:
    def __init__(self, model: str, provider: str, transport=None, base_url=None, api_key=None):
        default = default_endpoint(provider)
        base = (base_url or default).rstrip("/")
        url = httpx.URL(base)
        if url.scheme not in ("http", "https") or not url.host:
            raise ValueError("The endpoint must be an http(s) URL")
        if url.userinfo or url.query:
            raise ValueError("Put credentials in the API key, not in the endpoint URL")
        key = api_key or None
        # The key in the environment belongs to the environment's endpoint only.
        if provider == "openai" and not key and base == default:
            key = os.getenv("OPENAI_API_KEY")
        if provider == "openai" and not key and url.host == "api.openai.com":
            raise ValueError("Set OPENAI_API_KEY for the hosted API")
        self.model = model
        self.endpoint = base
        self.client = httpx.Client(
            base_url=base + "/",
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=90, transport=transport,
        )

    def __call__(self, messages):
        response = self.client.post("chat/completions", json={
            "model": self.model, "messages": messages, "temperature": 0, "stream": False,
        })
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def close(self):
        self.client.close()
