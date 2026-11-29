"""OpenAI-compatible chat endpoint, including local Ollama and vLLM."""
import os

import httpx


class ChatJudge:
    def __init__(self, model: str, provider: str, transport=None):
        if provider == "ollama":
            base = os.getenv("OLLAMA_HOST") or "http://localhost:11434"
            base = base.rstrip("/") + "/v1"
            key = None
        elif provider == "openai":
            base = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
            key = os.getenv("OPENAI_API_KEY")
            if not key and httpx.URL(base).host == "api.openai.com":
                raise ValueError("Set OPENAI_API_KEY for the hosted API")
        else:
            raise ValueError("Expected ollama or openai")
        self.model = model
        self.client = httpx.Client(
            base_url=base.rstrip("/") + "/",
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
