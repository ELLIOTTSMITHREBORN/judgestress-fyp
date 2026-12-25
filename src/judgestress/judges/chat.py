"""Judge adapters for Ollama's native API and OpenAI-compatible endpoints."""
import os

import httpx

HOSTED_OPENAI = "https://api.openai.com/v1"
# Ollama defaults to 2048 context and silently truncates long 2-turn prompts; pin 8192 and check eval count
OLLAMA_OPTIONS = dict(temperature=0, seed=42, num_ctx=8192, num_predict=16)


class ContextOverflow(ValueError):
    """Raised when prompt_eval_count fills num_ctx - num_predict."""


def default_endpoint(provider: str) -> str:
    if provider == "ollama":
        return normalise_endpoint(provider, os.getenv("OLLAMA_HOST") or "http://localhost:11434")
    if provider == "openai":
        return (os.getenv("OPENAI_BASE_URL") or HOSTED_OPENAI).rstrip("/")
    raise ValueError("Expected ollama or openai")


def normalise_endpoint(provider: str, url: str) -> str:
    base = url.strip().rstrip("/")
    return base.removesuffix("/v1") if provider == "ollama" else base


def ollama_status(base_url: str, transport=None) -> dict:
    with httpx.Client(base_url=base_url, timeout=10, transport=transport) as client:
        version = client.get("/api/version").raise_for_status().json()["version"]
        models = client.get("/api/tags").raise_for_status().json()["models"]
    return dict(
        version=version,
        models=[
            dict(
                model=m["name"],
                digest=m.get("digest"),
                parameters=(m.get("details") or {}).get("parameter_size"),
                quantization=(m.get("details") or {}).get("quantization_level"),
                format=(m.get("details") or {}).get("format"),
            )
            for m in models
        ],
    )


class ChatJudge:
    def __init__(self, model: str, provider: str, transport=None, base_url=None, api_key=None, options=None):
        default = default_endpoint(provider)
        base = normalise_endpoint(provider, base_url or default)
        url = httpx.URL(base)
        if url.scheme not in ("http", "https") or not url.host:
            raise ValueError("The endpoint must be an http(s) URL")
        if url.userinfo or url.query:
            raise ValueError("Put credentials in the API key, not in the endpoint URL")
        key = api_key or None
        # only attach OPENAI_API_KEY from env if base_url wasn't changed to some other server
        if provider == "openai" and not key and base == default:
            key = os.getenv("OPENAI_API_KEY")
        if provider == "openai" and not key and url.host == "api.openai.com":
            raise ValueError("Set OPENAI_API_KEY for the hosted API")
        self.model = model
        self.provider = provider
        self.endpoint = base
        self.options = {**OLLAMA_OPTIONS, **(options or {})} if provider == "ollama" else dict(temperature=0)
        self.transport = transport
        self.client = httpx.Client(
            base_url=base + "/",
            headers={"Authorization": f"Bearer {key}"} if key else {},
            # first call to a cold local model can be slow while weights load
            timeout=httpx.Timeout(300, connect=10),
            transport=transport,
        )

    def __call__(self, messages):
        body = {"model": self.model, "messages": messages, "stream": False}
        if self.provider == "ollama":
            response = self.client.post("api/chat", json={**body, "options": self.options})
            response.raise_for_status()
            result = response.json()
            if result.get("prompt_eval_count", 0) >= self.options["num_ctx"] - self.options["num_predict"]:
                raise ContextOverflow("Prompt does not fit the context length")
            return result["message"]["content"]
        response = self.client.post("chat/completions", json={**body, **self.options})
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def describe(self) -> dict:
        info = dict(provider=self.provider, model=self.model, endpoint=self.endpoint, options=self.options)
        if self.provider == "ollama":
            status = ollama_status(self.endpoint, self.transport)
            info["server_version"] = status["version"]
            wanted = self.model if ":" in self.model else self.model + ":latest"
            build = next((m for m in status["models"] if m["model"] == wanted), None)
            if build is None:
                raise ValueError(f"{self.model} is not installed. Run: ollama pull {self.model}")
            info.update(build, model=self.model)
        return info

    def close(self):
        self.client.close()
