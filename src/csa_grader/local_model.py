"""Ollama HTTP adapter. Only loopback endpoints and local models are permitted."""

import json
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

MODEL_OPTIONS = {"temperature": 0, "num_ctx": 12288, "num_predict": 3200}


class ModelOutputError(ValueError):
    def __init__(self, message, response):
        super().__init__(message)
        self.response = response


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Local inference must not redirect to another endpoint")


class Ollama:
    def __init__(self, base_url="http://127.0.0.1:11435", timeout=300):
        u = urlsplit(base_url)
        if u.scheme != "http" or u.hostname not in ("127.0.0.1", "localhost", "::1") or u.username or u.password or u.path not in ("", "/") or u.query or u.fragment:
            raise ValueError("Use a plain loopback Ollama URL; remote/cloud endpoints are disabled")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, route, payload=None):
        request = Request(self.base_url + route,
                          data=None if payload is None else json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:500]
            raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Cannot reach local Ollama at {self.base_url}. Run scripts/start_local.sh.") from exc

    def describe(self, model):
        if ":cloud" in model or "/" in model:
            raise ValueError("Select a downloaded local Ollama model, not a cloud model")
        models = self.request("/api/tags").get("models", [])
        found = next((m for m in models if m["name"] == model or m.get("model") == model), None)
        if found is None:
            raise ValueError(f"Local model {model!r} is not downloaded")
        if found.get("remote_host") or found.get("remote_model"):
            raise ValueError("Remote inference models are disabled")
        detail = self.request("/api/show", {"model": model})
        if detail.get("remote_host") or detail.get("remote_model"):
            raise ValueError("Remote inference models are disabled")
        return {"runtime": self.request("/api/version"), "model": found,
                "details": detail.get("details"), "capabilities": detail.get("capabilities"),
                "template": detail.get("template"), "parameters": detail.get("parameters")}

    def grade(self, model, messages, schema, seed=42):
        payload = {"model": model, "messages": messages, "format": schema, "stream": False,
                   "think": False,
                   "keep_alive": "10m", "options": {**MODEL_OPTIONS, "seed": seed}}
        started = time.monotonic()
        for attempt in range(3):
            try:
                response = self.request("/api/chat", payload)
                break
            except RuntimeError as exc:
                if attempt == 2 or not any(s in str(exc) for s in ("HTTP 429", "HTTP 500", "HTTP 503")):
                    raise
                time.sleep(2 ** attempt)
        if response.get("done_reason") == "length":
            raise ModelOutputError("Model output hit the token limit; refusing partial prediction", response)
        if response.get("done") is not True or not response.get("message", {}).get("content"):
            raise ModelOutputError("Model did not complete a structured prediction", response)
        try:
            parsed = json.loads(response["message"]["content"])
        except json.JSONDecodeError as exc:
            raise ModelOutputError("Model returned invalid JSON", response) from exc
        return parsed, response, round(time.monotonic() - started, 3)
