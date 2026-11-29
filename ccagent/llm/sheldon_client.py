"""SHELDON's model client, set up for our model and behind the same gate as the agent's client.

SHELDON reaches Gemini through its OpenAI-compatible backend, pointed at the Gemini API's
OpenAI-compatible endpoint. Left alone that backend would
  - send no thinking setting ("no portable equivalent across proxied models"), so the model
    would run at its own default instead of the agent's thinking level: `_Backend` adds
    reasoning_effort, which the endpoint maps to Gemini 4's thinking_level of the same name;
  - price calls at SHELDON's fallback rate: `configure()` adds our list price;
  - assume OpenAI's token conventions: `_Backend._usage` adds reasoning tokens to output unless
    the totals show they are already inside it, the same never-undercount rule as the agent.
With a Vertex AI project (settings.VERTEX_PROJECT_ENV) the same backend points at Vertex AI's
OpenAI-compatible endpoint in that project instead, signed in with the machine's Google login:
`_VertexBackend` refreshes the hour-long access token before a call when it has expired and
names the model as Vertex does ("google/gemini-4-argon").
None of this edits SHELDON's code.

The real client exists only with --allow-llm and an API key, as for the agent (guard.py).
"""
from __future__ import annotations

import os

import sheldon.core.llm as sllm
from sheldon.core.cache import DiskCache

from ccagent.llm import settings
from ccagent.llm.guard import LLMNotAllowed, key_env, vertex_env
from ccagent.llm.real import rates

MODEL, EFFORT = settings.AGENT_MODEL, settings.AGENT_EFFORT
PROVIDER = "openai"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
VERTEX_MODEL = f"google/{MODEL}"
SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]


def vertex_base_url(project: str) -> str:
    return (f"https://aiplatform.googleapis.com/v1/projects/{project}/locations/"
            f"{settings.VERTEX_LOCATION}/endpoints/openapi")


def configure(vertex: bool = False) -> None:
    inp, out = rates(MODEL, endpoint="vertex" if vertex else "gemini-api")
    sllm.PRICING[MODEL] = sllm.PRICING[VERTEX_MODEL] = (inp * 1e6, out * 1e6)


class SheldonLLM(sllm.LLM):
    """SHELDON's model client; the Gemini specifics live in the backend."""


def reasoning_outside_completion(usage) -> int:
    """Reasoning tokens to add to completion_tokens: all of them unless total_tokens shows
    completion_tokens already includes them."""
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", 0) or 0
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    total = getattr(usage, "total_tokens", None)
    if reasoning and total is not None and total < prompt + completion + reasoning:
        return 0
    return reasoning


class _Backend(sllm.OpenAIBackend):
    def __init__(self, api_key: str | None = None, base_url: str = BASE_URL) -> None:
        super().__init__(base_url, api_key)

    def _params(self, req, schema):
        params = super()._params(req, schema)
        params["reasoning_effort"] = EFFORT
        return params

    @staticmethod
    def _usage(resp):
        usage = sllm.OpenAIBackend._usage(resp)
        extra = reasoning_outside_completion(getattr(resp, "usage", None))
        if extra:
            usage.output_tokens += extra
            usage.cost_usd = sllm.estimate_cost(getattr(resp, "model", "") or MODEL, usage)
        return usage


class _VertexBackend(_Backend):
    """Vertex AI's OpenAI-compatible endpoint, with the Google login's access token as the key."""

    def __init__(self, project: str, credentials=None) -> None:
        if credentials is None:
            import google.auth  # only a real run loads Google's auth library

            credentials, _ = google.auth.default(scopes=SCOPES)
        self.credentials = credentials
        super().__init__(self._token(), vertex_base_url(project))

    def _token(self) -> str:
        if not self.credentials.valid:
            from google.auth.transport.requests import Request

            self.credentials.refresh(Request())
        return self.credentials.token

    def _params(self, req, schema):
        params = super()._params(req, schema)
        params["model"] = VERTEX_MODEL
        return params

    async def call(self, req, schema):
        self.client.api_key = self._token()  # the token lasts an hour; runs can be longer
        return await super().call(req, schema)


class SheldonFake(sllm.FakeLLM, SheldonLLM):
    """SHELDON's scripted offline model, with our request settings (so tests see them)."""


def make_llm(kind: str, allow_llm: bool = False, env=None, cache_path=None, key: str = "1",
             **fake_kwargs) -> sllm.LLM:
    """'fake' -> SHELDON's scripted offline model. 'real' -> needs the flag and the key."""
    configure(vertex=kind == "real" and bool((os.environ if env is None else env).get(
        vertex_env(key))))
    common = dict(model=MODEL, effort=EFFORT, max_tokens=settings.MAX_TOKENS, thinking=True,
                  provider=PROVIDER)
    if kind == "fake":
        return SheldonFake(**common, **fake_kwargs)
    if kind != "real":
        raise ValueError("kind must be 'fake' or 'real'")
    env = os.environ if env is None else env
    if not allow_llm:
        raise LLMNotAllowed("real model calls need the --allow-llm flag")
    name, project_name = key_env(key), vertex_env(key)
    project, api_key = env.get(project_name), env.get(name)
    if not (project or api_key):
        raise LLMNotAllowed(f"real model calls need {project_name} or {name} to be set")
    if project:
        backend = _VertexBackend(project)
        llm = SheldonLLM(**common, base_url=vertex_base_url(project),
                         cache=DiskCache(cache_path, enabled=True))
    else:
        backend = _Backend(api_key)
        llm = SheldonLLM(**common, api_key=api_key, base_url=BASE_URL,
                         cache=DiskCache(cache_path, enabled=True))
    llm._backend_impl = backend
    return llm
