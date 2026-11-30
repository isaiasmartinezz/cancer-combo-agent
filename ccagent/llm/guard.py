"""The gate that keeps real LLM calls off until someone explicitly turns them on.

Real calls need BOTH the --allow-llm flag and a credential in the environment: an API key, or a
Vertex AI project (used with the machine's Google login). The default everywhere is the offline
fake client. --key picks which slot (settings.KEYS): its environment variables and its own spend
log and cap.
"""
import argparse
import os
from collections.abc import Mapping

from ccagent.llm import settings
from ccagent.llm.client import LLMClient
from ccagent.llm.fake import FakeLLMClient

API_KEY_ENV = settings.KEYS["1"][0]


def key_env(key: str = "1") -> str:
    """The environment variable that holds API key `key`."""
    if key not in settings.KEYS:
        raise ValueError(f"unknown key {key!r}; choose one of {sorted(settings.KEYS)}")
    return settings.KEYS[key][0]


def vertex_env(key: str = "1") -> str:
    key_env(key)
    return settings.VERTEX_PROJECT_ENV[key]


def uses_vertex(key: str = "1", env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return bool(env.get(vertex_env(key)))


def spend_log(key: str = "1") -> str:
    key_env(key)
    return settings.KEYS[key][1]


class LLMNotAllowed(RuntimeError):
    """A real model call was requested without the explicit opt-in."""


def add_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--allow-llm",
        action="store_true",
        help="permit real (billed) model calls; without it only the offline fake is used",
    )
    parser.add_argument(
        "--key", choices=sorted(settings.KEYS), default="1",
        help="which API key to use; each key has its own spend log and cap",
    )


def _build_real_client(api_key: str | None, run_id: str = "", key: str = "1",
                       max_run_usd: float | None = None,
                       vertex_project: str | None = None, tier: str = "standard",
                       budget_usd: float | None = None) -> LLMClient:
    # Kept separate so tests can prove the gate without building a client.
    from ccagent.llm.real import RealClient, SpendLedger

    ledger = SpendLedger(spend_log(key)) if budget_usd is None else \
        SpendLedger(spend_log(key), budget_usd=budget_usd)
    return RealClient(api_key, run_id=run_id, ledger=ledger,
                      max_run_usd=max_run_usd, vertex_project=vertex_project, tier=tier)


def get_client(
    mode: str = "fake",
    allow_llm: bool = False,
    env: Mapping[str, str] | None = None,
    run_id: str = "",
    key: str = "1",
    max_run_usd: float | None = None,
    tier: str = "standard",
    budget_usd: float | None = None,
) -> LLMClient:
    """Return the fake client by default; the real one only if explicitly allowed."""
    if mode == "fake":
        return FakeLLMClient()
    if mode != "real":
        raise ValueError(f"unknown client mode: {mode!r}")
    if not allow_llm:
        raise LLMNotAllowed("real model calls need the --allow-llm flag")
    env = os.environ if env is None else env
    name, project_name = key_env(key), vertex_env(key)
    project = env.get(project_name, "")
    if project:  # Vertex AI, signed in with the machine's Google login
        return _build_real_client(None, run_id, key, max_run_usd, vertex_project=project,
                                  tier=tier, budget_usd=budget_usd)
    api_key = env.get(name, "")
    if not api_key:
        raise LLMNotAllowed(f"real model calls need {project_name} or {name} to be set")
    return _build_real_client(api_key, run_id, key, max_run_usd, tier=tier,
                              budget_usd=budget_usd)
