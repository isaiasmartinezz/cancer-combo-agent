"""The language model used inside the agent, fixed once for every run so runs are comparable.

Chosen 2026-11-28 (Isaias): Gemini 4 Hydrogen, thinking level medium, for every arm and SHELDON,
called through Vertex AI so the Google Cloud education credit pays. It replaces Gemini 4 Argon
(Nov 27), which costs $4 / $20 per million tokens on Vertex, and Claude Sonnet 5.5 (Nov 26); no
real run had been made with either. If the model is ever changed again, every earlier result
must be rerun (see docs/decision_log.md).
"""
AGENT_PROVIDER = "gemini"
AGENT_MODEL: str | None = "gemini-4-hydrogen"
AGENT_EFFORT = "medium"  # Gemini thinking_level (Hydrogen's default is high); same level as before
MAX_TOKENS = 16000
# Hard cap per key on the summed cost of its real calls, across all runs. Each key holds $50;
# $48 leaves room for billing rounding and an estimate that runs high (decision log, Nov 27).
BUDGET_USD = 48.0

# One environment variable, spend log and $BUDGET_USD cap per API key (decision log, Nov 27).
# Key 1 is the original; key 2 keeps its own log, so each key's cap is checked separately.
KEYS = {"1": ("LLM_API_KEY", "runs/llm_spend.jsonl"),
        "2": ("LLM_API_KEY_2", "runs/llm_spend_key2.jsonl")}
SPEND_LOG = KEYS["1"][1]
# Vertex AI instead of an API key (decision log, Nov 28): if this variable is set for a key slot,
# that slot calls Gemini through Vertex AI in the named Google Cloud project, signed in with the
# machine's Google application-default login, so Google Cloud credits pay for it. Same model,
# same request; only the endpoint and the sign-in differ.
VERTEX_PROJECT_ENV = {"1": "LLM_VERTEX_PROJECT", "2": "LLM_VERTEX_PROJECT_2"}
VERTEX_LOCATION = "global"  # Argon's Vertex SKUs are on the global endpoint

# USD per token: (input, output). Thinking is billed as output. Cached input is charged at the
# full input rate (real.py says why). Prices depend on the endpoint.
# Gemini API (AI Studio key), paid tier, Standard, as listed on 2026-11-27:
PRICES = {
    "gemini-4-argon": (2e-6, 10e-6),
    "gemini-4-hydrogen": (1.5e-6, 7.5e-6),
}
# Vertex AI, global endpoint, Online predictions, from Google's Cloud Billing catalog on
# 2026-11-28 (service C7E2-9256-1C43; Argon SKUs 3BAE-62B7-C9B9 / 1E84-F91D-8B95):
VERTEX_PRICES = {
    "gemini-4-argon": (4e-6, 20e-6),
    "gemini-4-hydrogen": (1.5e-6, 7.5e-6),
}
# Vertex AI Flex tier (same model, lower priority), same catalog: half the Online price.
VERTEX_FLEX_PRICES = {
    "gemini-4-hydrogen": (0.75e-6, 3.75e-6),
}
FLEX_WAIT_S = 180  # a Flex call not answered in this time is sent again on standard
# Scheduled price changes: (first day, new (input, output)). Argon doubles on 2026-12-01.
PRICE_CHANGES = {
    "gemini-4-argon": [("2026-12-01", (4e-6, 20e-6))],
}
# An answer from a model not listed above is priced at the highest listed Gemini 4 rate after
# the December change ($4 / $20 per million tokens), so spend is never undercounted.
UNKNOWN_PRICE = (4e-6, 20e-6)
