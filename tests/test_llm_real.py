"""The real client, tested against a stand-in for the provider SDK: no network, no key."""
import json
import sys
from datetime import date
from types import SimpleNamespace

import pytest

from ccagent.llm import settings
from ccagent.llm.real import BudgetExceeded, RealClient, SpendLedger, billed_output, price, rates
from ccagent.steps import SCHEMAS

ARGON = "gemini-4-argon"


def usage(inp=1000, out=200, thought=300, cached=0, total=None):
    return SimpleNamespace(total_input_tokens=inp, total_output_tokens=out,
                           total_thought_tokens=thought, total_cached_tokens=cached,
                           total_tool_use_tokens=0,
                           total_tokens=inp + out + thought if total is None else total)


class StubSDK:
    """Records each request and answers with a canned interaction."""

    def __init__(self, text='{"picks": []}', model=ARGON, status="completed", use=None,
                 errors=None, fail_first=0, fail_code=503, fail_message="busy"):
        self.requests, self.fail_first, self.fail_code = [], fail_first, fail_code
        self.fail_message = fail_message
        self.response = SimpleNamespace(model=model, status=status, output_text=text,
                                        usage=use or usage(), errors=errors or [])
        self.interactions = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if self.fail_first:
            self.fail_first -= 1
            raise type("APIStatusError", (Exception,), {"status_code": self.fail_code})(
                self.fail_message)
        return self.response


def client(tmp_path, sdk=None, budget=48.0, model=ARGON):
    return RealClient("key", model=model, effort="medium", pause=0,
                      ledger=SpendLedger(tmp_path / "spend.jsonl", budget), sdk=sdk or StubSDK())


def test_request_shape(tmp_path):
    sdk = StubSDK()
    client(tmp_path, sdk).complete("SYSTEM", "PROMPT", SCHEMAS["select"])
    (req,) = sdk.requests
    assert req["model"] == ARGON and req["store"] is False
    assert req["system_instruction"] == "SYSTEM" and req["input"] == "PROMPT"
    assert req["generation_config"] == {"thinking_level": "medium",
                                        "max_output_tokens": settings.MAX_TOKENS}
    assert req["response_format"] == {"type": "text", "mime_type": "application/json",
                                      "schema": SCHEMAS["select"]}
    assert "temperature" not in json.dumps(req)


def test_answer_text_tokens_and_cost_with_thoughts_counted_once(tmp_path):
    r = client(tmp_path).complete("s", "p")
    assert r.text == '{"picks": []}' and r.model == ARGON
    in_rate, out_rate = rates(ARGON)
    assert r.output_tokens == 500  # 200 output + 300 thought, reported separately
    assert r.cost_usd == pytest.approx(1000 * in_rate + 500 * out_rate)


def test_thoughts_inside_output_are_not_charged_twice():
    u = {"total_input_tokens": 1000, "total_output_tokens": 500, "total_thought_tokens": 300,
         "total_tokens": 1500}  # 1000 + 500: output already holds the 300 thoughts
    assert billed_output(u) == 500
    assert billed_output({**u, "total_tokens": None}) == 800  # unknown: charge both


def test_cached_input_gets_no_discount_so_spend_is_never_undercounted():
    u = {"total_input_tokens": 10_000, "total_cached_tokens": 8_000, "total_output_tokens": 0}
    assert price(ARGON, u, date(2026, 11, 28)) == pytest.approx(10_000 * 2e-6)


def test_price_doubles_on_december_first():
    assert rates(ARGON, date(2026, 11, 30)) == (2e-6, 10e-6)
    assert rates(ARGON, date(2026, 12, 1)) == (4e-6, 20e-6)


@pytest.mark.parametrize("status", ["incomplete", "failed", "budget_exceeded", "cancelled",
                                    "requires_continuation"])
def test_any_unfinished_status_returns_no_text_so_the_step_retries(tmp_path, status):
    r = client(tmp_path, StubSDK(status=status, text='{"partial"')).complete("s", "p")
    assert r.text == "" and r.stop_reason.startswith(status)


def test_errors_are_logged_with_the_status(tmp_path):
    err = SimpleNamespace(message="blocked by safety settings")
    r = client(tmp_path, StubSDK(status="failed", errors=[err])).complete("s", "p")
    assert r.stop_reason == "failed: blocked by safety settings"
    entry = json.loads((tmp_path / "spend.jsonl").read_text())
    assert entry["errors"] == ["blocked by safety settings"] and entry["status"] == "failed"


def test_transient_errors_are_retried_and_others_raised(tmp_path):
    sdk = StubSDK(fail_first=2)
    assert client(tmp_path, sdk).complete("s", "p").text
    assert len(sdk.requests) == 3
    bad = StubSDK(fail_first=1, fail_code=400)
    with pytest.raises(Exception, match="busy"):
        client(tmp_path, bad).complete("s", "p")
    assert len(bad.requests) == 1


def test_unknown_served_model_is_priced_conservatively(tmp_path):
    r = client(tmp_path, StubSDK(model="gemini-future", use=usage(1000, 0, 0))).complete("s", "p")
    assert r.cost_usd == pytest.approx(1000 * settings.UNKNOWN_PRICE[0])
    entry = json.loads((tmp_path / "spend.jsonl").read_text())
    assert entry["model_requested"] == ARGON and entry["model_served"] == "gemini-future"
    assert entry["total_thought_tokens"] == 0  # raw usage is logged for exact recomputation


def test_every_call_is_logged_and_the_budget_stops_further_calls(tmp_path):
    in_rate = rates(ARGON)[0]
    expensive = StubSDK(use=usage(1_000_000, 0, 0))
    c = client(tmp_path, expensive, budget=2.5 * in_rate * 1_000_000)
    for _ in range(3):
        c.complete("s", "p")
    with pytest.raises(BudgetExceeded):
        c.complete("s", "p")
    assert len(expensive.requests) == 3  # the refused call never reached the API


def test_ledger_sums_across_clients_and_runs(tmp_path):
    for _ in range(2):
        client(tmp_path, StubSDK(use=usage(500_000, 0, 0))).complete("s", "p")
    assert SpendLedger(tmp_path / "spend.jsonl").total() == pytest.approx(
        2 * 500_000 * rates(ARGON)[0])


def test_no_model_chosen_means_no_client():
    with pytest.raises(ValueError, match="no agent model chosen"):
        RealClient("key", model=None, sdk=StubSDK())
    assert settings.AGENT_MODEL == "gemini-4-hydrogen"
    assert settings.AGENT_MODEL in settings.PRICES
    assert settings.AGENT_MODEL in settings.VERTEX_PRICES


def test_building_the_real_client_with_a_stub_does_not_load_the_sdk(tmp_path):
    client(tmp_path)
    assert "google.genai" not in sys.modules


def test_schemas_are_strict_objects():
    for schema in SCHEMAS.values():
        item = next(iter(schema["properties"].values()))["items"]
        assert schema["additionalProperties"] is False and item["additionalProperties"] is False
        assert set(item["required"]) == set(item["properties"])


def test_one_run_is_stopped_at_its_own_cap_without_touching_others(tmp_path):
    led = SpendLedger(tmp_path / "spend.jsonl", 48.0)
    per_call = 1_000_000 * rates(ARGON)[0]
    sdk = StubSDK(use=usage(1_000_000, 0, 0))
    run = RealClient("k", ledger=led, sdk=sdk, pause=0, run_id="seed0",
                     max_run_usd=1.5 * per_call)
    run.complete("s", "p")
    run.complete("s", "p")  # cost so far 1x < cap, so this call goes ahead
    with pytest.raises(BudgetExceeded, match="seed0"):
        run.complete("s", "p")
    other = RealClient("k", ledger=led, sdk=sdk, pause=0, run_id="seed1",
                       max_run_usd=1.5 * per_call)
    other.complete("s", "p")  # another run's cap is its own
    assert len(sdk.requests) == 3


def test_a_quota_of_zero_fails_at_once_instead_of_retrying(tmp_path):
    msg = "Rate limit exceeded for model gemini-4-argon (limit: 0 input tokens per minute)"
    sdk = StubSDK(fail_first=5, fail_code=429, fail_message=msg)
    with pytest.raises(Exception, match="limit: 0"):
        client(tmp_path, sdk).complete("s", "p")
    assert len(sdk.requests) == 1
    sdk = StubSDK(fail_first=1, fail_code=429, fail_message="Rate limit exceeded")
    assert client(tmp_path, sdk).complete("s", "p").text  # an ordinary rate limit is retried
    assert len(sdk.requests) == 2


def test_vertex_mode_builds_a_vertex_client_on_the_global_endpoint(monkeypatch):
    import types

    made = []
    fake = types.ModuleType("google.genai")
    fake.Client = lambda **kw: made.append(kw) or StubSDK()
    pkg = types.ModuleType("google")
    pkg.genai = fake
    monkeypatch.setitem(sys.modules, "google", pkg)
    monkeypatch.setitem(sys.modules, "google.genai", fake)
    from ccagent.llm.real import make_sdk

    make_sdk(vertex_project="cs224-test")
    make_sdk(api_key="k")
    assert made[0]["vertexai"] is True and made[0]["project"] == "cs224-test"
    assert made[0]["location"] == "global" and "api_key" not in made[0]
    assert made[1]["api_key"] == "k" and "vertexai" not in made[1]
    assert made[0]["http_options"]["retry_options"] == {"attempts": 1}


def test_the_endpoint_is_logged_with_every_call(tmp_path):
    c = RealClient(None, ledger=SpendLedger(tmp_path / "s.jsonl"), sdk=StubSDK(), pause=0,
                   vertex_project="cs224-test")
    c.complete("s", "p")
    assert json.loads((tmp_path / "s.jsonl").read_text())["endpoint"] == "vertex:cs224-test"


def test_vertex_calls_are_priced_at_vertex_rates(tmp_path):
    assert rates(ARGON, date(2026, 11, 28), endpoint="vertex:cs224") == (4e-6, 20e-6)
    assert rates(ARGON, date(2026, 11, 28), endpoint="gemini-api") == (2e-6, 10e-6)
    c = RealClient(None, ledger=SpendLedger(tmp_path / "s.jsonl"), pause=0, vertex_project="p",
                   sdk=StubSDK(use=usage(1_000_000, 0, 0)))
    assert c.complete("s", "p").cost_usd == pytest.approx(4.0)  # 1M input tokens at $4 / M


def test_capacity_errors_get_several_retries_with_capped_waits(tmp_path, monkeypatch):
    from ccagent.llm import real

    waits = []
    monkeypatch.setattr(real.time, "sleep", waits.append)
    sdk = StubSDK(fail_first=6, fail_code=429, fail_message="Resource exhausted")
    c = RealClient("k", ledger=SpendLedger(tmp_path / "s.jsonl"), sdk=sdk, pause=10.0)
    assert c.complete("s", "p").text and len(sdk.requests) == 7
    assert waits == [10.0, 20.0, 40.0, 80.0, 120.0, 120.0]  # doubling, capped at 2 minutes


class FlexSDK(StubSDK):
    """Fails Flex requests with `flex_error` (or answers them), and answers standard ones."""

    def __init__(self, flex_error=None, **kw):
        super().__init__(**kw)
        self.flex_error = flex_error

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if kwargs.get("service_tier") == "flex" and self.flex_error is not None:
            raise self.flex_error
        return self.response


def flex_client(tmp_path, sdk):
    return RealClient(None, ledger=SpendLedger(tmp_path / "s.jsonl"), sdk=sdk, pause=0,
                      vertex_project="p", tier="flex", model="gemini-4-hydrogen")


def test_flex_answer_is_priced_at_half_and_logged(tmp_path):
    sdk = FlexSDK(use=usage(1_000_000, 0, 0), model="gemini-4-hydrogen")
    r = flex_client(tmp_path, sdk).complete("s", "p")
    assert sdk.requests[0]["service_tier"] == "flex"
    assert sdk.requests[0]["timeout"] == settings.FLEX_WAIT_S
    assert r.cost_usd == pytest.approx(0.75)  # 1M input tokens at the Flex $0.75 / M
    entry = json.loads((tmp_path / "s.jsonl").read_text())
    assert entry["tier"] == "flex" and entry["flex_fallback"] == ""


@pytest.mark.parametrize("error", [
    type("APIStatusError", (Exception,), {"status_code": 429})("Resource exhausted"),
    type("APIStatusError", (Exception,), {"status_code": 503})("Flex capacity unavailable"),
    type("ReadTimeout", (Exception,), {})("timed out"),
])
def test_busy_or_slow_flex_falls_back_to_standard_at_the_standard_price(tmp_path, error):
    sdk = FlexSDK(flex_error=error, use=usage(1_000_000, 0, 0), model="gemini-4-hydrogen")
    r = flex_client(tmp_path, sdk).complete("s", "p")
    assert [q.get("service_tier") for q in sdk.requests] == ["flex", None]
    assert r.cost_usd == pytest.approx(1.50) and r.text
    entry = json.loads((tmp_path / "s.jsonl").read_text())
    assert entry["tier"] == "standard" and entry["flex_fallback"]


def test_other_flex_errors_are_not_hidden_by_a_fallback(tmp_path):
    bad = type("APIStatusError", (Exception,), {"status_code": 400})("bad request")
    sdk = FlexSDK(flex_error=bad)
    with pytest.raises(Exception, match="bad request"):
        flex_client(tmp_path, sdk).complete("s", "p")
    assert len(sdk.requests) == 1


def test_standard_tier_sends_no_tier_and_has_no_timeout_override(tmp_path):
    sdk = StubSDK()
    client(tmp_path, sdk).complete("s", "p")
    assert "service_tier" not in sdk.requests[0] and "timeout" not in sdk.requests[0]
