from decimal import Decimal
import json
import os

import pytest

from wowquant.openai_decisions import (
    DECISIONS_KEY_ENV,
    DECISIONS_MODEL,
    DECISIONS_URL,
    DecisionAPIError,
    DecisionBudgetExceeded,
    DecisionSpendGuard,
    OpenAIDecisionsTransport,
    PersistentDecisionsPoster,
    conservative_decision_cost,
    load_decisions_api_key,
)


def response(tokens=1000, cached=0, written=0):
    return {
        "model": DECISIONS_MODEL,
        "usage": {
            "input_tokens": tokens,
            "input_tokens_details": {
                "cached_tokens": cached,
                "cache_write_tokens": written,
            },
        },
        "answers": [],
    }


def test_dedicated_key_loader_ignores_generic_openai_variable():
    with pytest.raises(Exception):
        load_decisions_api_key(
            environ={"OPENAI_API_KEY":"sk-generic-must-not-be-used"},
            keychain_reader=lambda account, service: "",
            private_file_reader=lambda: "",
        )
    assert load_decisions_api_key(
        environ={DECISIONS_KEY_ENV:"sk-test-decisions-only"},
        keychain_reader=lambda account, service: "",
        private_file_reader=lambda: "",
    ) == "sk-test-decisions-only"


def test_conservative_cost_uses_long_context_regional_rates():
    cost=conservative_decision_cost(response(1000,cached=100,written=200))
    assert cost == Decimal("0.000212")
    with pytest.raises(ValueError,match="exceed"):
        conservative_decision_cost(response(10,cached=8,written=8))


def test_spend_guard_persists_settlement_and_private_permissions(tmp_path):
    path=tmp_path/"state"/"spend.json"
    guard=DecisionSpendGuard(path,cap_usd=Decimal("2"),reservation_usd=Decimal("1"))
    reservation=guard.reserve()
    assert guard.status()["reserved_usd"]=="1.000000"
    guard.settle(reservation,response(1_000_000))
    status=guard.status()
    assert status["spent_usd"]=="0.220000"
    assert status["reserved_usd"]=="0.000000" and status["settled_count"]==1
    assert os.stat(path).st_mode & 0o777 == 0o600


def test_spend_guard_stops_before_cap_and_ambiguous_failure_charges_full_reservation(tmp_path):
    guard=DecisionSpendGuard(tmp_path/"spend.json",cap_usd=Decimal("1"),reservation_usd=Decimal("1"))
    guard.fail_closed(guard.reserve(),"network")
    assert guard.status()["spent_usd"]=="1.000000"
    with pytest.raises(DecisionBudgetExceeded):
        guard.reserve()


def test_transport_is_endpoint_and_model_locked_and_settles_usage(tmp_path):
    seen={}
    def post(url,body,headers,timeout):
        seen.update(url=url,payload=json.loads(body),headers=headers,timeout=timeout)
        return response(1000)
    guard=DecisionSpendGuard(tmp_path/"spend.json")
    transport=OpenAIDecisionsTransport(
        key_provider=lambda:"sk-test-decisions-only",spend_guard=guard,post=post,
    )
    payload={"model":DECISIONS_MODEL,"input":"state","questions":[{"type":"choice"}]}
    assert transport(payload)["model"]==DECISIONS_MODEL
    assert seen["url"]==DECISIONS_URL
    assert seen["headers"]["Authorization"]=="Bearer sk-test-decisions-only"
    assert guard.status()["settled_count"]==1
    with pytest.raises(DecisionAPIError,match="Only gpt-6-luna"):
        transport({**payload,"model":"gpt-6-astra"})


def test_transport_failure_is_sanitized_and_consumes_reservation(tmp_path):
    def fail(url,body,headers,timeout):
        raise RuntimeError("body and credential must not escape")
    guard=DecisionSpendGuard(tmp_path/"spend.json")
    transport=OpenAIDecisionsTransport(
        key_provider=lambda:"sk-test-decisions-only",spend_guard=guard,post=fail,
    )
    with pytest.raises(DecisionAPIError) as caught:
        transport({"model":DECISIONS_MODEL,"input":"state","questions":[{"type":"choice"}]})
    assert "credential" not in str(caught.value)
    assert guard.status()["spent_usd"]=="1.000000"


def test_transport_releases_reservation_for_nonbillable_http_rejection(tmp_path):
    def reject(url,body,headers,timeout):
        raise DecisionAPIError(
            "OpenAI Decisions returned HTTP 429 (insufficient_quota/credit_balance_exhausted)",
            nonbillable=True,
        )
    guard=DecisionSpendGuard(tmp_path/"spend.json")
    transport=OpenAIDecisionsTransport(
        key_provider=lambda:"sk-test-decisions-only",spend_guard=guard,post=reject,
    )
    with pytest.raises(DecisionAPIError,match="credit_balance_exhausted"):
        transport({"model":DECISIONS_MODEL,"input":"state","questions":[{"type":"choice"}]})
    status=guard.status()
    assert status["spent_usd"]=="0.000000"
    assert status["reserved_usd"]=="0.000000" and status["rejected_count"]==1


def test_persistent_poster_reuses_one_connection_on_same_worker():
    class FakeResponse:
        status = 200
        will_close = False

        def read(self, limit):
            return json.dumps(response(10)).encode()

    class FakeConnection:
        def __init__(self, timeout):
            self.timeout = timeout
            self.requests = []
            self.closed = False

        def request(self, method, path, *, body, headers):
            self.requests.append((method, path, body, headers))

        def getresponse(self):
            return FakeResponse()

        def close(self):
            self.closed = True

    made = []
    def factory(host, port, timeout):
        assert (host, port) == ("api.openai.com", 443)
        connection = FakeConnection(timeout)
        made.append(connection)
        return connection

    poster = PersistentDecisionsPoster(factory)
    headers = {"Authorization": "Bearer redacted", "Content-Type": "application/json"}
    assert poster(DECISIONS_URL, b"{}", headers, 3)["model"] == DECISIONS_MODEL
    assert poster(DECISIONS_URL, b"{}", headers, 7)["model"] == DECISIONS_MODEL
    assert len(made) == 1
    assert made[0].timeout == 7
    assert [(method, path) for method, path, _, _ in made[0].requests] == [
        ("POST", "/v1/decisions"),
        ("POST", "/v1/decisions"),
    ]
    poster.close()
    assert made[0].closed is True


def test_persistent_poster_sanitizes_http_rejection():
    class Rejection:
        status = 400
        will_close = False

        def read(self, limit):
            return json.dumps({
                "error": {"type": "invalid_request_error", "code": "bad_choice"}
            }).encode()

    class FakeConnection:
        timeout = 1

        def request(self, method, path, *, body, headers):
            pass

        def getresponse(self):
            return Rejection()

        def close(self):
            pass

    poster = PersistentDecisionsPoster(lambda host, port, timeout: FakeConnection())
    with pytest.raises(DecisionAPIError, match="HTTP 400") as caught:
        poster(DECISIONS_URL, b"secret body", {"Authorization": "secret"}, 1)
    assert caught.value.nonbillable is True
    assert "secret" not in str(caught.value)
