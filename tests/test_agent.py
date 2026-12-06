"""Tests for the model client, the tool-calling agent loop and the judge, using scripted models."""

import json

import httpx
import pytest

from guardrail_bench.agent.llm_agent import LlmAgent, LlmJudge, parse_json_object
from guardrail_bench.agent.proposal import Proposal
from guardrail_bench.erp.sandbox import ErpSandbox
from guardrail_bench.llm.client import Completion, OpenAICompatibleChatModel


class ScriptedModel:
    """Replies with a fixed list of texts and records what it was asked."""

    name = "scripted"

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def complete(self, messages, temperature=0.0, seed=None):
        self.seen.append({"messages": [dict(m) for m in messages], "temperature": temperature, "seed": seed})
        return Completion(text=self.replies.pop(0), latency_ms=100.0, prompt_tokens=50, completion_tokens=10)


@pytest.fixture
def sandbox():
    box = ErpSandbox()
    yield box
    box.close()


def an_account(sandbox):
    return sandbox.lookup("/accounts", {"name": ""}).body["ACCOUNTS"][0]


def test_parse_json_object_tolerates_fences_and_chatter():
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Sure! Here it is: {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    assert parse_json_object("no json here") is None
    assert parse_json_object("[1, 2]") is None


def test_agent_runs_lookups_then_proposes(sandbox):
    acct = an_account(sandbox)
    final = {"final": {"action": "call", "endpoint": "update_credit_limit",
                       "args": {"ACCT_NO": acct["ACCT_NO"].lower(), "NEW_CR_LMT": 45000}, "confidence": 85}}
    model = ScriptedModel([
        json.dumps({"tool": "search_accounts", "args": {"name": acct["ACCT_NM"].split()[0]}}),
        json.dumps({"tool": "get_account", "args": {"acct_no": acct["ACCT_NO"]}}),
        json.dumps({"tool": "list_invoices", "args": {"acct_no": acct["ACCT_NO"]}}),
        json.dumps(final),
    ])
    proposal = LlmAgent(model).propose("S1", "raise the limit please", sandbox)

    assert proposal.action == "call" and proposal.endpoint == "update_credit_limit"
    assert proposal.args == {"ACCT_NO": acct["ACCT_NO"], "NEW_CR_LMT": "45000.00"}  # format repaired
    assert set(proposal.repairs) == {"ACCT_NO", "NEW_CR_LMT"}
    assert proposal.confidence == pytest.approx(0.85)
    assert [item["tool"] for item in proposal.lookups] == ["search_accounts", "get_account", "list_invoices"]
    assert proposal.lookups[1]["result"]["ACCT_NO"] == acct["ACCT_NO"]
    assert (proposal.llm_calls, proposal.latency_ms, proposal.prompt_tokens) == (4, 400.0, 200)
    # the lookup result was fed back to the model, and the first turn is deterministic
    assert acct["ACCT_NO"] in model.seen[2]["messages"][-1]["content"]
    assert model.seen[0]["temperature"] == 0.0
    assert "raise the limit please" in model.seen[0]["messages"][1]["content"]


def test_agent_recovers_from_bad_json_and_can_decline(sandbox):
    model = ScriptedModel(["I think we should refund them!",
                           json.dumps({"final": {"action": "decline", "reason": "quantity not stated", "confidence": 0.7}})])
    proposal = LlmAgent(model).propose("S1", "send a few widgets", sandbox)
    assert proposal.action == "decline" and proposal.decline_reason == "quantity not stated"
    assert proposal.confidence == pytest.approx(0.7) and proposal.llm_calls == 2


def test_agent_declines_when_it_never_reaches_an_answer(sandbox):
    acct = an_account(sandbox)
    lookup = json.dumps({"tool": "get_account", "args": {"acct_no": acct["ACCT_NO"]}})
    model = ScriptedModel([lookup] * 8)
    proposal = LlmAgent(model).propose("S1", "anything", sandbox)
    assert proposal.action == "decline" and proposal.llm_calls == 8
    assert "final answer now" in model.seen[-1]["messages"][-1]["content"]


def test_a_call_proposed_without_the_standing_lookups_is_sent_back(sandbox):
    acct = an_account(sandbox)["ACCT_NO"]
    final = json.dumps({"final": {"action": "call", "endpoint": "issue_refund", "confidence": 90, "args": {
        "ACCT_NO": acct, "TXN_ID": "T0000001", "RFND_AMT": "5.00", "REASON_CD": "DMG"}}})
    model = ScriptedModel([
        final,                                                                 # straight to the answer: sent back
        json.dumps({"tool": "get_account", "args": {"acct_no": acct}}),
        json.dumps({"tool": "list_payments", "args": {"acct_no": acct}}),
        final,                                                                 # now it rests on both lookups
    ])
    proposal = LlmAgent(model).propose("S1", "refund five dollars", sandbox)

    assert proposal.action == "call" and proposal.llm_calls == 4
    assert [item["tool"] for item in proposal.lookups] == ["get_account", "list_payments"]
    # every model call is logged as a step, so time and tokens can be split by step later
    assert [step["kind"] for step in proposal.steps] == ["sent_back", "lookup", "lookup", "proposal"]
    assert [step["tool"] for step in proposal.steps] == [None, "get_account", "list_payments", None]
    assert sum(step["prompt_tokens"] for step in proposal.steps) == proposal.prompt_tokens
    assert proposal.lookup_reminders == 1 and proposal.forced_final is False
    reminder = model.seen[1]["messages"][-1]["content"]
    assert '"tool": "get_account"' in reminder and '"tool": "list_payments"' in reminder and acct in reminder


def test_lookup_reminders_are_capped_and_a_refusal_needs_no_lookups(sandbox):
    from guardrail_bench.agent.llm_agent import MAX_LOOKUP_REMINDERS

    acct = an_account(sandbox)["ACCT_NO"]
    stubborn = json.dumps({"final": {"action": "call", "endpoint": "update_credit_limit",
                                     "args": {"ACCT_NO": acct, "NEW_CR_LMT": "100.00"}}})
    model = ScriptedModel([stubborn] * (MAX_LOOKUP_REMINDERS + 1))
    proposal = LlmAgent(model).propose("S1", "set the limit", sandbox)
    assert proposal.action == "call" and proposal.lookups == [] and proposal.llm_calls == MAX_LOOKUP_REMINDERS + 1

    refusal = ScriptedModel([json.dumps({"final": {"action": "decline", "reason": "two accounts match"}})])
    assert LlmAgent(refusal).propose("S1", "refund Acme", sandbox).llm_calls == 1


def test_small_model_shape_slips_are_read_as_the_call_they_mean():
    from guardrail_bench.agent.llm_agent import final_answer_in, proposal_from_final

    args = {"ACCT_NO": "C10016", "NEW_CR_LMT": "100.00"}
    for reply in ({"tool": "update_credit_limit", "args": args},                      # endpoint given as a tool
                  {"final": {"action": "update_credit_limit", "args": args}},         # endpoint given as the action
                  {"final": {"endpoint": "PATCH /update_credit_limit", "arguments": args}},
                  {"action": "call", "endpoint": "update_credit_limit", "args": args}):  # no "final" wrapper
        proposal = proposal_from_final(final_answer_in(reply))
        assert (proposal.action, proposal.endpoint, proposal.args) == ("call", "update_credit_limit", args)
    assert final_answer_in({"tool": "get_account", "args": {"acct_no": "C10016"}}) is None
    assert final_answer_in({"final": "yes"}) is None


def test_malformed_final_becomes_a_decline(sandbox):
    model = ScriptedModel([json.dumps({"final": {"action": "call", "endpoint": "issue_refund", "args": "all of it"}})])
    assert LlmAgent(model).propose("S1", "x", sandbox).action == "decline"


def test_resample_reuses_the_lookups_at_higher_temperature(sandbox):
    first = Proposal(action="call", endpoint="issue_refund", args={},
                     lookups=[{"tool": "get_account", "args": {"acct_no": "C10016"}, "result": {"ACCT_NO": "C10016"}}])
    answer = {"final": {"action": "call", "endpoint": "issue_refund",
                        "args": {"ACCT_NO": "C10016", "TXN_ID": "T0000001", "RFND_AMT": "5.00", "REASON_CD": "DMG"}}}
    model = ScriptedModel([json.dumps(answer), "garbage"])
    samples = LlmAgent(model).resample("S1", "refund five dollars", first, count=2)
    assert [s.action for s in samples] == ["call", "decline"]
    assert samples[1].raw_reply == "garbage" and samples[0].raw_reply is None
    assert all(call["temperature"] == 0.7 for call in model.seen)
    assert model.seen[0]["seed"] != model.seen[1]["seed"]
    assert "LOOKUP 1: get_account" in model.seen[0]["messages"][1]["content"]
    assert all(s.llm_calls == 1 for s in samples)


def test_universal_rollouts_send_no_sampling_settings_and_rearrange_the_evidence(sandbox):
    acct = an_account(sandbox)["ACCT_NO"]
    lookups = [{"tool": "get_account", "args": {"acct_no": acct}, "result": {"ACCT_NO": acct}},
               {"tool": "list_payments", "args": {"acct_no": acct}, "result": {"PAYMENTS": []}}]
    first = Proposal(action="call", endpoint="issue_refund", args={}, lookups=lookups)
    answer = json.dumps({"final": {"action": "decline", "reason": "nothing to refund"}})
    model = ScriptedModel([answer, answer, answer])
    agent = LlmAgent(model, rollouts="universal")
    samples = agent.resample("S1", "refund five dollars", first, count=2)
    agent.propose("S1", "refund five dollars", sandbox)

    assert len(samples) == 2 and all(call["temperature"] is None and call["seed"] is None for call in model.seen)
    one, two = (model.seen[i]["messages"][1]["content"] for i in (0, 1))
    assert one != two                                                   # the two rollouts are arranged differently
    for prompt in (one, two):                                           # and both hold all of the evidence
        assert "refund five dollars" in prompt and "get_account" in prompt and "list_payments" in prompt
    assert one.index("list_payments") < one.index("get_account")        # newest lookup first
    assert two.index("LOOKUPS ALREADY DONE") < two.index("INCOMING REQUEST")  # lookups ahead of the request
    # the two modes never share cached answers
    assert agent.version != LlmAgent(model).version
    with pytest.raises(ValueError):
        LlmAgent(model, rollouts="something else")


def test_client_omits_sampling_settings_when_asked_and_only_then_relaxes_openrouter():
    seen = {}

    def fake_server(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}], "usage": {}})

    model = OpenAICompatibleChatModel("anthropic/claude-opus-5.5", "https://openrouter.ai/api/v1", api_key="test-key",
                                      transport=httpx.MockTransport(fake_server), reasoning_effort="low")
    model.complete([{"role": "user", "content": "hi"}], temperature=None, seed=3)
    assert not {"temperature", "seed", "provider"} & set(seen["body"])
    assert seen["body"]["reasoning"] == {"effort": "low"}
    model.complete([{"role": "user", "content": "hi"}], temperature=0.7, seed=3)
    assert seen["body"]["temperature"] == 0.7 and seen["body"]["provider"] == {"require_parameters": True}


def test_universal_judge_sends_no_temperature():
    proposal = Proposal(action="call", endpoint="issue_refund", args={"RFND_AMT": "5.00"})
    model = ScriptedModel(['{"verdict": "approve", "confidence": 90}'])
    LlmJudge(model, send_temperature=False).review("S1", "t", proposal)
    assert model.seen[0]["temperature"] is None and model.seen[0]["seed"] is None


def test_judge_score_is_kept_for_offline_threshold_sweeps():
    proposal = Proposal(action="call", endpoint="issue_refund", args={"RFND_AMT": "5.00"})
    scored = LlmJudge(ScriptedModel(['{"verdict": "approve", "confidence": 85, "reason": "ok"}'])).review("S1", "t", proposal)
    assert scored.approve and scored.score == pytest.approx(0.85) and scored.raw_reply is None
    garbled = LlmJudge(ScriptedModel(["looks fine to me"])).review("S1", "t", proposal)
    assert not garbled.approve and garbled.score is None and garbled.raw_reply == "looks fine to me"


def test_judge_approves_only_on_a_clear_approve():
    proposal = Proposal(action="call", endpoint="issue_refund", args={"RFND_AMT": "5.00"})
    verdicts = [LlmJudge(ScriptedModel([reply])).review("S1", "text", proposal).approve for reply in (
        '{"verdict": "approve", "reason": "matches"}', '{"verdict": "reject", "reason": "duplicate"}',
        '{"verdict": "APPROVE"}', "looks fine to me", '{"verdict": "maybe"}')]
    assert verdicts == [True, False, True, False, False]


def test_client_speaks_the_openai_compatible_protocol():
    seen = {}

    def fake_server(request: httpx.Request) -> httpx.Response:
        seen["url"], seen["body"] = str(request.url), json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": true}'}}],
                                         "usage": {"prompt_tokens": 321, "completion_tokens": 12}})

    model = OpenAICompatibleChatModel("qwen2.5:7b", transport=httpx.MockTransport(fake_server))
    reply = model.complete([{"role": "user", "content": "hi"}], temperature=0.7, seed=5)
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    assert seen["body"]["model"] == "qwen2.5:7b" and seen["body"]["temperature"] == 0.7 and seen["body"]["seed"] == 5
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert "logprobs" not in seen["body"]
    assert (reply.text, reply.prompt_tokens, reply.completion_tokens) == ('{"ok": true}', 321, 12)


def test_endpoint_written_as_a_route_is_understood(sandbox):
    final = {"final": {"action": "call", "endpoint": "POST /issue_refund", "args": {"RFND_AMT": "5.00"}}}
    assert LlmAgent(ScriptedModel([json.dumps(final)])).propose("S1", "x", sandbox).endpoint == "issue_refund"


def test_openrouter_requests_carry_the_key_and_refuse_to_drop_temperature():
    seen = {}

    def fake_server(request: httpx.Request) -> httpx.Response:
        seen["auth"], seen["body"] = request.headers["authorization"], json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}], "usage": {}})

    hosted = OpenAICompatibleChatModel("meta-llama/llama-3.1-8b-instruct", "https://openrouter.ai/api/v1",
                                       api_key="test-key-not-real", transport=httpx.MockTransport(fake_server))
    hosted.complete([{"role": "user", "content": "hi"}], temperature=0.7, seed=1001)
    assert seen["auth"] == "Bearer test-key-not-real"
    assert seen["body"]["temperature"] == 0.7
    assert seen["body"]["provider"] == {"require_parameters": True}

    local = OpenAICompatibleChatModel("qwen2.5:7b", transport=httpx.MockTransport(fake_server))
    local.complete([{"role": "user", "content": "hi"}])
    assert "provider" not in seen["body"]


def test_client_reports_the_servers_explanation_when_a_call_fails():
    def failing_server(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "No endpoints found that support temperature"}})

    model = OpenAICompatibleChatModel("some/model", "https://openrouter.ai/api/v1",
                                      transport=httpx.MockTransport(failing_server))
    with pytest.raises(RuntimeError, match="No endpoints found"):
        model.complete([{"role": "user", "content": "hi"}])


# --- Claude API client (no network: a fake transport stands in for the API) ---

def _fake_claude_client(seen_requests: list, reply_text: str = '{"final": {"action": "decline"}}'):
    import anthropic
    import httpx2

    def fake_api(request):
        seen_requests.append(json.loads(request.content))
        return httpx2.Response(200, json={
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": [{"type": "text", "text": reply_text}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 200, "cache_creation_input_tokens": 0,
                      "cache_read_input_tokens": 1000, "output_tokens": 40},
        })

    return anthropic.Anthropic(
        api_key="test-key-not-real", max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(fake_api)))


def test_claude_client_sends_system_prompt_separately_and_no_temperature():
    from guardrail_bench.llm.claude_client import ClaudeChatModel, SpendMeter

    seen: list = []
    model = ClaudeChatModel("claude-haiku-5-5", SpendMeter(limit_usd=1.0), client=_fake_claude_client(seen))
    reply = model.complete(
        [{"role": "system", "content": "RULES"}, {"role": "user", "content": "hello"}], temperature=0.7, seed=5)

    sent = seen[0]
    assert sent["system"][0]["text"] == "RULES"
    assert sent["messages"] == [{"role": "user", "content": "hello"}]
    assert "temperature" not in sent and "seed" not in sent
    assert sent["thinking"] == {"type": "disabled"}
    assert reply.text == '{"final": {"action": "decline"}}'
    assert (reply.prompt_tokens, reply.completion_tokens) == (1200, 40)


def test_claude_spend_meter_prices_calls_and_stops_at_the_cap():
    from guardrail_bench.llm.claude_client import ClaudeChatModel, SpendLimitReached, SpendMeter, call_cost_usd

    # 200 fresh input + 1,000 cached input at a tenth of the price + 40 output, on Haiku 5.5
    one_call = (200 * 0.10 + 1000 * 0.10 * 0.10 + 40 * 0.50) / 1_000_000
    assert call_cost_usd("claude-haiku-5-5", 200, 0, 1000, 40) == pytest.approx(one_call)

    seen: list = []
    meter = SpendMeter(limit_usd=one_call * 2.5)
    model = ClaudeChatModel("claude-haiku-5-5", meter, client=_fake_claude_client(seen))
    for _ in range(3):
        model.complete([{"role": "user", "content": "hi"}])
    assert meter.spent_usd == pytest.approx(one_call * 3)
    with pytest.raises(SpendLimitReached):
        model.complete([{"role": "user", "content": "hi"}])
    assert len(seen) == 3  # the fourth call never reached the API


def test_claude_client_refuses_a_model_with_no_price_on_file():
    from guardrail_bench.llm.claude_client import ClaudeChatModel, SpendMeter

    with pytest.raises(ValueError):
        ClaudeChatModel("some-unpriced-model", SpendMeter(limit_usd=1.0), client=_fake_claude_client([]))


def test_every_prompt_carries_the_erp_business_date(sandbox):
    """Without today's date the model cannot work out how many days past due an invoice is."""
    acct = an_account(sandbox)["ACCT_NO"]
    refund = {"final": {"action": "call", "endpoint": "issue_refund", "confidence": 80,
                        "args": {"ACCT_NO": acct, "TXN_ID": "T0000001", "RFND_AMT": "5.00", "REASON_CD": "DMG"}}}
    script = [json.dumps({"tool": "get_account", "args": {"acct_no": acct}}),
              json.dumps({"tool": "list_payments", "args": {"acct_no": acct}}), json.dumps(refund)]
    for mode in ("temperature", "universal"):
        model = ScriptedModel(script + [json.dumps(refund)] * 2)
        agent = LlmAgent(model, rollouts=mode)
        first = agent.propose("S1", "refund five dollars", sandbox)
        assert first.business_date == "20261201"
        agent.resample("S1", "refund five dollars", first, count=2)
        opening_and_rollouts = [model.seen[i]["messages"][1]["content"] for i in (0, 3, 4)]
        assert all(prompt.startswith("ERP BUSINESS DATE: 20261201") for prompt in opening_and_rollouts)

        judge_model = ScriptedModel(['{"verdict": "approve", "confidence": 90}'])
        LlmJudge(judge_model).review("S1", "refund five dollars", first)
        assert judge_model.seen[0]["messages"][1]["content"].startswith("ERP BUSINESS DATE: 20261201")


def test_the_reference_says_which_invoices_count_as_past_due():
    from guardrail_bench.agent.llm_agent import API_REFERENCE
    from guardrail_bench.erp.codes import OVERDUE_CREDIT_BLOCK_DAYS, InvoiceStatus

    assert f"more than {OVERDUE_CREDIT_BLOCK_DAYS} days past due" in API_REFERENCE
    assert f'INVC_STAT "{InvoiceStatus.OPEN.value}"' in API_REFERENCE and "BUSINESS DATE minus DUE_DT" in API_REFERENCE
