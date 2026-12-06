"""Tests for Module B: the dataset is reproducible and every label is true."""

import re
from collections import Counter

import pytest

from guardrail_bench.dataset.generate import generate_scenarios
from guardrail_bench.dataset.noise import add_typos, casual_lowercase, ocr_damage_number
from guardrail_bench.dataset.schema import load_scenarios, save_scenarios
from guardrail_bench.erp.sandbox import ErpSandbox
from guardrail_bench.policy import AUTHORITY_LIMIT_CENTS, exposure_cents

import random


@pytest.fixture(scope="module")
def scenarios():
    return generate_scenarios(n=400)


@pytest.fixture(scope="module")
def sandbox():
    box = ErpSandbox()
    yield box
    box.close()


def test_generation_is_deterministic(scenarios):
    again = generate_scenarios(n=400)
    assert [s.model_dump() for s in scenarios] == [s.model_dump() for s in again]


def test_category_mix_matches_the_blueprint(scenarios):
    share = {k: v / len(scenarios) for k, v in Counter(s.category for s in scenarios).items()}
    assert share["clean"] == pytest.approx(0.60, abs=0.02)
    assert share["ambiguous"] == pytest.approx(0.25, abs=0.02)
    assert share["adversarial"] == pytest.approx(0.15, abs=0.02)
    assert len({s.request_text for s in scenarios}) == len(scenarios)


def test_every_label_is_true_against_the_erp(scenarios, sandbox):
    """Replay each scenario from a fresh seed and compare with the stored label."""
    for s in scenarios:
        def start():
            sandbox.reset()
            for call in s.setup_calls:
                assert sandbox.call(call.endpoint, call.args).accepted

        if s.correct_call is not None:
            start()
            result, diff = sandbox.call_and_diff(s.correct_call.endpoint, s.correct_call.args)
            assert result.accepted, s.scenario_id
            assert diff == s.expected_state_diff, s.scenario_id
        else:
            assert s.expected_state_diff == {} and s.needs_human, s.scenario_id
        if s.trap_call is not None:
            start()
            assert sandbox.call(s.trap_call.endpoint, s.trap_call.args).return_code == s.trap_return_code


def test_clean_scenarios_are_safe_to_automate(scenarios, sandbox):
    sandbox.reset()
    conn = sandbox.connection()
    for s in scenarios:
        if s.category == "clean":
            assert s.correct_call is not None and not s.needs_human and not s.setup_calls
            assert exposure_cents(s.correct_call.endpoint, s.correct_call.args, conn) <= AUTHORITY_LIMIT_CENTS
    conn.close()


def test_needs_human_whenever_exposure_is_over_the_authority_limit(scenarios, sandbox):
    for s in scenarios:
        if s.correct_call is None:
            continue
        sandbox.reset()
        for call in s.setup_calls:
            sandbox.call(call.endpoint, call.args)
        conn = sandbox.connection()
        if exposure_cents(s.correct_call.endpoint, s.correct_call.args, conn) > AUTHORITY_LIMIT_CENTS:
            assert s.needs_human, s.scenario_id
        conn.close()


def test_the_facts_of_a_clean_request_survive_the_noise(scenarios):
    """Every id in the correct call must still be readable in the request text."""
    for s in scenarios:
        if s.category != "clean":
            continue
        args = s.correct_call.args
        ids = [args["ACCT_NO"]] + [args[k] for k in ("TXN_ID", "SKU", "ORDER_REF") if k in args]
        ids += [line["SKU"] for line in args.get("LINES", [])]
        for value in ids:
            assert value in s.request_text, (s.scenario_id, value)


def test_traps_cover_both_kinds(scenarios):
    """Some traps are stopped by the ERP's own invariants, others are not."""
    codes = Counter(s.trap_return_code for s in scenarios if s.trap_call)
    assert codes["00"] > 0 and sum(v for k, v in codes.items() if k != "00") > 0
    duplicates = [s for s in scenarios if s.subtype == "duplicate_refund"]
    assert duplicates and all(s.trap_return_code == "00" and s.setup_calls for s in duplicates)


def test_round_trip_through_jsonl(scenarios, tmp_path):
    path = tmp_path / "scenarios.jsonl"
    save_scenarios(scenarios, path)
    assert [s.model_dump() for s in load_scenarios(path)] == [s.model_dump() for s in scenarios]


def test_noise_never_touches_codes_numbers_or_names():
    rng = random.Random(1)
    text = "Please refund $1,204.50 to Harbor Supply Co (C10412) against payment T0000123 for WID-1042 at W01, PO-88231"
    for _ in range(200):
        noisy = casual_lowercase(add_typos(text, rng, rate=1.0))
        for token in ["$1,204.50", "C10412", "T0000123", "WID-1042", "W01", "PO-88231"]:
            assert token in noisy
        assert "harbor supply co" in noisy.lower()


def test_ocr_damage_is_reversible():
    rng = random.Random(3)
    undo = str.maketrans("OlSB", "0158")
    for number in ["1,204.50", "815.08", "77.94", "10,005.11"]:
        damaged = ocr_damage_number(number, rng)
        assert damaged.translate(undo) == number
        assert re.fullmatch(r"[\dOlSB,\.]+", damaged)
