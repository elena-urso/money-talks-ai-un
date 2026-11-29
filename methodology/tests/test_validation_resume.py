"""Resume semantics of ffs.validation: an interrupted 03V run, relaunched with the same command,
must reuse accepted answers and send Qwen exactly the requests an uninterrupted run would send.

All model answers are replayed from recordings (tests/fixtures/replay/); no network access.
"""
import json

import pytest

import ffs.core
from ffs.core import json_only
from ffs.validation import ask
from replay_harness import (InterruptingClient, NoCallClient, ReplayClient, ReplayProject, SimulatedInterruption,
                            as_recorded, case_ids, load_case, replayable_case_ids, run_case)

ALL_CASES = replayable_case_ids()  # cases whose recorded requests are unchanged by T1


@pytest.fixture(autouse=True)
def forbid_network_and_foreign_writes(monkeypatch, tmp_path):
    import socket

    import httpx

    from ffs.qwen import LocalQwen

    def refuse(*args, **kwargs):
        raise ConnectionRefusedError("network/model access attempted during an offline test")

    for target, name in ((httpx.Client, "send"), (httpx.AsyncClient, "send"), (socket.socket, "connect"),
                         (socket, "create_connection"), (LocalQwen, "generate"), (LocalQwen, "preflight")):
        monkeypatch.setattr(target, name, refuse)
    original_write_once = ffs.core.write_once

    def write_inside_tmp_only(path, data):
        if not path.resolve().is_relative_to(tmp_path.resolve()):
            raise PermissionError(f"artifact write outside tmp_path: {path}")
        return original_write_once(path, data)

    monkeypatch.setattr(ffs.core, "write_once", write_inside_tmp_only)


def served_keys(client):
    return [key for _, _, key in client.served]


@pytest.mark.parametrize("oid", ALL_CASES)
def test_resume_after_complete_candidate_reuses_cache_without_model_calls(oid, tmp_path):
    case = load_case(oid)
    first, _ = run_case(case, tmp_path)
    second, _ = run_case(case, tmp_path, client=NoCallClient())
    assert as_recorded(second) == as_recorded(first) == case["recorded_result"]
    # Same content AND same key order as the uninterrupted run.
    assert json.dumps(second) == json.dumps(first)


@pytest.mark.parametrize("oid", ALL_CASES)
def test_resume_after_interruption_at_every_call_sends_the_recorded_requests(oid, tmp_path):
    """Interrupt the run before model call k (k = 0..n-1), then relaunch in the same output.

    The relaunch must ask Qwen only the calls that were not yet accepted, with messages identical
    (by digest) to the recorded uninterrupted run, and reach the recorded decision."""
    case = load_case(oid)
    project = ReplayProject()
    reference, reference_client = run_case(case, tmp_path / "reference")
    order = served_keys(reference_client)
    for k in range(len(order)):
        output = tmp_path / f"interrupted_before_call_{k + 1}"
        interrupted = InterruptingClient(ReplayClient(case["calls"], project), limit=k)
        with pytest.raises(SimulatedInterruption):
            run_case(case, output, client=interrupted, project=project)
        resumed_client = ReplayClient(case["calls"], project)
        resumed, _ = run_case(case, output, client=resumed_client, project=project)
        assert served_keys(resumed_client) == order[k:], f"call {k + 1}"
        assert as_recorded(resumed) == as_recorded(reference) == case["recorded_result"], f"call {k + 1}"
        assert json.dumps(resumed) == json.dumps(reference), f"call {k + 1}"


def test_cached_answer_keeps_model_content_and_key_order(tmp_path):
    case = load_case("S237-D001")
    project = ReplayProject()
    candidate, segments = case["candidate"], case["segments"]
    _, client = run_case(case, tmp_path)
    folder = tmp_path / "calls" / "S237" / "S237-D001"
    request = next(r for r in client.requests if r["stage"] == "fidelity")
    user = request["messages"][1]["content"]
    accepted = json.loads((folder / "fidelity.json").read_text())
    model_answer = json_only(accepted["raw"])
    assert list(model_answer) != sorted(model_answer), "fixture must exercise a non-alphabetical key order"
    # Storage format is unchanged: the accepted file keeps the verbatim reply and a key-sorted copy.
    assert list(accepted["parsed"]) == sorted(accepted["parsed"])
    cached = ask(NoCallClient(), project, "fidelity", user, folder, candidate, segments)
    assert cached == accepted["parsed"] == model_answer
    assert list(cached) == list(model_answer)


def test_cached_answer_inconsistent_with_its_raw_reply_is_rejected(tmp_path):
    case = load_case("S227-D001")
    run_case(case, tmp_path)
    accepted_path = tmp_path / "calls" / "S227" / "S227-D001" / "fidelity.json"
    accepted = json.loads(accepted_path.read_text())
    tampered = {**accepted, "parsed": {**accepted["parsed"], "decision": "UNSUPPORTED"}}
    accepted_path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="does not match its raw model reply"):
        run_case(case, tmp_path, client=NoCallClient())


def test_cached_answer_for_a_different_request_is_still_rejected(tmp_path):
    """The request-digest compatibility check is kept unchanged by the fix."""
    case = load_case("S227-D001")
    run_case(case, tmp_path)
    changed = {**case["candidate"], "label": case["candidate"]["label"] + " changed"}
    with pytest.raises(ValueError, match="cached validation input does not match current request"):
        run_case(case, tmp_path, client=NoCallClient(), candidate=changed)
