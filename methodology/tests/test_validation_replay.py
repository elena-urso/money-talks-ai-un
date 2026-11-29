"""Offline replay tests for the full 03V orchestration (ffs.validation.validate_one).

Every model answer comes from recordings of validation_v4_7f29b3b437b7
(tests/fixtures/replay/). No test contacts Qwen/LM Studio, and every output is
written under pytest's tmp_path, never under runs/.

Test groups:
- Replay fidelity: the current code reproduces each recorded decision exactly.
- Python gate: the recorded final disposition follows from the recorded stages.
- Resume/cache semantics.
- Technical failures and stage inconsistencies.
- Documented problems. ``CURRENT`` tests pin today's behavior. Tests marked
  ``xfail(strict=True)`` describe a *possible* behavior after a methodological
  decision that has not been taken. They are expected to fail now; if one starts
  passing, pytest reports it, so a change in behavior cannot go unnoticed.
"""
import json
import re
from collections import Counter

import pytest

from ffs.refinement import evidence_units
from ffs.validation import PROMPTS, final_disposition, has_explicit_ai
from replay_harness import (RECORDED_PROMPTS, NoCallClient, ReplayClient, ReplayMiss, ReplayProject, as_recorded,
                            case_ids, load_case, recorded_answer, replayable_case_ids, run_case, T1_CHANGED_CASES)

ALL_CASES = case_ids()
REPLAYABLE = replayable_case_ids()  # recorded requests unchanged by T1

PENDING_DECISION_2 = ("PENDING-DECISION-2 (not adopted): may a negative fidelity be overridden when the "
                      "claim sentence names AI and locator/adjudication agree? Current rule: no.")


class OfflineViolation(Exception):
    """Network access or a write outside tmp_path. Not an AssertionError, so no xfail can absorb it."""


@pytest.fixture(autouse=True)
def forbid_network_and_foreign_writes(monkeypatch, tmp_path):
    """Any attempt to reach LM Studio, open a socket, or write an artifact outside tmp_path fails."""
    import socket

    import httpx

    import ffs.core
    from ffs.qwen import LocalQwen

    def refuse(*args, **kwargs):
        raise OfflineViolation("network/model access attempted during an offline replay test")

    monkeypatch.setattr(httpx.Client, "send", refuse)
    monkeypatch.setattr(httpx.AsyncClient, "send", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(LocalQwen, "generate", refuse)
    monkeypatch.setattr(LocalQwen, "preflight", refuse)

    original_write_once = ffs.core.write_once

    def write_inside_tmp_only(path, data):
        if not path.resolve().is_relative_to(tmp_path.resolve()):
            raise OfflineViolation(f"artifact write outside tmp_path: {path}")
        return original_write_once(path, data)

    monkeypatch.setattr(ffs.core, "write_once", write_inside_tmp_only)


def units_of(case):
    return evidence_units(case["segments"])


def gate(case, result, **replace):
    """Recompute the Python gate from stage outputs, optionally with counterfactual stage values."""
    parts = {"fidelity": result["fidelity"], "locator": result["locator"],
             "links": result["links"], "adjudication": result["adjudication"]}
    parts.update(replace)
    return final_disposition(parts["fidelity"], parts["locator"], parts["links"], parts["adjudication"],
                             units_of(case), case["segments"])


# --- Replay fidelity --------------------------------------------------------------------------

def test_fixture_set_covers_all_recorded_current_identity_cases():
    assert len(ALL_CASES) == 12
    assert {load_case(c)["source"]["validation_id"][:12] for c in ALL_CASES} == {"7f29b3b437b7"}


@pytest.mark.parametrize("oid", REPLAYABLE)
def test_replay_reproduces_recorded_decision_exactly(oid, tmp_path):
    case = load_case(oid)
    result, _ = run_case(case, tmp_path)
    assert as_recorded(result) == case["recorded_result"]


@pytest.mark.parametrize("oid", REPLAYABLE)
def test_replay_consumes_every_recording_exactly_once(oid, tmp_path):
    """Lookup is by exact message digest, so a served answer always belongs to its own request.
    The recorded global call order is not asserted: the fixtures do not carry a trustworthy one."""
    case = load_case(oid)
    _, client = run_case(case, tmp_path)
    assert Counter(stage for stage, _, _ in client.served) == Counter(c["stage"] for c in case["calls"])
    assert sorted(key for _, _, key in client.served) == sorted(c["messages_digest"] for c in case["calls"])
    assert all(source == "recording" for _, source, _ in client.served)
    assert client.unused_recordings() == []


@pytest.mark.parametrize("oid", REPLAYABLE)
def test_replay_writes_every_attempt_and_accepted_answer_under_output(oid, tmp_path):
    case = load_case(oid)
    run_case(case, tmp_path)
    folder = tmp_path / "calls" / case["candidate"]["speech_id"] / oid
    written = {p.relative_to(folder).as_posix() for p in folder.rglob("*.json")}
    attempts = {c["relative_path"] for c in case["calls"]}
    accepted = {c["relative_path"].rsplit("_attempt_", 1)[0] + ".json"
                for c in case["calls"] if c["status"] == "accepted"}
    assert written == attempts | accepted


# --- Python gate --------------------------------------------------------------------------------

# Recorded exclusions that the current gate (recall fix B: anchor-only extra segments) would pass.
GATE_RECOVERED_CASES = {"S276-D007"}


@pytest.mark.parametrize("oid", ALL_CASES)
def test_recorded_final_disposition_follows_from_the_python_gate(oid):
    case = load_case(oid)
    result = case["recorded_result"]
    included = result["final"]["disposition"] == "INCLUDE"
    if result["final"]["label_status"] == "UNRESOLVED_LABEL" or oid in GATE_RECOVERED_CASES:
        assert gate(case, result) is True and not included
    else:
        assert gate(case, result) is included


INCLUDED_CASES = [c for c in ALL_CASES if load_case(c)["recorded_result"]["final"]["disposition"] == "INCLUDE"]


@pytest.mark.parametrize("oid", INCLUDED_CASES)
def test_included_cases_have_explicit_anchor_and_linked_claims(oid):
    case = load_case(oid)
    final = case["recorded_result"]["final"]
    units = units_of(case)
    assert final["ai_anchor_sentence_ids"]
    assert all(has_explicit_ai(units[k]["quote"], case["segments"]) for k in final["ai_anchor_sentence_ids"])
    links = case["recorded_result"]["links"]
    for claim in final["claim_sentence_ids"]:
        assert has_explicit_ai(units[claim]["quote"], case["segments"]) or links[claim] is True


# --- Resume and cache semantics -------------------------------------------------------------------

# Resume after an interruption (including the former key-order defect, fixed in ffs.validation.ask)
# is tested in tests/test_validation_resume.py.


def test_cached_answer_for_a_different_request_is_rejected(tmp_path):
    case = load_case("S227-D001")
    run_case(case, tmp_path)
    changed = {**case["candidate"], "label": case["candidate"]["label"] + " changed"}
    with pytest.raises(ValueError, match="cached validation input does not match") as excinfo:
        run_case(case, tmp_path, client=NoCallClient(), candidate=changed)
    # Rejected at the very first stage, not later (e.g. by the key-order resume defect at adjudication).
    ask_frames = [entry for entry in excinfo.traceback if entry.name == "ask"]
    assert ask_frames[-1].locals["stage"] == "fidelity"


# --- Technical failures ---------------------------------------------------------------------------

def test_missing_recording_raises_instead_of_excluding(tmp_path):
    case = load_case("S227-D001")
    calls = [c for c in case["calls"] if c["stage"] != "adjudication"]
    client = ReplayClient(calls, ReplayProject())
    with pytest.raises(ReplayMiss, match="adjudication"):
        run_case(case, tmp_path, client=client)


def test_changed_prompt_is_detected_as_replay_miss(tmp_path):
    case = load_case("S227-D001")
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()
    for stage in PROMPTS:
        (prompt_dir / f"{stage}.txt").write_text((RECORDED_PROMPTS / f"{stage}.txt").read_text())
    (prompt_dir / "fidelity.txt").write_text((prompt_dir / "fidelity.txt").read_text() + "\n")
    changed_project = ReplayProject(prompt_dir=prompt_dir)
    client = ReplayClient(case["calls"], changed_project)
    with pytest.raises(ReplayMiss, match="system prompt differs"):
        run_case(case, tmp_path / "out", client=client, project=changed_project)


def test_recorded_prompt_snapshot_matches_recorded_hashes():
    """The snapshot used by the replay is exactly the prompt set recorded with the fixtures."""
    from ffs.core import sha256_file
    hashes = load_case(ALL_CASES[0])["source"]["prompt_hashes"]
    assert {stage: sha256_file(RECORDED_PROMPTS / f"{stage}.txt") for stage in PROMPTS} == hashes


def test_three_truncated_answers_are_a_technical_failure_not_an_exclusion(tmp_path):
    case = load_case("S227-D001")
    truncated = {**recorded_answer(case, "fidelity"), "finish_reason": "length"}
    client = ReplayClient(case["calls"], ReplayProject(), overrides={"fidelity": [truncated] * 3})
    with pytest.raises(RuntimeError, match="S227-D001/fidelity: exhausted invalid answers"):
        run_case(case, tmp_path, client=client)
    assert client.unused_overrides() == {}
    folder = tmp_path / "calls" / "S227" / "S227-D001"
    logs = [json.loads((folder / f"fidelity_attempt_00{i}.json").read_text()) for i in (1, 2, 3)]
    assert [(log["status"], log["error"]) for log in logs] == [("invalid", "truncated output")] * 3
    assert not (folder / "fidelity.json").exists()


def test_invalid_json_is_retried_with_technical_message_then_replay_continues(tmp_path):
    case = load_case("S227-D001")
    client = ReplayClient(case["calls"], ReplayProject(),
                          overrides={"fidelity": [{"raw": "not json"}, recorded_answer(case, "fidelity")]})
    result, client = run_case(case, tmp_path, client=client)
    assert client.unused_overrides() == {}
    fidelity_requests = [r for r in client.requests if r["stage"] == "fidelity"]
    assert len(fidelity_requests) == 2
    assert "TECHNICAL RETRY" not in fidelity_requests[0]["messages"][1]["content"]
    assert "TECHNICAL RETRY" in fidelity_requests[1]["messages"][1]["content"]
    assert as_recorded(result) == case["recorded_result"]


def test_adjudication_anchor_without_ai_is_retried_then_excluded(tmp_path):
    """Recall fix A2: three positive adjudications citing no sentence that names AI do not meet the
    inclusion rule. Retried with a technical message, then excluded (no longer a TECHNICAL_FAILURE)."""
    case = load_case("S227-D001")
    units = units_of(case)
    non_ai = next(k for k, u in units.items() if not has_explicit_ai(u["quote"], case["segments"]))
    answer = json.loads(recorded_answer(case, "adjudication")["raw"])
    bad = {"raw": json.dumps({**answer, "ai_anchor_sentence_ids": [non_ai]})}
    client = ReplayClient(case["calls"], ReplayProject(), overrides={"adjudication": [bad] * 3})
    result, client = run_case(case, tmp_path, client=client)
    assert client.unused_overrides() == {}
    requests = [r for r in client.requests if r["stage"] == "adjudication"]
    assert len(requests) == 3 and "TECHNICAL RETRY" in requests[1]["messages"][1]["content"]
    assert result["adjudication_failure"]["attempts"] == 3
    assert result["final"]["disposition"] == "EXCLUDE" and result["label_qa"] is None


# --- Stage inconsistencies ------------------------------------------------------------------------
# These tests serve a scripted answer for one stage regardless of its exact request (the model is
# assumed to answer as scripted). Every other stage is replayed from recordings.

def test_adjudication_claims_differing_from_fidelity_force_exclusion(tmp_path):
    case = load_case("S227-D001")
    recorded = case["recorded_result"]
    assert recorded["final"]["disposition"] == "INCLUDE"
    other = next(k for k in units_of(case)
                 if k not in recorded["fidelity"]["claim_sentence_ids"]
                 and units_of(case)[k]["segment_id"] in recorded["fidelity"]["segment_ids"])
    answer = json.loads(recorded_answer(case, "adjudication")["raw"])
    swapped = {"raw": json.dumps({**answer, "claim_sentence_ids": [other]})}
    client = ReplayClient(case["calls"], ReplayProject(), overrides={"adjudication": [swapped]})
    result, client = run_case(case, tmp_path, client=client)
    assert client.unused_overrides() == {}
    assert result["adjudication"]["disposition"].startswith("INCLUDE")
    assert result["final"]["disposition"] == "EXCLUDE"
    assert result["label_qa"] is None
    # The claim mismatch is the cause: restoring the fidelity claims alone makes the gate pass.
    restored = {**result["adjudication"], "claim_sentence_ids": recorded["fidelity"]["claim_sentence_ids"]}
    assert gate(case, result, adjudication=restored) is True


def test_negative_bridge_blocks_inclusion_even_if_adjudication_includes(tmp_path):
    case = load_case("S102-B006-T001")
    assert case["recorded_result"]["final"]["disposition"] == "INCLUDE"
    assert case["recorded_result"]["bridges"], "case must contain a bridge call"
    client = ReplayClient(case["calls"], ReplayProject(), overrides={
        "bridge_qa": [{"raw": json.dumps({"linked": False, "competing_sentence_ids": []})}],
        "adjudication": [recorded_answer(case, "adjudication")]})
    result, client = run_case(case, tmp_path, client=client)
    assert client.unused_overrides() == {}
    assert result["adjudication"]["disposition"].startswith("INCLUDE")
    assert not all(result["links"].values())
    assert result["final"]["disposition"] == "EXCLUDE"
    assert gate(case, result, links={k: True for k in result["links"]}) is True


# --- Branches absent from the recordings, exercised with single-stage overrides --------------------

def test_three_rejected_rewrites_give_unresolved_label_exclusion(tmp_path):
    """Mechanism of the historical S102-B006-T001 false negative: a disputed label never reverts silently.
    Recall fix D: the original label is then checked by the guard; here the guard rejects it too."""
    case = load_case("S237-D001")
    accept = {"raw": json.dumps({"accept": True, "reason": ""})}
    reject = {"raw": json.dumps({"accept": False, "reason": "omits a component"})}
    not_covered = {"raw": json.dumps({"covered": False, "reason": "omits a component"})}
    repairs = [{"raw": json.dumps({"label": "AI may deepen global division"})},
               {"raw": json.dumps({"label": "AI opportunities and risks for global division"})}]
    client = ReplayClient(case["calls"], ReplayProject(), overrides={
        "label_guard": [accept] * 3 + [reject], "label_coverage": [not_covered] * 9, "label_repair": repairs})
    result, client = run_case(case, tmp_path, client=client)
    assert client.unused_overrides() == {}
    assert gate(case, result) is True
    assert result["adjudication"]["disposition"].startswith("INCLUDE")
    assert result["final"]["disposition"] == "EXCLUDE"
    assert result["final"]["label_status"] == "UNRESOLVED_LABEL"
    assert result["final"]["label"] is None
    repair_requests = [r for r in client.requests if r["stage"] == "label_repair"]
    assert "AI offers opportunities but may cement global division" in repair_requests[0]["messages"][1]["content"]


def test_repeating_a_rejected_label_is_not_accepted(tmp_path):
    case = load_case("S237-D001")
    rejected = json.loads(recorded_answer(case, "label_qa")["raw"])["label"]
    client = ReplayClient(case["calls"], ReplayProject(), overrides={
        "label_guard": [{"raw": json.dumps({"accept": True, "reason": ""})},
                        {"raw": json.dumps({"accept": False, "reason": "original label incomplete"})}],
        "label_coverage": [{"raw": json.dumps({"covered": False, "reason": "omits a component"})}] * 3,
        "label_repair": [{"raw": json.dumps({"label": rejected})}] * 2})
    result, client = run_case(case, tmp_path, client=client)
    assert client.unused_overrides() == {}
    guards = [r for r in client.requests if r["stage"] == "label_guard"]
    assert len(guards) == 2   # the rewrite once, then (fix D) the original label; repeats are never re-guarded
    assert guards[1]["messages"][1]["content"].startswith(
        "REVISED LABEL TO CHECK: " + case["recorded_result"]["adjudication"]["label"] + "\n")
    assert result["final"]["label_status"] == "UNRESOLVED_LABEL"
    assert result["final"]["disposition"] == "EXCLUDE"


def test_no_locator_anchor_excludes_without_bridge_or_adjudication(tmp_path):
    """T1 adds the nearest anchor only when the locator found one; an empty locator answer still
    means no AI anchor for this proposition."""
    case = load_case("S108-D002")
    claim = "S108-010#07"
    client = ReplayClient(case["calls"], ReplayProject(), overrides={
        "link_locator": [{"raw": json.dumps({"claim_sentence_ids": [claim], "ai_anchor_sentence_ids": []})}]})
    result, client = run_case(case, tmp_path, client=client)
    assert client.unused_overrides() == {}
    assert [r["stage"] for r in client.requests] == ["fidelity", "link_locator"]
    assert result["links"] == {claim: False}
    assert result["adjudication"] == {"disposition": "EXCLUDE", "label": None, "segment_ids": [],
                                      "claim_sentence_ids": [], "ai_anchor_sentence_ids": []}
    assert result["final"]["disposition"] == "EXCLUDE"


def test_negative_block_fidelity_is_rechecked_on_the_complete_speech(tmp_path):
    case = load_case("S102-B006-T001")
    assert case["candidate"]["origin"] == "recovery" and "-B" in case["candidate"]["occurrence_id"]
    negative = {"raw": json.dumps({"decision": "UNSUPPORTED", "label": None,
                                   "segment_ids": [], "claim_sentence_ids": []})}
    client = ReplayClient(case["calls"], ReplayProject(),
                          overrides={"fidelity": [negative, recorded_answer(case, "fidelity")]})
    result, client = run_case(case, tmp_path, client=client)
    assert client.unused_overrides() == {}
    fidelity_requests = [r for r in client.requests if r["stage"] == "fidelity"]
    assert len(fidelity_requests) == 2
    assert "COMPLETE SPEECH SOURCE SENTENCES" in fidelity_requests[1]["messages"][1]["content"]
    assert (tmp_path / "calls/S102/S102-B006-T001/fidelity_full_recheck/fidelity.json").exists()
    assert as_recorded(result) == case["recorded_result"]


# --- Documented problem: S102-D001 (fidelity veto on an explicit AI sentence) ----------------------

def test_CURRENT_S102_D001_fidelity_is_the_only_blocking_condition(tmp_path):
    case = load_case("S102-D001")
    result, client = run_case(case, tmp_path)
    claim = "S102-013#02"
    assert has_explicit_ai(units_of(case)[claim]["quote"], case["segments"])
    # Full-speech fidelity and its focused local recheck are both negative.
    assert [s for s, _, _ in client.served].count("fidelity") == 2
    assert result["fidelity_raw"]["decision"] == "UNSUPPORTED"
    assert result["fidelity"]["decision"] == "UNSUPPORTED"
    # Locator and adjudication agree on the explicit AI sentence.
    assert result["locator"]["claim_sentence_ids"] == [claim]
    assert result["adjudication"]["disposition"] == "INCLUDE_ORIGINAL"
    assert result["adjudication"]["claim_sentence_ids"] == [claim]
    assert result["final"] == {"disposition": "EXCLUDE", "label": None, "label_status": "NOT_INCLUDED",
                               "segment_ids": [], "claim_sentence_ids": [], "ai_anchor_sentence_ids": []}
    # Diagnostic counterfactual (test-only): a positive fidelity on the same evidence would pass the gate.
    positive = {"decision": "SUPPORTED", "label": case["candidate"]["label"],
                "segment_ids": result["adjudication"]["segment_ids"], "claim_sentence_ids": [claim]}
    assert gate(case, result) is False
    assert gate(case, result, fidelity=positive) is True


def replay_unchanged_or_error(oid, tmp_path):
    """Replay a case; a harness/precondition problem raises a non-AssertionError so xfail cannot hide it."""
    case = load_case(oid)
    result, _ = run_case(case, tmp_path)
    if as_recorded(result) != case["recorded_result"]:
        raise RuntimeError(f"precondition failed: {oid} no longer replays to its recorded result")
    return result


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=PENDING_DECISION_2)
def test_POSSIBLE_S102_D001_would_be_included_after_decision_2(tmp_path):
    result = replay_unchanged_or_error("S102-D001", tmp_path)
    assert result["final"]["disposition"] == "INCLUDE"


# --- Documented problem: S276-D007 (segment identity in the Python gate) ---------------------------

def test_RECORDED_S276_D007_was_excluded_only_by_segment_identity():
    """Diagnosis of the recorded (pre-T1) run, from the recorded stage outputs."""
    case = load_case("S276-D007")
    result = case["recorded_result"]
    units = units_of(case)
    assert result["fidelity"]["decision"] == "SUPPORTED"
    assert result["links"] == {"S276-017#15": True}
    assert result["adjudication"]["disposition"] == "INCLUDE_REVISED"
    extra = set(result["adjudication"]["segment_ids"]) - set(result["fidelity"]["segment_ids"])
    assert extra == {"S276-014"}
    assert all(units[k]["segment_id"] not in extra for k in result["fidelity"]["claim_sentence_ids"])
    assert {units[k]["segment_id"] for k in result["adjudication"]["ai_anchor_sentence_ids"]} == {"S276-014"}
    assert result["final"]["disposition"] == "EXCLUDE"
    # Recall fix B: the extra segment holds only explicit AI anchors, so the current gate passes it.
    assert gate(case, result) is True
    widened = {**result["adjudication"], "segment_ids": result["adjudication"]["segment_ids"] + ["S276-016"]}
    assert gate(case, result, adjudication=widened) is False   # a segment without an explicit anchor


def test_T1_S276_D007_bridge_now_uses_the_nearest_explicit_anchor(tmp_path):
    """Under T1 the bridge for S276-017#15 is asked about S276-017#13 (2 sentences away) instead of
    S276-014#08 (35-sentence passage). The new request has no recording: its answer needs Qwen."""
    case = load_case("S276-D007")
    client = ReplayClient(case["calls"], ReplayProject())
    with pytest.raises(ReplayMiss, match="bridge_qa"):
        run_case(case, tmp_path, client=client)
    user = client.requests[-1]["messages"][1]["content"]
    assert "EXPLICIT AI ANCHOR SENTENCE ID: S276-017#13" in user
    assert re.findall(r"^\[(S276-\d+#\d+)\]", user, re.M) == ["S276-017#13", "S276-017#14", "S276-017#15"]


def test_T1_changes_the_recorded_requests_of_exactly_the_pinned_cases():
    """Recompute, from recorded stage outputs, which bridge anchors T1 changes."""
    from ffs.validation import nearest_explicit_anchor
    changed = set()
    for oid in ALL_CASES:
        case = load_case(oid)
        r, units = case["recorded_result"], units_of(case)
        ordered = list(units)
        explicit = [k for k in ordered if has_explicit_ai(units[k]["quote"], case["segments"])]
        claims = r["fidelity"]["claim_sentence_ids"]
        old = list(dict.fromkeys(r["locator"]["ai_anchor_sentence_ids"] + [k for k in claims if k in explicit]))
        nearest = [x for x in (nearest_explicit_anchor(c, ordered, explicit)
                               for c in claims if c not in explicit) if x] if r["locator"]["ai_anchor_sentence_ids"] else []
        new = list(dict.fromkeys(old + nearest))
        if new != old:
            changed.add(oid)
    assert changed == T1_CHANGED_CASES


# --- Documented problem group C: implicit references (PENDING-DECISION-1, no target asserted) ------

@pytest.mark.parametrize("oid", ["S108-D002", "S137-D002"])
def test_CURRENT_implicit_reference_excluded_by_negative_bridge(oid, tmp_path):
    case = load_case(oid)
    result, _ = run_case(case, tmp_path)
    units = units_of(case)
    claims = result["fidelity"]["claim_sentence_ids"]
    assert result["fidelity"]["decision"] == "SUPPORTED"
    assert claims and not any(has_explicit_ai(units[k]["quote"], case["segments"]) for k in claims)
    assert all(result["bridges"][k]["linked"] is False for k in claims)
    assert all(result["referents"][k]["relation"] == "NONE" for k in claims)
    assert result["adjudication"]["disposition"] == "EXCLUDE"
    assert result["final"]["disposition"] == "EXCLUDE"
