"""Recall fixes of the Python gate and of the label stages, and exact reuse of recorded replies.

A  The gate ignores adjudication anchors that do not name AI, provided an explicit one remains.
A2 Three positive adjudications without any explicit AI anchor are an exclusion (rule not met),
   not a TECHNICAL_FAILURE.
B  The adjudication may add segments that only hold explicit AI anchors; claims stay in their segments.
C  A faithful revised label that does not name AI gets the "AI: " prefix instead of being rejected.
D  After three rejected rewrites the ORIGINAL label is accepted only if it passes the same independent
   guard and coverage checks; otherwise the candidate stays UNRESOLVED_LABEL.
R  A recorded reply is reused only for the same call path with byte-identical messages.

Synthetic speeches (S900-S905) are test data; model answers are scripted per stage, never real.
"""
import contextlib
import io
import json
import shutil

import pytest

import ffs.core
from ffs.refinement import evidence_units
from ffs.validation import (RecordedReplies, TechnicalFailure, check, final_disposition, main,
                            validate_one)
from replay_harness import ROOT, NoCallClient, ReplayClient, ReplayProject


@pytest.fixture(autouse=True)
def forbid_network_and_foreign_writes(monkeypatch, tmp_path):
    import socket

    import httpx

    from ffs.qwen import LocalQwen

    def refuse(*args, **kwargs):
        raise ConnectionRefusedError("network/model access attempted during an offline test")

    for target, name in ((httpx.Client, "send"), (socket.socket, "connect"), (socket, "create_connection"),
                         (LocalQwen, "generate"), (LocalQwen, "preflight")):
        monkeypatch.setattr(target, name, refuse)
    original = ffs.core.write_once
    monkeypatch.setattr(ffs.core, "write_once", lambda path, data: original(path, data)
                        if path.resolve().is_relative_to(tmp_path.resolve()) else (_ for _ in ()).throw(
                            PermissionError(f"write outside tmp_path: {path}")))


SEGS = [
    {"segment_id": "S900-001", "speech_id": "S900",
     "text": "Artificial intelligence will change military planning. AI weapons need a treaty."},
    {"segment_id": "S900-002", "speech_id": "S900",
     "text": "Our ports are expanding. Fisheries matter to our people. Tourism is recovering."},
    {"segment_id": "S900-003", "speech_id": "S900",
     "text": "AI can help farmers predict harvests. Its use in schools is also growing. "
             "These tools must remain affordable."},
]
UNITS = evidence_units(SEGS)


def gate(claims, fid_segs, adj_segs, anchors, links=None, locator_anchors=None):
    fidelity = {"decision": "SUPPORTED", "label": "x", "segment_ids": fid_segs, "claim_sentence_ids": claims}
    locator = {"claim_sentence_ids": claims, "ai_anchor_sentence_ids": locator_anchors or []}
    adjudication = {"disposition": "INCLUDE_ORIGINAL", "label": "x", "segment_ids": adj_segs,
                    "claim_sentence_ids": claims, "ai_anchor_sentence_ids": anchors}
    return final_disposition(fidelity, locator, links or {}, adjudication, UNITS, SEGS)


# --- A: non-explicit adjudication anchors are ignored, not fatal ---------------------------------

def test_A_non_explicit_anchor_is_ignored_when_an_explicit_one_remains():
    assert gate(["S900-001#02"], ["S900-001"], ["S900-001"], ["S900-001#02", "S900-001#01"])
    # S255-D009 pattern: an extra anchor that does not name AI no longer excludes the candidate
    assert gate(["S900-001#02"], ["S900-001"], ["S900-001"], ["S900-001#02", "S900-002#01"])


def test_A_no_explicit_anchor_still_excludes():
    assert not gate(["S900-001#02"], ["S900-001"], ["S900-001"], ["S900-002#01"])
    assert not gate(["S900-001#02"], ["S900-001"], ["S900-001"], [])


# --- B: anchor-only extra segments are tolerated ------------------------------------------------

def test_B_extra_segment_holding_an_explicit_anchor_is_tolerated():
    # S276-B008-T013 pattern: claim in S900-003 (bridged), anchor in S900-001 added to segment_ids
    assert gate(["S900-003#02"], ["S900-003"], ["S900-001", "S900-003"], ["S900-001#01", "S900-003#01"],
                links={"S900-003#02": True}, locator_anchors=["S900-003#01"])


def test_B_extra_segment_without_explicit_anchor_still_excludes():
    assert not gate(["S900-003#02"], ["S900-003"], ["S900-002", "S900-003"], ["S900-003#01"],
                    links={"S900-003#02": True}, locator_anchors=["S900-003#01"])


def test_B_adjudication_must_keep_the_claim_segments():
    assert not gate(["S900-003#02"], ["S900-003"], ["S900-001"], ["S900-001#01"],
                    links={"S900-003#02": True}, locator_anchors=["S900-001#01"])


def test_B_gate_still_requires_a_positive_bridge():
    assert not gate(["S900-003#02"], ["S900-003"], ["S900-001", "S900-003"], ["S900-001#01", "S900-003#01"],
                    links={"S900-003#02": False}, locator_anchors=["S900-003#01"])


# --- Orchestration helpers ----------------------------------------------------------------------

LABEL, CLAIM, SEG = "AI weapons need a treaty", "S900-001#02", "S900-001"
CAND = {"speech_id": "S900", "occurrence_id": "S900-D001", "origin": "discovery", "label": LABEL,
        "segment_ids": [SEG]}


def raw(obj):
    return {"raw": json.dumps(obj)}


def upstream(adjudication_anchors=(CLAIM,), adjudication_times=1):
    return {
        "fidelity": [raw({"decision": "SUPPORTED", "label": LABEL, "segment_ids": [SEG],
                          "claim_sentence_ids": [CLAIM]})],
        "link_locator": [raw({"claim_sentence_ids": [CLAIM], "ai_anchor_sentence_ids": [CLAIM]})],
        "adjudication": [raw({"disposition": "INCLUDE_ORIGINAL", "label": LABEL, "segment_ids": [SEG],
                              "claim_sentence_ids": [CLAIM],
                              "ai_anchor_sentence_ids": list(adjudication_anchors)})] * adjudication_times,
    }


def run(overrides, tmp_path, client=None):
    client = client or ReplayClient([], ReplayProject(), overrides=overrides)
    return validate_one(client, ReplayProject(), tmp_path, CAND, SEGS), client


def stages(client):
    return [r["stage"] for r in client.requests]


def test_A_final_record_and_label_stages_use_only_explicit_anchors(tmp_path):
    overrides = {**upstream(adjudication_anchors=(CLAIM, "S900-002#01")),
                 "label_qa": [raw({"decision": "KEEP", "label": LABEL})]}
    result, client = run(overrides, tmp_path)
    assert result["final"]["disposition"] == "INCLUDE"
    assert result["final"]["ai_anchor_sentence_ids"] == [CLAIM]
    qa = next(r for r in client.requests if r["stage"] == "label_qa")["messages"][1]["content"]
    assert "S900-002#01" not in qa
    assert client.unused_overrides() == {}


# --- A2: no explicit anchor after three attempts is an exclusion, not a technical failure --------

def test_A2_adjudication_without_any_explicit_anchor_is_excluded(tmp_path):
    result, client = run(upstream(adjudication_anchors=("S900-002#01",), adjudication_times=3), tmp_path)
    assert stages(client).count("adjudication") == 3
    assert result["final"]["disposition"] == "EXCLUDE"
    assert result["final"]["label_status"] == "NOT_INCLUDED"
    assert result["adjudication"]["disposition"] == "EXCLUDE"
    assert "does not explicitly name AI" in result["adjudication_failure"]["error"]
    assert client.unused_overrides() == {}


def test_A2_other_adjudication_failures_remain_technical(tmp_path):
    overrides = {**upstream(), "adjudication": [{"raw": "not json"}] * 3}
    with pytest.raises(TechnicalFailure):
        run(overrides, tmp_path)


# --- C: label without AI wording gets the prefix -------------------------------------------------

def test_C_check_prefixes_revised_and_repaired_labels_that_do_not_name_AI():
    cand = {**CAND, "label": LABEL}
    assert check("label_repair", {"label": "Risks of superintelligence"}, cand, SEGS) == \
        {"label": "AI: Risks of superintelligence"}
    assert check("label_qa", {"decision": "REVISE", "label": "Machines must not decide over lives"},
                 cand, SEGS) == {"decision": "REVISE", "label": "AI: Machines must not decide over lives"}
    assert check("label_qa", {"decision": "REVISE", "label": "AI weapons need a global treaty"},
                 cand, SEGS)["label"] == "AI weapons need a global treaty"


def test_C_prefix_counts_toward_the_ten_word_limit():
    ten = "one two three four five six seven eight nine ten"
    with pytest.raises(ValueError, match="11 words; maximum is 10"):
        check("label_repair", {"label": ten}, CAND, SEGS)


def test_C_keep_and_malformed_labels_are_unchanged():
    assert check("label_qa", {"decision": "KEEP", "label": LABEL}, CAND, SEGS)["label"] == LABEL
    with pytest.raises(ValueError, match="KEEP changed the label"):
        check("label_qa", {"decision": "KEEP", "label": "Weapons need a treaty"}, CAND, SEGS)
    with pytest.raises(ValueError, match="invalid label repair answer"):
        check("label_repair", {"label": None}, CAND, SEGS)
    with pytest.raises(ValueError, match="invalid label QA label"):
        check("label_qa", {"decision": "REVISE", "label": " "}, CAND, SEGS)


def test_C_revised_label_without_AI_wording_is_verified_and_included(tmp_path):
    overrides = {**upstream(),
                 "label_qa": [raw({"decision": "REVISE", "label": "Weapons need an international treaty"})],
                 "label_guard": [raw({"accept": True, "reason": ""})],
                 "label_coverage": [raw({"covered": True, "reason": ""})]}
    result, client = run(overrides, tmp_path)
    assert stages(client).count("label_qa") == 1
    assert result["final"]["label"] == "AI: Weapons need an international treaty"
    assert result["final"]["label_status"] == "REVISED_VERIFIED"
    assert client.unused_overrides() == {}


# --- D: verified original label after rejected rewrites -----------------------------------------

def rejected_rewrites(original_guard, original_coverage=None):
    reject = raw({"accept": False, "reason": "adds an unsupported effect"})
    return {**upstream(),
            "label_qa": [raw({"decision": "REVISE", "label": "AI weapons threaten every nation"})],
            "label_repair": [raw({"label": "AI weapons endanger peace"}),
                             raw({"label": "AI weapons cause wars"})],
            "label_guard": [reject, reject, reject, original_guard],
            **({"label_coverage": [original_coverage]} if original_coverage else {})}


def test_D_original_label_accepted_only_after_independent_checks(tmp_path):
    overrides = rejected_rewrites(raw({"accept": True, "reason": ""}), raw({"covered": True, "reason": ""}))
    result, client = run(overrides, tmp_path)
    assert result["final"]["disposition"] == "INCLUDE"
    assert result["final"]["label"] == LABEL
    assert result["final"]["label_status"] == "ORIGINAL_VERIFIED"
    last_guard = [r for r in client.requests if r["stage"] == "label_guard"][-1]["messages"][1]["content"]
    assert last_guard.startswith("REVISED LABEL TO CHECK: " + LABEL + "\n")
    assert (tmp_path / "calls/S900/S900-D001/label_original_check/label_guard.json").exists()
    assert client.unused_overrides() == {}


def test_D_original_label_rejected_by_guard_stays_unresolved(tmp_path):
    result, client = run(rejected_rewrites(raw({"accept": False, "reason": "incomplete"})), tmp_path)
    assert "label_coverage" not in stages(client)
    assert result["final"]["disposition"] == "EXCLUDE"
    assert result["final"]["label_status"] == "UNRESOLVED_LABEL"
    assert client.unused_overrides() == {}


def test_D_original_label_not_covering_a_claim_stays_unresolved(tmp_path):
    overrides = rejected_rewrites(raw({"accept": True, "reason": ""}), raw({"covered": False, "reason": "x"}))
    result, client = run(overrides, tmp_path)
    assert result["final"]["label_status"] == "UNRESOLVED_LABEL"
    assert result["final"]["label"] is None
    assert client.unused_overrides() == {}


# --- R: exact reuse of recorded replies ---------------------------------------------------------

def recorded_run(tmp_path):
    overrides = {**upstream(), "label_qa": [{"raw": "not json"}, raw({"decision": "KEEP", "label": LABEL})]}
    return run(overrides, tmp_path / "source")


def test_R_identical_requests_are_served_from_the_recording_without_model_calls(tmp_path):
    original, _ = recorded_run(tmp_path)
    client = RecordedReplies(NoCallClient(), tmp_path / "source", tmp_path / "target")
    reused, _ = run({}, tmp_path / "target", client=client)
    assert reused == original
    assert client.reused == 5   # fidelity, locator, adjudication, label_qa (invalid + accepted)
    logs = sorted((tmp_path / "target/calls/S900/S900-D001").glob("*_attempt_*.json"))
    assert logs and all(json.loads(p.read_text())["reused_from"] for p in logs)
    invalid = json.loads((tmp_path / "target/calls/S900/S900-D001/label_qa_attempt_001.json").read_text())
    assert invalid["status"] == "invalid" and invalid["reused_from"] == "S900/S900-D001/label_qa_attempt_001.json"


def test_R_a_request_that_differs_by_one_character_goes_to_the_model(tmp_path):
    recorded_run(tmp_path)
    path = tmp_path / "source/calls/S900/S900-D001/adjudication_attempt_001.json"
    log = json.loads(path.read_text())
    log["messages"][1]["content"] += " "
    path.write_text(json.dumps(log))
    inner = ReplayClient([], ReplayProject(), overrides={"adjudication": upstream()["adjudication"]})
    client = RecordedReplies(inner, tmp_path / "source", tmp_path / "target")
    result, _ = run({}, tmp_path / "target", client=client)
    assert stages(inner) == ["adjudication"]
    # same adjudication answer -> identical downstream requests -> both label_qa attempts reused
    assert client.reused == 4 and result["final"]["disposition"] == "INCLUDE"


def test_R_no_reuse_outside_the_target_calls_folder(tmp_path):
    recorded_run(tmp_path)
    client = RecordedReplies(NoCallClient(), tmp_path / "source", tmp_path / "elsewhere")
    assert client.recorded(tmp_path / "target/calls/S900/S900-D001/fidelity_attempt_001.json", []) is None


# --- R in main(): provenance, subsets and explicit retries ---------------------------------------

CONFIG = str(ROOT / "research_config.yaml")
RUN, FOLDER = "ffs-v3.1-e0f0c71fcdae88", "candidates_961866fe0939"


def run_main(out, client, *extra):
    argv = ["--config", CONFIG, "--source-run", RUN, "--candidates-folder", FOLDER, "--output", str(out),
            "--speech-ids", "S108", *extra]
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            main(argv, client=client)
            return 0
        except SystemExit as exc:
            return exc.code


def subset(out):
    from ffs.core import digest
    return out / "subsets" / digest({"speech_ids": ["S108"], "case_ids": None})[:12]


def test_R_main_reuses_a_complete_validation_and_records_its_provenance(tmp_path):
    from test_validation_failures import ScriptedClient
    assert run_main(tmp_path / "a", ScriptedClient()) == 0
    assert run_main(tmp_path / "b", NoCallClient(), "--reuse-calls-from", str(subset(tmp_path / "a"))) == 0
    a, b = subset(tmp_path / "a"), subset(tmp_path / "b")
    ra = json.loads((a / "decisions/S108.json").read_text())
    rb = json.loads((b / "decisions/S108.json").read_text())
    assert ra["results"] == rb["results"]
    ma, mb = (json.loads((x / "validation_manifest.json").read_text()) for x in (a, b))
    assert mb["reused_calls_from"] == ma["validation_id"] and mb["validation_id"] != ma["validation_id"]


def test_R_explicit_retry_never_reuses_recorded_replies(tmp_path):
    from test_validation_failures import ScriptedClient
    assert run_main(tmp_path / "a", ScriptedClient(fail=["S108-D001"])) == 1
    source = str(subset(tmp_path / "a"))
    assert run_main(tmp_path / "b", NoCallClient(), "--reuse-calls-from", source) == 1   # same failure replayed
    fresh = ScriptedClient()
    assert run_main(tmp_path / "b", fresh, "--reuse-calls-from", source, "--retry-technical-failures", "r1") == 0
    assert fresh.calls[:1] == ["fidelity"]   # the retry asked the model again


def test_R_run_py_forwards_reuse_option(monkeypatch):
    import runpy
    import sys

    import ffs.validation
    seen = []
    monkeypatch.setattr(ffs.validation, "main", lambda argv: seen.append(argv))
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", CONFIG, "--phase", "03V", "--source-run", RUN,
                                      "--candidates-folder", FOLDER, "--reuse-calls-from", "validation_v4_x"])
    with pytest.raises(SystemExit):
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
    assert seen and seen[0][-2:] == ["--reuse-calls-from", "validation_v4_x"]


def test_R_source_with_a_different_model_is_refused(tmp_path):
    from test_validation_failures import ScriptedClient
    assert run_main(tmp_path / "a", ScriptedClient()) == 0
    source = subset(tmp_path / "a")
    manifest = json.loads((source / "validation_manifest.json").read_text())
    shutil.copytree(source, tmp_path / "other")
    (tmp_path / "other/validation_manifest.json").write_text(json.dumps({**manifest, "model": "another"}))
    with pytest.raises(ValueError, match="model"):
        run_main(tmp_path / "b", NoCallClient(), "--reuse-calls-from", str(tmp_path / "other"))
