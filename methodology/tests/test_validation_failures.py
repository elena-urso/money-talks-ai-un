"""TECHNICAL_FAILURE handling in ffs.validation.main: per-candidate failures, infrastructure stops,
resume, explicit retry and export. Model answers are scripted (synthetic) or replayed recordings;
all outputs go to tmp_path. runs/ is read only."""
import contextlib
import csv
import io
import json

import httpx
import pytest

import ffs.validation as validation
from ffs.core import digest
from ffs.qwen import ContextOverflow, QwenReply
from ffs.validation import PROMPTS, TechnicalFailure, ask, main
from replay_harness import ROOT, ReplayClient, ReplayProject, load_case

CONFIG = str(ROOT / "research_config.yaml")
RUN = "ffs-v3.1-e0f0c71fcdae88"
FOLDER = "candidates_961866fe0939"
S108 = ["S108-D001", "S108-D002", "S108-B005-T001", "S108-B005-T002", "S108-B005-T003"]
STAGE_BY_PROMPT = {(ROOT / path).read_text(): stage for stage, path in PROMPTS.items()}


class ScriptedClient:
    """Negative path for every candidate (fidelity UNSUPPORTED, no locator anchor) -> EXCLUDE.
    Candidates in ``fail`` get invalid JSON at fidelity -> TECHNICAL_FAILURE."""

    def __init__(self, fail=(), interrupt_at=None, error=None):
        self.fail, self.interrupt_at, self.error, self.calls = set(fail), interrupt_at, error, []

    def preflight(self, messages, budget, minimum_output_tokens=0):
        return {"output_budget": budget}

    def generate(self, messages, budget):
        stage = STAGE_BY_PROMPT[messages[0]["content"]]
        self.calls.append(stage)
        if self.error:
            raise self.error
        if self.interrupt_at is not None and len(self.calls) > self.interrupt_at:
            raise KeyboardInterrupt
        user = messages[1]["content"]
        if stage == "fidelity" and any(f'"occurrence_id": "{oid}"' in user for oid in self.fail):
            raw = "not json"
        elif stage == "fidelity":
            raw = json.dumps({"decision": "UNSUPPORTED", "label": None, "segment_ids": [], "claim_sentence_ids": []})
        elif stage == "link_locator":
            raw = json.dumps({"claim_sentence_ids": [], "ai_anchor_sentence_ids": []})
        else:
            raise AssertionError(f"unexpected stage {stage}")
        return QwenReply(raw=raw, finish_reason="stop", usage={}, served_model="scripted",
                         duration_seconds=0.0, response_id=None)


LAST = {}


def run(tmp_path, client, *extra, speech="S108"):
    """Run validation main(); returns the exit code and keeps the printed summary in LAST."""
    argv = ["--config", CONFIG, "--source-run", RUN, "--candidates-folder", FOLDER,
            "--output", str(tmp_path / "out"), "--speech-ids", speech, *extra]
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            main(argv, client=client)
        code = 0
    except SystemExit as exc:
        code = exc.code
    finally:
        lines = [l for l in buffer.getvalue().splitlines() if l.startswith("{") and "export_folder" in l]
        LAST.clear()
        LAST.update(json.loads(lines[-1]) if lines else {})
    return code


def subset_dir(tmp_path, speech="S108"):
    return tmp_path / "out" / "subsets" / digest({"speech_ids": [speech], "case_ids": None})[:12]


def summary_and_ledger(out):
    latest = out / LAST["export_folder"]   # the export written by the last run()
    summary = json.loads((latest / "run_summary.json").read_text())
    ledger = list(csv.DictReader(io.StringIO((latest / "all_occurrences.csv").read_text())))
    topics = list(csv.DictReader(io.StringIO((latest / "topics_final.csv").read_text())))
    return summary, ledger, topics


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network access in an offline test")
    monkeypatch.setattr(httpx.Client, "send", refuse)


# --- Per-candidate technical failures --------------------------------------------------------

@pytest.mark.parametrize("position", [0, 2, 4], ids=["first", "intermediate", "last"])
def test_one_failure_does_not_lose_the_other_candidates_of_the_speech(tmp_path, position):
    failed = S108[position]
    code = run(tmp_path, ScriptedClient(fail=[failed]))
    out = subset_dir(tmp_path)
    assert code == 1   # incomplete: an unresolved technical failure remains
    decision = json.loads((out / "decisions" / "S108.json").read_text())
    assert [r["candidate"]["occurrence_id"] for r in decision["results"]] == S108
    statuses = {r["candidate"]["occurrence_id"]: r["final"]["disposition"] for r in decision["results"]}
    assert statuses[failed] == "TECHNICAL_FAILURE"
    assert all(v == "EXCLUDE" for k, v in statuses.items() if k != failed)
    failure = next(r for r in decision["results"] if r["candidate"]["occurrence_id"] == failed)["technical_failure"]
    assert failure["stage"] == "fidelity" and failure["attempts"] == 3 and failure["kind"] == "invalid_answers"
    assert "Not a single valid JSON object" in failure["error"]
    summary, ledger, topics = summary_and_ledger(out)
    assert summary["complete"] is False and summary["processed_speeches"] == 1
    assert summary["status_counts"] == {"INCLUDE": 0, "EXCLUDE": 4, "UNRESOLVED_LABEL": 0,
                                        "TECHNICAL_FAILURE": 1, "PENDING": 0}
    assert summary["unresolved_technical_failures"] == [failed] and summary["candidates_to_resolve"] == 1
    row = next(r for r in ledger if r["topic_id"] == failed)
    assert (row["status"], row["failure_stage"], row["failure_attempts"]) == ("TECHNICAL_FAILURE", "fidelity", "3")
    assert not (out / "topics_final.csv").exists(), "root files are written only when complete"


def test_status_categories_are_distinct():
    base = {"candidate": {}, "final": {"disposition": "EXCLUDE", "label_status": "NOT_INCLUDED"}}
    assert validation.final_status(base) == "EXCLUDE"
    assert validation.final_status({**base, "final": {"disposition": "EXCLUDE", "label_status": "UNRESOLVED_LABEL"}}) \
        == "UNRESOLVED_LABEL"
    assert validation.final_status({**base, "final": {"disposition": "TECHNICAL_FAILURE"}}) == "TECHNICAL_FAILURE"
    assert validation.final_status({**base, "final": {"disposition": "INCLUDE"}}) == "INCLUDE"


# --- Infrastructure errors stop the run ------------------------------------------------------

def test_unreachable_model_server_stops_without_recording_failures(tmp_path):
    with pytest.raises(httpx.ConnectError):
        run(tmp_path, ScriptedClient(error=httpx.ConnectError("LM Studio not reachable")))
    out = subset_dir(tmp_path)
    assert not (out / "decisions").exists() and not (out / "technical_failures").exists()


def test_disk_error_stops_the_run(tmp_path, monkeypatch):
    original = validation.write_json

    def failing(path, obj):
        if "decisions" in path.parts:
            raise OSError("disk full")
        return original(path, obj)

    monkeypatch.setattr(validation, "write_json", failing)
    with pytest.raises(OSError, match="disk full"):
        run(tmp_path, ScriptedClient())


def test_cache_incompatibility_stops_the_run(tmp_path):
    out = subset_dir(tmp_path)
    corrupted = out / "calls" / "S108" / "S108-D001" / "fidelity.json"
    corrupted.parent.mkdir(parents=True)
    corrupted.write_text(json.dumps({"request_digest": "not-this-request", "raw": "{}", "parsed": {}}))
    with pytest.raises(ValueError, match="cached validation input does not match"):
        run(tmp_path, ScriptedClient())
    assert not (out / "technical_failures").exists()


def test_unknown_input_stops_before_any_call(tmp_path):
    client = ScriptedClient()
    with pytest.raises(ValueError, match="unknown or empty speech selection"):
        run(tmp_path, client, speech="S999")
    assert client.calls == []


# --- Resume and ledger integrity -------------------------------------------------------------

def test_interrupted_run_resumes_to_the_same_ledger(tmp_path):
    ref_client = ScriptedClient(fail=["S108-B005-T001"])
    reference = run(tmp_path / "ref", ref_client)
    ref_summary, ref_ledger, _ = summary_and_ledger(subset_dir(tmp_path / "ref"))
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, ScriptedClient(fail=["S108-B005-T001"], interrupt_at=7))
    assert not (subset_dir(tmp_path) / "decisions").exists()
    resumed = ScriptedClient(fail=["S108-B005-T001"])
    assert run(tmp_path, resumed) == reference == 1
    summary, ledger, _ = summary_and_ledger(subset_dir(tmp_path))
    assert ledger == ref_ledger and summary["status_counts"] == ref_summary["status_counts"]
    # Exactly the 7 calls answered before the interruption are not asked again.
    assert len(resumed.calls) == len(ref_client.calls) - 7


def test_rerun_after_completion_makes_no_call_and_rewrites_nothing(tmp_path):
    run(tmp_path, ScriptedClient(fail=["S108-D002"]))
    out = subset_dir(tmp_path)
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    client = ScriptedClient(error=AssertionError("no call expected"))
    assert run(tmp_path, client) == 1 and client.calls == []
    after = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert after == before


def test_interrupted_retry_sequence_resumes_from_recorded_attempts(tmp_path):
    case = load_case("S227-D001")
    folder = tmp_path / "calls" / "S227" / "S227-D001"
    bad = ReplayClient([], ReplayProject(), overrides={"fidelity": [{"raw": "not json"}]})
    with pytest.raises(AssertionError):
        # After one invalid attempt the client has no more scripted answers -> interruption.
        ask(_Strict(bad), ReplayProject(), "fidelity", "USER", folder, case["candidate"], case["segments"])
    assert (folder / "fidelity_attempt_001.json").exists() and not (folder / "fidelity.json").exists()
    good = case["recorded_result"]["fidelity_raw"]          # a recorded, valid fidelity answer
    client = ReplayClient([], ReplayProject(), overrides={"fidelity": [{"raw": json.dumps(good)}]})
    parsed = ask(client, ReplayProject(), "fidelity", "USER", folder, case["candidate"], case["segments"])
    assert parsed == good and len(client.requests) == 1
    assert "TECHNICAL RETRY" in client.requests[0]["messages"][1]["content"]   # attempt 2, not a restart
    assert (folder / "fidelity_attempt_002.json").exists()


class _Strict:
    def __init__(self, inner):
        self.inner = inner

    def preflight(self, *a, **k):
        return self.inner.preflight(*a, **k)

    def generate(self, messages, budget):
        if not self.inner._overrides.get("fidelity"):
            raise AssertionError("interrupted")
        return self.inner.generate(messages, budget)


def test_context_overflow_is_a_candidate_technical_failure(tmp_path):
    case = load_case("S227-D001")

    class Overflow(ScriptedClient):
        def preflight(self, messages, budget, minimum_output_tokens=0):
            raise ContextOverflow("request exceeds context")

    with pytest.raises(TechnicalFailure) as info:
        ask(Overflow(), ReplayProject(), "fidelity", "USER", tmp_path / "calls" / "S227" / "S227-D001",
            case["candidate"], case["segments"])
    assert info.value.record["kind"] == "context_overflow" and info.value.record["attempts"] == 0


# --- Explicit retry procedure ----------------------------------------------------------------

def test_explicit_retry_resolves_a_failure_without_rewriting_history(tmp_path):
    run(tmp_path, ScriptedClient(fail=["S108-D002"]))
    out = subset_dir(tmp_path)
    decision_bytes = (out / "decisions" / "S108.json").read_bytes()
    marker_bytes = (out / "technical_failures" / "S108-D002.json").read_bytes()
    assert run(tmp_path, ScriptedClient(fail=["S108-D002"]), "--retry-technical-failures", "r1") == 1
    assert (out / "technical_retries" / "r1" / "technical_failures" / "S108-D002.json").exists()
    assert run(tmp_path, ScriptedClient(), "--retry-technical-failures", "r2") == 0
    assert (out / "decisions" / "S108.json").read_bytes() == decision_bytes
    assert (out / "technical_failures" / "S108-D002.json").read_bytes() == marker_bytes
    summary, ledger, _ = summary_and_ledger(out)
    assert summary["complete"] is True and summary["status_counts"]["TECHNICAL_FAILURE"] == 0
    row = next(r for r in ledger if r["topic_id"] == "S108-D002")
    assert (row["status"], row["resolved_by_retry"], row["failure_stage"]) == ("EXCLUDE", "r2", "fidelity")
    assert (out / "run_summary.json").exists() and (out / "all_occurrences.csv").exists()


def test_retry_tag_is_validated(tmp_path):
    run(tmp_path, ScriptedClient(fail=["S108-D002"]))
    with pytest.raises(ValueError, match="retry tag"):
        run(tmp_path, ScriptedClient(), "--retry-technical-failures", "../escape")


# --- Export with real recorded answers ---------------------------------------------------------

def test_complete_export_with_recorded_answers(tmp_path):
    calls = load_case("S102-D001")["calls"] + load_case("S102-B006-T001")["calls"]
    assert run(tmp_path, ReplayClient(calls, ReplayProject()), speech="S102") == 0
    out = subset_dir(tmp_path, "S102")
    summary = json.loads((out / "run_summary.json").read_text())
    assert summary["complete"] is True and summary["status_counts"]["INCLUDE"] == 1
    assert summary["status_counts"]["EXCLUDE"] == 1
    topics = list(csv.DictReader(io.StringIO((out / "topics_final.csv").read_text())))
    assert [t["topic_id"] for t in topics] == ["S102-B006-T001"]
    t = topics[0]
    assert t["claim_sentence_ids"] == "S102-013#03" and t["claim_text"].startswith("[S102-013#03] Their ability")
    assert t["ai_anchor_sentence_ids"] == "S102-013#02" and "artificial intelligence" in t["anchor_text"]
    assert t["year"] and t["country_code"] and t["speech_text"]
    ledger = list(csv.DictReader(io.StringIO((out / "all_occurrences.csv").read_text())))
    assert {r["topic_id"]: r["status"] for r in ledger} == {"S102-D001": "EXCLUDE", "S102-B006-T001": "INCLUDE"}


def test_storage_error_while_logging_a_call_stops_the_run_without_failure_markers(tmp_path, monkeypatch):
    original = validation.write_json

    def failing(path, obj):
        if "calls" in path.parts:
            raise OSError("disk error")
        return original(path, obj)

    monkeypatch.setattr(validation, "write_json", failing)
    with pytest.raises(OSError, match="disk error"):
        run(tmp_path, ScriptedClient())
    assert not (subset_dir(tmp_path) / "technical_failures").exists()


def test_three_recorded_invalid_attempts_replay_as_failure_without_calls(tmp_path):
    case = load_case("S227-D001")
    folder = tmp_path / "calls" / "S227" / "S227-D001"
    bad = ReplayClient([], ReplayProject(), overrides={"fidelity": [{"raw": "not json"}] * 3})
    with pytest.raises(TechnicalFailure):
        ask(bad, ReplayProject(), "fidelity", "USER", folder, case["candidate"], case["segments"])
    silent = ScriptedClient(error=AssertionError("no call expected"))
    with pytest.raises(TechnicalFailure) as info:
        ask(silent, ReplayProject(), "fidelity", "USER", folder, case["candidate"], case["segments"])
    assert silent.calls == [] and info.value.record["attempts"] == 3


def test_recorded_attempt_for_another_request_is_rejected(tmp_path):
    case = load_case("S227-D001")
    folder = tmp_path / "calls" / "S227" / "S227-D001"
    folder.mkdir(parents=True)
    (folder / "fidelity_attempt_001.json").write_text(json.dumps({"request_digest": "other", "status": "invalid",
                                                                  "error": "x"}))
    with pytest.raises(ValueError, match="cached validation input does not match"):
        ask(ScriptedClient(), ReplayProject(), "fidelity", "USER", folder, case["candidate"], case["segments"])


def test_context_overflow_in_main_is_recorded_and_the_speech_continues(tmp_path):
    class OverflowFor(ScriptedClient):
        def preflight(self, messages, budget, minimum_output_tokens=0):
            if '"occurrence_id": "S108-B005-T002"' in messages[1]["content"]:
                raise ContextOverflow("request exceeds context")
            return super().preflight(messages, budget, minimum_output_tokens)

    assert run(tmp_path, OverflowFor()) == 1
    decision = json.loads((subset_dir(tmp_path) / "decisions" / "S108.json").read_text())
    failed = [r for r in decision["results"] if r["final"]["disposition"] == "TECHNICAL_FAILURE"]
    assert [r["candidate"]["occurrence_id"] for r in failed] == ["S108-B005-T002"]
    assert failed[0]["technical_failure"]["kind"] == "context_overflow"
    assert sum(r["final"]["disposition"] == "EXCLUDE" for r in decision["results"]) == 4


def test_output_folder_with_an_older_export_format_is_refused_before_any_call(tmp_path):
    out = subset_dir(tmp_path)
    out.mkdir(parents=True)
    (out / "run_summary.json").write_text(json.dumps({"all_candidates_complete": True, "failures": []}))
    client = ScriptedClient()
    with pytest.raises(ValueError, match="older export format"):
        run(tmp_path, client)
    assert client.calls == []


def test_year_column_holds_the_four_digit_year(tmp_path):
    calls = load_case("S102-D001")["calls"] + load_case("S102-B006-T001")["calls"]
    run(tmp_path, ReplayClient(calls, ReplayProject()), speech="S102")
    master = {s["speech_id"]: s for s in json.loads((ROOT / "runs" / RUN / "02" / "master_speeches.json").read_text())}
    _, ledger, _ = summary_and_ledger(subset_dir(tmp_path, "S102"))
    assert {r["year"] for r in ledger} == {master["S102"]["metadata"]["date"][:4]}
