"""Phase 03H, final step: the global human check of the labels. It writes the new input of 04C, identical to its source
when no label is revised, and changes only the labels a person revised (REVISE_LABEL)."""
import csv

import pytest
import yaml

from ffs.core import sha256_file
from ffs.human_adjudication import adjudicate
from ffs.verification import verify
from test_human_adjudication import SEGMENTS, VID, decisions, validation  # noqa: F401  (fixture)


def read_rows(path):
    return list(csv.DictReader(path.open(newline="")))


def closed_pass(validation, duplicate=False):
    """A complete 03H pass h1 built by the real code; with duplicate=True S900-D002 duplicates S900-D001."""
    doc = decisions(validation)
    if duplicate:
        doc["decisions"][0].update(label="AI will change work", segment_ids=["S900-001"],
                                   claim_sentence_ids=["S900-001#01"])
    adjudicate(validation, SEGMENTS, yaml.safe_dump(doc, sort_keys=False).encode())
    return validation / "human_adjudication" / "h1"


def verification(validation, *revisions, tag="r1", **changes):
    doc = {"phase": "04V", "validation_id": VID, "source_pass": "h1",
           "source_topics_sha256": sha256_file(validation / "human_adjudication/h1/topics_final.csv"),
           "tag": tag, "reviewer": "test", "date": "2026-11-25", "decisions": list(revisions)}
    doc.update(changes)
    return verify(validation, yaml.safe_dump(doc, sort_keys=False).encode())


def revise(topic_id="S900-D001", previous="AI will change work", label="AI will transform the world of work"):
    return {"topic_id": topic_id, "decision": "REVISE_LABEL", "previous_label": previous, "label": label,
            "rationale": "the original label is too vague"}


def test_without_revisions_the_new_dataset_is_identical(validation):
    h1 = closed_pass(validation)
    summary = verification(validation)
    out = validation / "verification/r1"
    assert summary["identical_to_source"] is True and summary["revised_labels"] == 0 and summary["complete"]
    assert sha256_file(out / "topics_final.csv") == sha256_file(h1 / "topics_final.csv")
    assert sha256_file(out / "all_occurrences.csv") == sha256_file(h1 / "all_occurrences.csv")
    assert read_rows(out / "changes.csv") == [] and (out / "changes.csv").read_text().startswith("topic_id,")
    assert summary["topics_sha256"] == sha256_file(out / "topics_final.csv")


def test_revision_changes_only_the_label(validation):
    h1 = closed_pass(validation)
    summary = verification(validation, revise())
    out = validation / "verification/r1"
    assert summary["identical_to_source"] is False and summary["human_revised"] == {
        "S900-D001": "AI will transform the world of work"}
    before = {r["topic_id"]: r for r in read_rows(h1 / "all_occurrences.csv")}
    after = {r["topic_id"]: r for r in read_rows(out / "all_occurrences.csv")}
    changed = {k for k in after["S900-D001"] if after["S900-D001"][k] != before["S900-D001"][k]}
    assert changed == {"final_label", "label_status", "resolved_by_retry"}
    assert (after["S900-D001"]["label_status"], after["S900-D001"]["resolved_by_retry"]) == ("HUMAN_REVISED", "human:r1")
    assert all(after[t] == before[t] for t in after if t != "S900-D001")
    topics = {t["topic_id"]: t["topic"] for t in read_rows(out / "topics_final.csv")}
    assert topics["S900-D001"] == "AI will transform the world of work"
    [change] = read_rows(out / "changes.csv")
    assert (change["previous_label"], change["label"], change["applied_to"]) == (
        "AI will change work", "AI will transform the world of work", "S900-D001")


def test_revision_keeps_the_trail_of_an_earlier_human_decision(validation):
    closed_pass(validation)
    verification(validation, revise("S900-D002", "Countries must not be left behind in AI", "Countries must keep pace with AI"))
    row = {r["topic_id"]: r for r in read_rows(validation / "verification/r1/all_occurrences.csv")}["S900-D002"]
    assert (row["final_label"], row["resolved_by_retry"]) == ("Countries must keep pace with AI", "human:h1;human:r1")


def test_revision_applies_to_the_duplicates_of_the_topic(validation):
    closed_pass(validation, duplicate=True)
    verification(validation, revise())
    rows = {r["topic_id"]: r for r in read_rows(validation / "verification/r1/all_occurrences.csv")}
    assert rows["S900-D002"]["final_label"] == "AI will transform the world of work"
    assert rows["S900-D002"]["duplicate_of"] == "S900-D001"
    assert [t["topic_id"] for t in read_rows(validation / "verification/r1/topics_final.csv")] == ["S900-D001"]
    assert read_rows(validation / "verification/r1/changes.csv")[0]["applied_to"] == "S900-D001;S900-D002"


def test_a_revised_label_identical_to_another_topic_makes_it_a_duplicate(validation):
    doc = decisions(validation)
    doc["decisions"][0].update(segment_ids=["S900-001"], claim_sentence_ids=["S900-001#01"])
    adjudicate(validation, SEGMENTS, yaml.safe_dump(doc, sort_keys=False).encode())
    verification(validation, revise("S900-D002", "Countries must not be left behind in AI", "AI will change work"))
    rows = {r["topic_id"]: r for r in read_rows(validation / "verification/r1/all_occurrences.csv")}
    assert rows["S900-D002"]["duplicate_of"] == "S900-D001"


def test_rerun_is_idempotent_but_a_changed_file_needs_a_new_tag(validation):
    closed_pass(validation)
    first = verification(validation, revise())
    assert verification(validation, revise()) == first
    with pytest.raises(Exception, match="differs"):
        verification(validation, revise(label="AI reshapes jobs"))


@pytest.mark.parametrize("mutate, message", [
    (lambda r: r.update(topic_id="S900-D003"), "not an included topic"),
    (lambda r: r.update(topic_id="S900-D004"), "not an included topic"),
    (lambda r: r.update(previous_label="AI changes work"), "previous_label"),
    (lambda r: r.update(label="Work will change"), "name AI"),
    (lambda r: r.update(label="AI " + "word " * 10), "10 words"),
    (lambda r: r.update(label="AI will change work"), "equals the current"),
    (lambda r: r.update(rationale=" "), "rationale"),
    (lambda r: r.update(decision="EXCLUDE"), "REVISE_LABEL"),
    (lambda r: r.update(segment_ids=["S900-001"]), "exactly the keys"),
    (lambda r: r.pop("previous_label"), "exactly the keys"),
])
def test_invalid_revisions_are_refused_without_output(validation, mutate, message):
    closed_pass(validation)
    r = revise()
    mutate(r)
    with pytest.raises(ValueError, match=message):
        verification(validation, r)
    assert not (validation / "verification").exists()


@pytest.mark.parametrize("changes, message", [
    ({"phase": "03H"}, "phase"),
    ({"validation_id": "0" * 64}, "validation_id"),
    ({"source_topics_sha256": "0" * 64}, "sha256"),
    ({"source_pass": "h9"}, "unknown source pass"),
    ({"source_pass": "../h1"}, "unknown source pass"),
    ({"tag": "bad tag"}, "tag"),
    ({"decisions": None}, "list"),
])
def test_invalid_headers_are_refused_without_output(validation, changes, message):
    closed_pass(validation)
    with pytest.raises(ValueError, match=message):
        verification(validation, **changes)
    assert not (validation / "verification").exists()


def test_duplicate_decisions_are_refused(validation):
    closed_pass(validation)
    with pytest.raises(ValueError, match="duplicate decision"):
        verification(validation, revise(), revise(label="AI reshapes jobs"))


def test_an_incomplete_source_pass_is_refused(validation):
    closed_pass(validation)
    summary = validation / "human_adjudication/h1/run_summary.json"
    import json
    data = json.loads(summary.read_text()); data["complete"] = False
    summary.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="not a complete pass"):
        verification(validation)


def test_run_py_runs_the_label_check_as_the_final_step_of_03H(monkeypatch):
    import runpy
    import sys

    import ffs.verification
    from replay_harness import ROOT
    seen = []
    monkeypatch.setattr(ffs.verification, "main", lambda argv: seen.append(argv))
    monkeypatch.setattr(sys, "argv", ["run.py", "--phase", "03H", "--validation", "validation_v4_x",
                                      "--decisions", "adjudication/verification_r1.yaml"])
    with pytest.raises(SystemExit):
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
    assert seen and seen[0][-4:] == ["--validation", "validation_v4_x", "--decisions", "adjudication/verification_r1.yaml"]
