"""Phase 03H: human adjudication of the TECHNICAL_FAILURE candidates a validation could not resolve.

The human decision replaces only the failed model stage; Python applies the same structural rules
as the automatic gate (explicit AI anchor, localized claims, AI-naming label of at most 10 words)
and writes a separate, complete export. Synthetic speech S900 is test data.
"""
import copy

import pytest
import yaml

from ffs.core import sha256_file, write_csv, write_json
from ffs.human_adjudication import adjudicate
from ffs.validation import LEDGER_FIELDS

VID = "f" * 64
SEGMENTS = [
    {"speech_id": "S900", "segment_id": "S900-001",
     "text": "Artificial intelligence will change work. Jobs matter to us."},
    {"speech_id": "S900", "segment_id": "S900-002",
     "text": "Technology moves fast. Therefore, countries must not be left behind."},
]


def row(topic_id, status, **extra):
    base = {"speech_id": "S900", "topic_id": topic_id, "country_code": "XYZ", "year": "2024",
            "origin": "discovery", "candidate_label": "Candidate label", "candidate_segment_ids": "S900-002",
            "status": status, "disposition": status, "final_label": "", "label_status": status,
            "final_segment_ids": "", "claim_sentence_ids": "", "claim_text": "", "ai_anchor_sentence_ids": "",
            "anchor_text": "", "duplicate_of": "", "failure_stage": "", "failure_kind": "",
            "failure_attempts": "", "failure_error": "", "resolved_by_retry": "", "speech_text": "full text"}
    base.update(extra)
    return base


LEDGER = [
    row("S900-D001", "INCLUDE", disposition="INCLUDE", final_label="AI will change work",
        label_status="UNCHANGED", final_segment_ids="S900-001", claim_sentence_ids="S900-001#01",
        claim_text="[S900-001#01] Artificial intelligence will change work.",
        ai_anchor_sentence_ids="S900-001#01",
        anchor_text="[S900-001#01] Artificial intelligence will change work.", candidate_segment_ids="S900-001"),
    row("S900-D002", "TECHNICAL_FAILURE", failure_stage="link_locator", failure_kind="invalid_answers",
        failure_attempts="3", failure_error="invalid ai_anchor_sentence_ids",
        candidate_segment_ids="S900-002"),
    row("S900-D003", "TECHNICAL_FAILURE", failure_stage="bridge_qa", failure_kind="invalid_answers",
        failure_attempts="3", failure_error="invalid competing_sentence_ids"),
    row("S900-D004", "UNRESOLVED_LABEL", disposition="EXCLUDE", candidate_segment_ids="S900-001"),
]


@pytest.fixture
def validation(tmp_path):
    out = tmp_path / "validation_v4_ffffffffffff"
    write_json(out / "validation_manifest.json", {"validation_id": VID})
    folder = out / "exports" / "abc123abc123"
    write_csv(folder / "all_occurrences.csv", LEDGER, LEDGER_FIELDS)
    write_json(folder / "run_summary.json", {"validation_id": VID, "complete": False,
                                             "selected_speeches": 1, "processed_speeches": 1})
    return out


def decisions(validation, **changes):
    doc = {"validation_id": VID, "source_export": "abc123abc123",
           "source_ledger_sha256": sha256_file(validation / "exports/abc123abc123/all_occurrences.csv"),
           "tag": "h1", "reviewer": "test", "date": "2026-11-23",
           "decisions": [
               {"topic_id": "S900-D002", "decision": "INCLUDE",
                "label": "Countries must not be left behind in AI",
                "segment_ids": ["S900-001", "S900-002"], "claim_sentence_ids": ["S900-002#02"],
                "ai_anchor_sentence_ids": ["S900-001#01"], "rationale": "explicit link"},
               {"topic_id": "S900-D003", "decision": "EXCLUDE", "label": None, "segment_ids": [],
                "claim_sentence_ids": [], "ai_anchor_sentence_ids": [], "rationale": "generic technology"}]}
    doc.update(changes)
    return doc


def run(validation, doc):
    return adjudicate(validation, SEGMENTS, yaml.safe_dump(doc, sort_keys=False).encode())


def read_rows(path):
    import csv
    return list(csv.DictReader(path.open(newline="")))


def test_complete_export_replaces_only_the_failed_rows(validation):
    summary = run(validation, decisions(validation))
    out = validation / "human_adjudication" / "h1"
    assert summary["complete"] is True
    assert summary["status_counts"] == {"INCLUDE": 2, "EXCLUDE": 1, "UNRESOLVED_LABEL": 1,
                                        "TECHNICAL_FAILURE": 0, "PENDING": 0}
    assert summary["human_adjudicated"] == {"S900-D002": "INCLUDE", "S900-D003": "EXCLUDE"}
    rows = {r["topic_id"]: r for r in read_rows(out / "all_occurrences.csv")}
    source = {r["topic_id"]: r for r in read_rows(validation / "exports/abc123abc123/all_occurrences.csv")}
    assert rows["S900-D001"] == source["S900-D001"]
    included = rows["S900-D002"]
    assert (included["status"], included["disposition"], included["label_status"], included["resolved_by_retry"]) == (
        "INCLUDE", "HUMAN_INCLUDE", "HUMAN_ADJUDICATED", "human:h1")
    assert included["claim_text"] == "[S900-002#02] Therefore, countries must not be left behind."
    assert included["anchor_text"].startswith("[S900-001#01] Artificial intelligence")
    assert included["failure_stage"] == "link_locator"  # the failure stays visible as evidence
    excluded = rows["S900-D003"]
    assert (excluded["status"], excluded["disposition"], excluded["final_label"]) == (
        "EXCLUDE", "HUMAN_EXCLUDE", "")
    topics = read_rows(out / "topics_final.csv")
    assert [t["topic_id"] for t in topics] == ["S900-D001", "S900-D002"]
    assert summary["ledger_sha256"] == sha256_file(out / "all_occurrences.csv")
    assert summary["topics_sha256"] == sha256_file(out / "topics_final.csv")
    assert (out / "decisions.yaml").exists()
    assert not (validation / "all_occurrences.csv").exists()  # the automatic validation stays untouched


def test_rerun_is_idempotent_but_a_changed_decision_needs_a_new_tag(validation):
    run(validation, decisions(validation))
    run(validation, decisions(validation))
    changed = decisions(validation)
    changed["decisions"][1]["rationale"] = "other"
    with pytest.raises(Exception, match="differs"):
        run(validation, changed)


def test_duplicates_follow_the_export_rule(validation):
    doc = decisions(validation)
    doc["decisions"][0].update(label="AI will change work", segment_ids=["S900-001"],
                               claim_sentence_ids=["S900-001#01"])
    run(validation, doc)
    rows = {r["topic_id"]: r for r in read_rows(validation / "human_adjudication/h1/all_occurrences.csv")}
    assert rows["S900-D002"]["duplicate_of"] == "S900-D001"
    topics = read_rows(validation / "human_adjudication/h1/topics_final.csv")
    assert [t["topic_id"] for t in topics] == ["S900-D001"]


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(validation_id="0" * 64), "validation_id"),
    (lambda d: d.update(source_ledger_sha256="0" * 64), "ledger"),
    (lambda d: d.update(tag="bad tag"), "tag"),
    (lambda d: d["decisions"].pop(), "every unresolved TECHNICAL_FAILURE"),
    (lambda d: d["decisions"].append(copy.deepcopy(d["decisions"][1])), "duplicate"),
    (lambda d: d["decisions"][1].update(topic_id="S900-D001"), "not an unresolved TECHNICAL_FAILURE"),
    (lambda d: d["decisions"][0].update(decision="MAYBE"), "decision"),
    (lambda d: d["decisions"][0].update(rationale=""), "rationale"),
    (lambda d: d["decisions"][0].update(label="Countries must not be left behind"), "name AI"),
    (lambda d: d["decisions"][0].update(label="AI " + "word " * 10), "10 words"),
    (lambda d: d["decisions"][0].update(ai_anchor_sentence_ids=["S900-002#01"]), "explicit AI anchor"),
    (lambda d: d["decisions"][0].update(claim_sentence_ids=["S900-002#09"]), "unknown sentence"),
    (lambda d: d["decisions"][0].update(claim_sentence_ids=[]), "claim"),
    (lambda d: d["decisions"][0].update(segment_ids=["S900-001"]), "segment"),
    (lambda d: d["decisions"][0].update(segment_ids=["S900-002"]), "segment"),
    (lambda d: d["decisions"][1].update(label="AI something"), "EXCLUDE"),
    (lambda d: d.update(source_export="../elsewhere"), "unknown source export"),
    (lambda d: d.update(source_export="human_adjudication/h9"), "unknown source export"),
])
def test_invalid_decisions_are_refused_without_output(validation, mutate, message):
    doc = decisions(validation)
    mutate(doc)
    with pytest.raises(ValueError, match=message):
        run(validation, doc)
    assert not (validation / "human_adjudication").exists()



def test_run_py_forwards_phase_03H(monkeypatch):
    import runpy
    import sys

    import ffs.human_adjudication
    from replay_harness import ROOT
    seen = []
    monkeypatch.setattr(ffs.human_adjudication, "main", lambda argv: seen.append(argv))
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", "research_config.yaml",
                                      "--phase", "03H", "--validation", "validation_v4_x",
                                      "--decisions", "decisions.yaml"])
    with pytest.raises(SystemExit):
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
    assert seen and seen[0][-4:] == ["--validation", "validation_v4_x", "--decisions", "decisions.yaml"]


def test_unresolved_label_is_decided_in_a_chained_pass(validation):
    run(validation, decisions(validation))  # h1 closes the technical failures; S900-D004 stays unresolved
    h1 = validation / "human_adjudication/h1"
    doc = {"validation_id": VID, "source_export": "human_adjudication/h1",
           "source_ledger_sha256": sha256_file(h1 / "all_occurrences.csv"), "tag": "h2", "reviewer": "test",
           "date": "2026-11-24",
           "decisions": [{"topic_id": "S900-D004", "decision": "INCLUDE", "label": "AI changes work that matters",
                          "segment_ids": ["S900-001"], "claim_sentence_ids": ["S900-001#01", "S900-001#02"],
                          "ai_anchor_sentence_ids": ["S900-001#01"], "rationale": "label verified by a person"}]}
    summary = run(validation, doc)
    assert summary["complete"] is True
    assert summary["status_counts"]["UNRESOLVED_LABEL"] == 0 and summary["status_counts"]["INCLUDE"] == 3
    rows = {r["topic_id"]: r for r in read_rows(validation / "human_adjudication/h2/all_occurrences.csv")}
    assert rows["S900-D004"]["resolved_by_retry"] == "human:h2"
    assert rows["S900-D004"]["label_status"] == "HUMAN_ADJUDICATED"
    assert rows["S900-D002"]["resolved_by_retry"] == "human:h1"  # the earlier pass is carried over unchanged
    assert read_rows(h1 / "all_occurrences.csv")[3]["status"] == "UNRESOLVED_LABEL"  # h1 is not rewritten
