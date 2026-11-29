"""tools/label_review_template.py prepares a label check (final step of 03H) that the code accepts as it is."""
import csv
import importlib.util

import pytest
import yaml

from ffs.core import sha256_file, write_csv, write_json
from ffs.verification import verify
from ffs.validation import LEDGER_FIELDS, TOPIC_FIELDS
from test_human_adjudication import LEDGER, VID

from replay_harness import ROOT

spec = importlib.util.spec_from_file_location("label_review_template", ROOT / "tools" / "label_review_template.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


@pytest.fixture
def validation(tmp_path):
    out = tmp_path / "validation_v4_ffffffffffff"
    write_json(out / "validation_manifest.json", {"validation_id": VID})
    h2 = out / "human_adjudication" / "h2"
    write_csv(h2 / "all_occurrences.csv", [LEDGER[0], LEDGER[3]], LEDGER_FIELDS)  # a closed pass: no failures
    write_csv(h2 / "topics_final.csv", [{**LEDGER[0], "topic": LEDGER[0]["final_label"],
                                         "segment_ids": LEDGER[0]["final_segment_ids"]}], TOPIC_FIELDS)
    write_json(h2 / "run_summary.json", {"validation_id": VID, "complete": True,
                                          "ledger_sha256": sha256_file(h2 / "all_occurrences.csv"),
                                          "topics_sha256": sha256_file(h2 / "topics_final.csv")})
    return out


def args(validation, tmp_path):
    return ["--validation", str(validation), "--pass", "h2", "--tag", "r1",
            "--decisions-dir", str(tmp_path / "adj"), "--sheet-dir", str(tmp_path)]


def test_template_and_worksheet(validation, tmp_path):
    decisions, sheet = tool.main(args(validation, tmp_path))
    doc = yaml.safe_load(decisions.read_text())
    assert decisions.name == "verification_r1.yaml" and doc["phase"] == "04V"
    assert doc["validation_id"] == VID and doc["source_pass"] == "h2" and doc["tag"] == "r1"
    assert doc["source_topics_sha256"] == sha256_file(validation / "human_adjudication/h2/topics_final.csv")
    assert doc["decisions"] == []
    rows = list(csv.DictReader(sheet.open(newline="")))
    assert [(r["topic_id"], r["label"]) for r in rows] == [("S900-D001", "AI will change work")]
    assert rows[0]["claim_text"].startswith("[S900-001#01]") and rows[0]["proposed_label"] == ""


def test_filled_template_is_accepted_by_the_label_check(validation, tmp_path):
    decisions, _ = tool.main(args(validation, tmp_path))
    doc = yaml.safe_load(decisions.read_text())
    doc.update(reviewer="test", decisions=[{"topic_id": "S900-D001", "decision": "REVISE_LABEL",
                                             "previous_label": "AI will change work",
                                             "label": "AI will transform work", "rationale": "more precise"}])
    summary = verify(validation, yaml.safe_dump(doc, sort_keys=False).encode())
    assert summary["human_revised"] == {"S900-D001": "AI will transform work"}


def test_empty_template_gives_an_identical_dataset(validation, tmp_path):
    decisions, _ = tool.main(args(validation, tmp_path))
    summary = verify(validation, decisions.read_bytes())
    assert summary["identical_to_source"] is True


def test_never_overwrites(validation, tmp_path):
    tool.main(args(validation, tmp_path))
    with pytest.raises(SystemExit, match="not overwritten"):
        tool.main(args(validation, tmp_path))


def test_refuses_an_existing_pass_or_a_missing_source(validation, tmp_path):
    (validation / "verification" / "r1").mkdir(parents=True)
    with pytest.raises(SystemExit, match="already exists"):
        tool.main(args(validation, tmp_path))
    with pytest.raises(SystemExit, match="no human adjudication pass"):
        tool.main(["--validation", str(validation), "--pass", "h9", "--tag", "h4",
                   "--decisions-dir", str(tmp_path / "adj"), "--sheet-dir", str(tmp_path)])
