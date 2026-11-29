#!/usr/bin/env python3
"""Prepare the final step of 03H, the global label check: a decisions file and a worksheet for checking labels by hand.

  .venv/bin/python tools/label_review_template.py --validation validation_v4_08b695f85aeb --pass h2 --tag r2

Writes two files and calls no model:
  adjudication/verification_<tag>.yaml  the decisions file of the label check, with its header filled in (validation_id, source
                                        03H pass, SHA-256 of its topics_final.csv) and no decision yet; versioned
  label_review_<pass>.csv               a worksheet (not versioned): one row per included topic, with its label next
                                        to the claim and anchor sentences it comes from, and empty review columns

Each approved revision is then added to the YAML file as
  - topic_id: S316-D002
    decision: REVISE_LABEL
    previous_label: <the label exactly as it is now>
    label: <the new label: at most 10 words, naming AI>
    rationale: <why the label was wrong>
and applied with: run.py --phase 03H --validation <validation> --decisions adjudication/verification_<tag>.yaml
With no decision, the label check writes a dataset identical to the source; 04C then runs with --verification <tag>.
Neither file is overwritten if it already exists.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from ffs.core import read_json, sha256_file  # noqa: E402

SHEET_FIELDS = ["topic_id", "speech_id", "country_code", "year", "label", "claim_text", "anchor_text",
                "critical", "proposed_label", "note"]


def validation_folder(name: str) -> Path:
    path = Path(name)
    if path.is_dir():
        return path.resolve()
    source_run = yaml.safe_load((ROOT / "refinement_config.yaml").read_text())["source_run"]
    return ROOT / "runs" / source_run / "03" / name


def template(validation_id: str, source_pass: str, topics_sha256: str, tag: str, today: str) -> str:
    return f"""# Phase 03H, final step (label check {tag}): human check of all labels of the dataset of pass {source_pass}.
# One REVISE_LABEL decision per label judged critical, each approved case by case. Only the label changes;
# previous_label must be the current label exactly. With no decision the new dataset is identical. Apply with:
#   .venv/bin/python run.py --phase 03H --validation <validation> --decisions adjudication/verification_{tag}.yaml
# (the field phase: 04V below is the identifier of label-check files; keep it as it is)
phase: 04V
validation_id: {validation_id}
source_pass: {source_pass}
source_topics_sha256: {topics_sha256}
tag: {tag}
reviewer: FILL IN
date: '{today}'
decisions: []
# Example (replace the empty list above with entries like this one):
#  - topic_id: S000-D001
#    decision: REVISE_LABEL
#    previous_label: The label exactly as it is now
#    label: The corrected label naming AI
#    rationale: Why the current label misrepresents the claim sentences.
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validation", required=True, help="validation folder name under the source run, or a path")
    ap.add_argument("--pass", dest="source_pass", required=True, help="03H pass whose dataset is checked (e.g. h2)")
    ap.add_argument("--tag", required=True, help="tag of the new label check (e.g. r3)")
    ap.add_argument("--decisions-dir", default=str(ROOT / "adjudication"))
    ap.add_argument("--sheet-dir", default=str(ROOT))
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", args.tag):
        ap.error("--tag must be 1-40 characters [A-Za-z0-9_.-]")

    validation = validation_folder(args.validation)
    source = validation / "human_adjudication" / args.source_pass
    if not (source / "all_occurrences.csv").exists():
        raise SystemExit(f"no human adjudication pass {args.source_pass!r} in {validation}")
    if (validation / "verification" / args.tag).exists():
        raise SystemExit(f"verification {args.tag!r} already exists in {validation}: choose a new --tag")
    decisions = Path(args.decisions_dir) / f"verification_{args.tag}.yaml"
    sheet = Path(args.sheet_dir) / f"label_review_{args.source_pass}.csv"
    for path in (decisions, sheet):
        if path.exists():
            raise SystemExit(f"{path} already exists: it is not overwritten")

    validation_id = read_json(validation / "validation_manifest.json")["validation_id"]
    text = template(validation_id, args.source_pass, sha256_file(source / "topics_final.csv"), args.tag,
                    datetime.date.today().isoformat())
    with (source / "topics_final.csv").open(newline="", encoding="utf-8") as f:
        topics = list(csv.DictReader(f))
    decisions.parent.mkdir(parents=True, exist_ok=True)
    decisions.write_text(text, encoding="utf-8")
    with sheet.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_FIELDS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for t in topics:
            w.writerow({**t, "label": t["topic"]})
    print({"decisions": str(decisions), "worksheet": str(sheet), "topics": len(topics)})
    return decisions, sheet


if __name__ == "__main__":
    main()
