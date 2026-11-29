"""Phase 03H, final step: global human check of all labels before the macroarguments (04C).

After the unresolved cases are closed (03H passes h1, h2), this step reads the topics_final.csv of the last pass and
writes a NEW dataset, the only input of 04C. A person checks every label by hand and records, in a versioned YAML
file, the labels the sentences do not support and their correction (REVISE_LABEL); with no decision the
new dataset is byte-identical to its source. Only labels change: evidence, segments and status stay as they are.

A decision has topic_id, decision: REVISE_LABEL, previous_label, label and rationale. Python checks that the
topic is included in the source, that previous_label is its current label exactly (no revision of a superseded
version), and that the new label differs from it, has at most 10 words and names AI. A revision also applies to
the duplicates of the topic, and duplicates are recomputed with the export rule. Output, write-once, in
<validation>/verification/<tag>/: topics_final.csv, all_occurrences.csv, changes.csv (one row per revised label,
for the manual check), decisions.yaml and run_summary.json. No model call is made.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import yaml

from ffs.core import Project, digest, read_json, sha256_file, write_csv, write_json, write_once
from ffs.refinement import ai_specific_label
from ffs.validation import LEDGER_FIELDS, STATUSES, TOPIC_FIELDS

LABEL_MAX_WORDS = 10
HEADER = {"phase", "validation_id", "source_pass", "source_topics_sha256", "tag", "reviewer", "date", "decisions"}
DECISION = {"topic_id", "decision", "previous_label", "label", "rationale"}
CHANGE_FIELDS = ["topic_id", "speech_id", "country_code", "year", "previous_label", "label", "rationale",
                 "applied_to"]
TAG = r"[A-Za-z0-9_.-]{1,40}"


def check_decision(d, current):
    if not isinstance(d, dict) or set(d) != DECISION:
        raise ValueError(f"each decision needs exactly the keys {sorted(DECISION)}")
    tid = d["topic_id"]
    if d["decision"] != "REVISE_LABEL":
        raise ValueError(f"{tid}: decision must be REVISE_LABEL")
    if not isinstance(d["rationale"], str) or not d["rationale"].strip():
        raise ValueError(f"{tid}: a rationale is required")
    if tid not in current:
        raise ValueError(f"{tid} is not an included topic of the source dataset: only its label can be revised")
    if d["previous_label"] != current[tid]:
        raise ValueError(f"{tid}: previous_label does not match the current label {current[tid]!r}")
    label = d["label"]
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"{tid}: the decision needs a label")
    if len(label.split()) > LABEL_MAX_WORDS:
        raise ValueError(f"{tid}: label has more than {LABEL_MAX_WORDS} words")
    if not ai_specific_label(label):
        raise ValueError(f"{tid}: label does not name AI")
    if label == d["previous_label"]:
        raise ValueError(f"{tid}: the revised label equals the current one")


def verify(validation_dir, decisions_bytes):
    """Apply the decisions file to the 03H pass it names; return the summary of the new dataset."""
    validation_dir = Path(validation_dir)
    doc = yaml.safe_load(decisions_bytes)
    if not isinstance(doc, dict) or set(doc) != HEADER:
        raise ValueError(f"decisions file needs exactly the keys {sorted(HEADER)}")
    if doc["phase"] != "04V":
        raise ValueError("phase must be 04V (the identifier recorded in label-check decision files)")
    manifest = read_json(validation_dir / "validation_manifest.json")
    if doc["validation_id"] != manifest["validation_id"]:
        raise ValueError("validation_id does not match the validation manifest")
    tag, source_pass = doc["tag"], doc["source_pass"]
    if not isinstance(tag, str) or not re.fullmatch(TAG, tag):
        raise ValueError("tag must be 1-40 characters [A-Za-z0-9_.-]")
    if not isinstance(source_pass, str) or not re.fullmatch(TAG, source_pass):
        raise ValueError(f"unknown source pass: {source_pass}")
    source = validation_dir / "human_adjudication" / source_pass
    if not (source / "run_summary.json").exists():
        raise ValueError(f"unknown source pass: {source_pass}")
    summary = read_json(source / "run_summary.json")
    if summary.get("validation_id") != manifest["validation_id"] or not summary.get("complete"):
        raise ValueError(f"source pass {source_pass} is not a complete pass of this validation")
    if sha256_file(source / "topics_final.csv") != doc["source_topics_sha256"] or \
            summary.get("topics_sha256") != doc["source_topics_sha256"]:
        raise ValueError("source topics_final.csv sha256 does not match the decisions file")
    if sha256_file(source / "all_occurrences.csv") != summary.get("ledger_sha256"):
        raise ValueError("source all_occurrences.csv does not match its run_summary.json")
    decisions = doc["decisions"]
    if not isinstance(decisions, list):
        raise ValueError("decisions must be a list (empty when no label is revised)")

    rows = list(csv.DictReader((source / "all_occurrences.csv").open(newline="", encoding="utf-8")))
    current = {r["topic_id"]: r["final_label"] for r in rows if r["status"] == "INCLUDE" and not r["duplicate_of"]}
    revised = {}
    for d in decisions:
        check_decision(d, current)
        if d["topic_id"] in revised:
            raise ValueError(f"duplicate decision for {d['topic_id']}")
        revised[d["topic_id"]] = d

    ledger, topics, counts = [], [], {s: 0 for s in STATUSES}
    applied = {tid: [] for tid in revised}
    seen, speech = {}, None
    for r in rows:
        r = dict(r)
        if r["speech_id"] != speech:  # duplicates are detected within a speech, as in the 03V/03H export
            seen, speech = {}, r["speech_id"]
        target = r["topic_id"] if r["topic_id"] in revised else r["duplicate_of"]
        if target in revised:  # a revised label also applies to the duplicates of that topic
            trail = r["resolved_by_retry"]
            r.update({"final_label": revised[target]["label"], "label_status": "HUMAN_REVISED",
                      "resolved_by_retry": f"{trail};human:{tag}" if trail else f"human:{tag}"})
            applied[target].append(r["topic_id"])
        counts[r["status"]] += 1
        key = (r["final_label"], r["final_segment_ids"]) if r["status"] == "INCLUDE" else None
        r["duplicate_of"] = seen.get(key, "") if key else ""
        if key and key not in seen:
            seen[key] = r["topic_id"]
        ledger.append(r)
        if r["status"] == "INCLUDE" and not r["duplicate_of"]:
            topics.append({**{k: r[k] for k in TOPIC_FIELDS if k in r}, "topic": r["final_label"],
                           "segment_ids": r["final_segment_ids"]})

    index = {r["topic_id"]: r for r in rows}
    changes = [{"topic_id": tid, "speech_id": index[tid]["speech_id"], "country_code": index[tid]["country_code"],
                "year": index[tid]["year"], "previous_label": d["previous_label"], "label": d["label"],
                "rationale": d["rationale"], "applied_to": ";".join(applied[tid])} for tid, d in revised.items()]

    out = validation_dir / "verification" / tag
    write_once(out / "decisions.yaml", decisions_bytes)
    write_csv(out / "all_occurrences.csv", ledger, LEDGER_FIELDS)
    write_csv(out / "topics_final.csv", topics, TOPIC_FIELDS)
    write_csv(out / "changes.csv", changes, CHANGE_FIELDS)
    topics_sha256 = sha256_file(out / "topics_final.csv")
    result = {"validation_id": manifest["validation_id"], "phase": "04V human verification", "tag": tag,
              "source_pass": source_pass, "source_topics_sha256": doc["source_topics_sha256"],
              "decisions_sha256": sha256_file(out / "decisions.yaml"), "reviewer": doc["reviewer"],
              "date": str(doc["date"]), "complete": True, "revised_labels": len(revised),
              "human_revised": {tid: d["label"] for tid, d in revised.items()},
              "identical_to_source": topics_sha256 == doc["source_topics_sha256"],
              "status_counts": counts, "validated_topics": len(topics),
              "ledger_sha256": sha256_file(out / "all_occurrences.csv"), "topics_sha256": topics_sha256,
              "changes_sha256": sha256_file(out / "changes.csv"),
              "export_id": digest({"ledger": ledger, "topics": topics})[:12]}
    write_json(out / "run_summary.json", result)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="research_config.yaml")
    ap.add_argument("--workflow-config", default="refinement_config.yaml")
    ap.add_argument("--source-run")
    ap.add_argument("--validation", required=True, help="validation folder name under <run>/03/ or a path")
    ap.add_argument("--decisions", required=True, help="versioned YAML file of the final label check of 03H")
    args = ap.parse_args(argv)
    project = Project(args.config)
    validation_dir = Path(args.validation)
    if not validation_dir.is_dir():
        settings = yaml.safe_load(project.resolve(args.workflow_config).read_text())
        run = args.source_run or settings["source_run"]
        validation_dir = project.resolve(project.cfg["outputs"]["root"]) / run / "03" / args.validation
    summary = verify(validation_dir, project.resolve(args.decisions).read_bytes())
    print(json.dumps({"output": str(validation_dir / "verification" / summary["tag"]),
                      **{k: summary[k] for k in ("source_pass", "revised_labels", "identical_to_source",
                                                 "validated_topics", "topics_sha256")}}, ensure_ascii=False),
          flush=True)


if __name__ == "__main__":
    main()
