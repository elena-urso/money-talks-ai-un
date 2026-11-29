"""Phase 03H: human adjudication of TECHNICAL_FAILURE and UNRESOLVED_LABEL candidates left by a validation.

At temperature 0 a repeated technical failure is deterministic, so retries cannot resolve it. A
reviewer then decides each remaining case in a versioned YAML file. The decision replaces only the
failed model stage: Python applies the same structural rules as the automatic gate (localized claims,
at least one explicit AI anchor, an AI-naming label of at most 10 words) and writes a separate,
write-once export under <validation>/human_adjudication/<tag>/. The automatic validation, its
decisions and its exports are only read. No model call is made.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import yaml

from ffs.core import Project, digest, read_json, sha256_file, write_csv, write_json, write_once
from ffs.refinement import ai_specific_label, bind_source, evidence_units
from ffs.validation import LEDGER_FIELDS, STATUSES, TOPIC_FIELDS, evidence_text, has_explicit_ai

LABEL_MAX_WORDS = 10
HEADER = {"validation_id", "source_export", "source_ledger_sha256", "tag", "reviewer", "date", "decisions"}
DECISION = {"topic_id", "decision", "label", "segment_ids", "claim_sentence_ids", "ai_anchor_sentence_ids",
            "rationale"}


def split(value):
    return [x for x in value.split(";") if x]


def check_include(d, row, units, segments):
    tid = d["topic_id"]
    label = d["label"]
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"{tid}: INCLUDE needs a label")
    if len(label.split()) > LABEL_MAX_WORDS:
        raise ValueError(f"{tid}: label has more than {LABEL_MAX_WORDS} words")
    if not ai_specific_label(label):
        raise ValueError(f"{tid}: label does not name AI")
    seg_ids = d["segment_ids"]
    order = [s["segment_id"] for s in segments]
    if not seg_ids or any(s not in order for s in seg_ids) or seg_ids != sorted(set(seg_ids), key=order.index):
        raise ValueError(f"{tid}: invalid segment_ids")
    claims, anchors = d["claim_sentence_ids"], d["ai_anchor_sentence_ids"]
    if not claims:
        raise ValueError(f"{tid}: INCLUDE needs at least one claim sentence")
    for k in claims + anchors:
        if k not in units:
            raise ValueError(f"{tid}: unknown sentence ID {k}")
    if not any(has_explicit_ai(units[k]["quote"], segments) for k in anchors):
        raise ValueError(f"{tid}: INCLUDE needs at least one explicit AI anchor")
    claim_segments = {units[k]["segment_id"] for k in claims}
    anchor_segments = {units[k]["segment_id"] for k in anchors}
    # Same containment as the automatic gate: claims and anchors lie in the declared segments, which
    # add to the candidate's own segments only segments holding an anchor.
    if not (claim_segments | anchor_segments) <= set(seg_ids):
        raise ValueError(f"{tid}: claim or anchor outside the declared segment_ids")
    if not set(seg_ids) <= set(split(row["candidate_segment_ids"])) | anchor_segments:
        raise ValueError(f"{tid}: segment_ids outside the candidate and anchor segments")


def adjudicate(validation_dir, segments, decisions_bytes):
    """Apply the decisions file to the export it names; return the summary of the complete export."""
    validation_dir = Path(validation_dir)
    doc = yaml.safe_load(decisions_bytes)
    if not isinstance(doc, dict) or set(doc) != HEADER:
        raise ValueError(f"decisions file needs exactly the keys {sorted(HEADER)}")
    manifest = read_json(validation_dir / "validation_manifest.json")
    if doc["validation_id"] != manifest["validation_id"]:
        raise ValueError("validation_id does not match the validation manifest")
    tag = doc["tag"]
    if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", tag):
        raise ValueError("tag must be 1-40 characters [A-Za-z0-9_.-]")
    # The source is an automatic export (exports/<id>) or an earlier adjudication (human_adjudication/<tag>),
    # so successive passes chain without rewriting each other.
    source_name = str(doc["source_export"])
    source = validation_dir / (source_name if "/" in source_name else f"exports/{source_name}")
    if not re.fullmatch(r"(exports/)?[0-9a-f]{12}|human_adjudication/[A-Za-z0-9_.-]{1,40}", source_name) or \
            not (source / "all_occurrences.csv").exists():
        raise ValueError(f"unknown source export: {source_name}")
    source_summary = read_json(source / "run_summary.json")
    if source_summary["validation_id"] != manifest["validation_id"]:
        raise ValueError("source export belongs to another validation_id")
    if sha256_file(source / "all_occurrences.csv") != doc["source_ledger_sha256"]:
        raise ValueError("source ledger sha256 does not match the decisions file")
    rows = list(csv.DictReader((source / "all_occurrences.csv").open(newline="", encoding="utf-8")))
    failures = {r["topic_id"] for r in rows if r["status"] == "TECHNICAL_FAILURE"}
    # A candidate that passed the inclusion rule but whose label could not be verified may also be decided.
    adjudicable = failures | {r["topic_id"] for r in rows if r["status"] == "UNRESOLVED_LABEL"}

    by_speech = {}
    for s in segments:
        by_speech.setdefault(s["speech_id"], []).append(s)
    index = {r["topic_id"]: r for r in rows}
    decided = {}
    for d in doc["decisions"]:
        if not isinstance(d, dict) or set(d) != DECISION:
            raise ValueError(f"each decision needs exactly the keys {sorted(DECISION)}")
        tid = d["topic_id"]
        if tid in decided:
            raise ValueError(f"duplicate decision for {tid}")
        if tid not in adjudicable:
            raise ValueError(f"{tid} is not an unresolved TECHNICAL_FAILURE or UNRESOLVED_LABEL of the source export")
        if not isinstance(d["rationale"], str) or not d["rationale"].strip():
            raise ValueError(f"{tid}: a rationale is required")
        row = index[tid]
        if d["decision"] == "INCLUDE":
            sp_segments = by_speech[row["speech_id"]]
            check_include(d, row, evidence_units(sp_segments), sp_segments)
        elif d["decision"] == "EXCLUDE":
            if d["label"] or d["segment_ids"] or d["claim_sentence_ids"] or d["ai_anchor_sentence_ids"]:
                raise ValueError(f"{tid}: an EXCLUDE decision carries no label or IDs")
        else:
            raise ValueError(f"{tid}: decision must be INCLUDE or EXCLUDE")
        decided[tid] = d
    if not failures <= set(decided):
        raise ValueError(f"every unresolved TECHNICAL_FAILURE needs a decision; missing {sorted(failures - set(decided))}")

    ledger, topics, counts = [], [], {s: 0 for s in STATUSES}
    seen, speech = {}, None
    for r in rows:
        r = dict(r)
        if r["speech_id"] != speech:  # duplicates are detected within a speech, as in export()
            seen, speech = {}, r["speech_id"]
        d = decided.get(r["topic_id"])
        if d:
            units = evidence_units(by_speech[r["speech_id"]])
            include = d["decision"] == "INCLUDE"
            r.update({"status": d["decision"], "disposition": "HUMAN_" + d["decision"],
                      "final_label": d["label"] if include else "", "label_status": "HUMAN_ADJUDICATED",
                      "final_segment_ids": ";".join(d["segment_ids"]),
                      "claim_sentence_ids": ";".join(d["claim_sentence_ids"]),
                      "claim_text": evidence_text(units, d["claim_sentence_ids"]),
                      "ai_anchor_sentence_ids": ";".join(d["ai_anchor_sentence_ids"]),
                      "anchor_text": evidence_text(units, d["ai_anchor_sentence_ids"]),
                      "resolved_by_retry": f"human:{tag}"})
        counts[r["status"]] += 1
        key = (r["final_label"], r["final_segment_ids"]) if r["status"] == "INCLUDE" else None
        r["duplicate_of"] = seen.get(key, "") if key else ""
        if key and key not in seen:
            seen[key] = r["topic_id"]
        ledger.append(r)
        if r["status"] == "INCLUDE" and not r["duplicate_of"]:
            topics.append({**{k: r[k] for k in TOPIC_FIELDS if k in r}, "topic": r["final_label"],
                           "segment_ids": r["final_segment_ids"]})

    out = validation_dir / "human_adjudication" / tag
    write_once(out / "decisions.yaml", decisions_bytes)
    write_csv(out / "all_occurrences.csv", ledger, LEDGER_FIELDS)
    write_csv(out / "topics_final.csv", topics, TOPIC_FIELDS)
    complete = counts["PENDING"] == 0 and counts["TECHNICAL_FAILURE"] == 0
    summary = {"validation_id": manifest["validation_id"], "phase": "03H human adjudication", "tag": tag,
               "source_export": str(doc["source_export"]), "source_ledger_sha256": doc["source_ledger_sha256"],
               "decisions_sha256": sha256_file(out / "decisions.yaml"), "reviewer": doc["reviewer"],
               "date": str(doc["date"]), "complete": complete,
               "selected_speeches": source_summary.get("selected_speeches"),
               "processed_speeches": source_summary.get("processed_speeches"),
               "candidate_occurrences": len(ledger), "status_counts": counts,
               "human_adjudicated": {tid: d["decision"] for tid, d in decided.items()},
               "unresolved_technical_failures": [r["topic_id"] for r in ledger if r["status"] == "TECHNICAL_FAILURE"],
               "validated_topics": len(topics),
               "ledger_sha256": sha256_file(out / "all_occurrences.csv"),
               "topics_sha256": sha256_file(out / "topics_final.csv"),
               "export_id": digest({"ledger": ledger, "topics": topics})[:12],
               "note": "COMPLETE after human adjudication of the remaining technical failures (label_status "
                       "HUMAN_ADJUDICATED)." if complete else "INCOMPLETE"}
    write_json(out / "run_summary.json", summary)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="research_config.yaml")
    ap.add_argument("--workflow-config", default="refinement_config.yaml")
    ap.add_argument("--source-run")
    ap.add_argument("--validation", required=True, help="validation folder name under <run>/03/ or a path")
    ap.add_argument("--decisions", required=True, help="YAML file with one decision per remaining failure")
    args = ap.parse_args(argv)
    project = Project(args.config)
    settings = yaml.safe_load(project.resolve(args.workflow_config).read_text())
    source, _, segments = bind_source(project, args.source_run or settings["source_run"])
    validation_dir = Path(args.validation)
    if not validation_dir.is_dir():
        validation_dir = source / "03" / args.validation
    manifest = read_json(validation_dir / "validation_manifest.json")
    if manifest["segments_sha256"] != sha256_file(source / "02/candidate_segments.json"):
        raise ValueError("segments of the source run differ from those of the validation")
    summary = adjudicate(validation_dir, segments, project.resolve(args.decisions).read_bytes())
    print(json.dumps({"output": str(validation_dir / "human_adjudication" / summary["tag"]),
                      **{k: summary[k] for k in ("complete", "status_counts", "human_adjudicated",
                                                 "validated_topics")}}, ensure_ascii=False), flush=True)
    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
