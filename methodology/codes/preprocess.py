"""Phase 02: register -> whole-document screening -> candidate segmentation -> marking."""
from __future__ import annotations

import collections
import csv
import re
from pathlib import Path
from typing import Any

from .core import FFSValidationError, Project, digest, load_csv, sha256_text, write_csv, write_json, write_once


def load_patterns(path: Path) -> list[dict]:
    rows = load_csv(path)
    if len(rows) != 100:
        raise FFSValidationError(f"Vocabulary must have exactly 100 expressions, found {len(rows)}")
    if not rows or set(rows[0]) != {"expression_id", "expression"}:
        raise FFSValidationError("Vocabulary requires expression_id,expression columns")
    seen_ids, seen_terms = set(), set()
    for r in rows:
        i, term = r["expression_id"].strip(), r["expression"].strip()
        if not re.fullmatch(r"K\d{3}", i) or i in seen_ids:
            raise FFSValidationError(f"Invalid/repeated expression id: {i}")
        if not term or term.casefold() in seen_terms:
            raise FFSValidationError(f"Empty/repeated expression: {term!r}")
        seen_ids.add(i)
        seen_terms.add(term.casefold())
    return rows


def compile_matchers(rows: list[dict], case_sensitive: bool) -> list[tuple[str, str, re.Pattern]]:
    compiled = []
    flags = re.UNICODE | (0 if case_sensitive else re.IGNORECASE)
    for row in rows:
        term = row["expression"].strip()
        escaped = re.escape(term).replace(r"\ ", r"\s+")
        # Never match AI inside aid or another word. Literal punctuation is not discarded.
        left = r"(?<!\w)" if term[0].isalnum() else ""
        right = r"(?!\w)" if term[-1].isalnum() else ""
        compiled.append((row["expression_id"], term, re.compile(left + escaped + right, flags)))
    return compiled


def match_full_speech(text: str, patterns: list[tuple[str, str, re.Pattern]]) -> list[dict]:
    matches = []
    for code, name, pat in patterns:
        for m in pat.finditer(text):
            matches.append({"expression_id": code, "expression": name,
                            "start_offset": m.start(), "end_offset": m.end(),
                            "matched_text": m.group(0)})
    return sorted(matches, key=lambda x: (x["start_offset"], x["end_offset"], x["expression_id"]))


def make_spacy_segmenter():
    import spacy
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer", config={"punct_chars": [".", "!", "?", "…"]})
    nlp.max_length = 3_000_000
    return nlp


def segment_candidate(text: str, speech_id: str, target_words: int, nlp) -> list[dict]:
    """Boundary construction independent of matches. Exact source slices cover all characters."""
    if not text.strip():
        raise FFSValidationError("Cannot segment missing/blank speech")
    doc = nlp(text)
    starts = [sent.start_char for sent in doc.sents]
    if not starts:
        starts = [0]
    if starts[0] != 0:
        starts.insert(0, 0)
    starts = sorted(set(starts))
    sentence_spans = [(a, starts[i + 1] if i + 1 < len(starts) else len(text))
                      for i, a in enumerate(starts)]
    groups, group_start, group_words = [], None, 0
    last_end = 0
    for a, b in sentence_spans:
        if a != last_end:
            raise FFSValidationError("Sentence boundary gap")
        n = len(text[a:b].split())
        if group_start is None:
            group_start, group_words = a, n
        else:
            structural_break = bool(re.search(r"\n\s*\n", text[max(a - 4, 0):min(a + 4, len(text))]))
            if structural_break or (group_words > 0 and group_words + n > target_words):
                groups.append((group_start, a))
                group_start, group_words = a, n
            else:
                group_words += n
        last_end = b
    if group_start is not None:
        groups.append((group_start, len(text)))
    results = []
    for index, (start, end) in enumerate(groups, 1):
        if start >= end:
            raise FFSValidationError("Empty segment")
        results.append({"speech_id": speech_id,
                        "segment_id": f"{speech_id}-{index:03d}", "segment_index": index,
                        "text": text[start:end], "start_offset": start, "end_offset": end})
    if "".join(s["text"] for s in results) != text:
        raise FFSValidationError("Reconstruction mismatch")
    if results[0]["start_offset"] != 0 or results[-1]["end_offset"] != len(text):
        raise FFSValidationError("Invalid reconstruction boundaries")
    for prev, nxt in zip(results, results[1:]):
        if prev["end_offset"] != nxt["start_offset"]:
            raise FFSValidationError("Segment source gap/overlap")
    return results


def mark_segments(segments: list[dict], matches: list[dict]) -> tuple[list[dict], list[dict]]:
    boundary_cases = []
    for seg in segments:
        touched = [m["expression_id"] for m in matches if m["start_offset"] < seg["end_offset"]
                   and m["end_offset"] > seg["start_offset"]]
        seg["keyword_match"] = "YES" if touched else "NO"
        seg["matched_expression_ids"] = sorted(set(touched))
    for m in matches:
        affected = [s["segment_id"] for s in segments if m["start_offset"] < s["end_offset"]
                    and m["end_offset"] > s["start_offset"]]
        if not affected:
            raise FFSValidationError("Match span was lost")
        if len(affected) > 1:
            boundary_cases.append({"match": m, "segments_intersected": affected})
    return segments, boundary_cases


def serialize_speech(speech_id: str, segments: list[dict]) -> str:
    header = f"SPEECH_ID: {speech_id}\nRESEARCH_FOCUS: Distinct AI-related issues in the complete speech\n"
    blocks = [header]
    for seg in segments:
        blocks.append(f"\n[SEGMENT {seg['segment_id']} | KEYWORD_MATCH={seg['keyword_match']}]\n{seg['text']}\n")
    return "".join(blocks)


def preprocess(p: Project) -> dict:
    """Strict order: (1) import ALL -> (2) screen ALL -> (3) segment candidates -> (4) mark."""
    p.freeze()
    cfg = p.cfg
    rows = load_csv(p.csv_path)
    expected = cfg["input"]["expected_rows"]
    if len(rows) != expected:
        raise FFSValidationError(f"Corpus row count differs: expected {expected}, got {len(rows)}")
    id_col, txt_col = cfg["input"]["id_column"], cfg["input"]["text_column"]
    if not rows or id_col not in rows[0] or txt_col not in rows[0]:
        raise FFSValidationError("Missing required corpus columns")
    vocab = load_patterns(p.vocab_path)
    matchers = compile_matchers(vocab, cfg["screening"]["case_sensitive"])
    out = p.out / "02"
    master, candidates, match_rows, errors = [], [], [], []
    seg_by_speech, matches_by_speech, all_segments, cross, serialized_meta = {}, {}, [], [], []
    # DUPLICATES: both/all rows with the repeated ID or text are marked erroneous.
    id_counts = collections.Counter((row.get(id_col) or "").strip() for row in rows)
    text_counts = collections.Counter(sha256_text(row[txt_col]) for row in rows
                                      if isinstance(row.get(txt_col), str) and row[txt_col].strip())

    # PASS 1. Preserve and validate every source speech before ANY screening/segmentation.
    for index, row in enumerate(rows, 1):
        speech_id = (row.get(id_col) or "").strip()
        original = row.get(txt_col)
        raw = original if isinstance(original, str) else ""
        record = {"speech_id": speech_id, "source_row_number": index,
                  "source_hash": sha256_text(raw), "original_text": raw,
                  "normalized_text": raw, "normalization_version": cfg["segmentation"]["normalization"],
                  "screening_status": "not_screened", "input_quality_status": "valid",
                  "matched_expression_ids": [], "match_count": 0,
                  "processing_version": p.run_id,
                  "metadata": {k: v for k, v in row.items() if k not in (id_col, txt_col)}}
        problems = []
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", speech_id):
            problems.append("invalid_speech_id")
        if not raw.strip():
            problems.append("missing_or_blank_text")
        if original is None:
            problems.append("missing_text_column_value")
        if id_counts[speech_id] > 1:
            problems.append("duplicate_speech_id")
        if raw.strip() and text_counts[sha256_text(raw)] > 1:
            problems.append("duplicate_speech_text")
        if problems:
            record["screening_status"] = "input_error"
            record["input_quality_status"] = "|".join(problems)
            errors.append({"row": index, "speech_id": speech_id, "reasons": problems})
        master.append(record)
    # PASS 2. Screen entire ORIGINAL, UNSEGMENTED valid speeches.
    for record in master:
        if record["input_quality_status"] != "valid":
            continue
        raw, speech_id = record["original_text"], record["speech_id"]
        matches = match_full_speech(raw, matchers)
        matches_by_speech[speech_id] = matches
        record["matched_expression_ids"] = sorted(set(m["expression_id"] for m in matches))
        record["match_count"] = len(matches)
        record["screening_status"] = "candidate_pending" if matches else "screened_out"
        for match in matches:
            match_rows.append({"speech_id": speech_id, **match, "source_text_hash": record["source_hash"]})
        if matches:
            candidates.append({"speech_id": speech_id, "source_row_number": record["source_row_number"],
                               "source_hash": record["source_hash"],
                               "matched_expression_ids": record["matched_expression_ids"],
                               "screening_status": "candidate_pending", "discovery_status": "candidate_pending"})
    # PASS 3. Segment selected whole documents WITHOUT reading keyword spans or flags.
    nlp = make_spacy_segmenter()
    source_by_id = {r["speech_id"]: r for r in master if r["input_quality_status"] == "valid"}
    for candidate in candidates:
        sid = candidate["speech_id"]
        segments = segment_candidate(source_by_id[sid]["original_text"], sid,
                                     cfg["segmentation"]["target_words"], nlp)
        seg_by_speech[sid] = segments
    # PASS 4. Mark the FROZEN segment boundaries based on previously persisted source spans.
    for candidate in candidates:
        sid = candidate["speech_id"]
        segments, boundary_cases = mark_segments(seg_by_speech[sid], matches_by_speech[sid])
        cross.extend([{"speech_id": sid, **case} for case in boundary_cases])
        for segment in segments:
            segment.update({"normalization_version": cfg["segmentation"]["normalization"],
                            "segmentation_version": cfg["segmentation"]["version"]})
        all_segments.extend(segments)
        serialized = serialize_speech(sid, segments)
        path = p.out / "02" / "qwen_inputs" / f"{sid}.txt"
        write_once(path, serialized.encode("utf-8"))
        serialized_meta.append({"speech_id": sid, "input_hash": sha256_text(serialized),
                                "segment_ids": [seg["segment_id"] for seg in segments],
                                "segment_count": len(segments), "path": str(path.relative_to(p.out))})
    write_csv(out / "master_speeches.csv", master, list(master[0]))
    write_json(out / "master_speeches.json", master)
    write_csv(out / "screening_register.csv", master,
              ["speech_id", "source_hash", "screening_status", "matched_expression_ids", "match_count", "source_row_number", "input_quality_status"])
    write_csv(out / "candidate_speeches.csv", candidates,
              ["speech_id", "source_row_number", "source_hash", "matched_expression_ids", "screening_status", "discovery_status"])
    write_csv(out / "candidate_segments.csv", all_segments,
              ["speech_id", "segment_id", "segment_index", "text", "start_offset", "end_offset", "keyword_match", "matched_expression_ids", "normalization_version", "segmentation_version"])
    write_json(out / "candidate_segments.json", all_segments)
    write_csv(out / "match_spans.csv", match_rows,
              ["speech_id", "expression_id", "expression", "start_offset", "end_offset", "matched_text", "source_text_hash"])
    write_json(out / "qwen_inputs_manifest.json", serialized_meta)
    report = {"run_id": p.run_id, "source_total": len(master), "candidates": len(candidates),
              "screened_out": sum(r["screening_status"] == "screened_out" for r in master),
              "input_errors": errors, "segments": len(all_segments),
              "segments_yes": sum(s["keyword_match"] == "YES" for s in all_segments),
              "segments_no": sum(s["keyword_match"] == "NO" for s in all_segments),
              "matches": len(match_rows), "cross_boundary_match_count": len(cross),
              "cross_boundary_matches": cross, "exploratory_reference_candidates_not_target": cfg["screening"]["exploratory_reference_candidates"],
              "vocabulary_version": cfg["screening"]["vocabulary_version"],
              "vocabulary_provenance": cfg["screening"]["vocabulary_provenance"],
              "segmentation_version": cfg["segmentation"]["version"],
              "ordered_processing_stages": ["import_validate_all", "screen_all_complete_speeches",
                                            "segment_candidates_keyword_independent", "mark_fixed_segments", "serialize_full_candidates"],
              "no_llm_calls": True}
    write_json(out / "integrity_report.json", report)
    return report
