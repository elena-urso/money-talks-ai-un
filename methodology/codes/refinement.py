"""Phase 03R: AI candidate inventory per speech (whole-speech discovery, block recovery and
explicit-AI sentence coverage), with immutable per-call caches. Candidates are validated in 03V."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import re
import yaml

from .core import (FFSValidationError, Project, digest, ensure_keys, json_only,
                   read_json, sha256_file, sha256_text, write_json, write_once)
from .qwen import ContextOverflow, LocalQwen, ModelNotConfigured, QwenReply

VERSION = "candidate_inventory_v1"
PROMPTS = {"discovery": "prompts/03_discovery_system.txt",
           "recovery": "prompts/03_robustness_blocks.txt"}


def safe_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,80}", value):
        raise FFSValidationError(f"Unsafe name: {value}")
    return value


def bind_source(project, run_id):
    """Check historical data integrity independently of deliberately updated code."""
    if not re.fullmatch(r"ffs-v3\.1-[a-f0-9]{14}", run_id):
        raise FFSValidationError("Invalid source run")
    source = project.resolve(project.cfg["outputs"]["root"]) / run_id
    manifest = read_json(source / "01/version_manifest.json")
    if manifest["run_id"] != run_id or manifest["configuration"] != project.cfg:
        raise FFSValidationError("Source configuration mismatch")
    checks = {source / "01/research_config.yaml": manifest["source_config_sha256"],
              project.csv_path: manifest["dependency_hashes"]["source_csv_sha256"],
              source / "01/screening_expressions.csv": manifest["dependency_hashes"]["screening_csv_sha256"],
              source / "01/03_discovery_prompt.txt": manifest["dependency_hashes"]["discovery_prompt_sha256"]}
    for path, expected in checks.items():
        if sha256_file(path) != expected:
            raise FFSValidationError(f"Frozen source changed: {path}")
    speeches = read_json(source / "02/qwen_inputs_manifest.json")
    segments = read_json(source / "02/candidate_segments.json")
    master = {s["speech_id"]: s for s in read_json(source / "02/master_speeches.json")}
    if not speeches or len({s["speech_id"] for s in speeches}) != len(speeches):
        raise FFSValidationError("Empty/duplicate source manifest")
    for sp in speeches:
        sid = sp["speech_id"]
        if sha256_file(source / sp["path"]) != sp["input_hash"]:
            raise FFSValidationError(f"Changed serialized source: {sid}")
        ss = [s for s in segments if s["speech_id"] == sid]
        original = master[sid]["original_text"]
        if (sha256_text(original) != master[sid]["source_hash"] or
                [s["segment_id"] for s in ss] != sp["segment_ids"] or
                "".join(s["text"] for s in ss) != original):
            raise FFSValidationError(f"Invalid segmentation: {sid}")
        for s in ss:
            if original[s["start_offset"]:s["end_offset"]] != s["text"]:
                raise FFSValidationError(f"Incorrect offsets: {s['segment_id']}")
    return source, speeches, segments


def make_blocks(segments, core_size, halo):
    if core_size < 1 or halo < 0:
        raise FFSValidationError("Invalid block/context size")
    return [{"core_ids": [s["segment_id"] for s in segments[i:i + core_size]],
             "segments": segments[max(0, i - halo):i + core_size + halo]}
            for i in range(0, len(segments), core_size)]


def passage(segments, core_ids=()):
    return "\n\n".join(f"[SEGMENT {s['segment_id']} | " +
        (("CORE" if s["segment_id"] in core_ids else "CONTEXT") if core_ids else "SOURCE") +
        f"]\n{s['text']}" for s in segments)


def ai_cues(segments):
    """Lexical attention cues, never a relevance filter or an exhaustive AI ontology."""
    return [{"segment_id": s["segment_id"], "quote": sentence.strip()}
            for s in segments for sentence in re.split(r"(?<=[.!?])\s+", s["text"])
            if re.search(r"\bAI\b|artificial intelligence", sentence, re.I)]


def ai_specific_label(label):
    """Conservative lexical check; unclear labels go to review, never rejection."""
    return bool(re.search(r"\bAI\b|artificial intelligence|\balgorithm\w*\b|"
                          r"\bautonomous\b|machine learning|\bchatbot\w*\b|"
                          r"language model", label, re.I))


def evidence_units(segments):
    """Stable sentence IDs let Python copy evidence, rather than the model."""
    units = {}
    for s in segments:
        for n, match in enumerate(re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", s["text"], re.S), 1):
            units[f"{s['segment_id']}#{n:02d}"] = {"segment_id": s["segment_id"], "quote": match.group()}
    return units


def validate_topics(obj, sid, segments, max_words, core_ids=None):
    ensure_keys(obj, {"speech_id", "topics"}, "topics")
    if obj["speech_id"] != sid or not isinstance(obj["topics"], list):
        raise FFSValidationError("Wrong speech/topics")
    order = {s["segment_id"]: i for i, s in enumerate(segments)}
    normalized_topics = []
    for t in obj["topics"]:
        ensure_keys(t, {"label", "segment_ids"}, "topic")
        if not isinstance(t["label"], str) or not t["label"].strip() or len(t["label"].split()) > max_words:
            raise FFSValidationError(f"Label must have 1-{max_words} words")
        ids = t["segment_ids"]
        if not isinstance(ids, list) or not ids:
            raise FFSValidationError("Invalid source IDs: supply a nonempty array of segment IDs")
        unknown = [x for x in ids if not isinstance(x, str) or x not in order]
        if unknown:
            raise FFSValidationError(
                f"Invalid source IDs {unknown[:5]!r}. Valid segment IDs: {list(order)!r}. "
                "Use segment IDs, not paragraph numbers printed inside the speech")
        # Repeating the same valid source ID adds no evidence. Remove only exact
        # repetitions; unknown or out-of-order distinct IDs still fail closed.
        unique_ids = list(dict.fromkeys(ids))
        if unique_ids != sorted(unique_ids, key=order.get):
            raise FFSValidationError("Unordered source IDs")
        if core_ids is not None and not set(unique_ids).intersection(core_ids):
            raise FFSValidationError("Recovered issue must cite a CORE segment")
        normalized_topics.append({**t, "segment_ids": unique_ids})
    return {**obj, "topics": normalized_topics}


class Workflow:
    def __init__(self, project, settings, client=None):
        self.project, self.settings, self.client, self.calls = project, settings, client, 0
        self.source, self.speeches, self.segments = bind_source(project, settings["source_run"])
        if settings["label_max_words"] != 10:
            raise FFSValidationError("Labels must have at most 10 words")
        if settings["technical_attempts"] < 1:
            raise FFSValidationError("Technical attempts must be positive")
        make_blocks([], settings["core_segments"], settings["context_segments"])
        self.prompts = {k: project.resolve(v).read_text(encoding="utf-8") for k, v in PROMPTS.items()}
        code = ["ffs/refinement.py", "ffs/core.py", "ffs/qwen.py"]
        self.provenance = {"version": VERSION, "settings": settings, "model": project.cfg["model"],
            "source_manifest_sha256": sha256_file(self.source / "01/version_manifest.json"),
            "speech_manifest_sha256": sha256_file(self.source / "02/qwen_inputs_manifest.json"),
            "segments_sha256": sha256_file(self.source / "02/candidate_segments.json"),
            "prompt_hashes": {k: sha256_text(v) for k, v in self.prompts.items()},
            "code_hashes": {k: sha256_file(project.resolve(k)) for k in code}}
        self.identity = digest(self.provenance)
        self.out = self.source / "03" / f"{safe_name(settings['output_name'])}_{self.identity[:12]}"

    def freeze(self):
        write_json(self.out / "workflow_manifest.json", {**self.provenance, "workflow_id": self.identity})
        for name, prompt in self.prompts.items():
            write_once(self.out / "prompts" / f"{name}.txt", prompt.encode("utf-8"))
        for name in self.provenance["code_hashes"]:
            write_once(self.out / "implementation" / name, self.project.resolve(name).read_bytes())

    def ss(self, sid):
        return [s for s in self.segments if s["speech_id"] == sid]

    def ask(self, stage, sid, user, budget, validator):
        messages = [{"role": "system", "content": self.prompts[stage]}, {"role": "user", "content": user}]
        key = digest({"workflow": self.identity, "stage": stage, "messages": messages, "budget": budget})
        folder = self.out / "calls" / sid / stage / key
        accepted = folder / "accepted.json"
        if accepted.exists():
            record = read_json(accepted)
            result = validator(record["result"])
            if record.get("key") != key or digest(result) != record["result_hash"]:
                raise FFSValidationError("Changed/mismatched cached result")
            return result
        if self.client is None:
            self.client = LocalQwen(self.project)
        error = ""
        for retry in range(self.settings["technical_attempts"]):
            attempt = len(list(folder.glob("attempt_*.json"))) + 1
            actual = copy.deepcopy(messages)
            if error:
                actual[1]["content"] += ("\nTECHNICAL RETRY: " + error[:500] +
                    ". Return complete strict JSON with supplied IDs and verbatim quotations. Re-read the source. No target topic count.")
            log = {"key": key, "attempt": attempt, "messages": actual, "budget": budget}
            try:
                log["preflight"] = self.client.preflight(actual, budget)
                request_key = digest({"messages": actual, "budget": budget,
                    "model": self.project.cfg["model"], "adapter": self.provenance["code_hashes"]["ffs/qwen.py"]})
                raw_cache = self.project.global_cache / "refinement_raw" / f"{request_key}.json"
                if raw_cache.exists():
                    cached = read_json(raw_cache)
                    if cached["request_key"] != request_key or digest(cached["response"]) != cached["response_hash"]:
                        raise FFSValidationError("Changed inference cache")
                    reply = QwenReply(**cached["response"])
                    log["reply_source"] = "inference_cache_revalidated"
                else:
                    self.calls += 1
                    reply = self.client.generate(actual, budget)
                    response = asdict(reply)
                    write_json(raw_cache, {"request_key": request_key, "response": response,
                        "response_hash": digest(response), "generation_workflow": self.identity})
                    log["reply_source"] = "fresh_inference"
                log["response"] = asdict(reply)
                if reply.finish_reason != "stop":
                    raise FFSValidationError("Truncated output; partial findings cannot be accepted")
                parsed = json_only(reply.raw)
                result = validator(parsed)
                if result != parsed:
                    log["normalization"] = {"original": parsed, "normalized": result}
                log["status"] = "accepted"
                write_json(folder / f"attempt_{attempt:03d}.json", log)
                write_json(accepted, {"key": key, "result": result, "result_hash": digest(result), "attempt": attempt})
                return result
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                log.update(status="technical_error", error=error)
                write_json(folder / f"attempt_{attempt:03d}.json", log)
                if isinstance(exc, (ContextOverflow, ModelNotConfigured)):
                    raise
        raise FFSValidationError(f"{sid}/{stage}: {error}")

    def discovery(self, sp):
        sid = sp["speech_id"]
        check = lambda obj: validate_topics(obj, sid, self.ss(sid), self.settings["label_max_words"])
        user = f"DOCUMENT ID: {sid}\n\n" + (self.source / sp["path"]).read_text(encoding="utf-8")
        result = self.ask("discovery", sid, user, self.settings["discovery_budget"], check)
        if not result["topics"]:
            result = self.ask("discovery", sid, user +
                "\nIndependent zero-result check: reconsider brief substantive AI assertions. Zero remains valid.",
                self.settings["discovery_budget"], check)
        return result["topics"]

    def recover(self, sp, initial):
        sid = sp["speech_id"]
        records = [{"speech_id": sid, "occurrence_id": f"{sid}-D{i:03d}", "origin": "discovery", **t}
                   for i, t in enumerate(initial, 1)]
        blocks = make_blocks(self.ss(sid), self.settings["core_segments"], self.settings["context_segments"])
        for index, block in enumerate(blocks, 1):
            shown = {s["segment_id"] for s in block["segments"]}
            existing = [{"label": t["label"], "segment_ids": t["segment_ids"]} for t in records
                        if shown.intersection(t["segment_ids"])]
            user = (f"DOCUMENT ID: {sid}\n"
                    f"ALREADY CODED LABELS: {json.dumps(existing, ensure_ascii=False)}\n\n" +
                    passage(block["segments"]) +
                    "\n\nAI REFERENCE CUES (not exhaustive; not proof of relevance): " +
                    json.dumps(ai_cues(block["segments"]), ensure_ascii=False) +
                    "\nTASK: Extract ONLY missing assertions ABOUT ARTIFICIAL INTELLIGENCE from this passage. "
                    "Do not summarize other subjects. A generic policy or technology claim without an AI connection is OUTSIDE SCOPE. "
                    "If none qualify return {\"speech_id\":\"" + sid + "\",\"topics\":[]}.")
            prior = {(t["label"], tuple(t["segment_ids"])) for t in records}
            def check(obj):
                ensure_keys(obj, {"speech_id", "topics"}, "topics")
                if obj["speech_id"] != sid or not isinstance(obj["topics"], list):
                    raise FFSValidationError("Wrong speech/topics")
                # A repeated prior candidate cannot add coverage, even if its
                # source segment lies outside this overlapping block. Remove
                # only exact copies; every novel candidate is still validated.
                fresh = [t for t in obj["topics"] if not (
                    isinstance(t, dict) and isinstance(t.get("label"), str) and
                    isinstance(t.get("segment_ids"), list) and
                    all(isinstance(x, str) for x in t["segment_ids"]) and
                    (t["label"], tuple(t["segment_ids"])) in prior)]
                return validate_topics({"speech_id": sid, "topics": fresh}, sid,
                                       block["segments"], self.settings["label_max_words"])
            try:
                result = self.ask("recovery", sid, user, self.settings["recovery_budget"], check)
            except FFSValidationError as exc:
                # A mixed-topic block can make the model enumerate unrelated
                # speech issues or emit overlong JSON. Narrow only that failed
                # call to one core segment at a time. Neither an invalid answer
                # nor an unprocessed core is silently interpreted as zero.
                print(f"{sid}: block {index} invalid, retrying core segments: {exc}", flush=True)
                fallback_topics = []
                for core_id in block["core_ids"]:
                    core = next(s for s in block["segments"] if s["segment_id"] == core_id)
                    coded = [{"label": t["label"], "segment_ids": t["segment_ids"]}
                             for t in records if core_id in t["segment_ids"]]
                    narrowed = (f"DOCUMENT ID: {sid}\nCORE SEGMENT ID: {core_id}\n"
                                f"ALREADY CODED LABELS FOR THIS SEGMENT: {json.dumps(coded, ensure_ascii=False)}\n\n"
                                + passage([core], [core_id]) +
                                "\nTASK: Return only substantive assertions ABOUT AI in this one CORE segment "
                                "that are missing from the coded labels. Ignore every non-AI subject. "
                                "If none remain return an empty topics array. Use only the CORE segment ID.")
                    core_check = lambda obj: validate_topics(obj, sid, [core],
                                                             self.settings["label_max_words"])
                    part = self.ask("recovery", sid, narrowed, self.settings["recovery_budget"], core_check)
                    fallback_topics.extend(part["topics"])
                result = check({"speech_id": sid, "topics": fallback_topics})
            for n, t in enumerate(result["topics"], 1):
                records.append({"speech_id": sid, "occurrence_id": f"{sid}-B{index:03d}-T{n:03d}",
                                "origin": "recovery", **t})
            print(f"{sid}: block {index}/{len(blocks)} +{len(result['topics'])}", flush=True)
        # Check each explicit AI sentence for assertions still absent from the
        # candidate inventory. Segment-level coverage can hide a second claim.
        for cue in ai_cues(self.ss(sid)):
            segment = next(s for s in self.ss(sid) if s["segment_id"] == cue["segment_id"])
            existing = [{"label": t["label"], "segment_ids": t["segment_ids"]}
                        for t in records if cue["segment_id"] in t["segment_ids"]]
            user = (f"DOCUMENT ID: {sid}\nSOURCE SEGMENT ID: {cue['segment_id']}"
                    "\nONE SOURCE SENTENCE: " + cue["quote"] +
                    "\nALREADY CODED LABELS ON THIS SEGMENT: " +
                    json.dumps(existing, ensure_ascii=False) +
                    "\nTASK: Extract only substantive assertions ABOUT AI in this sentence "
                    "that are not already represented by the coded labels. "
                    "First identify each distinct AI assertion in the source sentence; then compare "
                    "each assertion with the coded labels by its predicate, not just by the shared AI subject. "
                    "An opportunity is not covered by a risk label; a stated benefit is not covered "
                    "by a governance recommendation. Return each uncovered assertion. "
                    "One sentence can make multiple distinct claims; include each missing claim, "
                    "but do not restate a claim already coded with different wording. "
                    "Count distinct predicates, not components of one predicate: qualifiers such as "
                    "'generative' or 'military', examples, and comparisons with an arms race "
                    "do not create extra claims when they all describe the same competition. "
                    "A brief normative position, action or assessment qualifies. "
                    "If AI is one item in a list and the sentence predicates a concrete role, value or risk "
                    "of that list, the shared predicate can support a narrow AI assertion. "
                    "Do not code other subjects or invent a proposal. A bare name-drop may correctly yield zero topics. "
                    "Return the same speech_id/topics JSON, using the source segment ID.")
            result = self.ask("recovery", sid, user, self.settings["recovery_budget"],
                lambda obj: validate_topics(obj, sid, [segment], self.settings["label_max_words"]))
            cue_key = digest(cue)[:12]
            for n, t in enumerate(result["topics"], 1):
                records.append({"speech_id": sid, "occurrence_id": f"{sid}-R{cue_key}-T{n:03d}",
                                "origin": "recovery", **t})
            print(f"{sid}: sentence coverage {cue['segment_id']} +{len(result['topics'])}", flush=True)
        return records

    def candidates(self, sid):
        record = read_json(self.out / "candidates" / f"{sid}.json")
        sp = next(s for s in self.speeches if s["speech_id"] == sid)
        if record["workflow_id"] != self.identity or record["source_input_hash"] != sp["input_hash"]:
            raise FFSValidationError("Candidate workflow/source mismatch")
        for t in record["occurrences"]:
            validate_topics({"speech_id": sid, "topics": [{"label": t["label"], "segment_ids": t["segment_ids"]}]},
                            sid, self.ss(sid), self.settings["label_max_words"])
        ids = [t["occurrence_id"] for t in record["occurrences"]]
        if len(set(ids)) != len(ids):
            raise FFSValidationError("Duplicate occurrence IDs")
        return record["occurrences"]

    def run(self, ids=None):
        """Build the candidate inventory of each selected speech; a written inventory is final (resume)."""
        selected = [s for s in self.speeches if ids is None or s["speech_id"] in ids]
        if not selected or ids is not None and {s["speech_id"] for s in selected} != set(ids):
            raise FFSValidationError("Unknown/empty selected speech IDs")
        self.freeze()
        failures = []
        for sp in selected:
            sid = sp["speech_id"]
            try:
                path = self.out / "candidates" / f"{sid}.json"
                if not path.exists():
                    initial = self.discovery(sp)
                    records = self.recover(sp, initial)
                    write_json(path, {"workflow_id": self.identity, "source_input_hash": sp["input_hash"],
                                      "speech_id": sid, "initial_topics": initial, "occurrences": records})
                else:
                    self.candidates(sid)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                failures.append({"speech_id": sid, "error": f"{type(exc).__name__}: {exc}"})
                print(f"{sid}: ERROR {exc}", flush=True)
                if isinstance(exc, (ContextOverflow, ModelNotConfigured)):
                    break
        summary = {"workflow_id": self.identity, "output_folder": str(self.out),
                   "selected": len(selected), "model_calls": self.calls, "failures": failures}
        index = len(list((self.out / "invocations").glob("*.json"))) + 1
        write_json(self.out / "invocations" / f"{index:04d}.json", summary)
        return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="research_config.yaml")
    ap.add_argument("--workflow-config", default="refinement_config.yaml")
    ap.add_argument("--source-run")
    ap.add_argument("--speech-ids", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    p = Project(args.config)
    settings = yaml.safe_load(p.resolve(args.workflow_config).read_text(encoding="utf-8"))
    if args.source_run:
        settings["source_run"] = args.source_run
    workflow = Workflow(p, settings)
    if args.dry_run:
        print(json.dumps({"output_folder": str(workflow.out), "candidate_speeches": len(workflow.speeches),
                          "workflow_id": workflow.identity}, indent=2))
        return
    result = workflow.run(args.speech_ids)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
