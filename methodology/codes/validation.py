"""Candidate-level validation with source-linked final decisions."""
import argparse
import json
import re
from pathlib import Path
import yaml

from ffs.core import Project, digest, json_only, read_json, sha256_file, write_csv, write_json, write_once
from ffs.qwen import ContextOverflow, LocalQwen, QwenReply
from ffs.refinement import Workflow, ai_specific_label, bind_source, evidence_units, make_blocks, validate_topics

PROMPTS = {stage: f"prompts/03_validation_{stage}_v4.txt"
           for stage in ("fidelity", "link_locator", "claim_scope", "referent", "bridge_qa", "adjudication", "label_qa", "label_repair", "label_guard", "label_coverage")}
BUDGET = {"fidelity": 500, "link_locator": 450, "claim_scope": 220, "referent": 350,
          "bridge_qa": 300, "adjudication": 550, "label_qa": 250, "label_repair": 250,
          "label_guard": 180, "label_coverage": 180}
# "AI" must be upper case: a case-insensitive match also accepted unrelated words such as
# the Maori particle "ai". "artificial intelligence" stays case-insensitive.
AI_ANCHOR = re.compile(r"\bAI\b|(?i:artificial intelligence)")
OCR_AI_ALIAS = re.compile(r"\bAl(?:[-‑–][\w-]+)?\b")


NO_EXPLICIT_ANCHOR = "adjudication anchor ID does not explicitly name AI"
# Final labels must name AI. A faithful revised label that does not (e.g. "Risks of superintelligence")
# gets this prefix from Python, as adjudication labels always did, instead of being rejected.
AI_PREFIX = "AI: "
PREFIX_NOTE = " (including the 'AI:' prefix added because the label did not name AI)"


def with_ai_prefix(label):
    return label if ai_specific_label(label) else AI_PREFIX + label


def has_explicit_ai(quote, segments):
    if AI_ANCHOR.search(quote):
        return True
    # Some source transcriptions render AI with a lowercase L. Admit that
    # spelling only after the same speech defines it as artificial intelligence.
    return bool(OCR_AI_ALIAS.search(quote) and any(
        re.search(r"artificial intelligence\s*\(Al\)", s["text"], re.I) for s in segments))


def nearest_explicit_anchor(claim, ordered, explicit_ids):
    """Nearest explicit-AI sentence preceding ``claim``; the nearest following one only when no
    explicit AI sentence precedes it (same preference for backward reference as the bridge rule).
    Returns None when the speech has no other explicit AI sentence."""
    position = ordered.index(claim)
    before = [k for k in explicit_ids if ordered.index(k) < position]
    after = [k for k in explicit_ids if ordered.index(k) > position]
    return before[-1] if before else after[0] if after else None


def explicit_anchors(adjudication, units, segments):
    """Adjudication anchors whose exact sentence names AI, in the order given. Anchors that do not
    name AI are ignored (as for the locator), never a reason to exclude when an explicit one remains."""
    return [k for k in adjudication["ai_anchor_sentence_ids"] if has_explicit_ai(units[k]["quote"], segments)]


def final_disposition(fidelity, locator, links, adjudication, units, segments):
    if not adjudication["disposition"].startswith("INCLUDE"):
        return False
    if fidelity["decision"] not in {"SUPPORTED", "NEEDS_REVISION"}:
        return False
    claims = set(fidelity["claim_sentence_ids"])
    if not claims or set(adjudication["claim_sentence_ids"]) != claims:
        return False
    if not claims & set(locator["claim_sentence_ids"]):
        return False
    anchors = set(explicit_anchors(adjudication, units, segments))
    if not anchors:
        return False
    # The adjudication must keep every segment holding a claim; besides the fidelity segments it may
    # only add segments that hold an explicit AI anchor (never a segment that widens the claim).
    claim_segments = {units[k]["segment_id"] for k in claims}
    anchor_segments = {units[k]["segment_id"] for k in anchors}
    adjudicated = set(adjudication["segment_ids"])
    if not claim_segments <= adjudicated or not adjudicated <= set(fidelity["segment_ids"]) | anchor_segments:
        return False
    for claim in claims:
        if has_explicit_ai(units[claim]["quote"], segments):
            if claim not in anchors and not anchors & set(locator["ai_anchor_sentence_ids"]):
                return False
        elif not links.get(claim, False):
            return False
    return True


def source_lines(segments):
    return "\n".join(f"[{key}] {item['quote']}" for key, item in evidence_units(segments).items())


def export_speech_fields(master, speech_id):
    source = master[speech_id]
    country_code = source["metadata"].get("speaker")
    if not isinstance(country_code, str) or not re.fullmatch(r"[A-Z]{2,3}", country_code):
        raise ValueError(f"invalid country code in source metadata: {speech_id}")
    return {"country_code": country_code, "speech_text": source["original_text"]}


def ids(value, units, field):
    if not isinstance(value, list) or any(not isinstance(x, str) or x not in units for x in value):
        raise ValueError(f"invalid {field}")
    if len(value) != len(set(value)):
        raise ValueError(f"duplicate {field}")


def check(stage, result, candidate, segments):
    units = evidence_units(segments)
    common = {"claim_sentence_ids"}
    fields = {
        "fidelity": common | {"decision", "label", "segment_ids"},
        "link_locator": common | {"ai_anchor_sentence_ids"},
        "claim_scope": common,
        "referent": {"relation", "referring_expression", "antecedent_sentence_ids"},
        "bridge_qa": {"linked", "competing_sentence_ids"},
        "adjudication": common | {"disposition", "label", "segment_ids", "ai_anchor_sentence_ids"},
        "label_qa": {"decision", "label"},
        "label_repair": {"label"},
        "label_guard": {"accept", "reason"},
        "label_coverage": {"covered", "reason"},
    }[stage]
    if not isinstance(result, dict) or set(result) != fields:
        raise ValueError("wrong JSON keys")
    if stage == "claim_scope":
        ids(result["claim_sentence_ids"], units, "claim_sentence_ids")
        if not result["claim_sentence_ids"] or any(
                k not in candidate["allowed_sentence_ids"] for k in result["claim_sentence_ids"]):
            raise ValueError("claim scope must select nonempty subset of fidelity claims")
        return result
    if stage == "label_guard":
        if type(result["accept"]) is not bool or not isinstance(result["reason"], str):
            raise ValueError("invalid label guard answer")
        return result
    if stage == "label_coverage":
        if type(result["covered"]) is not bool or not isinstance(result["reason"], str):
            raise ValueError("invalid label coverage answer")
        return result
    if stage == "label_repair":
        if not isinstance(result["label"], str) or not result["label"].strip():
            raise ValueError("invalid label repair answer")
        result = {**result, "label": with_ai_prefix(result["label"])}
        if len(result["label"].split()) > 10:
            raise ValueError(f"label repair has {len(result['label'].split())} words; maximum is 10"
                             + PREFIX_NOTE * result["label"].startswith(AI_PREFIX))
        return result
    if stage == "label_qa":
        if result["decision"] not in {"KEEP", "REVISE"}:
            raise ValueError("invalid label QA decision")
        if not isinstance(result["label"], str) or not result["label"].strip():
            raise ValueError("invalid label QA label")
        if result["decision"] == "REVISE":
            result = {**result, "label": with_ai_prefix(result["label"])}
        if len(result["label"].split()) > 10:
            raise ValueError(f"label QA label has {len(result['label'].split())} words; maximum is 10"
                             + PREFIX_NOTE * result["label"].startswith(AI_PREFIX))
        if result["decision"] == "KEEP" and result["label"] != candidate["label"]:
            raise ValueError("KEEP changed the label")
        return result
    if ((stage == "fidelity" and result.get("decision") in {"UNSUPPORTED", "CONTEXT_INSUFFICIENT"}) or
            (stage == "adjudication" and result.get("disposition") == "EXCLUDE")):
        # Qwen sometimes uses null for an empty ID array on negative replies.
        # No source evidence is retained for a negative decision.
        result = {**result, **{key: [] for key in ("segment_ids", "claim_sentence_ids", "ai_anchor_sentence_ids")
                             if key in result and result[key] is None}}
    if stage == "bridge_qa":
        if type(result["linked"]) is not bool:
            raise ValueError("linked must be boolean")
        ids(result["competing_sentence_ids"], units, "competing_sentence_ids")
        if any(k not in candidate["intervening_sentence_ids"] for k in result["competing_sentence_ids"]):
            raise ValueError("competing referent must intervene between claim and anchor")
        if result["linked"] and result["competing_sentence_ids"]:
            raise ValueError("linked conflicts with listed competing referent")
        return result
    if stage == "referent":
        if isinstance(result["relation"], str):
            result = {**result, "relation": result["relation"].upper()}
        if result["relation"] not in {"COREFERENCE", "NONE", "AMBIGUOUS"}:
            raise ValueError("invalid referent relation")
        ids(result["antecedent_sentence_ids"], units, "antecedent_sentence_ids")
        if any(k not in candidate["allowed_sentence_ids"] for k in result["antecedent_sentence_ids"]):
            raise ValueError("referent cited sentence not shown to model")
        expression = result["referring_expression"]
        if not isinstance(expression, str):
            raise ValueError("referring_expression is not a string")
        if result["relation"] == "COREFERENCE":
            if not expression or not result["antecedent_sentence_ids"] or not any(
                    expression in units[k]["quote"] for k in candidate["claim_sentence_ids"]):
                raise ValueError("unverifiable referential expression")
            if expression.lower() in {"also", "furthermore", "in this respect", "we must bear in mind"}:
                raise ValueError("transition is not a referential expression")
        elif expression or result["antecedent_sentence_ids"]:
            raise ValueError("negative referent must have empty expression and IDs")
        return result
    if stage == "adjudication" and result.get("disposition") == "EXCLUDE":
        # A negative cannot leak a candidate into the final dataset. Preserve
        # the raw reply, but discard incidental evidence IDs in the normalized
        # disposition; segment IDs here are sometimes used instead of sentence IDs.
        result = {**result, "claim_sentence_ids": [], "ai_anchor_sentence_ids": []}
    if stage in {"fidelity", "adjudication"} and isinstance(result.get("segment_ids"), list):
        # Existing v1 normalization accepts a supplied sentence ID in this
        # field only when its parent source segment is unambiguous.
        mapped = [units[x]["segment_id"] if x in units else x for x in result["segment_ids"]]
        result = {**result, "segment_ids": list(dict.fromkeys(mapped))}
        if (result.get("disposition") == "INCLUDE_REVISED" and
                result.get("label") == candidate["label"] and
                result["segment_ids"] == candidate["segment_ids"]):
            result["disposition"] = "INCLUDE_ORIGINAL"
        if (stage == "adjudication" and result.get("disposition", "").startswith("INCLUDE") and
                isinstance(result.get("label"), str) and not ai_specific_label(result["label"])):
            result = {**result, "label": with_ai_prefix(result["label"]), "disposition": "INCLUDE_REVISED"}
    ids(result["claim_sentence_ids"], units, "claim_sentence_ids")
    if stage == "link_locator":
        ids(result["ai_anchor_sentence_ids"], units, "ai_anchor_sentence_ids")
        # This is retrieval, not a verdict. Deterministically discard proposed
        # anchors whose exact sentence does not name AI; keep the raw reply log.
        return {**result, "ai_anchor_sentence_ids": [k for k in result["ai_anchor_sentence_ids"]
                                                    if has_explicit_ai(units[k]["quote"], segments)]}
    if not isinstance(result["segment_ids"], list) or any(
            x not in {s["segment_id"] for s in segments} for x in result["segment_ids"]):
        raise ValueError("invalid segment IDs")
    if stage == "fidelity":
        verdict = result["decision"]
        if verdict not in {"SUPPORTED", "NEEDS_REVISION", "UNSUPPORTED", "CONTEXT_INSUFFICIENT"}:
            raise ValueError("invalid fidelity decision")
        positive = verdict in {"SUPPORTED", "NEEDS_REVISION"}
        if verdict == "SUPPORTED" and (result["label"] != candidate["label"] or
                                        result["segment_ids"] != candidate["segment_ids"]):
            # An adjacent continuation can supply additional evidence for the
            # same label. Preserve it as a revision, never as original support.
            source_ids = [s["segment_id"] for s in segments]
            old, new = set(candidate["segment_ids"]), set(result["segment_ids"])
            adjacent = all(any(abs(source_ids.index(extra) - source_ids.index(cited)) == 1
                               for cited in old) for extra in new - old) if new - old else False
            original_claim = any(units[k]["segment_id"] in old for k in result["claim_sentence_ids"])
            if (result["label"] == candidate["label"] and old < new and adjacent and original_claim):
                result = {**result, "decision": "NEEDS_REVISION"}
            else:
                raise ValueError("SUPPORTED changed original label/IDs")
    else:
        verdict = result["disposition"]
        if verdict not in {"INCLUDE_ORIGINAL", "INCLUDE_REVISED", "EXCLUDE"}:
            raise ValueError("invalid disposition")
        ids(result["ai_anchor_sentence_ids"], units, "ai_anchor_sentence_ids")
        positive = verdict != "EXCLUDE"
        if verdict == "INCLUDE_ORIGINAL" and (result["label"] != candidate["label"] or
                                               result["segment_ids"] != candidate["segment_ids"]):
            raise ValueError("INCLUDE_ORIGINAL changed original label/IDs")
        if positive and not any(has_explicit_ai(units[k]["quote"], segments) for k in result["ai_anchor_sentence_ids"]):
            raise ValueError(NO_EXPLICIT_ANCHOR)
    if positive:
        # Same acceptance rule as before; each failure now gets a specific message so that the
        # technical retry can tell the model what to correct.
        if not isinstance(result["label"], str):
            raise ValueError("invalid positive label/IDs: label must be a string")
        if stage == "adjudication" and not ai_specific_label(result["label"]):
            raise ValueError("invalid positive label/IDs: label must name AI explicitly")
        if len(result["label"].split()) > 10:
            raise ValueError(f"invalid positive label/IDs: label has {len(result['label'].split())} words; "
                             "maximum is 10")
        if not result["segment_ids"] or not result["claim_sentence_ids"]:
            raise ValueError("invalid positive label/IDs: segment_ids and claim_sentence_ids must be nonempty")
        if stage == "fidelity" and any(units[k]["segment_id"] not in result["segment_ids"]
                                       for k in result["claim_sentence_ids"]):
            raise ValueError("fidelity claim sentence must be in supporting segment")
    elif result["label"] is not None or result["segment_ids"] or (
            stage == "fidelity" and result["claim_sentence_ids"]):
        raise ValueError("negative verdict must use null label and empty IDs")
    return result


class TechnicalFailure(RuntimeError):
    """A candidate-level technical failure: the model kept returning invalid answers (or the request
    cannot fit the context). Recorded per candidate; never an inclusion decision. Infrastructure
    errors (network, disk, cache mismatch, corrupted input) are NOT TechnicalFailure and stop the run."""

    def __init__(self, occurrence_id, stage, attempts, error, kind, call_folder):
        super().__init__(f"{occurrence_id}/{stage}: exhausted invalid answers" if kind == "invalid_answers"
                         else f"{occurrence_id}/{stage}: {error}")
        self.record = {"stage": stage, "attempts": attempts, "error": error, "kind": kind,
                       "call_folder": call_folder}


def call_folder_name(folder):
    parts = Path(folder).parts
    return "/".join(parts[parts.index("calls") + 1:]) if "calls" in parts else str(folder)


def ask(client, project, stage, user, folder, candidate, segments):
    accepted = folder / f"{stage}.json"
    prompt = project.resolve(PROMPTS[stage]).read_text()
    request_digest = digest({"stage": stage, "prompt": prompt, "user": user,
                             "candidate": candidate, "segments": segments,
                             "budget": BUDGET[stage], "model": project.cfg["model"]})
    if accepted.exists():
        cached = read_json(accepted)
        if cached.get("request_digest") != request_digest:
            raise ValueError("cached validation input does not match current request")
        # Rebuild the answer from the verbatim reply, exactly as on first acceptance. The stored
        # "parsed" copy is key-sorted by write_json; later requests embed json.dumps() of upstream
        # answers, so returning it would change those requests on resume.
        parsed = check(stage, json_only(cached["raw"]), candidate, segments)
        if parsed != cached["parsed"]:
            raise ValueError("cached validation answer does not match its raw model reply")
        return parsed
    last_error = ""
    for attempt in range(1, 4):
        attempt_path = folder / f"{stage}_attempt_{attempt:03d}.json"
        if attempt_path.exists():
            # Resume: replay recorded attempts instead of asking again, so an interrupted retry
            # sequence continues exactly where it stopped and immutable logs are never rewritten.
            prior = read_json(attempt_path)
            if prior.get("request_digest") != request_digest:
                raise ValueError("cached validation input does not match current request")
            if prior.get("status") == "invalid":
                last_error = prior["error"]
                continue
            parsed = check(stage, json_only(prior["raw"]), candidate, segments)
            if parsed != prior["parsed"]:
                raise ValueError("recorded validation attempt does not match its raw model reply")
            write_json(accepted, prior)
            return parsed
        retry = ""
        if last_error:
            retry = ("\nTECHNICAL RETRY: " + last_error +
                     ". Correct only the invalid field for the SAME candidate. "
                     "Segment IDs have the form S123-001; sentence IDs have the form S123-001#01. "
                     "Do not use a source from an unrelated segment.")
            if stage == "fidelity":
                retry += (" Original cited segment IDs: " + json.dumps(candidate["segment_ids"]) +
                          ". Allowed sentence IDs in this context: " +
                          json.dumps(list(evidence_units(segments))) +
                          ". If the label or supporting segments change, use NEEDS_REVISION. "
                          "SUPPORTED must copy both exactly.")
            if stage == "referent":
                retry += (" Examine ONLY target claim sentence " +
                          json.dumps(candidate["claim_sentence_ids"]) +
                          ". Do not resolve an expression in a neighboring sentence. "
                          "Use COREFERENCE, NONE or AMBIGUOUS.")
            if stage == "label_qa":
                retry += (" Count words separated by spaces. The revised label MUST have at most "
                          "10 words. Do not repeat the invalid label; shorten it while preserving "
                          "the source-supported AI assertion and its normative stance.")
            elif "words; maximum is 10" in last_error:
                retry += (" Count words separated by spaces: the label MUST have at most 10 words. "
                          "Shorten the label without changing the proposition, its actor, polarity "
                          "or status; keep the same decision and source IDs.")
        text = user + retry
        messages = [{"role": "system", "content": prompt},
                    {"role": "user", "content": text}]
        lookup = getattr(client, "recorded", None)
        recorded = lookup(attempt_path, messages) if lookup else None
        if recorded:
            # Byte-identical request recorded by an earlier validation: reuse its verbatim reply.
            # The reply is judged below by the CURRENT check(), exactly like a new reply.
            preflight = recorded["preflight"]
            reply = QwenReply(raw=recorded["raw"], finish_reason=recorded["finish_reason"], usage={},
                              served_model="recorded", duration_seconds=0.0, response_id=None)
        else:
            try:
                preflight = client.preflight(messages, BUDGET[stage])
            except ContextOverflow as exc:
                raise TechnicalFailure(candidate["occurrence_id"], stage, attempt - 1, str(exc),
                                       "context_overflow", call_folder_name(folder)) from exc
            reply = client.generate(messages, BUDGET[stage])
        log = {"request_digest": request_digest, "messages": messages, "preflight": preflight, "raw": reply.raw,
               "finish_reason": reply.finish_reason}
        if recorded:
            log["reused_from"] = recorded["source"]
        # Only the model answer is judged here; storage errors below are infrastructural and propagate.
        try:
            if reply.finish_reason != "stop":
                raise ValueError("truncated output")
            parsed = check(stage, json_only(reply.raw), candidate, segments)
        except Exception as exc:
            last_error = str(exc)
            log.update(status="invalid", error=last_error)
            write_json(attempt_path, log)
            continue
        log.update(status="accepted", parsed=parsed)
        write_json(attempt_path, log)
        write_json(accepted, log)
        return parsed
    raise TechnicalFailure(candidate["occurrence_id"], stage, 3, last_error, "invalid_answers",
                           call_folder_name(folder))


class RecordedReplies:
    """Model client that reuses the replies recorded by an earlier validation.

    A recorded attempt is reused only when it has the same path under calls/ (same speech, candidate,
    stage and attempt number) AND byte-identical messages (system prompt and user message, including
    any technical-retry text). Every other request goes to ``inner``. Reused attempt logs carry
    ``reused_from``. The earlier validation's files are only read."""

    def __init__(self, inner, source_output, target_output):
        self.inner = inner
        self.source = Path(source_output) / "calls"
        self.target = Path(target_output) / "calls"
        self.reused = 0

    def recorded(self, attempt_path, messages):
        try:
            relative = Path(attempt_path).relative_to(self.target)
        except ValueError:
            return None
        path = self.source / relative
        if not path.is_file():
            return None
        log = read_json(path)
        if log.get("messages") != messages:
            return None
        self.reused += 1
        return {"raw": log["raw"], "finish_reason": log["finish_reason"], "preflight": log["preflight"],
                "source": relative.as_posix()}

    def preflight(self, *args, **kwargs):
        return self.inner.preflight(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.inner.generate(*args, **kwargs)


STATUSES = ("INCLUDE", "EXCLUDE", "UNRESOLVED_LABEL", "TECHNICAL_FAILURE", "PENDING")


def failure_result(candidate, failure):
    """Ledger record for a candidate whose validation ended in a TechnicalFailure."""
    return {"candidate": candidate, "technical_failure": failure.record,
            "final": {"disposition": "TECHNICAL_FAILURE", "label": None, "label_status": "TECHNICAL_FAILURE",
                      "segment_ids": [], "claim_sentence_ids": [], "ai_anchor_sentence_ids": []}}


def final_status(result):
    final = result["final"]
    if final["disposition"] in ("INCLUDE", "TECHNICAL_FAILURE"):
        return final["disposition"]
    return "UNRESOLVED_LABEL" if final.get("label_status") == "UNRESOLVED_LABEL" else "EXCLUDE"


def validate_candidate(client, project, root, candidate, segments):
    """Validate one candidate under ``root``; a TechnicalFailure is persisted at once and returned as
    a TECHNICAL_FAILURE record. Any other exception propagates and stops the run."""
    marker = root / "technical_failures" / f"{candidate['occurrence_id']}.json"
    if marker.exists():
        return read_json(marker)
    try:
        return validate_one(client, project, root, candidate, segments)
    except TechnicalFailure as failure:
        record = failure_result(candidate, failure)
        write_json(marker, record)
        print(candidate["occurrence_id"], "TECHNICAL_FAILURE", failure.record, flush=True)
        return record


def resolutions(output):
    """occurrence_id -> (tag, result) for TECHNICAL_FAILURE candidates later resolved by an explicit
    retry pass. A candidate is resolved at most once: later passes skip resolved candidates.
    Original decisions are never rewritten."""
    out = {}
    for tag_dir in sorted((output / "technical_retries").glob("*")):
        for path in sorted((tag_dir / "resolved").glob("*.json")):
            out[path.stem] = (tag_dir.name, read_json(path))
    return out


def evidence_text(units, ids):
    return " || ".join(f"[{k}] {units[k]['quote']}" for k in ids if k in units)


def main(argv=None, client=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="research_config.yaml")
    ap.add_argument("--workflow-config", default="refinement_config.yaml")
    ap.add_argument("--source-run")
    ap.add_argument("--candidates-folder")
    ap.add_argument("--output")
    ap.add_argument("--speech-ids", nargs="*")
    ap.add_argument("--case-ids", nargs="*")
    ap.add_argument("--retry-technical-failures", metavar="TAG",
                    help="Explicitly re-validate unresolved TECHNICAL_FAILURE candidates into "
                         "technical_retries/TAG/ (original decisions are never rewritten)")
    ap.add_argument("--reuse-calls-from", metavar="VALIDATION",
                    help="Earlier validation folder (name under <run>/03/ or path) whose recorded replies "
                         "are reused for byte-identical requests; it is only read. Part of the validation "
                         "identity. Never used by --retry-technical-failures.")
    args = ap.parse_args(argv)
    project = Project(args.config)
    settings = yaml.safe_load(project.resolve(args.workflow_config).read_text())
    source_run = args.source_run or settings["source_run"]
    settings["source_run"] = source_run
    source, speech_manifest, all_segments = bind_source(project, source_run)
    master = {speech["speech_id"]: speech for speech in read_json(source / "02/master_speeches.json")}
    candidates_folder = args.candidates_folder or Workflow(project, settings).out.name
    base = source / "03" / candidates_folder / "candidates"
    candidate_workflow = read_json(base.parent / "workflow_manifest.json")
    prompts = {stage: sha256_file(project.resolve(path)) for stage, path in PROMPTS.items()}
    provenance = {"version": "validation_v4", "source_run": source_run,
                  "source_manifest_sha256": sha256_file(source / "01/version_manifest.json"),
                  "segments_sha256": sha256_file(source / "02/candidate_segments.json"),
                  "candidate_workflow_manifest_sha256": sha256_file(base.parent / "workflow_manifest.json"),
                  "prompt_hashes": prompts, "code_sha256": sha256_file(Path(__file__)),
                  "model": project.cfg["model"]}
    reuse_source = None
    if args.reuse_calls_from:
        reuse_source = Path(args.reuse_calls_from)
        if not reuse_source.is_dir():
            reuse_source = source / "03" / args.reuse_calls_from
        reuse_manifest = read_json(reuse_source / "validation_manifest.json")
        if reuse_manifest["model"] != project.cfg["model"]:
            raise ValueError(f"cannot reuse replies of another model: {reuse_manifest['model']}")
        provenance["reused_calls_from"] = reuse_manifest["validation_id"]
    identity = digest(provenance)
    base_output = Path(args.output) if args.output else source / "03" / f"validation_v4_{identity[:12]}"
    subset = bool(args.speech_ids or args.case_ids)
    output = (base_output / "subsets" / digest({"speech_ids": args.speech_ids,
              "case_ids": args.case_ids})[:12]) if subset else base_output
    legacy = output / "run_summary.json"
    if legacy.exists() and "complete" not in read_json(legacy):
        raise ValueError(f"{output} holds outputs of an older export format; use a new --output")
    write_json(output / "validation_manifest.json", {**provenance, "validation_id": identity})
    for stage, path in PROMPTS.items():
        write_once(output / "prompts" / f"{stage}.txt", project.resolve(path).read_bytes())
    client = client or LocalQwen(project)
    if reuse_source and not args.retry_technical_failures:
        # An explicit retry must ask the model again; reusing would replay the same failed replies.
        client = RecordedReplies(client, reuse_source, output)
    selected = [sp for sp in speech_manifest if not args.speech_ids or sp["speech_id"] in args.speech_ids]
    if not selected or (args.speech_ids and {s["speech_id"] for s in selected} != set(args.speech_ids)):
        raise ValueError("unknown or empty speech selection")

    # Input integrity: any problem here is infrastructural and stops the run before validation.
    speech_inputs = {}
    for sp in selected:
        sid = sp["speech_id"]
        if not (base / f"{sid}.json").exists():
            raise ValueError(f"candidate recovery not complete: {sid}")
        record = read_json(base / f"{sid}.json")
        if (record["source_input_hash"] != sp["input_hash"] or
                record["workflow_id"] != candidate_workflow["workflow_id"] or
                record["speech_id"] != sid):
            raise ValueError(f"candidate source hash mismatch: {sid}")
        segments = [s for s in all_segments if s["speech_id"] == sid]
        occurrence_ids = [c["occurrence_id"] for c in record["occurrences"]]
        if len(occurrence_ids) != len(set(occurrence_ids)):
            raise ValueError(f"duplicate candidate occurrence ID: {sid}")
        for c in record["occurrences"]:
            if c["speech_id"] != sid:
                raise ValueError(f"candidate speech ID mismatch: {sid}")
            validate_topics({"speech_id": sid, "topics": [{"label": c["label"],
                             "segment_ids": c["segment_ids"]}]}, sid, segments, 10)
        selected_candidates = [c for c in record["occurrences"] if
                               not args.case_ids or c["occurrence_id"] in args.case_ids]
        if selected_candidates:
            speech_inputs[sid] = (sp, segments, selected_candidates)
    found_case_ids = {c["occurrence_id"] for _, _, cs in speech_inputs.values() for c in cs}
    if args.case_ids and found_case_ids != set(args.case_ids):
        raise ValueError(f"requested candidate IDs missing: {sorted(set(args.case_ids) - found_case_ids)}")

    def decision_path(sid):
        return output / "decisions" / f"{sid}.json"

    def check_decision(sid):
        record = read_json(decision_path(sid))
        if (record["validation_id"] != identity or
                record["candidates_sha256"] != sha256_file(base / f"{sid}.json") or
                [r["candidate"] for r in record["results"]] != speech_inputs[sid][2]):
            raise ValueError(f"decision/candidate coverage mismatch: {sid}")
        return record

    if args.retry_technical_failures:
        tag = args.retry_technical_failures
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", tag):
            raise ValueError("retry tag must be 1-40 characters [A-Za-z0-9_.-]")
        retry_root = output / "technical_retries" / tag
        resolved = resolutions(output)
        for sid, (sp, segments, _) in speech_inputs.items():
            if not decision_path(sid).exists():
                continue
            for result in check_decision(sid)["results"]:
                oid = result["candidate"]["occurrence_id"]
                if result["final"]["disposition"] != "TECHNICAL_FAILURE" or oid in resolved:
                    continue
                done = retry_root / "resolved" / f"{oid}.json"
                if done.exists():
                    continue
                if (retry_root / "technical_failures" / f"{oid}.json").exists():
                    print(oid, f"already failed in retry pass {tag}; use a new tag for a new attempt", flush=True)
                retried = validate_candidate(client, project, retry_root, result["candidate"], segments)
                if retried["final"]["disposition"] != "TECHNICAL_FAILURE":
                    write_json(done, retried)
                print(oid, "RETRY", tag, retried["final"]["disposition"], flush=True)
    else:
        for sid, (sp, segments, selected_candidates) in speech_inputs.items():
            if decision_path(sid).exists():
                continue  # resume: a written decision record is final for this validation pass
            results = [validate_candidate(client, project, output, candidate, segments)
                       for candidate in selected_candidates]
            write_json(decision_path(sid), {"validation_id": identity, "speech_id": sid,
                       "source_input_hash": sp["input_hash"],
                       "candidates_sha256": sha256_file(base / f"{sid}.json"), "results": results})

    summary = export(output, identity, master, speech_inputs, check_decision, decision_path,
                     resolutions(output), subset)
    print(json.dumps({"output": str(output), **{k: summary[k] for k in (
        "complete", "status_counts", "processed_speeches", "selected_speeches", "export_folder")}},
        ensure_ascii=False), flush=True)
    if isinstance(client, RecordedReplies):
        print(json.dumps({"reused_recorded_replies": client.reused}), flush=True)
    if not summary["complete"]:
        raise SystemExit(1)


LEDGER_FIELDS = ["speech_id", "topic_id", "country_code", "year", "origin", "candidate_label",
                 "candidate_segment_ids", "status", "disposition", "final_label", "label_status",
                 "final_segment_ids", "claim_sentence_ids", "claim_text", "ai_anchor_sentence_ids", "anchor_text",
                 "duplicate_of", "failure_stage", "failure_kind", "failure_attempts", "failure_error",
                 "resolved_by_retry", "speech_text"]
TOPIC_FIELDS = ["speech_id", "topic_id", "country_code", "year", "topic", "segment_ids", "claim_sentence_ids",
                "claim_text", "ai_anchor_sentence_ids", "anchor_text", "speech_text"]


def export(output, identity, master, speech_inputs, check_decision, decision_path, resolved, subset):
    """Write the ledger of ALL selected candidates (with status), the final topic file (INCLUDE only)
    and the run summary. In-progress exports go to exports/<content digest>/ (immutable, idempotent);
    the root-level files are written once, only when the result is complete."""
    ledger, topics, counts = [], [], {s: 0 for s in STATUSES}
    processed = 0
    for sid, (sp, segments, selected_candidates) in speech_inputs.items():
        units = evidence_units(segments)
        fields = export_speech_fields(master, sid)
        year_match = re.match(r"\d{4}", str(master[sid]["metadata"].get("date", "")))
        year = year_match.group() if year_match else ""
        if decision_path(sid).exists():
            processed += 1
            results = []
            for result in check_decision(sid)["results"]:
                oid = result["candidate"]["occurrence_id"]
                if result["final"]["disposition"] == "TECHNICAL_FAILURE" and oid in resolved:
                    tag, retried = resolved[oid]
                    results.append((retried, tag, result))
                else:
                    results.append((result, "", None))
        else:
            results = [({"candidate": c, "final": {"disposition": "PENDING", "label": None, "label_status": "",
                         "segment_ids": [], "claim_sentence_ids": [], "ai_anchor_sentence_ids": []}}, "", None)
                       for c in selected_candidates]
        seen = {}
        for result, tag, original in results:
            c, f = result["candidate"], result["final"]
            status = "PENDING" if f["disposition"] == "PENDING" else final_status(result)
            counts[status] += 1
            key = (f["label"], tuple(f["segment_ids"])) if status == "INCLUDE" else None
            duplicate_of = seen.get(key) if key else None
            if key and key not in seen:
                seen[key] = c["occurrence_id"]
            failure = (original or result).get("technical_failure") or {}
            ledger.append({"speech_id": sid, "topic_id": c["occurrence_id"], **fields, "year": year,
                           "origin": c["origin"], "candidate_label": c["label"],
                           "candidate_segment_ids": ";".join(c["segment_ids"]), "status": status,
                           "disposition": f["disposition"], "final_label": f["label"] or "",
                           "label_status": f["label_status"], "final_segment_ids": ";".join(f["segment_ids"]),
                           "claim_sentence_ids": ";".join(f["claim_sentence_ids"]),
                           "claim_text": evidence_text(units, f["claim_sentence_ids"]),
                           "ai_anchor_sentence_ids": ";".join(f["ai_anchor_sentence_ids"]),
                           "anchor_text": evidence_text(units, f["ai_anchor_sentence_ids"]),
                           "duplicate_of": duplicate_of or "",
                           "failure_stage": failure.get("stage", ""), "failure_kind": failure.get("kind", ""),
                           "failure_attempts": failure.get("attempts", ""), "failure_error": failure.get("error", ""),
                           "resolved_by_retry": tag})
            if status == "INCLUDE" and not duplicate_of:
                topics.append({"speech_id": sid, "topic_id": c["occurrence_id"], **fields, "year": year,
                               "topic": f["label"], "segment_ids": ";".join(f["segment_ids"]),
                               "claim_sentence_ids": ";".join(f["claim_sentence_ids"]),
                               "claim_text": evidence_text(units, f["claim_sentence_ids"]),
                               "ai_anchor_sentence_ids": ";".join(f["ai_anchor_sentence_ids"]),
                               "anchor_text": evidence_text(units, f["ai_anchor_sentence_ids"])})
    complete = counts["PENDING"] == 0 and counts["TECHNICAL_FAILURE"] == 0
    export_id = digest({"identity": identity, "ledger": ledger, "topics": topics})[:12]
    folder = output / "exports" / export_id
    write_csv(folder / "all_occurrences.csv", ledger, LEDGER_FIELDS)
    write_csv(folder / "topics_final.csv", topics, TOPIC_FIELDS)
    summary = {"validation_id": identity, "subset": subset, "complete": complete,
               "selected_speeches": len(speech_inputs), "processed_speeches": processed,
               "candidate_occurrences": len(ledger), "status_counts": counts,
               "candidates_to_resolve": counts["PENDING"] + counts["TECHNICAL_FAILURE"],
               "validated_topics": len(topics), "export_folder": str(folder.relative_to(output)),
               "topics_sha256": sha256_file(folder / "topics_final.csv"),
               "ledger_sha256": sha256_file(folder / "all_occurrences.csv"),
               "unresolved_technical_failures": [r["topic_id"] for r in ledger if r["status"] == "TECHNICAL_FAILURE"],
               "note": ("COMPLETE: every selected candidate has a validation status." if complete else
                        "INCOMPLETE: pending candidates or unresolved technical failures remain.")}
    write_json(folder / "run_summary.json", summary)
    if complete:
        for name in ("all_occurrences.csv", "topics_final.csv", "run_summary.json"):
            write_once(output / name, (folder / name).read_bytes())
    return summary


def validate_one(client, project, output, candidate, segments):
    sid, oid = candidate["speech_id"], candidate["occurrence_id"]
    if candidate["origin"] == "discovery":
        discovery_context = segments
    elif "-B" in oid:
        index = int(oid.split("-B")[1].split("-")[0]) - 1
        discovery_context = make_blocks(segments, 2, 1)[index]["segments"]
    else:
        discovery_context = [s for s in segments if s["segment_id"] in candidate["segment_ids"]]
    folder = output / "calls" / sid / oid
    roles = {s["segment_id"]: ("SOURCE_CITED" if s["segment_id"] in candidate["segment_ids"]
                                else "CONTEXT_ONLY") for s in discovery_context}
    cited = [s for s in discovery_context if s["segment_id"] in candidate["segment_ids"]]
    a = ask(client, project, "fidelity",
            "CANDIDATE: " + json.dumps(candidate) + "\nCITED SOURCE FIRST:\n" + source_lines(cited) +
            "\nCONTEXT ROLES: " + json.dumps(roles) +
            "\nDISCOVERY CONTEXT SENTENCES:\n" + source_lines(discovery_context),
            folder, candidate, discovery_context)
    print(oid, "fidelity", json.dumps(a, ensure_ascii=False), flush=True)
    if a["decision"] in {"UNSUPPORTED", "CONTEXT_INSUFFICIENT"} and candidate["origin"] == "discovery":
        cited_positions = [i for i, s in enumerate(segments)
                           if s["segment_id"] in candidate["segment_ids"]]
        local_positions = {j for i in cited_positions
                           for j in range(max(0, i - 1), min(len(segments), i + 2))}
        local_context = [s for i, s in enumerate(segments) if i in local_positions]
        a_focused = ask(client, project, "fidelity",
                        "CANDIDATE: " + json.dumps(candidate) +
                        "\nFOCUSED RECHECK OF THE SAME CANDIDATE AFTER A NEGATIVE FULL-SPEECH PASS. "
                        "Examine the cited assertion and its immediate continuation; "
                        "do not substitute another topic."
                        "\nCITED SOURCE FIRST:\n" + source_lines(cited) +
                        "\nLOCAL SOURCE SENTENCES:\n" + source_lines(local_context),
                        folder / "fidelity_focused_recheck", candidate, local_context)
        print(oid, "fidelity_focused_recheck", json.dumps(a_focused, ensure_ascii=False), flush=True)
        if a_focused["decision"] in {"SUPPORTED", "NEEDS_REVISION"}:
            a = a_focused
    elif a["decision"] in {"UNSUPPORTED", "CONTEXT_INSUFFICIENT"}:
        a_full = ask(client, project, "fidelity",
                     "CANDIDATE: " + json.dumps(candidate) +
                     "\nRECHECK THE SAME CANDIDATE, NOT A DIFFERENT AI TOPIC. "
                     "The earlier block was insufficient or rejected it."
                     "\nCITED SOURCE FIRST:\n" + source_lines(cited) +
                     "\nCOMPLETE SPEECH SOURCE SENTENCES:\n" + source_lines(segments),
                     folder / "fidelity_full_recheck", candidate, segments)
        print(oid, "fidelity_full_recheck", json.dumps(a_full, ensure_ascii=False), flush=True)
        if a_full["decision"] in {"SUPPORTED", "NEEDS_REVISION"}:
            a = a_full
    b = ask(client, project, "link_locator",
            "CANDIDATE: " + json.dumps(candidate) +
            "\nFIDELITY CLAIM SENTENCE IDS: " + json.dumps(a["claim_sentence_ids"]) +
            "\nCOMPLETE SPEECH:\n" + source_lines(segments),
            folder, candidate, segments)
    print(oid, "link_locator", json.dumps(b, ensure_ascii=False), flush=True)
    units = evidence_units(segments)
    fidelity_raw = a
    claim_scope = None
    if (a["decision"] in {"SUPPORTED", "NEEDS_REVISION"} and
            set(b["claim_sentence_ids"]) < set(a["claim_sentence_ids"])):
        fidelity_claims = a["claim_sentence_ids"]
        scope_candidate = {**candidate, "allowed_sentence_ids": fidelity_claims}
        claim_scope = ask(client, project, "claim_scope",
                    "CANDIDATE LABEL: " + a["label"] +
                    "\nFIDELITY CLAIM IDS: " + json.dumps(fidelity_claims) +
                    "\nLOCATOR CLAIM IDS: " + json.dumps(b["claim_sentence_ids"]) +
                    "\nPOSSIBLE AI ANCHOR IDS: " + json.dumps(b["ai_anchor_sentence_ids"]) +
                    "\nDISPUTED SOURCE SENTENCES:\n" +
                    "\n".join(f"[{k}] {units[k]['quote']}" for k in fidelity_claims),
                    folder / "claim_scope", scope_candidate, segments)
        print(oid, "claim_scope", json.dumps(claim_scope, ensure_ascii=False), flush=True)
        a = {**a, "claim_sentence_ids": claim_scope["claim_sentence_ids"]}
    ordered = list(units)
    explicit_ids = [k for k in ordered if has_explicit_ai(units[k]["quote"], segments)]
    # The locator returns at most three anchors in source order, which in AI-dense speeches are
    # often far from the claim. When the locator found an AI anchor for this proposition, also
    # offer the nearest explicit AI sentence of every non-explicit claim. When it found none
    # (e.g. bots or generic technology), no anchor is added: proximity never creates a link.
    # The bridge still judges the link, and a negative bridge still excludes the candidate.
    nearest = [k for k in (nearest_explicit_anchor(claim, ordered, explicit_ids)
                           for claim in a["claim_sentence_ids"]
                           if not has_explicit_ai(units[claim]["quote"], segments)) if k
               ] if b["ai_anchor_sentence_ids"] else []
    anchors = list(dict.fromkeys(b["ai_anchor_sentence_ids"] +
                                 [k for k in a["claim_sentence_ids"]
                                  if has_explicit_ai(units[k]["quote"], segments)] + nearest))
    referents, bridges, links = {}, {}, {}
    packet_ids = set(a["claim_sentence_ids"] + anchors)
    for claim in a["claim_sentence_ids"]:
        if has_explicit_ai(units[claim]["quote"], segments):
            links[claim] = True
            continue
        if not anchors:
            links[claim] = False
            continue
        point = ordered.index(claim)
        before = [k for k in anchors if ordered.index(k) <= point]
        anchor = max(before, key=ordered.index) if before else min(anchors, key=ordered.index)
        near = ordered[max(0, point - 6):point + 1]
        near_segments = [s for s in segments if s["segment_id"] in
                         {units[k]["segment_id"] for k in near}]
        target = {**candidate, "claim_sentence_ids": [claim], "allowed_sentence_ids": near}
        d = ask(client, project, "referent",
                "TARGET CLAIM SENTENCE ID: " + claim +
                "\nRESOLVE ONLY AN EXPRESSION INSIDE THIS TARGET SENTENCE."
                "\nTARGET SENTENCE: [" + claim + "] " + units[claim]["quote"] +
                "\nPRECEDING SOURCE SENTENCES:\n" +
                "\n".join(f"[{k}] {units[k]['quote']}" for k in near[:-1]),
                folder / "claim_links" / claim, target, near_segments)
        referents[claim] = d
        lo, hi = sorted((point, ordered.index(anchor)))
        span = ordered[lo:hi + 1]
        packet_ids.update(span)
        bridge_candidate = {**candidate, "claim_sentence_ids": [claim],
                            "intervening_sentence_ids": ordered[lo + 1:hi]}
        q = ask(client, project, "bridge_qa",
                "TARGET CLAIM SENTENCE ID: " + claim +
                "\nEXPLICIT AI ANCHOR SENTENCE ID: " + anchor +
                "\nSOURCE SENTENCES INCLUDING INTERVENING REFERENTS:\n" +
                "\n".join(f"[{k}] {units[k]['quote']}" for k in span),
                folder / "claim_links" / claim, bridge_candidate, segments)
        bridges[claim] = q
        non_ai_referent = d["relation"] == "COREFERENCE" and not any(
            has_explicit_ai(units[k]["quote"], segments) for k in d["antecedent_sentence_ids"])
        links[claim] = q["linked"] and not non_ai_referent
        print(oid, "claim_link", claim, json.dumps({"referent": d, "bridge": q,
              "linked": links[claim]}, ensure_ascii=False), flush=True)
    packet = "\n".join(f"[{k}] {units[k]['quote']}" for k in ordered if k in packet_ids)
    adjudication_failure, c = None, None
    if anchors:
        try:
            c = ask(client, project, "adjudication",
                    "CANDIDATE: " + json.dumps(candidate) +
                    "\nFIDELITY (diagnostic): " + json.dumps(a) +
                    "\nLOCATED CLAIM IDS: " + json.dumps(b["claim_sentence_ids"]) +
                    "\nALL MATERIAL CLAIM SENTENCE IDS: " + json.dumps(a["claim_sentence_ids"]) +
                    "\nPOSSIBLE EXPLICIT AI ANCHOR IDS: " + json.dumps(anchors) +
                    "\nPER-SENTENCE AI LINKS: " + json.dumps(links) +
                    "\nPER-SENTENCE REFERENTS: " + json.dumps(referents) +
                    "\nPER-SENTENCE BRIDGES: " + json.dumps(bridges) +
                    "\nSOURCE PACKET:\n" + packet,
                    folder, candidate, segments)
            print(oid, "adjudication", json.dumps(c, ensure_ascii=False), flush=True)
        except TechnicalFailure as failure:
            if failure.record["error"] != NO_EXPLICIT_ANCHOR:
                raise
            # Three positive adjudications none of which cites a sentence that names AI: the inclusion
            # rule (an explicit AI anchor) is not met. A substantive exclusion, not a technical failure.
            adjudication_failure = failure.record
            print(oid, "adjudication_without_explicit_ai_anchor", json.dumps(failure.record), flush=True)
    if c is None:
        c = {"disposition": "EXCLUDE", "label": None, "segment_ids": [],
             "claim_sentence_ids": [], "ai_anchor_sentence_ids": []}
        if not anchors:
            print(oid, "no_explicit_ai_anchor", flush=True)
    final_include = final_disposition(a, b, links, c, units, segments)
    final_anchors = explicit_anchors(c, units, segments)
    final_label = c["label"]
    label_qa = None
    label_guard = None
    label_coverage = {}
    label_original_check = None
    label_status = "NOT_INCLUDED"
    if final_include:
        original_label = final_label
        claim_source = "\n".join(f"[{k}] {units[k]['quote']}" for k in a["claim_sentence_ids"])
        anchor_source = "\n".join(f"[{k}] {units[k]['quote']}" for k in final_anchors)
        qa_user = ("CANDIDATE PROPOSITION: " + json.dumps(candidate) +
                   "\nPROPOSED FINAL LABEL: " + original_label +
                   "\nVERIFIED CLAIM SENTENCES:\n" + claim_source +
                   "\nAI ANCHOR SENTENCES:\n" + anchor_source)
        label_status = "UNCHANGED"
        rejection_reason = ""
        rejected_labels = []
        for review_attempt in range(1, 4):
            review_folder = folder if review_attempt == 1 else folder / f"label_repair_{review_attempt}"
            if review_attempt == 1:
                label_qa = ask(client, project, "label_qa", qa_user,
                               review_folder, {**candidate, "label": original_label}, segments)
            else:
                repair = ask(client, project, "label_repair",
                             "VERIFIED CLAIM SENTENCES:\n" + claim_source +
                             "\nAI ANCHOR SENTENCES (reference context only):\n" + anchor_source +
                             "\nWHY THE LAST LABEL FAILED: " + rejection_reason +
                             "\nREJECTED LABELS (do not repeat): " + json.dumps(rejected_labels),
                             review_folder, candidate, segments)
                label_qa = {"decision": "REVISE", "label": repair["label"]}
            print(oid, "label_qa", json.dumps(label_qa, ensure_ascii=False), flush=True)
            if label_qa["decision"] == "KEEP":
                break
            if label_qa["label"] in rejected_labels:
                rejection_reason = "Repeated a previously rejected label: " + label_qa["label"]
                label_status = "REWRITE_REJECTED"
                continue
            label_guard = ask(client, project, "label_guard",
                              "REVISED LABEL TO CHECK: " + label_qa["label"] +
                              "\nVERIFIED AI CLAIM SENTENCES:\n" + claim_source +
                              "\nAI ANCHOR SENTENCES (reference context only):\n" + anchor_source +
                              ("\nSECOND PASS: Check whether this narrower label is true of the AI item alone. "
                               "It need not summarize independent non-AI items in the same sentence."
                               if review_attempt == 2 else ""),
                              review_folder, {**candidate, "label": label_qa["label"]}, segments)
            print(oid, "label_guard", json.dumps(label_guard, ensure_ascii=False), flush=True)
            if not label_guard["accept"]:
                rejection_reason = label_guard["reason"] or "unsupported wording"
                rejected_labels.append(label_qa["label"])
                label_status = "REWRITE_REJECTED"
                continue
            label_coverage = {}
            for claim in a["claim_sentence_ids"]:
                target = {**candidate, "label": label_qa["label"],
                          "target_claim_sentence_id": claim}
                coverage = ask(client, project, "label_coverage",
                               "PROPOSED LABEL: " + label_qa["label"] +
                               "\nTARGET CLAIM SENTENCE ID: " + claim +
                               "\nALL VERIFIED CLAIM SENTENCES:\n" + claim_source +
                               "\nAI ANCHOR SENTENCES (reference context only):\n" + anchor_source,
                               review_folder / "label_coverage" / claim, target, segments)
                label_coverage[claim] = coverage
                print(oid, "label_coverage", claim,
                      json.dumps(coverage, ensure_ascii=False), flush=True)
            missing = [f"{claim}: {answer['reason']}" for claim, answer in label_coverage.items()
                       if not answer["covered"]]
            if not missing:
                final_label = label_qa["label"]
                label_status = "REVISED_VERIFIED"
                break
            rejection_reason = "Missing material source components: " + "; ".join(missing)
            rejected_labels.append(label_qa["label"])
            label_status = "REWRITE_REJECTED"
        if label_status == "REWRITE_REJECTED":
            # No rewrite passed. The original label must not silently survive a QA that disputed it:
            # it is kept only if it passes the same independent guard and per-claim coverage checks
            # that a rewrite must pass; otherwise the candidate is UNRESOLVED_LABEL.
            check_folder = folder / "label_original_check"
            original_guard = ask(client, project, "label_guard",
                                 "REVISED LABEL TO CHECK: " + original_label +
                                 "\nVERIFIED AI CLAIM SENTENCES:\n" + claim_source +
                                 "\nAI ANCHOR SENTENCES (reference context only):\n" + anchor_source,
                                 check_folder, {**candidate, "label": original_label}, segments)
            print(oid, "label_original_guard", json.dumps(original_guard, ensure_ascii=False), flush=True)
            original_coverage = {}
            if original_guard["accept"]:
                for claim in a["claim_sentence_ids"]:
                    target = {**candidate, "label": original_label, "target_claim_sentence_id": claim}
                    original_coverage[claim] = ask(client, project, "label_coverage",
                                                   "PROPOSED LABEL: " + original_label +
                                                   "\nTARGET CLAIM SENTENCE ID: " + claim +
                                                   "\nALL VERIFIED CLAIM SENTENCES:\n" + claim_source +
                                                   "\nAI ANCHOR SENTENCES (reference context only):\n" +
                                                   anchor_source,
                                                   check_folder / "label_coverage" / claim, target, segments)
                    print(oid, "label_original_coverage", claim,
                          json.dumps(original_coverage[claim], ensure_ascii=False), flush=True)
            label_original_check = {"guard": original_guard, "coverage": original_coverage}
            if original_guard["accept"] and all(x["covered"] for x in original_coverage.values()):
                final_label = original_label
                label_status = "ORIGINAL_VERIFIED"
            else:
                final_include = False
                label_status = "UNRESOLVED_LABEL"
    print(oid, "FINAL", "INCLUDE" if final_include else "EXCLUDE", flush=True)
    return {"candidate": candidate, "fidelity": a, "fidelity_raw": fidelity_raw,
            "claim_scope": claim_scope, "locator": b,
            "referents": referents, "bridges": bridges, "links": links,
            "adjudication": c, "adjudication_failure": adjudication_failure,
            "label_qa": label_qa, "label_guard": label_guard,
            "label_coverage": label_coverage, "label_original_check": label_original_check,
            "final": {"disposition": "INCLUDE" if final_include else "EXCLUDE",
                      "label": final_label if final_include else None,
                      "label_status": label_status,
                      "segment_ids": c["segment_ids"] if final_include else [],
                      "claim_sentence_ids": a["claim_sentence_ids"] if final_include else [],
                      "ai_anchor_sentence_ids": final_anchors if final_include else []}}


if __name__ == "__main__":
    main()
