"""T1: anchor selection and explicit-AI detection.

Synthetic speeches (S900, S901) are test data; model answers are scripted per stage, never real.
"""
import json
import re

import pytest

import ffs.core
from ffs.refinement import evidence_units
from ffs.validation import has_explicit_ai, nearest_explicit_anchor, validate_one
from replay_harness import ReplayClient, ReplayProject, load_case


@pytest.fixture(autouse=True)
def forbid_network_and_foreign_writes(monkeypatch, tmp_path):
    import socket

    import httpx

    from ffs.qwen import LocalQwen

    def refuse(*args, **kwargs):
        raise ConnectionRefusedError("network/model access attempted during an offline test")

    for target, name in ((httpx.Client, "send"), (socket.socket, "connect"), (socket, "create_connection"),
                         (LocalQwen, "generate"), (LocalQwen, "preflight")):
        monkeypatch.setattr(target, name, refuse)
    original = ffs.core.write_once
    monkeypatch.setattr(ffs.core, "write_once", lambda path, data: original(path, data)
                        if path.resolve().is_relative_to(tmp_path.resolve()) else (_ for _ in ()).throw(
                            PermissionError(f"write outside tmp_path: {path}")))


# --- Explicit AI detection --------------------------------------------------------------------

SEG_PLAIN = [{"segment_id": "S1-001", "text": "Nothing here."}]
SEG_ALIAS = [{"segment_id": "S1-001", "text": "The rise of artificial intelligence (Al) matters."}]


@pytest.mark.parametrize("quote, segments, expected", [
    ("Kotahi ano te kdhao o te ngira e kuhii ai te miro ma.", SEG_PLAIN, False),   # Maori particle
    ("An exhibition by Ai Weiwei opened.", SEG_PLAIN, False),
    ("AI must serve humanity.", SEG_PLAIN, True),
    ("AI-powered tools spread.", SEG_PLAIN, True),
    ("Generative AI is here.", SEG_PLAIN, True),
    ("Artificial Intelligence is advancing.", SEG_PLAIN, True),
    ("ARTIFICIAL INTELLIGENCE governance.", SEG_PLAIN, True),
    ("The Al revolution is fast.", SEG_ALIAS, True),          # OCR alias defined in the speech
    ("Al Gore spoke yesterday.", SEG_PLAIN, False),           # alias not defined
])
def test_explicit_ai_detection(quote, segments, expected):
    assert has_explicit_ai(quote, segments) is expected


# --- Nearest anchor rule ------------------------------------------------------------------------

ORDER = ["a", "b", "c", "d", "e", "f"]


@pytest.mark.parametrize("claim, explicit, expected", [
    ("d", ["a", "b"], "b"),            # nearest preceding, not the first in source order
    ("c", ["b", "d"], "b"),            # preceding preferred even when a following one is as close
    ("c", ["a", "d"], "a"),            # preceding preferred even when the following one is closer
    ("b", ["d", "f"], "d"),            # no preceding explicit sentence: nearest following
    ("c", [], None),                   # no explicit AI anywhere
    ("c", ["c"], None),                # only the claim itself
])
def test_nearest_explicit_anchor(claim, explicit, expected):
    assert nearest_explicit_anchor(claim, ORDER, explicit) == expected


@pytest.mark.parametrize("oid, claim, expected", [
    ("S276-D007", "S276-017#15", "S276-017#13"),     # AI-dense speech: 2 sentences back, not 014#08
    ("S102-B006-T001", "S102-013#03", "S102-013#02"),
    ("S108-D002", "S108-010#07", "S108-010#06"),
    ("S137-D002", "S137-016#03", "S137-016#01"),
])
def test_nearest_anchor_on_recorded_speeches(oid, claim, expected):
    case = load_case(oid)
    units = evidence_units(case["segments"])
    ordered = list(units)
    explicit = [k for k in ordered if has_explicit_ai(units[k]["quote"], case["segments"])]
    assert nearest_explicit_anchor(claim, ordered, explicit) == expected


# --- Orchestration with scripted answers ---------------------------------------------------------

DENSE = [
    {"segment_id": "S900-001", "speech_id": "S900",
     "text": "Artificial intelligence will change military planning. AI weapons need a treaty."},
    {"segment_id": "S900-002", "speech_id": "S900",
     "text": "Our ports are expanding. Fisheries matter to our people. Tourism is recovering."},
    {"segment_id": "S900-003", "speech_id": "S900",
     "text": "AI can help farmers predict harvests. Its use in schools is also growing. "
             "These tools must remain affordable."},
]
NO_AI = [
    {"segment_id": "S901-001", "speech_id": "S901",
     "text": "Autonomous weapons must be banned. Drones with facial recognition are a threat."},
]


def candidate(segments, label, seg):
    sid = segments[0]["speech_id"]
    return {"speech_id": sid, "occurrence_id": f"{sid}-D001", "origin": "discovery",
            "label": label, "segment_ids": [seg]}


def answers(label, seg, claim, locator_anchors, linked, adjudication_anchor=None):
    a = {
        "fidelity": [{"raw": json.dumps({"decision": "SUPPORTED", "label": label, "segment_ids": [seg],
                                         "claim_sentence_ids": [claim]})}],
        "link_locator": [{"raw": json.dumps({"claim_sentence_ids": [claim],
                                             "ai_anchor_sentence_ids": locator_anchors})}],
        "referent": [{"raw": json.dumps({"relation": "NONE", "referring_expression": "",
                                         "antecedent_sentence_ids": []})}],
        "bridge_qa": [{"raw": json.dumps({"linked": linked, "competing_sentence_ids": []})}],
    }
    if adjudication_anchor:
        a["adjudication"] = [{"raw": json.dumps({"disposition": "INCLUDE_ORIGINAL", "label": label,
                                                 "segment_ids": [seg], "claim_sentence_ids": [claim],
                                                 "ai_anchor_sentence_ids": [adjudication_anchor]})}]
        a["label_qa"] = [{"raw": json.dumps({"decision": "KEEP", "label": label})}]
    return a


def run(segments, cand, overrides, tmp_path):
    client = ReplayClient([], ReplayProject(), overrides=overrides)
    result = validate_one(client, ReplayProject(), tmp_path, cand, segments)
    return result, client


def bridge_request(client):
    user = next(r for r in client.requests if r["stage"] == "bridge_qa")["messages"][1]["content"]
    anchor = re.search(r"EXPLICIT AI ANCHOR SENTENCE ID: (\S+)", user).group(1)
    return anchor, re.findall(r"^\[(S\d+-\d+#\d+)\]", user, re.M)


def test_dense_speech_bridge_uses_nearest_anchor_not_first_in_source_order(tmp_path):
    label, claim = "AI tools for schools must remain affordable", "S900-003#03"
    cand = candidate(DENSE, label, "S900-003")
    result, client = run(DENSE, cand, answers(label, "S900-003", claim, ["S900-001#01", "S900-001#02"],
                                              True, adjudication_anchor="S900-003#01"), tmp_path)
    anchor, passage = bridge_request(client)
    assert anchor == "S900-003#01"
    assert passage == ["S900-003#01", "S900-003#02", "S900-003#03"]
    adjudication = next(r for r in client.requests if r["stage"] == "adjudication")["messages"][1]["content"]
    assert '"S900-001#01", "S900-001#02", "S900-003#01"' in adjudication   # locator anchors kept
    assert client.unused_overrides() == {}
    assert result["final"]["disposition"] == "INCLUDE"


def test_nearest_anchor_on_a_different_ai_topic_still_needs_a_positive_bridge(tmp_path):
    """Proximity is not correctness: the nearest AI sentence is about farming; the bridge says no."""
    label, claim = "AI tools for schools must remain affordable", "S900-003#03"
    cand = candidate(DENSE, label, "S900-003")
    # Adversarial: the adjudication proposes INCLUDE; the Python gate must still exclude.
    overrides = answers(label, "S900-003", claim, ["S900-001#02"], False, adjudication_anchor="S900-003#01")
    del overrides["label_qa"]
    result, client = run(DENSE, cand, overrides, tmp_path)
    assert bridge_request(client)[0] == "S900-003#01"
    assert result["links"] == {claim: False}
    assert result["adjudication"]["disposition"] == "INCLUDE_ORIGINAL"
    assert result["final"]["disposition"] == "EXCLUDE"
    assert client.unused_overrides() == {}


def test_following_anchor_used_only_when_no_ai_sentence_precedes(tmp_path):
    segments = [{"segment_id": "S902-001", "speech_id": "S902",
                 "text": "We must protect children online. Machine-made images deceive them."},
                {"segment_id": "S902-002", "speech_id": "S902",
                 "text": "AI-generated content needs labels."},
                {"segment_id": "S902-003", "speech_id": "S902",
                 "text": "Trade is important. AI research needs funding."}]
    label, claim = "Protecting children online from AI deception", "S902-001#02"
    cand = candidate(segments, label, "S902-001")
    overrides = answers(label, "S902-001", claim, ["S902-003#02"], False)   # far following anchor
    overrides["adjudication"] = [{"raw": json.dumps({"disposition": "EXCLUDE", "label": None, "segment_ids": [],
                                                     "claim_sentence_ids": [], "ai_anchor_sentence_ids": []})}]
    result, client = run(segments, cand, overrides, tmp_path)
    anchor, passage = bridge_request(client)
    assert anchor == "S902-002#01" and passage == ["S902-001#02", "S902-002#01"]
    assert result["final"]["disposition"] == "EXCLUDE" and client.unused_overrides() == {}


def test_no_anchor_is_added_when_the_locator_found_none(tmp_path):
    """Bots/generic technology: the locator returns no explicit AI anchor for the proposition.
    T1 must not create a bridge from a nearby AI sentence (observed false-positive risk, S275-B005-T004)."""
    segments = [{"segment_id": "S903-001", "speech_id": "S903",
                 "text": "Artificial intelligence demands close multilateral cooperation. "
                         "We must also bear in mind that rights apply to individuals. "
                         "Freedom of expression is not for programmed bots that spread lies."}]
    label, claim = "Freedom of expression does not apply to AI bots", "S903-001#03"
    cand = candidate(segments, label, "S903-001")
    overrides = answers(label, "S903-001", claim, [claim], True)   # locator cites only the non-AI claim
    del overrides["referent"], overrides["bridge_qa"]
    result, client = run(segments, cand, overrides, tmp_path)
    assert [r["stage"] for r in client.requests] == ["fidelity", "link_locator"]
    assert result["links"] == {claim: False}
    assert result["final"]["disposition"] == "EXCLUDE"


def test_speech_without_explicit_ai_is_excluded_without_bridge_or_adjudication(tmp_path):
    label, claim = "Ban on autonomous weapons", "S901-001#01"
    cand = candidate(NO_AI, label, "S901-001")
    overrides = answers(label, "S901-001", claim, [], False)
    del overrides["referent"], overrides["bridge_qa"]
    result, client = run(NO_AI, cand, overrides, tmp_path)
    assert [r["stage"] for r in client.requests] == ["fidelity", "link_locator"]
    assert result["links"] == {claim: False}
    assert result["final"]["disposition"] == "EXCLUDE"
