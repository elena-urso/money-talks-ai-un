"""Technical retry messages: a too-long label must be reported with the 10-word limit.

The acceptance rule of check() is unchanged; only the error messages are more specific.
"""
import json

import pytest

from ffs.validation import ask, check
from replay_harness import ReplayClient, ReplayProject, load_case

# Verbatim fidelity reply produced by Qwen for S102-D001 in the mini A/B (P1 prompt, 2026-11-23):
# a NEEDS_REVISION with a 13-word label, rejected three times with an uninformative message.
REAL_13_WORD_REPLY = ('{\n  "decision": "NEEDS_REVISION",\n  "label": "Urgent need for regulatory supervisory '
                      'regime for new technologies in cyberspace and AI",\n  "segment_ids": [\n    "S102-013"\n  ],\n'
                      '  "claim_sentence_ids": [\n    "S102-013#02"\n  ]\n}')


@pytest.fixture
def s102():
    case = load_case("S102-D001")
    return case["candidate"], case["segments"]


def test_long_label_error_states_word_count_and_limit(s102):
    candidate, segments = s102
    with pytest.raises(ValueError, match=r"invalid positive label/IDs: label has 13 words; maximum is 10"):
        check("fidelity", json.loads(REAL_13_WORD_REPLY), candidate, segments)


@pytest.mark.parametrize("reply, message", [
    ({"decision": "NEEDS_REVISION", "label": "Need AI rules", "segment_ids": ["S102-013"],
      "claim_sentence_ids": []}, "must be nonempty"),
    ({"decision": "NEEDS_REVISION", "label": 7, "segment_ids": ["S102-013"],
      "claim_sentence_ids": ["S102-013#02"]}, "must be a string"),
])
def test_other_positive_failures_keep_a_specific_message(s102, reply, message):
    candidate, segments = s102
    with pytest.raises(ValueError, match=message):
        check("fidelity", reply, candidate, segments)


def test_adjudication_label_without_ai_is_normalized_then_still_bounded(s102):
    candidate, segments = s102
    long_reply = {"disposition": "INCLUDE_REVISED", "label": " ".join(["word"] * 9) + " AI",
                  "segment_ids": ["S102-013"], "claim_sentence_ids": ["S102-013#02"],
                  "ai_anchor_sentence_ids": ["S102-013#02"]}
    assert check("adjudication", long_reply, candidate, segments)["label"].endswith("AI")
    with pytest.raises(ValueError, match="label has 11 words; maximum is 10"):
        check("adjudication", {**long_reply, "label": long_reply["label"] + " now"}, candidate, segments)


def test_valid_recorded_answers_are_still_accepted():
    for oid in ("S102-B006-T001", "S237-D001", "S227-D001", "S276-D007"):
        case = load_case(oid)
        r = case["recorded_result"]
        check("fidelity", r["fidelity_raw"], case["candidate"], case["segments"])


def test_retry_message_states_the_word_limit_and_the_fix_is_accepted(s102, tmp_path):
    candidate, segments = s102
    short = json.loads(REAL_13_WORD_REPLY)
    short["label"] = "Urgent need for AI regulatory supervisory regime"
    client = ReplayClient([], ReplayProject(), overrides={
        "fidelity": [{"raw": REAL_13_WORD_REPLY}, {"raw": json.dumps(short)}]})
    parsed = ask(client, ReplayProject(), "fidelity", "CANDIDATE: test", tmp_path, candidate, segments)
    retry = client.requests[1]["messages"][1]["content"]
    assert "label has 13 words; maximum is 10" in retry
    assert "the label MUST have at most 10 words" in retry
    assert "TECHNICAL RETRY" not in client.requests[0]["messages"][1]["content"]
    assert parsed["label"] == short["label"] and client.unused_overrides() == {}
