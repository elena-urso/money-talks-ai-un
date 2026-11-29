"""Phase 03R: candidate inventory (blocks, AI cues, source-ID checks, per-call cache). No semantic-quality claim."""
import json
from pathlib import Path

import pytest
import yaml

from ffs import refinement as ref
from ffs.core import FFSValidationError, Project, read_json, write_json
from ffs.qwen import LocalQwen, QwenReply

ROOT = Path(__file__).resolve().parents[1]


def test_preflight_counts_input_ids_not_batch_encoding_fields():
    class Tokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return {"input_ids": list(range(12)), "attention_mask": [1] * 12}
    client = object.__new__(LocalQwen)
    client.config = {"model_id": "qwen35-local", "model_revision": "qwen/qwen3.5-9b@4bit",
                     "context_verified": True, "max_context_tokens": 2048,
                     "safety_margin_tokens": 10}
    client._load_tokenizer = lambda: Tokenizer()
    client._tokenizer_info = {"mode": "test"}
    result = client.preflight([{"role": "system", "content": "instructions"},
                               {"role": "user", "content": "hello"}], 20)
    assert result["input_tokens_exact"] == 12


def test_generic_digital_label_requires_review():
    assert not ref.ai_specific_label("Large-scale digitalization as national priority")
    assert ref.ai_specific_label("Widespread use of AI as national priority")
    assert ref.ai_specific_label("Prohibitions for autonomous weapons systems")


def seg(n, text="AI should benefit everyone."):
    return {"speech_id": "S001", "segment_id": f"S001-{n:03d}", "text": text}


def candidate(label="AI should benefit everyone"):
    return {"speech_id": "S001", "occurrence_id": "S001-D001", "origin": "discovery",
            "label": label, "segment_ids": ["S001-001"]}


def test_blocks_cover_every_segment_and_keep_boundary_context():
    segments = [seg(i) for i in range(1, 12)]
    blocks = ref.make_blocks(segments, 4, 1)
    assert [i for b in blocks for i in b["core_ids"]] == [s["segment_id"] for s in segments]
    assert [s["segment_id"] for s in blocks[1]["segments"]] == [f"S001-{i:03d}" for i in range(4, 10)]


def test_ai_cues_retain_distinct_sentences_on_same_segment():
    cues = ref.ai_cues([seg(1, "AI benefits youth. AI must not reduce human labour demand.")])
    assert [c["quote"] for c in cues] == [
        "AI benefits youth.", "AI must not reduce human labour demand."]


def test_recovery_checks_each_ai_sentence_even_with_existing_segment_label():
    workflow = object.__new__(ref.Workflow)
    workflow.segments = [seg(1, "AI benefits youth. AI must not reduce human labour demand.")]
    workflow.settings = {"core_segments": 2, "context_segments": 0,
                         "label_max_words": 10, "recovery_budget": 100}
    prompts = []
    def ask(stage, sid, user, budget, validator):
        prompts.append(user)
        return validator({"speech_id": sid, "topics": []})
    workflow.ask = ask
    workflow.recover({"speech_id": "S001"},
        [{"label": "AI benefits youth", "segment_ids": ["S001-001"]}])
    sentence_prompts = [p for p in prompts if "ONE SOURCE SENTENCE:" in p]
    assert len(sentence_prompts) == 2
    assert "human labour demand" in sentence_prompts[1]


def test_recovery_cannot_generate_from_context_only():
    obj = {"speech_id": "S001", "topics": [{"label": "AI benefits", "segment_ids": ["S001-002"]}]}
    with pytest.raises(FFSValidationError, match="CORE"):
        ref.validate_topics(obj, "S001", [seg(1), seg(2)], 10, ["S001-001"])


def test_repeated_identical_source_id_is_normalized_without_changing_input():
    obj = {"speech_id": "S001", "topics": [
        {"label": "AI risks democratic destabilization", "segment_ids": ["S001-001"] * 5}]}
    result = ref.validate_topics(obj, "S001", [seg(1), seg(2)], 10)
    assert result["topics"][0]["segment_ids"] == ["S001-001"]
    assert len(obj["topics"][0]["segment_ids"]) == 5


def test_distinct_source_ids_must_still_be_in_source_order():
    obj = {"speech_id": "S001", "topics": [
        {"label": "AI risks democratic destabilization", "segment_ids": ["S001-002", "S001-001", "S001-002"]}]}
    with pytest.raises(FFSValidationError, match="Unordered"):
        ref.validate_topics(obj, "S001", [seg(1), seg(2)], 10)


def test_unknown_paragraph_number_reports_allowed_segment_ids():
    obj = {"speech_id": "S001", "topics": [
        {"label": "AI benefits everyone", "segment_ids": ["50"]}]}
    with pytest.raises(FFSValidationError, match="Valid segment IDs:.*S001-001.*not paragraph numbers"):
        ref.validate_topics(obj, "S001", [seg(1), seg(2)], 10)


def test_block_recovery_drops_only_exact_prior_copies():
    workflow = object.__new__(ref.Workflow)
    workflow.segments = [seg(1), seg(2), seg(3)]
    workflow.settings = {"core_segments": 1, "context_segments": 0,
                         "label_max_words": 10, "recovery_budget": 100}
    def ask(stage, sid, user, budget, validator):
        topics = [] if "ONE SOURCE SENTENCE:" in user else [
            {"label": "AI should benefit everyone", "segment_ids": ["S001-001"]}]
        return validator({"speech_id": sid, "topics": topics})
    workflow.ask = ask
    found = workflow.recover({"speech_id": "S001"}, [
        {"label": "AI should benefit everyone", "segment_ids": ["S001-001"]}])
    assert len(found) == 1


def test_invalid_block_retries_each_core_segment():
    workflow = object.__new__(ref.Workflow)
    workflow.segments = [seg(1), seg(2)]
    workflow.settings = {"core_segments": 2, "context_segments": 0,
                         "label_max_words": 10, "recovery_budget": 100}
    narrowed = []
    def ask(stage, sid, user, budget, validator):
        if "ALREADY CODED LABELS:" in user:
            raise FFSValidationError("Invalid model output")
        if "CORE SEGMENT ID:" in user:
            narrowed.append(user)
        return validator({"speech_id": sid, "topics": []})
    workflow.ask = ask
    assert workflow.recover({"speech_id": "S001"}, []) == []
    assert len(narrowed) == 2


@pytest.mark.parametrize("change", ["quote", "segment"])
class Fake:
    def __init__(self, outputs):
        self.outputs, self.calls = iter(outputs), 0

    def preflight(self, messages, budget):
        return {"test": True}

    def generate(self, messages, budget):
        self.calls += 1
        return QwenReply(json.dumps(next(self.outputs)), "stop", {}, "fake", 0, None)


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    settings = yaml.safe_load((ROOT / "refinement_config.yaml").read_text())
    speeches = [{"speech_id": "S001", "input_hash": "source", "segment_ids": ["S001-001"]}]
    for path in ["01/version_manifest.json", "02/qwen_inputs_manifest.json", "02/candidate_segments.json"]:
        write_json(tmp_path / path, {})
    monkeypatch.setattr(ref, "bind_source", lambda p, run: (tmp_path, speeches, [seg(1)]))
    project = Project(ROOT / "research_config.yaml")
    project.global_cache = tmp_path / "test_raw_cache"
    return ref.Workflow(project, settings)


def test_cache_skips_inference_and_detects_mutation(workflow):
    reply = {"speech_id": "S001", "topics": [{"label": "AI should benefit everyone", "segment_ids": ["S001-001"]}]}
    workflow.client = Fake([reply])
    check = lambda obj: ref.validate_topics(obj, "S001", [seg(1)], 10)
    workflow.ask("discovery", "S001", "same input", 3500, check)
    workflow.ask("discovery", "S001", "same input", 3500, check)
    assert workflow.client.calls == 1
    path = next(workflow.out.glob("calls/S001/discovery/*/accepted.json"))
    obj = read_json(path)
    obj["result_hash"] = "changed"
    path.write_text(json.dumps(obj))
    with pytest.raises(FFSValidationError, match="cached"):
        workflow.ask("discovery", "S001", "same input", 3500, check)
