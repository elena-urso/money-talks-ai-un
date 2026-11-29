"""Deterministic offline replay of recorded 03V Qwen answers.

``ReplayClient`` implements the two methods ``ffs.validation.ask`` uses on the
Qwen client (``preflight`` and ``generate``). It serves the recorded answer for
a request only when the *exact* messages (system prompt and user message) match
the recording. It never contacts LM Studio.

Any request without a recording raises ``ReplayMiss``. This happens when a
prompt, the candidate, the source segments or an upstream stage answer differ
from the recorded run. A miss is never turned into an empty or negative answer,
so it cannot silently become a scientific EXCLUDE.

``overrides`` lets a test script the answers of one stage (for example a
truncated or malformed reply) while every other stage stays replayed exactly.
"""
import json
from collections import defaultdict
from pathlib import Path

import yaml

from ffs.core import digest
from ffs.qwen import QwenReply
from ffs.validation import PROMPTS, validate_one

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "replay"
CONFIG = ROOT / "research_config.yaml"


class ReplayMiss(Exception):
    """A request has no recorded answer, or differs in budget. A harness error, never a model verdict.

    Deliberately not an AssertionError: xfail(raises=AssertionError) tests must not absorb it."""


RECORDED_PROMPTS = FIXTURES / "prompts_7f29b3b437b7"


class ReplayProject:
    """Minimal stand-in for ffs.core.Project: validate_one/ask only use cfg['model'] and resolve().

    Validation prompts are read from ``prompt_dir`` (default: the exact prompt texts recorded with
    validation_v4_7f29b3b437b7), so the replay tests the CODE against the recorded model answers even
    when a prompt file in prompts/ is edited. Prompt variants are evaluated with Qwen, not by replay."""

    def __init__(self, root: Path = ROOT, config: Path = CONFIG, prompt_dir: Path = RECORDED_PROMPTS):
        self.root = root
        self.prompt_dir = prompt_dir
        self.cfg = {"model": yaml.safe_load(config.read_text(encoding="utf-8"))["model"]}

    def resolve(self, path):
        stage = PROMPT_STAGE_BY_PATH.get(str(path))
        if stage and self.prompt_dir is not None:
            return self.prompt_dir / f"{stage}.txt"
        return self.root / path


PROMPT_STAGE_BY_PATH = {path: stage for stage, path in PROMPTS.items()}


def prompt_stage_by_system_digest(project: ReplayProject):
    return {digest(project.resolve(path).read_text()): stage for stage, path in PROMPTS.items()}


class ReplayClient:
    def __init__(self, calls, project: ReplayProject, overrides=None):
        self._by_messages = defaultdict(list)
        for call in calls:
            self._by_messages[call["messages_digest"]].append(call)
        self._recorded_systems = {c["system_digest"]: c["stage"] for c in calls}
        self._stage_of_system = prompt_stage_by_system_digest(project)
        # stage -> list of {"raw": str, "finish_reason": str} answers served in order
        self._overrides = {stage: list(answers) for stage, answers in (overrides or {}).items()}
        self.served = []  # (stage, source, messages_digest) in call order
        self.requests = []  # every request, including overridden ones

    def _stage(self, messages):
        return self._stage_of_system.get(digest(messages[0]["content"]), "<unknown-prompt>")

    def preflight(self, messages, output_budget, minimum_output_tokens=0):
        """Return the recorded preflight; overridden stages get a neutral stub."""
        queue = self._by_messages.get(digest(messages))
        if queue and not self._overrides.get(self._stage(messages)):
            return queue[0]["preflight"]
        return {"replay": True, "output_budget": output_budget}

    def generate(self, messages, max_tokens):
        stage = self._stage(messages)
        key = digest(messages)
        self.requests.append({"stage": stage, "messages": messages, "max_tokens": max_tokens})
        if self._overrides.get(stage):
            answer = self._overrides[stage].pop(0)
            self.served.append((stage, "override", key))
            return self._reply(answer["raw"], answer.get("finish_reason", "stop"))
        queue = self._by_messages.get(key)
        if not queue:
            raise ReplayMiss(self._explain_miss(stage, messages))
        call = queue[0]
        recorded_budget = call["preflight"]["output_budget"]
        if max_tokens != recorded_budget:
            raise ReplayMiss(f"stage {stage!r}: output budget {max_tokens} differs from recorded "
                             f"{recorded_budget} (BUDGET changed?)")
        queue.pop(0)
        self.served.append((stage, "recording", key))
        return self._reply(call["raw"], call["finish_reason"])

    def unused_recordings(self):
        return [c for queue in self._by_messages.values() for c in queue]

    def unused_overrides(self):
        return {stage: answers for stage, answers in self._overrides.items() if answers}

    def _explain_miss(self, stage, messages):
        system = digest(messages[0]["content"])
        if system not in self._recorded_systems:
            reason = "the system prompt differs from every recorded prompt (prompt file changed?)"
        else:
            reason = "the user message differs from the recording (candidate, source or upstream answer changed?)"
        return f"no recorded answer for stage {stage!r}: {reason}"

    @staticmethod
    def _reply(raw, finish_reason):
        return QwenReply(raw=raw, finish_reason=finish_reason, usage={}, served_model="replay",
                         duration_seconds=0.0, response_id=None)


class UnexpectedModelCall(Exception):
    """A model call where none is allowed. Not an AssertionError, so no xfail can absorb it."""


class NoCallClient:
    """Fails on any model call; used to prove that a resume reads only accepted answers."""

    def preflight(self, *args, **kwargs):
        raise UnexpectedModelCall("unexpected preflight call")

    def generate(self, *args, **kwargs):
        raise UnexpectedModelCall("unexpected model call")


class SimulatedInterruption(Exception):
    """Stands in for a crash or Ctrl-C between two model calls."""


class InterruptingClient:
    """Delegates to another client for the first ``limit`` model calls, then interrupts the run
    before the next call is answered (nothing is written for the interrupted call)."""

    def __init__(self, inner, limit):
        self.inner, self.limit, self.calls = inner, limit, 0

    def preflight(self, messages, output_budget, minimum_output_tokens=0):
        return self.inner.preflight(messages, output_budget, minimum_output_tokens)

    def generate(self, messages, max_tokens):
        if self.calls >= self.limit:
            raise SimulatedInterruption(f"interrupted before model call {self.calls + 1}")
        self.calls += 1
        return self.inner.generate(messages, max_tokens)


def case_ids():
    return sorted(p.stem for p in FIXTURES.glob("*.json"))


# Result keys added after the 7f29b3b437b7 recordings (recall fixes A2 and D). On a recorded path they
# must be empty; comparisons with a recorded result use as_recorded().
NEW_RESULT_KEYS = ("adjudication_failure", "label_original_check")


def as_recorded(result):
    """``result`` without the keys added after the recordings; fails if one of them is not empty."""
    extra = {k: result[k] for k in NEW_RESULT_KEYS if result.get(k) is not None}
    if extra:
        raise AssertionError(f"recall-fix branch taken on a recorded path: {extra}")
    return {k: v for k, v in result.items() if k not in NEW_RESULT_KEYS}


# Recorded cases whose model requests change under T1 (nearest explicit AI anchor offered to the
# bridge). Their recorded answers cannot be replayed beyond the changed request; a test pins this set.
T1_CHANGED_CASES = {"S276-D007"}


def replayable_case_ids():
    return [c for c in case_ids() if c not in T1_CHANGED_CASES]


def load_case(occurrence_id):
    return json.loads((FIXTURES / f"{occurrence_id}.json").read_text(encoding="utf-8"))


def recorded_answer(case, stage, index=0):
    """Raw text of the n-th accepted recording of a stage, for overrides."""
    accepted = [c for c in case["calls"] if c["stage"] == stage and c["status"] == "accepted"]
    return {"raw": accepted[index]["raw"], "finish_reason": accepted[index]["finish_reason"]}


def run_case(case, output: Path, client=None, project=None, candidate=None):
    project = project or ReplayProject()
    if project.cfg["model"] != case["source"]["model"]:
        raise ReplayMiss("configured model differs from the model of the recording")
    client = client or ReplayClient(case["calls"], project)
    result = validate_one(client, project, output, candidate or case["candidate"], case["segments"])
    return result, client
