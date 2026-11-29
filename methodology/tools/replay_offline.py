#!/usr/bin/env python3
"""Re-run phase 03R or 03V using ONLY recorded model replies; any new model call stops the run.

This is how the reference result was reproduced from scratch with the delivered code:
  03R  every request is answered from runs/shared_validated_cache/refinement_raw, whose key is the
       exact request (messages, token budget, model configuration, adapter code);
  03V  every request is answered by --reuse-calls-from <earlier validation>, only when the call path
       and the messages are byte-identical; the current Python checks judge each recorded reply.
Token counting (preflight) uses the local tokenizer; LM Studio is never contacted.

usage (from the project root):
  .venv/bin/python tools/replay_offline.py 03R
  .venv/bin/python tools/replay_offline.py 03V --reuse-calls-from <path or name of an earlier validation>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from ffs.core import Project  # noqa: E402
from ffs.qwen import LocalQwen  # noqa: E402


class NewModelCallBlocked(SystemExit):
    """Subclass of SystemExit: it is never caught as a technical failure, so it stops the run."""


class OfflineClient:
    def __init__(self, project):
        self.local = LocalQwen(project)
        self.preflights = 0

    def preflight(self, *args, **kwargs):
        self.preflights += 1
        return self.local.preflight(*args, **kwargs)

    def generate(self, messages, *args, **kwargs):
        raise NewModelCallBlocked("BLOCKED: this request has no recorded reply; no model call is allowed")


def main(argv):
    if not argv or argv[0] not in ("03R", "03V"):
        raise SystemExit(__doc__)
    project = Project(ROOT / "research_config.yaml")
    client = OfflineClient(project)
    if argv[0] == "03R":
        from ffs.refinement import Workflow
        settings = yaml.safe_load((ROOT / "refinement_config.yaml").read_text(encoding="utf-8"))
        result = Workflow(project, settings, client=client).run()
        print({k: result[k] for k in ("workflow_id", "output_folder", "selected", "model_calls", "failures")})
        if result["failures"]:
            raise SystemExit(1)
    else:
        from ffs.validation import main as validate
        try:
            validate(["--config", str(ROOT / "research_config.yaml"),
                      "--workflow-config", str(ROOT / "refinement_config.yaml"), *argv[1:]], client=client)
        finally:
            print({"requests_without_recorded_reply": client.preflights})


if __name__ == "__main__":
    main(sys.argv[1:])
