#!/usr/bin/env python3
"""Run the pipeline FROM SCRATCH with new model calls (phases 01 -> 02 -> 03R -> 03V).

By default the repository re-uses the model replies that were recorded when the result was produced, so
no model is needed (see README.md). This command is the explicit switch for a completely new run: no
recorded reply and no cache is used, and every request goes to the model served by LM Studio.

  .venv/bin/python tools/fresh_run.py                         # shows what would run; writes nothing, calls nothing
  .venv/bin/python tools/fresh_run.py --allow-model-calls     # runs 01 -> 03V with new model calls

Model (defaults: the values in research_config.yaml):
  --base-url URL          LM Studio OpenAI-compatible endpoint ending in /v1 (default http://127.0.0.1:1234/v1)
  --model-id ID           model identifier exactly as LM Studio lists it under /v1/models
  --model-revision TEXT   free description of the exact weights (recorded in the run identity)
  --tokenizer DIR         local tokenizer folder of THAT model (Hugging Face format, with a chat template)
  --context-tokens N      context length actually loaded in LM Studio

Where it writes: a derived configuration `research_config.<name>.yaml` in the project root and every output
under `runs_<name>/` (default name: fresh). The reference results in `runs/` are never touched. The new
configuration differs from research_config.yaml only in `outputs.root` and in the model options given, so
screening, segmentation, prompts, inclusion rule and code are the same; the run ID is new.

Interrupted? Run the same command again: every phase resumes from its write-once outputs. To start another
independent run, use a new --name. After 03V the script prints the commands for 03H (human decisions on the
cases the model could not resolve, in a new YAML file) and 04C (macroarguments, which then needs the
embedding model in LM Studio).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from ffs.core import Project  # noqa: E402

BASE_CONFIG = ROOT / "research_config.yaml"
WORKFLOW_CONFIG = "refinement_config.yaml"


def derived_config(name: str, base_url=None, model_id=None, model_revision=None, tokenizer=None,
                   context_tokens=None) -> dict:
    cfg = copy.deepcopy(yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8")))
    cfg["outputs"]["root"] = f"runs_{name}"
    model = cfg["model"]
    for key, value in (("base_url", base_url), ("model_id", model_id), ("model_revision", model_revision),
                       ("tokenizer_path", tokenizer), ("max_context_tokens", context_tokens)):
        if value is not None:
            model[key] = value
    return cfg


def config_bytes(cfg: dict, name: str) -> bytes:
    header = (f"# Derived by tools/fresh_run.py from research_config.yaml for a new run from scratch.\n"
              f"# Differs only in outputs.root (runs_{name}) and in the model options given on the command line.\n")
    return (header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)).encode("utf-8")


def config_path(name: str) -> Path:
    return ROOT / f"research_config.{name}.yaml"


def preview_project(data: bytes) -> Project:
    """Project built from a temporary copy in the root (paths in the config are relative to the root)."""
    fd, tmp = tempfile.mkstemp(dir=ROOT, prefix=".staging-fresh-", suffix=".yaml")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return Project(tmp)
    finally:
        os.unlink(tmp)


def server_status(project: Project) -> str:
    from ffs.qwen import LocalQwen, ModelNotConfigured
    try:
        LocalQwen(project).check_server()
        return "reachable, model listed"
    except ModelNotConfigured as e:
        return f"NOT ready: {e}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-model-calls", action="store_true", help="really run, with new model calls")
    ap.add_argument("--name", default="fresh", help="names the outputs folder runs_<name>/ (default: fresh)")
    ap.add_argument("--base-url")
    ap.add_argument("--model-id")
    ap.add_argument("--model-revision")
    ap.add_argument("--tokenizer")
    ap.add_argument("--context-tokens", type=int)
    args = ap.parse_args(argv)
    if not args.name.replace("-", "").replace("_", "").isalnum():
        ap.error("--name may contain only letters, digits, '-' and '_'")

    cfg = derived_config(args.name, args.base_url, args.model_id, args.model_revision, args.tokenizer,
                         args.context_tokens)
    data = config_bytes(cfg, args.name)
    path = config_path(args.name)
    if path.exists() and path.read_bytes() != data:
        raise SystemExit(f"{path.name} already exists with other settings: use a new --name to start another run")

    project = preview_project(data)
    plan = {"run_id": project.run_id, "outputs": str(project.out), "config": path.name,
            "model": {k: cfg["model"][k] for k in ("base_url", "model_id", "model_revision", "tokenizer_path",
                                                   "max_context_tokens")},
            "lm_studio": server_status(project)}
    if not args.allow_model_calls:
        print(json.dumps(plan, indent=2))
        print("Nothing was written and no model was called. Add --allow-model-calls to run 01 -> 03V.")
        return plan
    if not plan["lm_studio"].startswith("reachable"):
        raise SystemExit(f"LM Studio is not ready: {plan['lm_studio']}")

    if not path.exists():
        path.write_bytes(data)
    project = Project(path)
    common = ["--config", str(path), "--workflow-config", WORKFLOW_CONFIG, "--source-run", project.run_id]

    from ffs.preprocess import preprocess
    from ffs.refinement import main as inventory
    from ffs.validation import main as validate

    print(f"== 01-02  run {project.run_id} (no model)", flush=True)
    print(json.dumps(preprocess(project), ensure_ascii=False)[:2000], flush=True)
    try:
        print("== 03R  candidate inventory (model calls)", flush=True)
        inventory(common)
        print("== 03V  validation (model calls)", flush=True)
        validate(common)
    except SystemExit as e:
        if e.code not in (None, 0):
            print("Stopped. Run the same command again to resume: completed work is reused.", file=sys.stderr)
        raise

    folders = sorted((project.out / "03").glob("validation_v4_*"))
    if len(folders) != 1:
        raise SystemExit(f"expected one validation folder in {project.out / '03'}, found {len(folders)}")
    validation = folders[0]
    print(f"""
Done: {validation}/run_summary.json
Next steps (see README.md, 'Run the pipeline from scratch'):
  03H  write a decisions YAML for the cases left UNRESOLVED_LABEL or TECHNICAL_FAILURE (format: adjudication/h1.yaml), then
       .venv/bin/python run.py --phase 03H --config {path.name} --source-run {project.run_id} --validation {validation.name} --decisions <your.yaml>
  04C  .venv/bin/python run.py --phase 04C --source-run {project.run_id} --validation {validation} --pass <tag> --allow-embedding-calls""")


if __name__ == "__main__":
    main()
