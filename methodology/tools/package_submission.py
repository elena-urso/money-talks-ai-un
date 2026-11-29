#!/usr/bin/env python3
"""Build the submission archive of this project and check that the unzipped copy reproduces the results.

  .venv/bin/python tools/package_submission.py [--out PATH] [--no-verify]

The archive holds the whole project folder under `speech-analysis/`: code, documentation, human decisions,
`.git` (so that the commits cited in PROVENANCE.md can be checked), `CLAUDE.md` and `.claude/` (the AI
assistant's rules and settings), `data/`, `runs/` (outputs and caches), `tokenizers/`, `logs/` and
`delivery_macroarguments/`. Left out: `.venv/`, `.pytest_cache/`, `__pycache__/`, `.DS_Store`, `*.pyc` and any
unfinished `.staging-*` folder. `SUBMISSION_MANIFEST.txt` (inside the archive) lists every file with its SHA-256.

Verification (default) on a fresh extraction, with the current Python environment and no model call:
  1. the Git copy is intact, on the expected commit and with a clean working tree;
  2. the whole test suite passes and no test is skipped (reference tests skip only if `runs/` is missing);
  3. phase 04C re-run offline writes into a folder that was already in the archive and creates or changes no file
     anywhere in runs/ (outputs are write-once; only a new record in a provenance/ folder is allowed).
The result is printed and saved next to the archive as `<archive>.verification.txt`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOP = "speech-analysis"
SKIP_DIRS = {".venv", ".pytest_cache", "__pycache__"}
SKIP_FILES = {".DS_Store"}
VALIDATION = "validation_v4_08b695f85aeb"
REFERENCE = ROOT / "runs" / "ffs-v3.1-e0f0c71fcdae88" / "03" / VALIDATION / "verification" / "r2"


def git(*args, cwd=ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files_to_pack() -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".staging-"))
        for name in sorted(filenames):
            if name in SKIP_FILES or name.endswith(".pyc"):
                continue
            p = Path(dirpath) / name
            if p.is_symlink():
                raise SystemExit(f"symbolic link not supported in the archive: {p}")
            out.append(p)
    return out


def tree_hashes(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): sha256(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and "provenance" not in p.relative_to(folder).parts}


def verify(archive: Path, commit: str) -> dict:
    report = {"archive": str(archive), "commit": commit}
    with tempfile.TemporaryDirectory(prefix="submission-check-") as tmp:
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        copy = Path(tmp).resolve() / TOP   # macOS: /var is a link to /private/var
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        report["git_head"] = git("rev-parse", "HEAD", cwd=copy)
        report["git_clean"] = git("status", "--porcelain", cwd=copy) == ""
        subprocess.run(["git", "fsck", "--no-progress"], cwd=copy, capture_output=True, check=True)
        report["git_fsck"] = "ok"

        t = time.time()
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs"], cwd=copy,
                           capture_output=True, text=True, env=env)
        summary = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:]
        report["pytest"] = {"exit_code": r.returncode, "summary": summary, "seconds": round(time.time() - t)}
        report["pytest_no_skips"] = "skipped" not in summary

        before = tree_hashes(copy / "runs")
        t = time.time()
        r = subprocess.run([sys.executable, "run.py", "--phase", "04C", "--validation", VALIDATION], cwd=copy,
                           capture_output=True, text=True, env=env)
        after = tree_hashes(copy / "runs")
        written = next((json.loads(l)["output"] for l in r.stdout.splitlines() if l.startswith('{"output"')), "")
        rel = Path(written).resolve().relative_to(copy / "runs").as_posix() + "/" if written else "?"
        report["rerun_04C"] = {"exit_code": r.returncode, "folder_written": rel.rstrip("/"),
                               "folder_was_in_archive": any(k.startswith(rel) for k in before),
                               "files_checked_in_runs": len(after),
                               "nothing_created_or_changed": before == after,
                               "seconds": round(time.time() - t), "error": r.stderr[-500:] if r.returncode else ""}
    report["ok"] = (report["git_head"] == commit and report["git_clean"] and report["pytest"]["exit_code"] == 0
                    and report["pytest_no_skips"] and report["rerun_04C"]["exit_code"] == 0
                    and report["rerun_04C"]["folder_was_in_archive"]
                    and report["rerun_04C"]["nothing_created_or_changed"])
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="archive path (default: ../speech-analysis-submission-<commit>.zip)")
    ap.add_argument("--no-verify", action="store_true", help="build the archive without checking it")
    args = ap.parse_args()

    if git("status", "--porcelain"):
        raise SystemExit("the working tree is not clean: commit or discard changes before packaging")
    if not REFERENCE.is_dir():
        raise SystemExit(f"reference outputs missing: {REFERENCE}")
    commit = git("rev-parse", "HEAD")
    out = Path(args.out) if args.out else ROOT.parent / f"speech-analysis-submission-{commit[:7]}.zip"
    out = out.resolve()
    if out.is_relative_to(ROOT):
        raise SystemExit("write the archive outside the project folder")

    files = files_to_pack()
    manifest = ["SUBMISSION MANIFEST", "",
                f"Project folder : {TOP}/", f"Git commit     : {commit} ({git('rev-parse', '--abbrev-ref', 'HEAD')})",
                f"Built          : {time.strftime('%Y-%m-%d %H:%M %Z')}", f"Files          : {len(files)}",
                "Left out       : .venv/ (recreate with the commands in README.md), .pytest_cache/, __pycache__/, "
                ".DS_Store, *.pyc, .staging-* folders",
                "How to verify  : see 'Verify the results' in README.md", "", "SHA-256  path", ""]
    t = time.time()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            manifest.append(f"{sha256(p)}  {rel}")
            z.write(p, f"{TOP}/{rel}")
        z.writestr(f"{TOP}/SUBMISSION_MANIFEST.txt", "\n".join(manifest) + "\n")
    size = out.stat().st_size
    print(json.dumps({"archive": str(out), "files": len(files), "size_mb": round(size / 1e6, 1),
                      "seconds": round(time.time() - t)}))
    if args.no_verify:
        return
    report = verify(out, commit)
    text = json.dumps(report, indent=2)
    Path(str(out) + ".verification.txt").write_text(text + "\n")
    print(text)
    if not report["ok"]:
        raise SystemExit("verification FAILED: see the report above")
    print("verification passed")


if __name__ == "__main__":
    main()
