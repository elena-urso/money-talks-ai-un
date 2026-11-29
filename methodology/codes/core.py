"""Immutable artifacts, configuration, hashes and input-independent validation."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any

import yaml


class FFSValidationError(ValueError):
    pass


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value: Any) -> str:
    return sha256_text(canonical_json(value))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_once(path: Path, data: bytes) -> None:
    """No silent edits of accepted research artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FFSValidationError(f"Immutable artifact differs: {path}")
        return
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".staging-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        # Calling processes are single-writer. Existing accepted artifacts never overwritten.
        if path.exists():
            if path.read_bytes() != data:
                raise FFSValidationError(f"Immutable artifact changed during write: {path}")
            return
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def write_json(path: Path, obj: Any) -> None:
    write_once(path, (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    import io
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({key: csv_value(row.get(key)) for key in fields})
    write_once(path, buf.getvalue().encode("utf-8"))


def csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return canonical_json(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, strict=True))


class Project:
    def __init__(self, config_path: str | Path):
        self.path = Path(config_path).resolve()
        self.root = self.path.parent
        if not self.path.exists():
            raise FFSValidationError(f"Missing configuration: {self.path}")
        self.cfg = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        if not isinstance(self.cfg, dict):
            raise FFSValidationError("Configuration is not a mapping")
        self.csv_path = self.resolve(self.cfg["input"]["csv"])
        self.vocab_path = self.resolve(self.cfg["screening"]["expressions_file"])
        self.discovery_prompt_path = self.resolve(self.cfg["discovery"]["prompt"])
        self.dependencies = {
            "source_csv_sha256": sha256_file(self.csv_path),
            "screening_csv_sha256": sha256_file(self.vocab_path),
            "discovery_prompt_sha256": sha256_file(self.discovery_prompt_path),
        }
        self.config_sha256 = sha256_file(self.path)
        # Scientific run ID also freezes the implementation of phases 01-02, not just human settings.
        # Later phases record their own code hashes (03R workflow, 03V validation).
        implementation_files = ["ffs/core.py", "ffs/preprocess.py", "ffs/qwen.py", "requirements.txt"]
        self.implementation_hashes = {f: sha256_file(self.root / f) for f in implementation_files}
        self.run_key = digest({"configuration": self.cfg, "dependencies": self.dependencies,
                               "implementation_hashes": self.implementation_hashes})
        self.run_id = f"ffs-v3.1-{self.run_key[:14]}"
        self.out = self.resolve(self.cfg["outputs"]["root"]) / self.run_id
        self.global_cache = self.resolve(self.cfg["outputs"]["root"]) / "shared_validated_cache"

    def resolve(self, path: str | Path) -> Path:
        p = Path(path)
        return p if p.is_absolute() else (self.root / p).resolve()

    def freeze(self) -> dict:
        c = self.cfg
        if str(c["architecture"]["version"]) != "3.1":
            raise FFSValidationError("Architecture version must be 3.1")
        if c["discovery"]["label_max_words"] != 10:
            raise FFSValidationError("Frozen labels must have at most 10 words")
        if c["screening"]["selection_rule"] != "at_least_one_expression_in_complete_speech":
            raise FFSValidationError("Selection rule is frozen at full-speech lexical any-match")
        if c["segmentation"]["normalization"] != "identity_v1":
            raise FFSValidationError("Only implemented lossless identity normalization is allowed")
        if c["segmentation"]["target_words"] < 1:
            raise FFSValidationError("Invalid segmentation target")
        if c["model"]["max_context_tokens"] < 2048:
            raise FFSValidationError("Model context budget must be >=2048")
        if c["screening"]["expression_count"] != 100:
            raise FFSValidationError("The architecture requires precisely 100 frozen expressions")
        from .preprocess import load_patterns
        terms = load_patterns(self.vocab_path)
        if len(terms) != 100:
            raise FFSValidationError(f"Expected 100 expressions, got {len(terms)}")
        try:
            import spacy
            segmenter_version = spacy.__version__
        except ImportError as e:
            raise FFSValidationError("Install spaCy for phase 02") from e
        manifest = {
            "run_id": self.run_id,
            "frozen_architecture_version": "3.1",
            "run_key_sha256": self.run_key,
            "configuration": c,
            "source_config_sha256": self.config_sha256,
            "dependency_hashes": self.dependencies,
            "implementation_hashes": self.implementation_hashes,
            "versions": {"spacy": segmenter_version, "python": __import__("sys").version},
            "screening_vocabulary_status": "provisional" if "provisional" in c["screening"]["vocabulary_version"] else "user_frozen",
        }
        write_once(self.out / "01" / "research_config.yaml", self.path.read_bytes())
        write_once(self.out / "01" / "screening_expressions.csv", self.vocab_path.read_bytes())
        write_once(self.out / "01" / "03_discovery_prompt.txt", self.discovery_prompt_path.read_bytes())
        write_json(self.out / "01" / "version_manifest.json", manifest)
        return manifest


def ensure_keys(obj: Any, keys: set[str], loc: str) -> None:
    if not isinstance(obj, dict) or set(obj) != keys:
        raise FFSValidationError(f"{loc}: required exact keys {sorted(keys)}, got {list(obj) if isinstance(obj, dict) else type(obj).__name__}")


def json_only(raw: str) -> dict:
    """Reject markdown wrappers, multiple JSON objects and trailing commentary."""
    def reject_duplicate_keys(pairs):
        obj = {}
        for key, val in pairs:
            if key in obj:
                raise FFSValidationError(f"JSON contains duplicate key: {key}")
            obj[key] = val
        return obj
    def reject_nonstandard_constant(value):
        raise FFSValidationError(f"Nonstandard JSON number: {value}")
    try:
        obj = json.loads(raw.strip(), object_pairs_hook=reject_duplicate_keys,
                         parse_constant=reject_nonstandard_constant)
    except FFSValidationError:
        raise
    except (ValueError, TypeError) as e:
        raise FFSValidationError("Not a single valid JSON object") from e
    if not isinstance(obj, dict):
        raise FFSValidationError("JSON root must be object")
    return obj
