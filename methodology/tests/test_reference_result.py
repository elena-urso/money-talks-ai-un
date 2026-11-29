"""Pin the delivered code to the reference result.

The reference result was produced by this code: run ffs-v3.1-e0f0c71fcdae88 (phases 01-02),
03R folder candidates_961866fe0939, validation validation_v4_08b695f85aeb, human adjudication
passes h1 + h2, the final label check r2 of 03H (7 labels corrected) and macroarguments clustering_d567dcae8b56.
The earlier baseline r1 (no correction) and its clustering clustering_0d13d7c76304 stay pinned as history. These tests recompute the identities from the current code and check the final CSV
hashes. A deliberate change to code, prompts or configuration makes them fail: that change then needs
a new run and new reference values, never silent edits of existing outputs.
Skipped when the run folder is not present (e.g. a code-only checkout).
"""
from pathlib import Path

import pytest
import yaml

from ffs.core import Project, read_json, sha256_file
from ffs.validation import PROMPTS

ROOT = Path(__file__).resolve().parents[1]
RUN = "ffs-v3.1-e0f0c71fcdae88"
INVENTORY = "candidates_961866fe0939"
VALIDATION = "validation_v4_08b695f85aeb"
FINAL_SHA256 = {
    "h1": {"all_occurrences.csv": "b6aa79da7135469132d0fc5366ed2a873107a54a60076675cf34f87ea3b618e4",
           "topics_final.csv": "6f05a807be4d9ef15d20d8e2ee746d4cbc4da01a6fae4844787be37858077138"},
    "h2": {"all_occurrences.csv": "c1477592d3285a6e6572442d1cf6683db827d458921dedaf8b756fafbba29698",
           "topics_final.csv": "f2f2668b9b177ba919157e36c9484976142d656ffe12d6c6e2c7ff40157483d2"},
}
VALIDATION_DIR = ROOT / "runs" / RUN / "03" / VALIDATION
pytestmark = pytest.mark.skipif(not VALIDATION_DIR.is_dir(), reason="reference run not present")


def test_phase_01_run_id_is_reproduced_by_the_current_code():
    project = Project(ROOT / "research_config.yaml")
    assert project.run_id == RUN
    manifest = read_json(ROOT / "runs" / RUN / "01" / "version_manifest.json")
    assert manifest["implementation_hashes"] == project.implementation_hashes


def test_03r_inventory_folder_is_reproduced_by_the_current_code():
    from ffs.refinement import Workflow
    settings = yaml.safe_load((ROOT / "refinement_config.yaml").read_text())
    assert settings["source_run"] == RUN
    assert Workflow(Project(ROOT / "research_config.yaml"), settings).out.name == INVENTORY


def test_validation_identity_matches_the_current_code_and_prompts():
    manifest = read_json(VALIDATION_DIR / "validation_manifest.json")
    assert manifest["validation_id"].startswith(VALIDATION.removeprefix("validation_v4_"))
    assert manifest["source_run"] == RUN
    assert manifest["code_sha256"] == sha256_file(ROOT / "ffs" / "validation.py")
    assert manifest["prompt_hashes"] == {stage: sha256_file(ROOT / path) for stage, path in PROMPTS.items()}


@pytest.mark.parametrize("tag", ["h1", "h2"])
def test_final_csv_files_are_the_reference_result(tag):
    folder = VALIDATION_DIR / "human_adjudication" / tag
    summary = read_json(folder / "run_summary.json")
    assert summary["complete"] is True and summary["unresolved_technical_failures"] == []
    for name, expected in FINAL_SHA256[tag].items():
        assert sha256_file(folder / name) == expected
    assert sha256_file(folder / "decisions.yaml") == sha256_file(ROOT / "adjudication" / f"{tag}.yaml")


# 03H final step, label check r1 of the h2 dataset (earlier baseline). No label is revised, so the dataset given to 04C is
# byte-identical to the h2 topics_final.csv and changes.csv holds only its header.
VERIFICATION_DIR = VALIDATION_DIR / "verification" / "r1"
CHANGES_HEADER_ONLY_SHA256 = "e20a7d812154b94fce9c88fb265f8000966c4921265ea896c7df76f2d161ff56"


def test_04v_dataset_is_the_h2_dataset_with_no_revision():
    summary = read_json(VERIFICATION_DIR / "run_summary.json")
    assert summary["complete"] and summary["identical_to_source"] and summary["revised_labels"] == 0
    assert summary["source_pass"] == "h2"
    for name in ("topics_final.csv", "all_occurrences.csv"):
        assert sha256_file(VERIFICATION_DIR / name) == FINAL_SHA256["h2"][name]
    assert sha256_file(VERIFICATION_DIR / "changes.csv") == CHANGES_HEADER_ONLY_SHA256
    assert sha256_file(VERIFICATION_DIR / "decisions.yaml") == sha256_file(ROOT / "adjudication" / "verification_r1.yaml")


# Phase 04C: macroarguments of the r1 dataset (label embeddings + k-means). The earlier folder
# human_adjudication/h2/clustering_1c803480fb9c (04C reading h2 directly; code at Git tag reference/clustering-1c80)
# has the same groups and files, except the folder name written in three report lines.
CLUSTERING_ID = "0d13d7c76304de450b9e52f6f549db0888e899ddfb670c2ac8a01276d6961616"
CLUSTERING_DIR = VERIFICATION_DIR / f"clustering_{CLUSTERING_ID[:12]}"
CLUSTERING_SHA256 = {
    "assignments.csv": "7b640939b4d5ba4aed7b8fb7967c6885cccc4261a47e05b3cbed4b62479439de",
    "final/topics_final_macroarguments_k4.csv": "c885fa5c04b508acdbfbfe469988211b1a898d1b63c44d10692cf8d5f6dd52a3",
    "final/topics_final_macroarguments_k5.csv": "54e522e27b03845b03be10fa4d55856b91e37abc22a60a2ea167b6315c4b1b3f",
    "final/topics_final_macroarguments_k6.csv": "03f1f0ff9777e94d56b8c7d3a9eb54feb2329f395fc9db310c8015132997a00f",
    "final/stability_report.txt": "4d74cf58bcadd8af66c27f8ab0c98d251d9d6952a59f6f1a1972a5bd1ed5717d",
}


@pytest.mark.skipif(not (ROOT / "runs" / "shared_embedding_cache").is_dir(), reason="embedding cache not present")
def test_04c_clustering_id_is_reproduced_by_the_current_code_config_names_and_embeddings():
    from ffs.clustering import prepare
    _, _, identity, clustering_id, _ = prepare(VALIDATION_DIR, "r1", ROOT / "clustering_config.yaml",
                                            ROOT / "adjudication" / "macroarguments.yaml")
    assert clustering_id == CLUSTERING_ID, identity
    assert identity["source_sha256"] == FINAL_SHA256["h2"]["topics_final.csv"]


def test_04c_outputs_are_the_reference_result_and_match_their_manifest():
    manifest = read_json(CLUSTERING_DIR / "clustering_manifest.json")
    assert manifest["clustering_id"] == CLUSTERING_ID and manifest["k_main"] == 4
    assert all(c["passed"] for c in manifest["checks"])
    for name, expected in CLUSTERING_SHA256.items():
        assert sha256_file(CLUSTERING_DIR / name) == expected
    for name, expected in manifest["outputs_sha256"].items():       # nothing was edited after the run
        assert sha256_file(CLUSTERING_DIR / name) == expected


def test_04c_final_datasets_keep_every_input_column_and_add_the_macroargument_after_topic():
    import csv
    with (VERIFICATION_DIR / "topics_final.csv").open(newline="") as f:
        source = list(csv.reader(f))
    for k in (4, 5, 6):
        with (CLUSTERING_DIR / "final" / f"topics_final_macroarguments_k{k}.csv").open(newline="") as f:
            rows = list(csv.reader(f))
        i = rows[0].index("macroargument")
        assert rows[0][i - 1] == "topic" and len(rows) == len(source)
        assert [r[:i] + r[i + 1:] for r in rows] == source
        assert {r[i][:3] for r in rows[1:]} == {f"M{g:02d}" for g in range(1, k + 1)}


# ---------------------------------------------------------------------------------------------- reference: r2
# 03H final step, label check r2: the human check of all 506 labels; 7 labels the claim and anchor sentences do not
# support were corrected on 8 rows (adjudication/verification_r2.yaml). Only those labels change; the two Maltese
# rows become one topic, so the dataset has 505 topics. Phase 04C clusters it with the names carried over from r1.
R2_DIR = VALIDATION_DIR / "verification" / "r2"
R2_SHA256 = {"topics_final.csv": "0173e1b1bd4be2acbbfea784d219ddfda8bf5ee4aa60228c82068593b0ba3fc8",
             "all_occurrences.csv": "d88e84f331051ed4b8c87b20db3e73ea55001fc86767ac2d7a95d91ca4a269a7",
             "changes.csv": "6065d7cf079f878abf52cedfec40fc70693e430c0fc9897a53947f388adc6853"}
R2_CLUSTERING_ID = "d567dcae8b5627448356d35f00e7229aaac2ff52ad41ccc3013b675f7e7515a4"
R2_CLUSTERING_DIR = R2_DIR / f"clustering_{R2_CLUSTERING_ID[:12]}"
R2_CLUSTERING_SHA256 = {
    "assignments.csv": "283682938bb6dced7f75810d378c25bde28b12a0712131c435af142862733da7",
    "final/topics_final_macroarguments_k4.csv": "462776309869256c1994071f253fc8976ff49a9900f0a6f908f10eece126b7b0",
    "final/topics_final_macroarguments_k5.csv": "f271cce5dc44c642239a3e1e29d8536e3fa38a3811ace90baaf4c34448db0eb7",
    "final/topics_final_macroarguments_k6.csv": "f4adea5ce8dc7d56576ce6414630a8455d064cac65d673261ae0631179e2989b",
    "final/stability_report.txt": "726b7f9856194b86f4247d9fd0482f82340d9fb8d359372be2831d20ea4d3301",
}


def test_04v_r2_changes_only_the_approved_labels():
    import csv
    summary = read_json(R2_DIR / "run_summary.json")
    assert summary["complete"] and not summary["identical_to_source"]
    assert summary["revised_labels"] == 8 and summary["validated_topics"] == 505
    for name, expected in R2_SHA256.items():
        assert sha256_file(R2_DIR / name) == expected
    assert sha256_file(R2_DIR / "decisions.yaml") == sha256_file(ROOT / "adjudication" / "verification_r2.yaml")
    with (VALIDATION_DIR / "human_adjudication" / "h2" / "all_occurrences.csv").open(newline="") as f:
        before = {r["topic_id"]: r for r in csv.DictReader(f)}
    with (R2_DIR / "all_occurrences.csv").open(newline="") as f:
        after = {r["topic_id"]: r for r in csv.DictReader(f)}
    revised = {r["topic_id"] for r in csv.DictReader((R2_DIR / "changes.csv").open(newline=""))}
    assert len(revised) == 8 and before.keys() == after.keys()
    for tid, row in after.items():
        changed = {k for k in row if row[k] != before[tid][k]}
        if tid == "S308-B011-T001":     # revised to the label of S308-D001, same segments: now its duplicate
            assert changed == {"final_label", "label_status", "resolved_by_retry", "duplicate_of"}
            assert row["duplicate_of"] == "S308-D001"
        elif tid in revised:
            assert changed == {"final_label", "label_status", "resolved_by_retry"}, tid
        else:
            assert changed == set(), tid


@pytest.mark.skipif(not (ROOT / "runs" / "shared_embedding_cache").is_dir(), reason="embedding cache not present")
def test_04c_r2_clustering_id_is_reproduced_by_the_current_code():
    from ffs.clustering import prepare
    _, _, identity, clustering_id, _ = prepare(VALIDATION_DIR, "r2", ROOT / "clustering_config.yaml",
                                            ROOT / "adjudication" / "macroarguments_r2.yaml")
    assert clustering_id == R2_CLUSTERING_ID, identity
    assert identity["source_sha256"] == R2_SHA256["topics_final.csv"]


def test_04c_r2_outputs_are_the_reference_result_with_every_group_named():
    manifest = read_json(R2_CLUSTERING_DIR / "clustering_manifest.json")
    assert manifest["clustering_id"] == R2_CLUSTERING_ID and manifest["k_main"] == 4
    assert all(c["passed"] for c in manifest["checks"])
    for name, expected in R2_CLUSTERING_SHA256.items():
        assert sha256_file(R2_CLUSTERING_DIR / name) == expected
    for name, expected in manifest["outputs_sha256"].items():
        assert sha256_file(R2_CLUSTERING_DIR / name) == expected
