# AI references in UN General Debate speeches, 2022–2025

This repository identifies every **substantive reference to artificial intelligence (AI)** in the speeches of the United Nations General Debate from 2022 to 2025. For each reference it gives:
- a short label;
- the exact sentences of the speech that express the point;
- the sentence that names AI explicitly.

A local language model (Qwen 3.5 9B, run through LM Studio) proposes and checks candidates with narrow, independent calls. Deterministic Python code enforces the inclusion rule and copies every piece of evidence verbatim from the source. A final, documented human check decides the few cases the model could not resolve and then re-reads every label, correcting those its sentences do not support.

**Research question.** Which substantive references to artificial intelligence are made in United Nations General Debate speeches from 2022 through 2025?

## Start here

**To look at the results** (nothing to install):
- the final list of AI topics: `runs/ffs-v3.1-e0f0c71fcdae88/03/validation_v4_08b695f85aeb/verification/r2/topics_final.csv` (after the final label check of 03H; what changed is in `changes.csv` next to it), read with [`docs/TOPICS_FINAL_GUIDE.txt`](docs/TOPICS_FINAL_GUIDE.txt);
- the macroarguments: `delivery_macroarguments/README.md`; open `delivery_macroarguments/results/macroarguments_3d.html` in a browser for the 3D view;
- how the pipeline works, step by step: open [`docs/pipeline-map.html`](docs/pipeline-map.html) in a browser.

**To check that the code reproduces the results**, run the four commands in [Verify the results](#verify-the-results). It takes about 10 minutes. You need Python 3.15 and an internet connection to install the packages. You need no language model.

---

## Result

| | |
|---|---|
| Speeches in the corpus | 767 (2022: 193, 2023: 192, 2024: 192, 2025: 190) |
| Speeches selected by the keyword screening | 185 (2022: 5, 2023: 46, 2024: 61, 2025: 73) |
| Candidate references checked | 709 |
| Included AI topics at the end of the extraction (03H) | 506, in 177 speeches by 110 countries |
| Decided automatically / by human adjudication | 649 / 60 candidates |
| Labels corrected in the final global label check of 03H | 7 labels (8 rows) |
| **Final AI topics** (`topics_final.csv` of the label check r2) | **505**, in 177 speeches by 110 countries (two Maltese rows became one topic) |

Final files of the extraction (`runs/ffs-v3.1-e0f0c71fcdae88/03/validation_v4_08b695f85aeb/human_adjudication/h2/`); the final step of 03H (global label check) writes `verification/r2/`, with the same files, the 7 corrected labels and `changes.csv`:

| File | Content |
|---|---|
| `topics_final.csv` | One row per included topic: label, segments, claim sentences and AI anchor sentences (IDs and verbatim text), country, year and full speech text. |
| `all_occurrences.csv` | All 709 candidates, included and excluded, with status and how each was decided. |
| `run_summary.json` | Counts, completeness (`complete: true`) and SHA-256 hashes of both CSV files. |
| `decisions.yaml` | The human decisions applied in the final pass. |

How to read a row and trace it back to the speech: [`docs/TOPICS_FINAL_GUIDE.txt`](docs/TOPICS_FINAL_GUIDE.txt).

**Macroarguments (phase 04C).** The 505 topics are grouped into broad themes with sentence embeddings of their labels and k-means; the number of groups is chosen by stability over speech resamples (ARI, per-group Jaccard). The rule picks **4 macroarguments**; levels 5 and 6 are exported as exploratory. It starts from the dataset written by the final label check of 03H (see below). Output: `…/verification/r2/clustering_d567dcae8b56/` (`final/topics_final_macroarguments_k4.csv` = `topics_final.csv` plus a `macroargument` column, `stability_report.txt`, `README_results.md`, an interactive 3D view; `clustering_manifest.json` with the SHA-256 of every file). Group **names** are the only human decision of this phase (`adjudication/macroarguments_r2.yaml`, the names first approved in `adjudication/macroarguments.yaml`, carried over to the matching groups). Method and delivery guide: [`docs/MACROARGUMENTS_README.md`](docs/MACROARGUMENTS_README.md).

---

## Pipeline

```
data/discorsi_2025.csv (767 speeches, 2022–2025)
        │
 01     freeze configuration, input files and phase 01–02 code into a run ID
 02     screen each COMPLETE speech with 100 fixed expressions → 185 speeches
        segment the selected speeches (~160 words, sentence boundaries)      no model
        │
 03R    candidate inventory per speech                                        Qwen
          D  read the whole speech
          B  re-read every block of 2 segments (+1 neighbour per side)
          R  re-read every sentence that names AI explicitly
        → 709 candidates
        │
 03V    validate every candidate with up to 10 narrow, independent calls      Qwen
          (fidelity, sentence location, claim scope, referent, AI bridge,
           adjudication, label QA/repair/guard/coverage)
        + Python inclusion rule → INCLUDE 475 · EXCLUDE 174
                                  UNRESOLVED_LABEL 51 · TECHNICAL_FAILURE 9
        │
 03H    human check (versioned YAML files)                                 person
          1. the 60 unresolved cases
             h1: 9 technical failures → 4 INCLUDE, 5 EXCLUDE
             h2: 51 unverified labels → 30 INCLUDE, 21 EXCLUDE (mostly duplicates)
             → INCLUDE 509 (506 distinct topics) · EXCLUDE 200 · complete
          2. final global check of all labels against their claim and anchor
             sentences; non-conforming labels corrected
             r2: 506 labels checked, 7 corrected (8 rows) → 505 topics,
             the topics_final.csv given to 04C
        │
 04C    macroarguments: label embeddings (local model, cached) → PCA → k-means   embedding
          k chosen by stability over speech resamples; controls; names from a
          versioned YAML → 4 groups (+ levels 5, 6)
```

Main design choices:
- **Screening before discovery.** Only speeches matching at least one of the 100 expressions anywhere in their full original text are analysed. The filter is never revisited.
- **Independent calls.** Every model request has one system message and one user message, with no conversation history. The model returns JSON. Python checks the schema, the IDs, the source and the decision. A reply that is still invalid after three attempts is recorded as a technical failure, never as an exclusion.
- **Evidence is copied, not generated.** Python numbers every sentence (`S316-005#06` = speech S316, segment 005, sentence 06). The model only selects IDs; Python copies the text.
- **Inclusion rule** (Python, `final_disposition()` in `ffs/validation.py`). A candidate is included only if all of the following hold:
  - the fidelity check is positive;
  - fidelity and adjudication agree on all claim sentences;
  - at least one claim sentence is located;
  - at least one anchor sentence names AI explicitly (`AI` or `artificial intelligence`);
  - every claim sentence either names AI itself or has a positive AI bridge to an anchor.

  A positive adjudication by the model is not enough.

Terms used in this README:
- **Candidate:** a possible AI reference proposed by the model in 03R, still to be validated.
- **Claim sentences:** the sentences of the speech that express the point of a topic.
- **AI anchor:** a sentence that names AI explicitly (`AI` or `artificial intelligence`).
- **AI bridge:** a model check that a claim sentence which does not name AI still refers to the AI named in an anchor (for example through "it" or "this technology").
- **Fidelity:** a model check that the label says what the cited text says.
- **Adjudication:** the model's proposed decision on a candidate (include, include with a corrected label, or exclude). Python accepts an inclusion only if the rule above holds.
- **D, B, R:** the three discovery passes of 03R: the whole speech (D), blocks of two segments (B), sentences that name AI (R).
- **Segment:** a piece of about 160 words cut at sentence boundaries. IDs look like `S316-005#06` (speech S316, segment 005, sentence 06).
- **Verified labels.** Labels are at most 10 words and must name AI. A rewritten label is accepted only after an independent guard and a coverage check of each claim sentence.
- **Human check (03H), step 1: unresolved cases** (`ffs/human_adjudication.py`). A person decides only the cases the model could not resolve, in a versioned YAML file with a rationale for each case. Python applies the same structural rules to the human decisions (explicit AI anchor, localized claims, 10-word label naming AI). These rows are marked `HUMAN_ADJUDICATED` in the CSV files.
- **Final global check of the labels** (last step of 03H, `ffs/verification.py`). After the unresolved cases are closed, the human check ends by reading every label of the dataset and writes a new dataset, the only input of 04C. Every label is read against its claim and anchor sentences (`tools/label_review_template.py` lists them side by side). A label the evidence does not support is corrected in a versioned YAML file with a rationale (`REVISE_LABEL`); Python checks the new label (at most 10 words, naming AI) and changes nothing else. `changes.csv` lists every corrected label. In the reference result (label check **r2**, `adjudication/verification_r2.yaml`), all 506 labels were read: Claude Code proposed the corrections and the user approved them. 7 labels (8 rows) were not supported by their sentences, for example a label stating as the speaker's view a fear the speaker attributes to media headlines, or a causal link the speech reverses. Every other row is unchanged. Label check r1 (no correction, identical to the h2 dataset) is kept as the earlier baseline. The decision files of this step carry the identifier `phase: 04V` and write to `verification/<tag>/`: these are internal names, kept because they are part of the recorded results.

Diagrams of the workflow and of the validation of one candidate: [`docs/PIPELINE_MAP.md`](docs/PIPELINE_MAP.md). Interactive version: [`docs/pipeline-map.html`](docs/pipeline-map.html). Full description of every phase and model call: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Reproducibility and evidence

Every output is written once (`write_once`) and carries a hash identity:

| Phase | Identity | Computed from |
|---|---|---|
| 01–02 | run `ffs-v3.1-e0f0c71fcdae88` | configuration, input CSV, screening list, discovery prompt, phase 01–02 code |
| 03R | `candidates_961866fe0939` | run, settings, prompts, 03R code |
| 03V | `validation_v4_08b695f85aeb` | run, 03R inventory, ten validation prompts, 03V code, model |
| 03H | `human_adjudication/h1`, `h2` | validation, decisions file, source ledger hash |
| 03H label check | `verification/r2` | validation, decisions file, hash of the h2 `topics_final.csv` |
| 04C | `verification/r2/clustering_d567dcae8b56` | `topics_final.csv` of the label check and its folder, `ffs/clustering.py`, `ffs/clustering_report.py`, `ffs/embedding.py`, `clustering_config.yaml`, `requirements-clustering.txt`, names file, embedding matrices |

Running a phase again with the same inputs resumes from these files without new model calls.

**This code reproduces the result from scratch.** The result was first produced on 2026-11-23/24 by an earlier version of this repository. That version also contained abandoned experiments, and it is preserved in Git as tag `reference/results-2026-11-24`. The repository was then reduced to the final pipeline. The clean code was run from phase 01 to 03H **without any new model call**:
- 03R took every reply from the inference cache, keyed by the exact request;
- 03V reused the recorded replies of the original validation, only for byte-identical requests;
- the client refused any request without a recorded reply (`tools/replay_offline.py`).

| Check (original run vs clean re-run) | Outcome |
|---|---|
| Phase 02 outputs (segments, model inputs, screening): 194 files | identical (3 files differ only by the run ID they record) |
| 03R inventory: 185 speeches, 709 candidates | identical; 0 model calls |
| 03V decisions: 709 candidates | identical; 4,086 recorded replies reused, 0 new calls |
| `all_occurrences.csv` / `topics_final.csv` after 03V | byte-identical |
| `all_occurrences.csv` / `topics_final.csv` after 03H h1 and h2 | byte-identical |

Final SHA-256: `topics_final.csv` `f2f2668b…7483d2`, `all_occurrences.csv` `c1477592…29698`. `tests/test_reference_result.py` recomputes the identities from the current code and checks these hashes.

---

## Verify the results

Open a terminal in the unzipped `speech-analysis/` folder and run:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-clustering.txt
.venv/bin/python -m pytest -q          # all tests; the reference tests must not be skipped
.venv/bin/python run.py --phase 04C --validation validation_v4_08b695f85aeb   # re-run 04C offline: rewrites nothing
```

| Step | Expected output | Time (tested) |
|---|---|---|
| create the environment and install | no errors; needs internet | about 30 s |
| `pytest` | `284 passed, 1 xfailed`; no `skipped` | about 1–2 min |
| 04C re-run | a JSON line ending in `"failed_checks": []` that names the folder `clustering_d567dcae8b56` | 5–20 min, depending on the machine; it prints nothing for long stretches |

- **Tested with Python 3.15.2 on macOS.** The clustering packages are pinned to recent releases (`requirements-clustering.txt`), so an older Python may fail to install them.
- **On Windows**, replace `.venv/bin/` with `.venv\Scripts\` (for example `.venv\Scripts\python -m pytest -q`).
- After the packages are installed, nothing needs the network, and no command in this section calls a language model.

1. `pytest` recomputes the run ID of phases 01–02, the 03R folder, the validation identity and the 04C clustering ID from the code in this folder, and checks the SHA-256 of the final CSV files of 03H (including its label check) and 04C. The reference tests are skipped only if `runs/` is missing.
2. The 04C re-run reads embeddings from the cache, recomputes everything and writes into the same folder. Outputs are write-once: if a single byte differed, the run would stop with an error instead of overwriting.
3. To re-derive the Qwen phases themselves from the recorded replies, without calling a model, see [Running the pipeline](#running-the-pipeline), way A (about 10 seconds).
4. `git log` shows the commits; `delivery_macroarguments/PROVENANCE.md` names the commit that produced the macroarguments.

---

## Running the pipeline

There are two ways to run the pipeline. Both start from the project root, after the installation in [Verify the results](#verify-the-results).

| | A. From the recorded model replies (default) | B. From scratch, with new model calls |
|---|---|---|
| Model needed | none | an open-weight model served by LM Studio |
| What it shows | that the code turns the recorded Qwen replies into exactly the delivered result | what the pipeline produces today with your model |
| Outputs | the reference folders in `runs/` (nothing is rewritten) and a new folder for the 03V replay | a new, separate run in `runs_<name>/` |

### A. From the recorded model replies (no model needed)

Every Qwen reply behind the result is stored in this folder: the 03R replies in `runs/shared_validated_cache` (keyed by the exact request) and the 03V replies in the calls of the reference validation. The commands below re-run the model phases with those replies. Their client blocks every new request: if a request had no recorded reply, the run would stop with `BLOCKED` instead of calling a model.

```sh
.venv/bin/python tools/replay_offline.py 03R           # candidate inventory: 185 speeches, 0 model calls
.venv/bin/python tools/replay_offline.py 03V --reuse-calls-from validation_v4_08b695f85aeb --output replay_03V
.venv/bin/python run.py --phase 03H --validation validation_v4_08b695f85aeb --decisions adjudication/h1.yaml
.venv/bin/python run.py --phase 03H --validation validation_v4_08b695f85aeb --decisions adjudication/h2.yaml
.venv/bin/python run.py --phase 03H --validation validation_v4_08b695f85aeb --decisions adjudication/verification_r2.yaml   # final label check
.venv/bin/python run.py --phase 04C --validation validation_v4_08b695f85aeb   # reads verification r2 with macroarguments_r2.yaml (defaults)
```

- **03R** re-runs into the reference 03R folder. It rewrites nothing and only adds a record of the run to its `invocations/` folder (with `model_calls: 0`).
- **03V** writes a new validation folder, `replay_03V/`. It has the same 709 decisions and byte-identical `all_occurrences.csv` and `topics_final.csv` (under `replay_03V/exports/`), with 0 model calls.
- **03H and 04C** re-run into the reference folders. Outputs are write-once: an identical file is left as it is, and any difference would stop the run instead of overwriting it.
- **Phases 01 and 02** use no model. `pytest` recomputes their identity from the code and the input files. Do not re-run `run.py --phase 01` on the reference run from another computer: phase 01 records the exact Python version, so the write-once rule would stop it.

To rebuild the macroarguments delivery from a 04C folder: `.venv/bin/python tools/export_delivery.py --clustering <…/clustering_<id>> --to <folder>`.

### B. From scratch, with new model calls

This mode ignores every recorded reply and cache and asks the model again. It needs:
- **LM Studio** with an open-weight model loaded and its local server on. The result was produced with `qwen/qwen3.5-9b` (4-bit), temperature 0 and a context of 32,768 tokens.
- **The tokenizer of that model**, in a local folder (Hugging Face format, with a chat template), used to count tokens exactly before each call. The Qwen 3.5 9B tokenizer is included in `tokenizers/qwen3.5-9b`.

```sh
.venv/bin/python tools/fresh_run.py                       # check: shows the new run ID, the folder, the model and whether LM Studio is ready; writes nothing
.venv/bin/python tools/fresh_run.py --allow-model-calls   # runs 01 → 02 → 03R → 03V with new model calls
```

With another model, or another name in LM Studio, add the options:

```sh
.venv/bin/python tools/fresh_run.py --allow-model-calls --model-id <id as listed by LM Studio> \
    --model-revision "<exact weights>" --tokenizer <tokenizer folder> --context-tokens <loaded context>
```

What the command does:
- It writes `research_config.fresh.yaml`, a copy of `research_config.yaml` that differs only in the output folder (`runs_fresh/`) and in the model options given. Screening, segmentation, prompts, inclusion rule and code stay the same; the run ID is new.
- It never touches `runs/`, except the embedding cache in 04C (below).
- If it is interrupted, the same command resumes it, reusing the completed work. `--name <name>` starts another independent run in `runs_<name>/`.

When 03V ends, the command prints the next two steps:
- **03H.** The files `adjudication/h1.yaml` and `h2.yaml` belong to the reference validation. A new run needs its own decisions file for its unresolved cases.
- **04C** with `--allow-embedding-calls`. It needs the embedding model `text-embedding-qwen3-embedding-0.6b` in LM Studio, and adds the new vectors to `runs/shared_embedding_cache`. Cached vectors are never changed. The names in `adjudication/macroarguments_r2.yaml` are bound to the reference groups, so new groups appear as `Group 1`, `Group 2`… until they are named in a new names file (`--names`).

---

## What is in this folder

Everything a reader needs to check the result is in this folder. The code, the documentation and the human decisions are versioned in Git; the data and the outputs are not versioned, but are included in the submitted archive because the tests need them.

| Item | Kind | What it is |
|---|---|---|
| `README.md` | documentation | This file: the entry point. By convention the main README sits at the root; the deeper documents are in `docs/`. |
| `docs/` | documentation | `ARCHITECTURE.md` (how each phase works, identities, limits), `PIPELINE_MAP.md` and `pipeline-map.html` (diagrams; the HTML is interactive, works offline and ends with the 3D view of the 4 macroarguments, `macroarguments_3d_k4.html`), `TOPICS_FINAL_GUIDE.txt` (how to read the final CSV), `MACROARGUMENTS_README.md` (README of the macroarguments delivery). |
| `run.py` | code | The single entry point: `run.py --phase 01`, `02`, `03R`, `03V`, `03H`, `04C`. |
| `ffs/` | code | The Python package of the pipeline, one module per phase (see the list below). `ffs` is the project's internal name; it is also the prefix of the run IDs (`ffs-v3.1-…`). The name is kept because the module paths enter the run identity: renaming them would change the IDs of the reference run. |
| `tools/` | code | Scripts outside the phases: `build_corpus_csv.py` (built the input CSV), `replay_offline.py` (re-runs 03R/03V from recorded model replies, with no model call), `fresh_run.py` (a new run from scratch with new model calls, in `runs_<name>/`), `label_review_template.py` (prepares the final label check of 03H: decisions file and a worksheet of every label with its sentences), `export_delivery.py` (builds `delivery_macroarguments/`), `build_map_3d.py` (cuts the k = 4 3D view for the pipeline map from the 04C output), `package_submission.py` (builds and checks the submission archive). |
| `tests/` | code | Unit, replay and reference-result tests. `test_reference_result.py` recomputes the identities of every phase from the current code and checks the SHA-256 of the final files. |
| `prompts/` | code | The 2 prompts of 03R and the 10 prompts of 03V sent to Qwen. |
| `adjudication/` | human decisions | `h1.yaml`, `h2.yaml` (the 60 cases decided by a person in 03H, each with a rationale), `verification_r2.yaml` (03H, final label check: the 7 labels corrected; `verification_r1.yaml` is the earlier baseline with no correction) and `macroarguments_r2.yaml` (the names of the 04C groups; `macroarguments.yaml` holds the same names for the r1 groups). These are the only results not produced by code. |
| `*.yaml`, `requirements*.txt` | configuration | `research_config.yaml` (corpus, screening, segmentation, model), `refinement_config.yaml` (03R), `clustering_config.yaml` (04C); Python dependencies (`requirements-clustering.txt` is kept apart because `requirements.txt` enters the run ID). |
| `data/` | input data | The corpus of 767 speeches and the 100 screening expressions. |
| `runs/` | outputs | Every output of every phase, written once: the reference run `ffs-v3.1-e0f0c71fcdae88` with its validation, human adjudication and macroarguments, plus `shared_validated_cache` (recorded Qwen replies of 03R) and `shared_embedding_cache` (embeddings of 04C). These caches let every phase be re-run without calling a model. Earlier stages are kept as history: under `human_adjudication/h2/`, `clustering_5754cc1c34fb` (superseded) and `clustering_1c803480fb9c` (read h2 directly, before the label check existed); under `verification/r1/`, the baseline with no label corrected and its clustering `clustering_0d13d7c76304` (same groups and files as `1c80`, apart from the folder name); under `verification/r2/`, `clustering_848104a0b5d3`, the r2 run before its groups were named. |
| `tokenizers/` | model file | The Qwen 3.5 9B tokenizer, used to count tokens exactly before each Qwen call (03R, 03V). Needed only to make new model calls. |
| `logs/` | evidence | Logs of the offline re-runs of 03R and 03V that reproduced the reference result from recorded replies. |
| `delivery_macroarguments/` | delivery | The macroarguments (phase 04C) packaged for reading: final datasets, stability report, interactive 3D view, `PROVENANCE.md`. Generated from `runs/` by `tools/export_delivery.py`; not versioned. |
| `.git/` | history | The Git history. It makes the commits cited in `PROVENANCE.md` and in the run manifests verifiable (`git log`, `git show <commit>`). |
| `CLAUDE.md`, `.claude/` | AI assistant | The project was developed with Claude Code, an AI coding assistant. `CLAUDE.md` (in Italian) holds the working rules it had to follow (no change to `runs/` or `data/`, no model call without approval, tests before merging); `.claude/` holds its local settings. They are kept for transparency; nothing in the pipeline reads them. |
| `.gitignore` | configuration | Allowlist of what Git versions: code, prompts, configuration, decisions, tests, tools and documentation. |

Not included in the submitted archive: `.venv/` (the Python environment, recreated with the commands in [Verify the results](#verify-the-results)), `.pytest_cache/`, `__pycache__/` and system files such as `.DS_Store`.

### Modules of `ffs/`

```
core.py                 configuration, hashing, write-once files, run identity (01)
preprocess.py           import, screening, segmentation (02)
qwen.py                 local model client and exact token preflight
refinement.py           candidate inventory (03R)
validation.py           validation calls, inclusion rule, export (03V)
human_adjudication.py   human check, step 1: unresolved cases (03H)
verification.py         human check, final step: global label check (03H)
embedding.py            local embedding client with content-addressed, offline-by-default cache (04C)
clustering.py           macroarguments: method, stability, controls, identity and outputs (04C)
clustering_report.py    04C figures, final datasets, reports and 3D view
```

---

## Limits

- **Keyword screening.** Speeches are selected by 100 expressions, tested as the pivot of the selection. A speech that mentions AI without any of them is not analysed. In 2022 only 5 speeches pass the screening, so the 2022 results are thin.
- **Explicit AI only.** A topic is included only when the speech names AI explicitly. Implicit references (autonomous weapons, automation or algorithms never called AI) are excluded by design.
- **Human decisions.** 60 of the 709 candidates (34 included, 26 excluded) were decided by a person, and 7 labels were corrected in the final label check, as documented in `adjudication/`.
