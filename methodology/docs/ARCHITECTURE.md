# Architecture

This document describes each phase of the pipeline, what the model receives in each call, what it must answer, and what Python checks afterwards. **The code is the source of truth for executable behaviour.** The README gives the overview, the result and the reproducibility evidence. Diagrams: [PIPELINE_MAP.md](PIPELINE_MAP.md).

## 1. Units, identifiers and corpus boundary

- **Input.** `data/discorsi_2025.csv` holds 767 speeches of the 2022–2025 sessions (columns `speech_id, date, speaker, text`). The year in the file name is historical; it was built by `tools/build_corpus_csv.py`.
- **Screening.** The 100 expressions of `data/screening_expressions.csv` are matched against the *complete original text* of every speech: case-insensitive, with word boundaries, and one match is enough. 185 speeches are selected and 582 screened out. **Only the 185 selected speeches receive model calls.** Inside a selected speech, segments without a keyword match are still read by the model.
- **Identifiers:**
  - `speech_id` (`S316`) is a speech;
  - `S316-005` is a segment, a block of about 160 words cut at sentence boundaries;
  - `S316-005#06` is a source sentence, numbered by Python inside its segment;
  - `occurrence_id` is a candidate and stays its `topic_id` in the final files.

  The suffix shows how the candidate was found:
  - `D` = discovery on the whole speech;
  - `B<block>-T<n>` = block recovery;
  - `R<hash>-T<n>` = recovery on one explicit-AI sentence.
- **Model calls.** Every request has exactly one system message and one user message, with no conversation history, to the local model `qwen35-local` (Qwen 3.5 9B, 4-bit) through LM Studio, with temperature 0. The model returns strict JSON. Python validates keys, IDs, source links and decisions. A technically invalid reply is retried at most three times; exhausting the retries records a `TECHNICAL_FAILURE`, never a semantic exclusion.
- **Token preflight.** Before every call the client counts the exact prompt tokens with the local Qwen tokenizer and refuses a request where prompt + output budget + margin exceeds 32,768 tokens.

## 2. Phases

| Phase | Purpose | Model input | Expected answer | Output and Python checks |
|---|---|---|---|---|
| **01** freeze | Fix configuration, input files and implementation. | none | none | `01/version_manifest.json`, copies of the configuration, screening list and discovery prompt. The run ID is a hash of the configuration, the input hashes and the phase 01–02 code (`ffs/core.py`, `ffs/preprocess.py`, `ffs/qwen.py`, `requirements.txt`). |
| **02** import, screening, segmentation | Check IDs, missing and duplicate texts; select speeches on their full text; segment only the selected speeches, without using keyword positions to place boundaries. | none | none | `master_speeches.json`, `screening_register.csv`, match spans, `candidate_segments.json` (segments rebuild the text exactly, with offsets), `qwen_inputs/<speech_id>.txt` with all segments of the speech, `integrity_report.json`. |
| **03R-a** discovery | Find substantive AI assertions in the whole speech, without a topic quota. One call per selected speech. | `prompts/03_discovery_system.txt`; the complete speech with segment IDs, including segments without keywords. | `{"speech_id", "topics": [{"label", "segment_ids"}]}`; observational labels of at most 10 words; `[]` is valid. | Candidates `D001…`. Python checks format, existing IDs and order. If the result is empty, a second independent call re-reads the speech, asking to reconsider brief AI assertions. |
| **03R-b** block recovery | Find local omissions in **every** selected speech. Blocks of 2 core segments plus 1 context segment per side. | `prompts/03_robustness_blocks.txt`; the block (CORE/CONTEXT), labels already coded on it, lexical AI cues. | Only new AI assertions, or `[]`. A broad label does not cover a distinct action or predicate. | Candidates `B…-T…`. Python drops exact copies of earlier candidates and checks IDs and length. An invalid block is retried one core segment at a time; it never becomes a silent zero. |
| **03R-c** explicit-sentence coverage | Catch AI predicates missed inside segments already covered by a label. One call per sentence containing `AI` or `artificial intelligence`. | Recovery prompt; **one** original sentence, its segment ID and the labels already coded on that segment. | Each distinct AI assertion not yet represented, comparing predicates and not just the AI subject; `[]` if none. | Candidates `R…-T…`. Result: 709 candidates (382 D, 255 B, 72 R), stored in `03/candidates_<id>/candidates/<speech_id>.json`. |
| **03V** validation | Validate **every** candidate with narrow calls (Section 3) and the Python inclusion rule (Section 4). | see Section 3 | see Section 3 | One decision record per speech in `decisions/`; statuses `INCLUDE`, `EXCLUDE`, `UNRESOLVED_LABEL`, `TECHNICAL_FAILURE`; exports in `exports/<digest>/`. |
| **03H** human check | Step 1: close the cases 03V could not resolve: technical failures that repeat identically at retry (deterministic at temperature 0) and candidates whose label could not be verified. Step 2 (final): a global check of all labels against their claim and anchor sentences; labels they do not support are corrected (Section 5b). | none; a person decides each case in a versioned YAML file (`adjudication/`). | — | Python applies the same structural rules as the gate (Section 5) and writes `human_adjudication/<tag>/` (write-once). |
| **04C** macroarguments | Group the included topics into broad themes. | Each topic **label** (no instruction) to a local embedding model (`Qwen3-Embedding-0.6B`); vectors cached and read offline. | A 1024-dimensional vector per label. | PCA to 20 dimensions, standard k-means; k from 2 to 40 judged by stability over speech resamples (ARI, per-group Jaccard) against random data; controls (duplicates, text, embedding model, instruction, technical choices). Names only from `adjudication/macroarguments.yaml`, matched by group fingerprint. See Section 8. |

Every candidate found by 03R goes through 03V; none is skipped. A speech whose discovery found nothing is still covered by all block and sentence checks.

## 3. 03V: what the model sees in each call

Each call concerns **one candidate**, never the full list of topics of the speech. The validation checks the candidate proposition; it does not look for new topics. Sentence IDs are produced by Python, the model selects IDs and never rewrites quotations.

| Step | Purpose | Model input | Expected answer | What happens next |
|---|---|---|---|---|
| **a. fidelity** (`03_validation_fidelity_v4.txt`) | Is the *same proposition* as the label faithful to the source? The AI link is not judged here. | Candidate; sentences of the cited segments first, then the discovery context: the whole speech for `D`, the same block for `B`, the cited segment for `R`. Each sentence is marked `SOURCE_CITED` or `CONTEXT_ONLY`. | `SUPPORTED`, `NEEDS_REVISION`, `UNSUPPORTED` or `CONTEXT_INSUFFICIENT`, with the material `claim_sentence_ids`. A sentence that only provides an antecedent is not part of the claim. | `SUPPORTED` must keep label and segments; adding a needed adjacent segment is `NEEDS_REVISION`. A rejected `B`/`R` is re-checked on the whole speech, a rejected `D` on its cited segment ±1. A negative re-check never creates new topics. |
| **b. link locator** (`…link_locator_v4.txt`) | Locate the claim sentences and the AI anchor sentences in the speech. This is ID retrieval, not a verdict. | Candidate, claim IDs from fidelity, whole speech numbered by sentence. | `claim_sentence_ids` and candidate `ai_anchor_sentence_ids`. | Python drops anchors whose exact sentence does not name AI. `Al` counts only if the speech defines "artificial intelligence (Al)". |
| **c. claim scope** (`…claim_scope_v4.txt`), only on disagreement | Separate a sentence that expresses the claim from one that only resolves a pronoun or supplies the AI anchor. | Label, claim IDs from fidelity and locator, possible anchors, the fidelity claim sentences. Called only when the locator IDs are a proper subset of the fidelity IDs. | A non-empty subset of the fidelity IDs that expresses the label's proposition. | Python checks membership; the narrowed IDs feed the next steps. |
| **d. referent** (`…referent_v4.txt`) | Resolve the referent of each material sentence that does not name AI. | One target claim sentence and up to 6 preceding sentences. Skipped if the sentence names AI. | `COREFERENCE`, `NONE` or `AMBIGUOUS`; for coreference, the expression and antecedent IDs. | Python checks the expression and the antecedent IDs. Coreference to a non-AI antecedent blocks the AI link for that sentence. |
| **e. bridge QA** (`…bridge_qa_v4.txt`) | Verify the AI link of each material sentence that does not name AI. | One target claim, the nearest eligible explicit AI anchor, and all sentences between them. | `linked: true/false` and intermediate `competing_sentence_ids`. | A false link blocks the whole proposition. Without an explicit anchor the link is false; no bridge is invented. |
| **f. adjudication** (`…adjudication_v4.txt`) | Propose the disposition of the original candidate, with a faithful correction if needed. | Candidate, fidelity and locator diagnoses, the per-sentence results, and the exact source packet between claims and anchors. | `INCLUDE_ORIGINAL`, `INCLUDE_REVISED` or `EXCLUDE`; for inclusion: AI-specific label, segments, all claim IDs, AI anchors. | Python applies the inclusion rule (Section 4). A label that does not name AI gets the prefix `AI: `. Three positive adjudications citing no sentence that names AI give `EXCLUDE`, not a technical failure. |
| **g. label QA and repair** (`…label_qa_v4.txt`, `…label_repair_v4.txt`) | Check precision and completeness of the included label without reopening the AI link. | Final label, candidate, confirmed claim sentences and AI anchors; after a rejection, a separate repair prompt sees only the claim sentences, the anchors, the rejection reason and the rejected labels. | `KEEP` or `REVISE`; repair returns one new label of at most 10 words. | A proposed label that does not name AI (`ai_specific_label()`) gets the `AI: ` prefix, which counts toward 10 words. At most three proposals. |
| **h. label guard** (`…label_guard_v4.txt`) | Check that a rewritten label is faithful **only** to the AI proposition. | Proposed label, confirmed claim sentences, AI anchors (for referents only). The previous label is not shown. | `accept: true/false` and a short reason. | A rejection goes back to step g. |
| **i. label coverage** (`…label_coverage_v4.txt`) | Check that the rewritten label keeps every distinct predicate, polarity and modality. One call per material sentence. | Proposed label, one target claim sentence, the other claim sentences, anchors as context. | `covered: true/false` and a short reason. | All sentences covered: `REVISED_VERIFIED`. After three failed rewrites, the original label is accepted only if it passes the same guard and coverage checks (`ORIGINAL_VERIFIED`); otherwise `UNRESOLVED_LABEL`. |
| **export** | Apply the rule, mark duplicates, write the files. | none | — | `all_occurrences.csv` (all candidates), `topics_final.csv` (INCLUDE without duplicates: same final label and segments within a speech), `run_summary.json`. Root files are written only when the result is complete. |

## 4. Inclusion rule (03V, Python)

A positive adjudication **is not enough**. A candidate is `INCLUDE` only if all of the following hold:

1. **Fidelity is positive** (`SUPPORTED` or `NEEDS_REVISION`).
2. **Same claims.** Fidelity and adjudication have the same material claim sentence IDs.
3. **Located.** At least one claim sentence is located.
4. **Explicit anchor.** At least one cited anchor names AI explicitly (`AI` or `artificial intelligence`). Cited anchors that do not name AI are ignored.
5. **Segments.** The adjudication segments contain all claim segments. Beyond the fidelity segments, they may add only segments holding an explicit AI anchor.
6. **AI link for every sentence.** Every material claim sentence either names AI itself or has a positive bridge. Coreference to a non-AI antecedent blocks inclusion.
7. **Verified label.** A rewritten label passes guard and coverage; otherwise the candidate is `UNRESOLVED_LABEL`.

An exclusion concerns *that candidate*, not the absence of AI in the speech. See `final_disposition()` and `validate_one()` in `ffs/validation.py`.

## 5. Human adjudication (03H)

`run.py --phase 03H --validation <validation> --decisions <yaml>` (`ffs/human_adjudication.py`).

- **Which cases.** A decision may target only a `TECHNICAL_FAILURE` or an `UNRESOLVED_LABEL` candidate of the source export. Every remaining technical failure must have a decision; otherwise the file is refused.
- **What the person decides.** Each decision has `decision` (INCLUDE/EXCLUDE), `label`, `segment_ids`, `claim_sentence_ids`, `ai_anchor_sentence_ids` and a written `rationale`. It replaces only the failed model stage.
- **Python checks on an INCLUDE:**
  - the label has at most 10 words and names AI;
  - every sentence ID exists in the speech;
  - the claims lie in the declared segments;
  - at least one anchor names AI explicitly;
  - the declared segments are limited to the candidate's segments plus the anchor segments.

  An EXCLUDE carries no label or IDs.
- **Integrity.** The file records the validation ID and the SHA-256 of the source ledger; both are verified. Passes chain: `source_export` is an automatic export or an earlier pass (`human_adjudication/<tag>`). An earlier pass is never rewritten.
- **Output.** A write-once folder holds:
  - the source ledger, where only the decided rows change (`status`, `disposition` `HUMAN_INCLUDE`/`HUMAN_EXCLUDE`, `label_status` `HUMAN_ADJUDICATED`, `resolved_by_retry` `human:<tag>`; the original failure stays in `failure_*`);
  - `topics_final.csv`;
  - `run_summary.json`;
  - a copy of the decisions.

For the reference result:
- pass **h1** decided the 9 deterministic technical failures (4 INCLUDE, 5 EXCLUDE);
- pass **h2** decided the 51 unverified labels (30 INCLUDE with a verified label, 21 EXCLUDE, mostly duplicates of included topics).

## 5b. 03H, final step: global check of the labels

`run.py --phase 03H --validation <validation> --decisions adjudication/verification_<tag>.yaml` (`ffs/verification.py`; `run.py` recognises a label-check file by its `source_pass` field).

The human check ends with a global check of the labels: after the unresolved cases are closed, this step reads the `topics_final.csv` of the last pass (h2) and writes a **new** dataset, the only input of 04C, so that labels judged critical by a manual check can be corrected before the embeddings.
- **Decisions.** The file names the 03H pass (`source_pass`) and the SHA-256 of its `topics_final.csv`; both are verified. `decisions` may be empty. Each decision is `REVISE_LABEL` with `topic_id`, `previous_label`, `label` and a written `rationale`.
- **Python checks.** The topic must be included in the source dataset; `previous_label` must equal its current label exactly, so a revision cannot land on a superseded version; the new label must differ from it, have at most 10 words and name AI.
- **What changes.** Only `final_label`, with `label_status` `HUMAN_REVISED` and `resolved_by_retry` extended with `human:<tag>`. Evidence, segments and status are unchanged. A revision also applies to the duplicates of its topic, and duplicates are recomputed with the export rule.
- **Output** (write-once, `verification/<tag>/`): `topics_final.csv`, `all_occurrences.csv`, `changes.csv` (one row per revised label: previous and new label, rationale, rows it applied to), a copy of the decisions, and `run_summary.json` with `identical_to_source` and the number of revised labels. No model call.
- **Preparation.** `tools/label_review_template.py` writes the decisions file with its header and a worksheet showing every label next to its claim and anchor sentences.

For the reference result, label check **r2** (`adjudication/verification_r2.yaml`) covered **all 506 labels**: each was read against its claim and anchor sentences, and against the speech text where in doubt. Claude Code proposed a correction wherever the sentences do not support the label, and the user approved each one. 7 labels on 8 rows were corrected:
- a fear the speaker attributes to media headlines presented as the speaker's own risk (Malta, 2 rows, which become one topic);
- "love it more than anything" referred to an AI institute instead of the country (Serbia);
- a cooperation with the United States and an "AI for defense" absent from the sentence (Israel);
- a causal link reversed (North Macedonia);
- a "weaponization" taken from a neighbouring sentence (Greece);
- a commitment or an action attributed to the wrong actor (Singapore, United Kingdom).

The r2 dataset has 505 topics; every other row is identical to h2. Label check **r1** (no correction, dataset byte-identical to h2) is kept as the earlier baseline. The decision files of this step carry the identifier `phase: 04V` and the outputs are in `verification/<tag>/`: internal names kept because they are part of the recorded results.

## 6. Identities, resumption and outputs

| Phase | Folder | Identity computed from |
|---|---|---|
| 01–02 | `runs/<run_id>/01`, `02` | configuration, input CSV, screening list, discovery prompt, phase 01–02 code |
| 03R | `runs/<run_id>/03/candidates_<hash>` | source run files, settings, the 2 prompts, `ffs/refinement.py`, `ffs/core.py`, `ffs/qwen.py` |
| 03V | `runs/<run_id>/03/validation_v4_<hash>` | source run, 03R inventory, the 10 prompts, `ffs/validation.py`, model, optional `reused_calls_from` |
| 03H | `…/human_adjudication/<tag>` | validation, decisions file, source ledger hash |
| 03H label check | `…/verification/<tag>` | validation, decisions file, source `topics_final.csv` hash |
| 04C | `…/verification/<tag>/clustering_<hash>` | input `topics_final.csv` (of the label check) and its folder, `ffs/clustering.py`, `ffs/clustering_report.py`, `ffs/embedding.py`, `clustering_config.yaml`, `requirements-clustering.txt`, names file, the embedding matrices (sha256 of their bytes) |

- **Changes create new folders.** Any change to code, prompts or configuration produces a new folder. Existing outputs are never edited.
- **Resumption.** An interrupted phase resumes when the same command is run again with the same files: accepted replies, attempts and failure markers are reused.
- **Model reply caches.**
  - 03R stores every raw reply in `runs/shared_validated_cache/refinement_raw/`, keyed by the exact request (messages, budget, model configuration, adapter code).
  - 03V can reuse the replies of an earlier validation of the same model with `--reuse-calls-from <validation>`, only for the same call path and byte-identical messages. The current Python checks judge each reply as if it were new, reused logs carry `reused_from`, and the source ID enters the identity.
- **Offline replay.** `tools/replay_offline.py` runs 03R or 03V with these caches only, and stops if any new model call would be needed.
- **Retrying technical failures.** `run.py --phase 03V --retry-technical-failures <TAG>` writes only to `technical_retries/<TAG>/`. Reuse is never active in this mode.
- **Subsets.** Targeted test runs (`--speech-ids`, `--case-ids`) go to `subsets/` and do not attest corpus coverage.

**Candidate statuses:**
- `INCLUDE`, `EXCLUDE`;
- `UNRESOLVED_LABEL`: the inclusion rule is met, but no label could be verified;
- `TECHNICAL_FAILURE`: three invalid replies, or the context is too long;
- `PENDING`: not yet processed.

Infrastructure errors (LM Studio, disk, corrupted input, incompatible cache) stop the run without recording failures.

**`label_status` values:**
- `UNCHANGED`, `REVISED_VERIFIED`, `ORIGINAL_VERIFIED` (included);
- `UNRESOLVED_LABEL`, `NOT_INCLUDED`, `TECHNICAL_FAILURE`;
- `HUMAN_ADJUDICATED` (03H step 1), `HUMAN_REVISED` (03H label check).

**Accepting a result.** Use a result only if its `run_summary.json` reports:
- `complete: true`;
- `processed_speeches` equal to `selected_speeches` (185);
- `unresolved_technical_failures: []` and `PENDING: 0`;
- hashes matching the CSV files.

## 7. Limits of the method

- Speeches are selected by 100 screening expressions, tested as the pivot of the selection; the selection is not revisited, and only 5 speeches of 2022 pass it.
- Implicit references to AI (autonomous weapons, automation, algorithms never called AI) are excluded by design: inclusion requires an explicit anchor.
- Retries cannot resolve technical failures that are deterministic at temperature 0; those cases, and labels the model could not verify, were decided by a person (03H) and are marked as such.
- Label accuracy, omissions and false inclusions require a human audit of an independent sample; it has not been carried out yet.

## 8. Macroarguments (04C)

- **Input.** `topics_final.csv` of a label check of 03H (`--verification`; `run.py` defaults to r2 with `adjudication/macroarguments_r2.yaml`), accepted only if its `run_summary.json` is complete and lists the same SHA-256. All rows are kept.
- **Representation.** The label of each topic, embedded by a local model with no instruction. Vectors live in `runs/shared_embedding_cache/<model>/<sha256(model, text)>.json` with the exact text; the phase is offline by default and stops if a vector is missing. `--verify-embeddings N` re-embeds a sample on the server and records whether the cache is identical to the model output.
- **Grouping.** PCA to 20 dimensions on L2-normalised vectors, then standard k-means (50 restarts, fixed seed); every topic keeps its k-means label (nearest centre, Euclidean).
- **Number of groups.** For each k, 50 replicates (100 for the exported levels) draw 80% of the speeches with all their topics, refit k-means and compare with the full partition: ARI (Steinley 2004 bands) and per-group Jaccard (Hennig 2007), against random data with the same spread. Admissible k: mean ARI ≥ 0.80, 10th percentile ≥ 0.65, every group Jaccard ≥ 0.75, smallest group ≥ 5%; the most stable above the random data is chosen. The criteria were defined during the exploratory analysis and then applied unchanged; all k from 2 to 40 are reported.
- **Controls.** Duplicates weighted or collapsed (three ways), label + claim text, another embedding model, two instructions, PCA 10/50, other seeds; each reports its ARI with the chosen partition and the k the same rule would pick.
- **Names.** The only human decision of the phase. `adjudication/macroarguments_r2.yaml` (for the r2 dataset; `macroarguments.yaml` for r1, with the same names) gives a name and a definition for each group of each exported level, with the group's fingerprint (hash of its member rows); a name is applied only where the fingerprint matches. The names were proposed by Claude Code from the generated profiles (distinctive words, central and boundary topics) and approved by the user.
- **Outputs.** `clustering_<hash>/`: `assignments.csv` (every topic with its group, second-nearest group, margin and per-row stability for each level), the k-selection and control tables, `report.md`, figures, and `final/` (`topics_final_macroarguments_k<K>.csv` = the input plus `macroargument` after `topic`; `stability_report.txt`; `README_results.md`; `macroarguments_3d.html`). `clustering_manifest.json` holds the identity and the SHA-256 of every output; `provenance/execution_<hash>.json` records the Git commit and whether the tree was clean, Python and package versions and the models exposed by the embedding server. All files are write-once.

