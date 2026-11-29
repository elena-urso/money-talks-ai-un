# Pipeline map

Operational map of the pipeline that produced the reference result. Two levels:
1. the whole workflow, from the input corpus to the final CSV and its macroarguments;
2. a zoom on validation (03V), where every candidate is checked.

Counts are those of the reference run (`ffs-v3.1-e0f0c71fcdae88`). An interactive version is [pipeline-map.html](pipeline-map.html). It shows one lane per phase, coloured by actor (Python blue and yellow, Qwen violet, person pink, result green), starts at phase 01 and reveals one phase per click. Open it in any browser; it works offline. For details on each step, see [ARCHITECTURE.md](ARCHITECTURE.md).

**Legend**

| Colour | Actor |
|---|---|
| grey | Python: deterministic code, no model |
| blue | Qwen: local language model, one independent call per request |
| orange | a person: versioned decisions in `adjudication/` |
| green | final result |

| Shape | Meaning |
|---|---|
| rectangle | operation |
| cylinder | file or data |
| diamond | decision |

## 1. Whole workflow

```mermaid
flowchart TB
    corpus[("data/discorsi_2025.csv<br/>767 speeches, 2022–2025")]
    p01["<b>01 Freeze</b><br/>configuration, inputs and code → run ID<br/><i>ffs/core.py</i>"]
    p02["<b>02 Screening</b><br/>100 expressions on the complete text<br/><i>ffs/preprocess.py</i>"]
    out02[/"582 speeches screened out<br/>(never sent to the model)"/]
    seg["<b>02 Segmentation</b><br/>~160-word segments, numbered sentences<br/>2,854 segments"]
    p03r["<b>03R Candidate inventory</b><br/>D: whole speech · B: blocks of 2 segments · R: each sentence naming AI<br/><i>ffs/refinement.py</i>"]
    inv[("709 candidates<br/>D 382 · B 255 · R 72")]
    p03v["<b>03V Validation</b><br/>up to 10 narrow calls per candidate<br/><i>ffs/validation.py</i>"]
    gate{"<b>Python inclusion rule</b><br/>final_disposition()"}
    inc["INCLUDE 475"]
    exc["EXCLUDE 174"]
    unr["UNRESOLVED_LABEL 51<br/>rule met, label not verified"]
    tf["TECHNICAL_FAILURE 9<br/>invalid replies ×3, deterministic"]
    p03h["<b>03H Human adjudication</b><br/>one decision + rationale per case, checked by Python<br/><i>ffs/human_adjudication.py</i>"]
    dec[("adjudication/h1.yaml · h2.yaml<br/>60 decisions")]
    final[("<b>topics_final.csv</b><br/>509 INCLUDE → 506 distinct topics<br/>177 speeches · 110 countries")]
    ledger[("all_occurrences.csv<br/>all 709 candidates with status")]
    p04v["<b>03H, final step: global label check</b><br/>each label read against its claim and anchor sentences;<br/>non-conforming ones corrected (REVISE_LABEL) · <i>ffs/verification.py</i>"]
    vdec[("adjudication/verification_r2.yaml<br/>r2: 7 labels corrected (8 rows)")]
    vdata[("<b>topics_final.csv after the label check</b><br/>r2: 505 topics<br/>+ changes.csv")]
    emb["<b>04C Embedding</b><br/>each topic label → 1024-d vector, no instruction<br/>Qwen3-Embedding 0.6B, offline cache<br/><i>ffs/embedding.py</i>"]
    p04c["<b>04C Macroarguments</b><br/>PCA 20 · k-means, k = 2..40 by stability over speech resamples<br/>controls · <i>ffs/clustering.py</i>"]
    names[("adjudication/macroarguments_r2.yaml<br/>group names, bound by fingerprint")]
    macro[("<b>4 macroarguments</b><br/>topics_final_macroarguments_k4.csv<br/>+ exploratory k = 5, 6")]

    corpus --> p01 --> p02
    p02 -->|"185 selected"| seg
    p02 -.->|"582"| out02
    seg --> p03r --> inv --> p03v --> gate
    gate --> inc & exc & unr & tf
    unr -->|"h2: 51 → 30 INCLUDE, 21 EXCLUDE"| p03h
    tf -->|"h1: 9 → 4 INCLUDE, 5 EXCLUDE"| p03h
    dec -.-> p03h
    inc --> final
    p03h -->|"+34 INCLUDE"| final
    exc --> ledger
    p03h -->|"+26 EXCLUDE"| ledger
    final -.-> ledger
    final --> p04v --> vdata --> emb --> p04c --> macro
    vdec -.-> p04v
    names -.-> p04c

    classDef python fill:#eceff3,stroke:#5b6470,color:#1d2329
    classDef qwen fill:#dbe9fb,stroke:#2f6fb6,color:#0f2a4a
    classDef human fill:#fde6cf,stroke:#c46a12,color:#4a2606
    classDef data fill:#ffffff,stroke:#5b6470,color:#1d2329
    classDef result fill:#d9f2df,stroke:#2e8a47,color:#0f3519
    classDef status fill:#f7f7f7,stroke:#9aa3ad,color:#1d2329,stroke-dasharray:3 3
    class p01,p02,seg,gate python
    class p03r,p03v,emb qwen
    class p03h,p04v human
    class p04c python
    class corpus,inv,dec,vdec,ledger,out02,names,vdata data
    class final,macro result
    class inc,exc,unr,tf status
```

| Phase | Actor | Module | Main output (under `runs/<run_id>/`) |
|---|---|---|---|
| 01 Freeze | Python | `ffs/core.py` | `01/version_manifest.json` |
| 02 Screening, segmentation | Python | `ffs/preprocess.py` | `02/candidate_segments.json`, `02/qwen_inputs/` |
| 03R Candidate inventory | Qwen + Python checks | `ffs/refinement.py` | `03/candidates_<hash>/candidates/<speech>.json` |
| 03V Validation | Qwen + Python rule | `ffs/validation.py` | `03/validation_v4_<hash>/decisions/`, `exports/` |
| 03H Human adjudication | person + Python checks | `ffs/human_adjudication.py` | `…/human_adjudication/h1`, `h2` → **`topics_final.csv`** |
| 03H, final step: global label check | person + Python checks | `ffs/verification.py` | `…/verification/r2/topics_final.csv` (the input of 04C), `changes.csv` |
| 04C Macroarguments | embedding model (cached) + Python; names by a person | `ffs/embedding.py`, `ffs/clustering.py`, `ffs/clustering_report.py` | `…/verification/r2/clustering_<hash>/final/` |

All phases run through `run.py --phase <01|02|03R|03V|03H|04C>` (the label check runs as `--phase 03H` with its decisions file).

## 2. Zoom: validation of one candidate (03V)

Each call concerns a single candidate and has no conversation history. The model selects sentence IDs; Python copies the text and makes the final decision.

```mermaid
flowchart TB
    cand[("One candidate<br/>label + segment IDs")]
    fid["<b>a. Fidelity</b><br/>is the label's proposition faithful to the source?<br/>which sentences express it?"]
    recheck["<b>a+. Re-check</b><br/>B/R: whole speech · D: cited segment ±1"]
    loc["<b>b. Link locator</b><br/>claim sentences and candidate AI anchors"]
    filt["Python keeps only anchors<br/>whose sentence names AI"]
    scope["<b>c. Claim scope</b><br/>only if fidelity and locator disagree"]
    ref["<b>d. Referent</b><br/>each claim sentence not naming AI"]
    bridge["<b>e. Bridge QA</b><br/>is that sentence linked to the nearest AI anchor?"]
    adj["<b>f. Adjudication</b><br/>INCLUDE_ORIGINAL · INCLUDE_REVISED · EXCLUDE"]
    rule["<b>Python inclusion rule</b> · final_disposition()<br/>1 fidelity positive<br/>2 same claim sentences in fidelity and adjudication<br/>3 at least one claim sentence located<br/>4 at least one anchor that names AI explicitly<br/>5 segments = claim segments + anchor segments<br/>6 every claim names AI or has a positive bridge"]
    gate{"all six met?"}
    qa["<b>g. Label QA / repair</b><br/>KEEP or REVISE (≤10 words, names AI)"]
    guard["<b>h. Label guard</b><br/>faithful only to the AI proposition?"]
    cov["<b>i. Label coverage</b><br/>one check per claim sentence"]
    lab{"Label verified?"}
    inc["INCLUDE<br/>UNCHANGED · REVISED_VERIFIED · ORIGINAL_VERIFIED"]
    exc["EXCLUDE"]
    unr["UNRESOLVED_LABEL<br/>→ 03H"]
    tf["TECHNICAL_FAILURE<br/>→ 03H"]
    anystep["any model step:<br/>invalid reply 3 times"]

    cand --> fid
    fid -->|"negative"| recheck --> loc
    fid -->|"positive"| loc
    loc --> filt --> scope --> ref --> bridge --> adj --> rule --> gate
    gate -->|"no"| exc
    gate -->|"yes"| qa --> guard --> cov --> lab
    guard -.->|"rejected: new proposal, max 3"| qa
    cov -.->|"not covered: new proposal, max 3"| qa
    lab -->|"yes"| inc
    lab -->|"no"| unr
    anystep -.-> tf

    classDef python fill:#eceff3,stroke:#5b6470,color:#1d2329
    classDef qwen fill:#dbe9fb,stroke:#2f6fb6,color:#0f2a4a
    classDef data fill:#ffffff,stroke:#5b6470,color:#1d2329
    classDef status fill:#f7f7f7,stroke:#9aa3ad,color:#1d2329,stroke-dasharray:3 3
    classDef ok fill:#d9f2df,stroke:#2e8a47,color:#0f3519
    class filt,rule,gate,lab python
    class fid,recheck,loc,scope,ref,bridge,adj,qa,guard,cov qwen
    class cand data
    class exc,unr,tf,anystep status
    class inc ok
```

| Step | Prompt (`prompts/`) | Called when |
|---|---|---|
| a. Fidelity (+ re-check) | `03_validation_fidelity_v4.txt` | always; the re-check runs after a negative answer |
| b. Link locator | `03_validation_link_locator_v4.txt` | always |
| c. Claim scope | `03_validation_claim_scope_v4.txt` | only when the locator returns a strict subset of the fidelity sentences |
| d. Referent | `03_validation_referent_v4.txt` | for each claim sentence that does not name AI |
| e. Bridge QA | `03_validation_bridge_qa_v4.txt` | for each claim sentence that does not name AI and has an explicit anchor |
| f. Adjudication | `03_validation_adjudication_v4.txt` | always |
| g. Label QA / repair | `03_validation_label_qa_v4.txt`, `03_validation_label_repair_v4.txt` | after the rule is met; repair only after a rejection |
| h. Label guard | `03_validation_label_guard_v4.txt` | for each rewritten label |
| i. Label coverage | `03_validation_label_coverage_v4.txt` | for each rewritten label that the guard accepts |

A technically invalid reply is retried at most three times. Any step can end in `TECHNICAL_FAILURE`, never in a silent exclusion. After three failed rewrites, the original label is accepted only if it passes the same guard and coverage checks (`ORIGINAL_VERIFIED`).
