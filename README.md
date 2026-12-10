# Money Talks, but What Does It Say About AI?

**Do Richer States Talk More, and Differently, About AI at the UN?**  
*Code, data provenance, and reproducibility guide for a computational analysis of United Nations General Debate speeches, 2022–2025.*

[Read the paper (PDF)](./money_talks_pnas_final.pdf)

This repository documents the complete workflow behind the **Money Talks** study, from identifying and validating AI-related arguments in UN General Debate speeches to comparing **attention**, **thematic emphasis**, and **vocabulary** across World Bank income groups.

The analysis has three connected components:

1. **AI extraction and macroargument construction (Python):** screen speeches, use a local language model to identify arguments, validate every retained claim against verbatim source sentences, and group arguments into four macroarguments.
2. **Income patterns (R):** match speeches to historical World Bank income groups and compare the frequency, extent, diversity, prevalence, and relative attention of AI discussion.
3. **Vocabulary analysis (R):** analyse the original English-language source sentences, quantify word-distribution differences, and assess their statistical and sample-size sensitivity.

**Central research question:** Do richer states discuss AI more often and more extensively, and do they emphasise different themes and use different vocabulary?

The study concerns **public diplomatic discourse**, not government policy implementation or causal effects of national income.

> **Reproducibility status:** The Python pipeline includes documented reference-result tests and an offline replay path, subject to availability of the original files and caches. The two R Markdown components document their calculations and fixed random seeds, but their results have not been independently re-executed in preparing these READMEs. The three components do not currently form a single automated, environment-locked command.

---

## Contents

- [Start here](#start-here)
- [Repository organization](#repository-organization)
- [Dataset and sample](#dataset-and-sample)
- [End-to-end workflow](#end-to-end-workflow)
- [Part I: AI argument extraction and macroarguments](#part-i-ai-argument-extraction-and-macroarguments)
- [Part II: Income patterns](#part-ii-income-patterns)
- [Part III: Vocabulary analysis](#part-iii-vocabulary-analysis)
- [Principal findings](#principal-findings)
- [Reproducing the analyses](#reproducing-the-analyses)
- [Outputs and provenance](#outputs-and-provenance)
- [Limitations](#limitations)

## Start here

| Goal | Where to go |
|---|---|
| Understand the full study | Read [End-to-end workflow](#end-to-end-workflow) and [Principal findings](#principal-findings) below. |
| Inspect the LLM extraction and clustering | Open [`final/README.md`](final/README.md), [`final/docs/ARCHITECTURE.md`](final/docs/ARCHITECTURE.md), and the [macroargument delivery guide](final/delivery_macroarguments/README.md), if present. |
| Inspect the income-group analysis | Open [`income-patterns/README.md`](income-patterns/README.md) and [`section4_calculations_5.Rmd`](income-patterns/section4_calculations_5.Rmd). |
| Inspect the lexical analysis | Open [`vocabulary-analysis/README.md`](vocabulary-analysis/README.md) and [`linguistic_analysis_AI_UN.Rmd`](vocabulary-analysis/linguistic_analysis_AI_UN.Rmd). |
| Re-run a component | Follow [Reproducing the analyses](#reproducing-the-analyses), then its component-specific README. |

**Important:** The links assume the *suggested* repository arrangement below. If the uploaded Python pipeline is named `methodology/` or `speech-analysis/` instead of `final/`, update the links and R input paths accordingly. The repository structure and presence of large input/output files must be checked after uploading.

## Repository organization

The following arrangement keeps the three analytical stages distinct while preserving the original relative paths expected by the income-patterns script:

```text
money-talks-ai-un/
├── README.md                           # this overview
├── final/                              # original extraction and clustering project
│   ├── README.md
│   ├── run.py
│   ├── requirements.txt
│   ├── requirements-clustering.txt
│   ├── research_config.yaml
│   ├── clustering_config.yaml
│   ├── ffs/                            # Python pipeline modules
│   ├── tools/
│   ├── tests/
│   ├── prompts/
│   ├── adjudication/
│   ├── docs/
│   ├── data/                           # may be excluded from Git
│   ├── runs/                           # reference results/caches may be excluded
│   └── delivery_macroarguments/        # final macroargument dataset, if distributed
├── income-patterns/
│   ├── README.md
│   ├── section4_calculations_5.Rmd
│   └── CLASS_hist_2026_11_11.xlsx      # if redistribution is permitted
└── vocabulary-analysis/
    ├── README.md
    ├── linguistic_analysis_AI_UN.Rmd
    └── OGHIST_2026_10_08.xlsx          # if redistribution is permitted
```

This is a **proposed logical layout**, not a claim that every file is already available in the online repository. In particular:

- The Python project's original documentation says that some datasets, model-response caches, and generated outputs are **included in its submission archive but not versioned in Git**.
- The income-patterns `.Rmd` references `../final/delivery_macroarguments/...` and `../final/runs/...`; the `final/` directory above preserves that convention.
- The vocabulary `.Rmd` currently expects the final arguments CSV in its working directory and contains an author-specific `setwd()` command. Its input path must be adapted to this layout (or the required file placed beside the script).
- **Do not upload the `.git/` directory nested inside an archived copy of the Python project.** The top-level GitHub repository maintains its own history.

## Dataset and sample

The initial corpus contains **767 UN General Debate speeches** across four years:

| Year | Corpus speeches | Selected by AI screening | Speeches with verified AI arguments | Retained arguments |
|---|---:|---:|---:|---:|
| 2022 | 193 | 5 | 5 | 5 |
| 2023 | 192 | 46 | 43 | 169 |
| 2024 | 192 | 61 | 58 | 150 |
| 2025 | 190 | 73 | 71 | 181 |
| **Total** | **767** | **185** | **177** | **505** |

The initial screening identifies speeches for model-based analysis; **a keyword match alone does not count as a substantive AI argument**. Eight of the 185 selected speeches ultimately contained no retained argument.

After matching historical World Bank income groups, **12 unclassified speeches are excluded**, leaving **755 income-classified speeches**. Among these, **172** contain at least one verified AI argument:

| World Bank income group | All classified speeches | Speeches with AI arguments | Share |
|---|---:|---:|---:|
| Low income | 99 | 9 | 9% |
| Lower-middle income | 204 | 50 | 25% |
| Upper-middle income | 208 | 36 | 17% |
| High income | 244 | 77 | 32% |
| **Total** | **755** | **172** | **23%** |

Historical income classifications are linked by **country/delegation and speech year**, rather than imposing one fixed income status across 2022–2025.

**Units differ across analyses:** the corpus contains whole speeches; extraction yields individual AI-related arguments; income patterns are calculated principally at speech level; vocabulary analysis tokenizes deduplicated **source sentences** supporting those arguments.

---

## End-to-end workflow

```text
767 UN General Debate speeches (2022–2025)
                 |
                 v
[01–02] Corpus preparation and 100-expression AI screening
                 |
                 v
      185 speeches selected for detailed analysis
                 |
                 v
[03R] Qwen candidate discovery in three passes
      - complete speeches
      - overlapping passage windows
      - individual sentences naming AI
                 |
                 v
          709 candidate arguments
                 |
                 v
[03V] Model-supported checking + deterministic Python inclusion rules
                 |
                 v
[03H] Human adjudication of unresolved cases
      + global review of retained labels against source evidence
                 |
                 v
       505 verified, source-linked AI arguments
                 |
                 v
[04C] Qwen embeddings -> PCA -> k-means
      + speech-level resampling and cluster-stability checks
                 |
                 v
           4 macroarguments (M01–M04)
                 |
                 +----------------------------+
                 |                            |
                 v                            v
       Income-patterns Rmd           Vocabulary-analysis Rmd
       + complete speeches           + original claim sentences
       + historical income           + historical income groups
                 |                            |
                 v                            v
       Attention, diversity,          Words, log-odds, JSD,
       prevalence, proportions,       permutations, bootstrap,
       clustered tests                sensitivity checks
                 |                            |
                 +-------------+--------------+
                               |
                               v
                   Paper figures and tables
```

The Python and R analyses are **separate software workflows**. The R stages use the verified output of the Python workflow; they do not call the language model again.

## Part I: AI argument extraction and macroarguments

**Primary documentation:** [`final/README.md`](final/README.md) and the pipeline-specific documents inside `final/docs/`.

### 1. Corpus preparation and screening (01–02)

The Python pipeline assembles speeches, checks identifiers and source text, and screens the **complete speech** using a fixed inventory of **100 AI-related expressions**. At least one expression selects a speech for further analysis.

Selected speeches are segmented at sentence boundaries into passages targeting approximately 160 words. Segments without keywords are retained for contextual searches. This stage produces **185 selected speeches** from the original **767**.

### 2. Candidate discovery (03R)

A locally served **Qwen 3.5 9B** model proposes candidate AI assertions using independent, structured requests in three stages:

1. **D:** inspect each complete numbered speech.
2. **B:** revisit consecutive passages with neighbouring context.
3. **R:** inspect individual sentences explicitly naming AI for distinct claims missed earlier.

The model is instructed to preserve the speaker's stance, negation, and whether an action is proposed or implemented. The three passes yield **709 candidates**.

### 3. Validation and human review (03V–03H)

Separate model calls check evidence fidelity, claim location and scope, AI anchoring, referents, contextual connections, and label quality. **Python**, rather than a positive model recommendation alone, applies the inclusion rule.

Claim sentences and explicit AI-anchor sentences are retained as **verbatim source quotations**, with identifiers allowing them to be traced to the speech. A person adjudicates **60 unresolved candidates** and reviews the retained labels. In a final global label check, **7 labels (8 rows)** are corrected and duplicate status is recalculated.

The resulting dataset contains **505 distinct arguments**, from **177 speeches by 110 delegations**. A row links the label, original claim text, AI anchor, speech, country, and year.

### 4. Macroargument construction (04C)

The verified argument **labels**, not entire speeches, are embedded using **Qwen3-Embedding-0.6B**. Embeddings are normalized, reduced to **20 principal components**, normalized again, and assigned by **k-means**.

Candidate solutions from **2 to 40 clusters** are assessed using speech-level subsampling (keeping a speech's arguments together) and measures of group stability:

- **Adjusted Rand Index (ARI):** whole-partition agreement after accounting for chance.
- **Jaccard overlap:** membership overlap for each reference group.
- **Selection constraints:** stability and minimum-size requirements, followed by improvement over a Gaussian stability baseline.

The selected solution has **four macroarguments**:

| Code | Macroargument | Mean Jaccard |
|---|---|---:|
| M01 | AI for development and economic opportunity | 0.929 |
| M02 | Risks and threats of AI | 0.986 |
| M03 | Global and multilateral governance of AI | 0.883 |
| M04 | Human-centred, ethical and inclusive AI | 0.925 |

The reported mean **ARI is 0.912** over 100 final resampling repeats. These scores assess **stability under resampling**, not independent semantic validity. Group names are documented human interpretations of the estimated clusters, not categories specified before extraction.

**Principal upstream dataset:** `topics_final_macroarguments_k4.csv`, exported in the macroargument delivery folder. It is the key handoff to both R analyses.

---

## Part II: Income patterns

**Source:** [`income-patterns/section4_calculations_5.Rmd`](income-patterns/section4_calculations_5.Rmd)  
**Full instructions:** [`income-patterns/README.md`](income-patterns/README.md)

### Inputs

The script reads **three inputs**:

| Script setting | Expected input | Role |
|---|---|---|
| `ARGS_FILE` | `../final/delivery_macroarguments/results/topics_final_macroarguments_k4.csv` | Verified argument labels, country/year IDs, and macroarguments |
| `SPEECH_FILE` | `../final/runs/ffs-v3.1-e0f0c71fcdae88/02/master_speeches.csv` | Full speech population, including those without verified AI arguments |
| `CLASS_FILE` | `CLASS_hist_2026_11_11.xlsx` | Historical World Bank income classifications, sheet `list` |

The inputs must exist at these paths or be **explicitly reassigned in the script's setup chunk**.

### Measures

For each speech the analysis constructs:

| Measure | Meaning |
|---|---|
| **AI presence** | Whether the speech contains at least one verified AI argument |
| **Attention** | Number of retained AI arguments |
| **Attention diversity** | Number of distinct macroarguments raised (1–4 among AI-positive speeches) |
| **Speech prevalence** | Whether a given macroargument appears at least once |
| **Relative attention** | Share of a speech's AI arguments assigned to a macroargument |

Prevalence is not the same as relative attention: a longer speech can mention more themes without allocating a larger proportion of its AI arguments to those themes.

### Statistical analysis

- Descriptive comparisons include all four income groups, but the **low-income group is excluded from joint hypothesis tests** because only nine of its speeches contain verified AI arguments.
- Regressions compare **lower-middle, upper-middle, and high income**, using high income as the reference group.
- **Delegation-clustered standard errors** allow the same delegation to contribute speeches over multiple years.
- **Joint Wald tests** examine mean differences across tested income groups.
- **Holm corrections** are applied within each block of four macroargument tests.
- Attention diversity is also compared **conditional on the number of arguments**, using `log(attention)` as a covariate.
- **1,000 delegation-level bootstrap resamples** provide descriptive 95% intervals.
- Prevalence is also examined among speeches with **three or more arguments**. This cutoff was chosen **after inspecting the data**, so those subgroup results remain exploratory; Holm correction for themes does not correct for choosing the cutoff.

### Reference findings

- High-income speeches contain an AI argument more often (**32%**) than lower-middle (**25%**) and upper-middle (**17%**) speeches; joint **p = 0.004**.
- Among AI-positive speeches, high-income delegations average **3.82 arguments**, versus **1.90** and **2.19** for lower-middle and upper-middle; joint **p = 0.028**.
- At equal attention, there is **no statistically significant difference** in the number of macroarguments discussed (**p = 0.15**).
- Governance and risks have **suggestive**, rather than 5%-significant, differences in overall speech prevalence after Holm correction (**p = 0.07** and **p = 0.06**).
- **No macroargument differs significantly in relative attention** after correction (corrected **p ≥ 0.19**).
- In speeches with **three or more AI arguments**, governance appears in **2/13** lower-middle, **9/12** upper-middle, and **22/29** high-income speeches (15%, 75%, 76%; corrected **p < 0.001**). This is an **exploratory subset result** due to the data-selected threshold and small group sizes.

The R Markdown creates the study's **attention and diversity figure**, **macroargument prevalence and relative-attention figure**, and descriptive/test tables. These plots appear inside the rendered document; this `.Rmd` does not automatically export all final figures as separate PNGs.

---

## Part III: Vocabulary analysis

**Source:** [`vocabulary-analysis/linguistic_analysis_AI_UN.Rmd`](vocabulary-analysis/linguistic_analysis_AI_UN.Rmd)  
**Full instructions:** [`vocabulary-analysis/README.md`](vocabulary-analysis/README.md)

### Inputs and scope

This analysis uses:

1. `topics_final_macroarguments_k4.csv`, specifically the **original claim sentences** (`claim_text`) associated with verified arguments, together with `speech_id`, `country_code`, and `year`.
2. `OGHIST_2026_10_08.xlsx`, the historical World Bank income classification read from sheet `Country Analytical History`.

**These are the original English-language speech records, not Qwen-generated short topic labels.** Some original records may be translations or edited transcripts.

The script splits source quotations, deduplicates repeated `(speech_id, sentence_id)` combinations, joins the country-year income category, tokenizes the sentences, and removes English stopwords, nonalphabetic tokens, and generic AI terms.

### Six analytical steps

| Step | Analysis | What it produces |
|---|---|---|
| 1 | Relative word frequencies per **1,000 retained words** | Top-word summaries and four income-group word clouds |
| 2 | **Smoothed log-odds z-scores** for high income versus all others | Distinctive vocabulary rankings and chart |
| 3 | **Jensen–Shannon distance (JSD)** between word distributions | Four-group pairwise matrix and pooled high-vs-other comparison |
| 4 | **Country-level permutation test** (1,000 repetitions) | Pooled comparison reference distribution and p-value |
| 5 | **Separate yearly JSD tests** (exact in 2022; 1,999 permutations for 2023–2025) | Annual distances, raw p-values, and Holm-adjusted p-values |
| 6 | **2023–2025 country-cluster bootstrap** (2,000 repetitions) and **matched-country-count subsampling** (2,000 draws) | Change estimates, intervals, and sensitivity measures |

**JSD convention:** the code computes the **square root of Jensen–Shannon divergence** using base-2 logarithms. Its range is **0** for identical word distributions to **1** for maximally different distributions.

The pooled high-income versus others permutation test **does not apply** to individual cells of the four-income-group JSD matrix.

### Reference findings

| Comparison | Result |
|---|---|
| Pooled high income vs all others | **JSD = 0.646**, permutation **p ≈ 0.096** |
| Pairwise distances | No clear **monotonic income gradient** |
| Year 2023, high income vs others | **JSD = 0.838**, **p = 0.002**, still significant after correction across the four annual tests |
| Year 2024 | **p ≈ 0.547**, not statistically significant |
| Year 2025 | **JSD ≈ 0.746**, **p = 0.391**, not statistically significant |
| Observed 2025–2023 distance change | **−0.092** |
| Country-cluster bootstrap for the change | 95% percentile interval **[−0.119, −0.026]**; approximate sign-based bootstrap **p ≈ 0.002** |
| 2025 subsampled to match 2023 country counts | Median **JSD ≈ 0.806** (rather than 0.746 in the full 2025 sample) |

The pooled result is **suggestive at the 10% level but not statistically significant at 5%**. The 2023 difference is statistically detectable, whereas the lack of significance in 2024 and 2025 **does not establish equivalence**.

The apparent decline in annual distance is **not conclusive evidence of lexical convergence**: sample sizes and word counts differ across years. Matching the number of countries substantially reduces the observed decline, but does **not** balance total words or exact country identities.

**2022 caution:** the first annual comparison has only **two high-income and three other speeches**. Its distance should not be used to support a temporal trend.

### Outputs and visualization limitations

The supplied `.Rmd` saves CSV summaries and figures including:

- `ai_word_frequencies_by_income.csv` and `ai_wordclouds_paper.png`;
- `ai_log_odds.csv` and `ai_distinctive_words.png`;
- `ai_js_distances.csv` and `ai_js_matrix_p_paper.png`;
- `ai_permutation_results.csv`;
- `ai_yearly_jsd_results.csv` and `ai_js_yearly_paper.png`;
- `ai_jsd_change_bootstrap.png`.

The **matched-sample density figure used in the paper/slides is not saved by the supplied `.Rmd`**: its `matched_2025` results are calculated and printed, but the final density chart requires its separate plotting code. See the vocabulary README for a complete output list.

---

## Principal findings

The three analyses answer different aspects of the research question:

| Dimension | Main conclusion |
|---|---|
| **How much is AI discussed?** | High-income delegations discuss AI more often and produce more AI arguments when they do. |
| **How broad is the discussion?** | High-income speeches cover more macroarguments in raw terms, but **not significantly more at equal attention**. |
| **Which themes appear?** | Governance and risk prevalence show suggestive differences overall; the especially large governance gap among longer discussions is **exploratory**. |
| **How much emphasis does each theme receive?** | The shares allocated to the four macroarguments do not show corrected 5%-significant differences. |
| **What words are used?** | Word distributions vary, but the pooled test yields **no clear 5%-significant high-income-versus-other difference** and no monotonic income gradient. |
| **Are lexical differences stable over time?** | The 2023 difference is detectable, but the annual series is sparse and sample-size-sensitive; **convergence is not established**. |

**Overall:** the most robust differences concern **how much** delegations discuss AI. Differences in thematic coverage and vocabulary are more limited, conditional, or exploratory. The findings describe what delegations **said** in UN speeches, not what their governments subsequently **did**.

---

## Reproducing the analyses

### 1. Python extraction and macroarguments

The Python component was documented and tested using **Python 3.15.2 on macOS**. Install packages in an environment from the original pipeline directory:

```sh
cd final
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-clustering.txt
.venv/bin/python -m pytest -q
.venv/bin/python run.py --phase 04C --validation validation_v4_08b695f85aeb
```

The reference README reports `284 passed, 1 xfailed` for its tests and expects `failed_checks: []` for the offline 04C reference run. **These outcomes require the original recorded datasets and caches**, even if they are absent from a code-only GitHub checkout. They have **not** been reverified as part of this overall README.

**On Windows:** replace `.venv/bin/` with `.venv\Scripts\`. The detailed pipeline README also documents replays using recorded Qwen responses, as well as a genuinely fresh run requiring **LM Studio, Qwen 3.5 9B, and the correct tokenizer**. Cached-reply replay and a fresh model inference are different reproduction modes; a new model run need not produce byte-identical answers.

### 2. R income-patterns analysis

Required R packages include `rmarkdown`, `knitr`, `readxl`, `dplyr`, `tidyr`, `ggplot2`, `scales`, `patchwork`, `sandwich`, `lmtest`, and `jsonlite`.

```r
install.packages(c(
  "rmarkdown", "knitr", "readxl", "dplyr", "tidyr",
  "ggplot2", "scales", "patchwork", "sandwich",
  "lmtest", "jsonlite"
))
```

Ensure all **three input files** listed under [Part II](#part-ii-income-patterns) are present. Then, from the `income-patterns/` directory, run:

```r
rmarkdown::render("section4_calculations_5.Rmd", output_format = "html_document")
```

An optional PDF render requires an appropriate LaTeX installation. The income script contains internal consistency checks but does **not** provide a separate fully pinned R test environment.

### 3. R vocabulary analysis

Required R packages include `rmarkdown`, `knitr`, `tidyverse`, `readxl`, `tidytext`, `ggwordcloud`, and `Matrix`:

```r
install.packages(c(
  "rmarkdown", "knitr", "tidyverse", "readxl",
  "tidytext", "ggwordcloud", "Matrix"
))
```

Before running:

1. **Remove or comment out the author-specific Windows `setwd()`** at the start of the vocabulary `.Rmd`.
2. Set its CSV input path to the exported `topics_final_macroarguments_k4.csv` (for example `../final/delivery_macroarguments/results/topics_final_macroarguments_k4.csv`), or place a copy alongside the `.Rmd`.
3. Supply `OGHIST_2026_10_08.xlsx` at the location used by `read_excel()`.
4. Check R Markdown chunk headers if the renderer rejects spaces in chunk labels; use `step2`, `step3`, etc., without altering the analysis.

From `vocabulary-analysis/`, run:

```r
rmarkdown::render("linguistic_analysis_AI_UN.Rmd", output_format = "html_document")
```

The lexical source sets seeds for its resampling procedures, but **R package versions are not pinned**. Graphics can also vary with installed fonts. Separately include the plotting code for the matched-country-count density figure if that specific figure must be regenerated.

### Reproducibility checklist

- [ ] The verified macroargument CSV is accessible to **both** R analyses.
- [ ] The full speech CSV is accessible to the income-patterns analysis.
- [ ] Both historical World Bank workbooks are supplied or their paths are adjusted.
- [ ] Absolute personal file paths have been removed from the vocabulary script.
- [ ] Required Python outputs/caches are present if validating or replaying upstream results.
- [ ] R and Python dependencies can be installed in the target environment.
- [ ] The R Markdown files render without missing-file errors.
- [ ] The separate plotting code for any figure not generated by the current `.Rmd` is included.

## Outputs and provenance

| Stage | Principal artifact | Purpose |
|---|---|---|
| Python extraction | `topics_final.csv` | Verified AI argument labels, source claims, anchor evidence and metadata |
| Python extraction | `all_occurrences.csv` | Record of all 709 candidate decisions |
| Python extraction | `run_summary.json` and YAML decisions | Completeness, hashes, adjudication and audit trail |
| Python clustering | `topics_final_macroarguments_k4.csv` | Verified arguments with their macroargument assignments |
| Python clustering | Stability reports and interactive 3D visualization | Group validation, interpretation and inspection |
| Income-patterns R Markdown | Rendered HTML/PDF with figures and tables | Income comparisons, significance tests and bootstrap intervals |
| Vocabulary R Markdown | Frequency, log-odds, JSD and resampling CSV/PNG outputs | Lexical descriptions, inference and sensitivity checks |

For the Python reference dataset, the detailed README identifies the run as `ffs-v3.1-e0f0c71fcdae88`, validation as `validation_v4_08b695f85aeb`, final reviewed labels as `verification/r2`, and clustering as `clustering_d567dcae8b56`. These are **provenance identifiers, not generic folder names**.

**Data distribution:** the original Python README explicitly distinguishes what is stored in Git from what was placed in the submission archive. The GitHub repository may therefore provide source code and documentation without every data file, recorded inference reply, embedding cache, or rendered result. A reader must not infer that a code-only download reproduces all results without those dependencies.

## Limitations

The main qualifications across the study are:

1. **Screening and scope:** the 100-expression keyword inventory may miss AI discussion phrased differently. Only substantive, verified AI references are retained.
2. **Model-dependent annotations:** candidate extraction and clustering depend on prompts, model representations, rule-based validation and documented human decisions. Cluster stability does not establish independent semantic accuracy.
3. **Uneven samples:** the low-income group has only nine AI-positive speeches; 2022 contains only five AI-positive speeches in the entire extracted sample.
4. **Exploratory subgroup selection:** the three-or-more-arguments cutoff was chosen after viewing the data. Its governance result should not be treated as an independently pre-specified confirmation.
5. **Observational inference:** the analysis compares income groups in public speeches and does not identify causal effects of economic development or actual AI policy implementation.
6. **Lexical interpretation:** speech records may have been translated or edited; raw words, clouds and log-odds are not direct evidence of national priorities.
7. **Annual lexical distances:** sparse and unequal yearly corpora affect raw JSD estimates. The bootstrap inference on the 2023–2025 change is approximate, and matching country counts is a descriptive check rather than a formal convergence test.
8. **Technical portability:** hard-coded paths, unavailable input files, unpinned R packages, fonts and absent Python caches may prevent exact reproduction without additional setup.

---

## Detailed component documentation

The **three component READMEs remain the authoritative instructions for their individual scripts**, while this file explains the complete workflow and the relationships between components:

- **Extraction, validation, clustering:** [`final/README.md`](final/README.md)
- **Income patterns:** [`income-patterns/README.md`](income-patterns/README.md)
- **Vocabulary analysis:** [`vocabulary-analysis/README.md`](vocabulary-analysis/README.md)

When citing or linking the project from the manuscript or presentation, link to the **repository root** so readers land on this overview and can navigate to the component they need.
