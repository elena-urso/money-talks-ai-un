# Income patterns in AI discourse at the UN, 2022–2025

This folder contains the **R Markdown analysis of income-group differences in AI discussion** in United Nations General Debate speeches from 2022 to 2025. It is the income-patterns component of the *Money Talks, but What Does It Say About AI?* study.

The analysis begins with the **verified AI arguments and macroarguments** produced by the extraction and clustering pipeline. It matches speeches to year-specific World Bank income groups, measures how often and extensively delegations discuss AI, compares the breadth and prevalence of four macroarguments, and produces the figures and tables used in the paper.

**Research question.** Do delegations in different income groups discuss AI more often and more extensively, and do they differ in thematic breadth and emphasis?

## Start here

**To inspect the analysis:** open [`section4_calculations_5.Rmd`](section4_calculations_5.Rmd). The document contains all the calculations, statistical tests, tables and plots in a single sequence of named R chunks.

**To reproduce it:** obtain the three input datasets listed below, preserve the relative folder layout (or adjust the three path settings at the top of the `.Rmd`), install the R packages, and render the document. No language-model calls are needed for this stage; argument extraction and clustering were completed upstream.

> **Scope.** This README documents the supplied `section4_calculations_5.Rmd`. The file was inspected, but the analysis has not been re-run here because its three input datasets were not supplied with it. Reported values below are the study's reference results, not a new verification run.

---

## Inputs and analytical sample

The first R chunk defines three relative paths:

| Setting in the script | Expected file | What it provides |
|---|---|---|
| `ARGS_FILE` | `../final/delivery_macroarguments/results/topics_final_macroarguments_k4.csv` | One row per verified AI argument, with `speech_id`, `country_code`, `year`, and `macroargument`. |
| `CLASS_FILE` | `CLASS_hist_2026_11_11.xlsx` | Historical World Bank income classifications, read from the Excel sheet `list` using `country`, `year` and `income`. |
| `SPEECH_FILE` | `../final/runs/ffs-v3.1-e0f0c71fcdae88/02/master_speeches.csv` | The full set of speeches, with speech IDs and JSON `metadata` containing the speaker and year. |

**Directory layout required by the unmodified script:**

```text
project/
├── final/
│   ├── delivery_macroarguments/
│   │   └── results/
│   │       └── topics_final_macroarguments_k4.csv
│   └── runs/
│       └── ffs-v3.1-e0f0c71fcdae88/
│           └── 02/
│               └── master_speeches.csv
└── income-patterns/
    ├── README.md
    ├── section4_calculations_5.Rmd
    └── CLASS_hist_2026_11_11.xlsx
```

This layout **illustrates how to satisfy the paths currently hard-coded in the R Markdown file**; it does not mean these files have already been uploaded to GitHub. If the extraction pipeline lives in a differently named folder, edit `ARGS_FILE`, `CLASS_FILE`, and `SPEECH_FILE` in the `setup` chunk. When knitting from RStudio, relative paths are normally evaluated from the folder containing the `.Rmd`.

Year-specific income classifications are joined to speeches using the delegation's code and year. Unclassified speeches are excluded. The low-income group is included in descriptive figures and tables but **excluded from the inferential regressions** because its AI-positive sample is small.

### Reference sample counts

| Income group | All income-classified speeches | Speeches with AI arguments | Share |
|---|---:|---:|---:|
| Low | 99 | 9 | 9% |
| Lower-middle | 204 | 50 | 25% |
| Upper-middle | 208 | 36 | 17% |
| High | 244 | 77 | 32% |
| **Total** | **755** | **172** | **23%** |

The source corpus contains **767 speeches**. The income classification excludes **12 speeches**, leaving 755; 172 contain at least one retained AI argument. Upstream extraction retained **505 arguments** from 177 AI-positive speeches before income-group exclusions. The script itself reconstructs the sample from the files rather than relying on these reported totals.

---

## Analysis pipeline

```text
Verified arguments and four macroarguments      Complete speeches
                  │                                    │
                  └───────────────┬────────────────────┘
                                  │
                       Join historical income data
                                  │
                    Exclude unclassified delegations
                                  │
                  Build per-speech indicators
                    ├─ any AI argument?
                    ├─ argument count (attention)
                    ├─ distinct macroarguments (breadth)
                    ├─ presence of each macroargument
                    └─ share devoted to each macroargument
                                  │
                    ├─ descriptive summaries
                    ├─ clustered regression tests
                    ├─ Holm corrections
                    ├─ exploratory 3+ argument subset
                    ├─ delegation-level bootstrap intervals
                    └─ main figures and paper tables
```

### Measures

For each speech, the script computes:

- **AI presence (`ai`):** 1 if at least one verified AI argument occurs, otherwise 0.
- **Attention (`a`):** total number of AI arguments.
- **Attention diversity (`r`):** number of distinct macroarguments, ranging from 1 to 4 among speeches discussing AI.
- **Speech prevalence (`Y_M01`–`Y_M04`):** whether each macroargument appears at least once in a speech.
- **Relative attention (`w_M01`–`w_M04`):** the fraction of a speech's AI arguments assigned to each macroargument.

The four macroarguments are: **M01** development and economic opportunity; **M02** risks and threats; **M03** global and multilateral governance; and **M04** human-centred, ethical and inclusive AI. The R Markdown extracts their full display names from the upstream argument dataset.

**Why distinguish prevalence from relative attention?** Longer discussions have more opportunities to mention a macroargument at least once; relative attention captures how much of a speech's AI discussion is devoted to that macroargument.

### Statistical comparisons

The `test_means()` function fits linear regressions with **high income as the reference group**, estimating differences for lower-middle and upper-middle income. The tests use:

- **Delegation-clustered standard errors** via `sandwich::vcovCL(..., type = "HC1")`, allowing a delegation to contribute speeches from multiple years.
- **Joint two-degree-of-freedom Wald tests** for the equality of the three tested income-group means.
- **Holm corrections** across the four macroarguments, separately for speech prevalence, relative attention, and prevalence among longer speeches.
- A comparison of attention diversity controlling for **`log(a)`**, to assess diversity at equal attention.

The `a >= 3` subgroup compares speech prevalence among discussions containing at least three AI arguments. **This threshold was selected after examining the data**, so this analysis is exploratory; the Holm adjustment for the four themes does not correct for choosing the threshold.

The `bootstrap` chunk performs **1,000 resamples of delegations** to obtain 95% percentile intervals for descriptive group means in the figures, with `set.seed(2026)`. These intervals are separate from the clustered regression tests. The plot's speech jitter is seeded separately with `set.seed(1)`.

---

## Main results

These are the reference findings reported in the study and calculated by the supplied script:

| Question | Reference finding |
|---|---|
| How often is AI discussed? | 32% of high-income speeches contain an AI argument, compared with 25% of lower-middle and 17% of upper-middle speeches (joint `p = 0.004`). |
| How extensive is discussion when AI appears? | High-income AI-positive speeches average 3.82 arguments, against 1.90 and 2.19 (joint `p = 0.028`). |
| Is thematic breadth different at equal attention? | No statistically significant difference is detected (`p = 0.15`). |
| Which themes appear in speeches? | Governance and risk prevalence show suggestive differences after Holm correction (`p = 0.07` and `p = 0.06`, respectively). |
| Do themes receive different shares of attention? | No macroargument shows a significant difference in relative attention after correction (corrected `p >= 0.19`). |
| What happens in longer AI discussions? | Governance occurs in 2/13 lower-middle, 9/12 upper-middle, and 22/29 high-income speeches (15%, 75%, 76%; corrected `p < 0.001`). This subset result is exploratory. |

The analysis describes **patterns in speeches**, not causal effects of national income or evidence of actual policy implementation.

---

## Figures and tables

The `.Rmd` builds the following outputs **inside the rendered document**. It does not contain `ggsave()` commands or directly write separate final `.png` files.

| R Markdown chunk | Output |
|---|---|
| `table-s1` | Summary of speeches, AI prevalence, attention and breadth by income group. |
| `tests-attention` | Joint tests for AI presence, attention and breadth at equal attention. |
| `tests-macroarguments` | Tests of macroargument prevalence, relative attention and the 3+ argument subset, with Holm correction. |
| `shares` | Descriptive macroargument proportions and breadth by argument count. |
| `bootstrap` | 95% delegation-bootstrap intervals for group means. |
| `fig1` | **Figure 1:** AI attention and attention diversity at equal attention. |
| `fig2` | **Figure 2:** macroargument speech prevalence and relative attention. |
| `paper-table-1` | Main-paper comparison of theme prevalence among all AI speeches and speeches with 3+ arguments (Table 2 in the paper). |
| `governance-by-length` | Governance prevalence by argument-count category and additional tests for 1- and 2-argument speeches. |
| `paper-table-s1`, `paper-table-s2`, `paper-table-s3` | Appendix descriptive tables and regression results (Tables E1–E3 in the paper). |
| `paper-numbers` | A compact check of numbers quoted in the manuscript. |

The figures are designed for the paper and use consistent colors for the four income groups. The chart labels and confidence intervals are generated from the analysis, not typed into the graphics manually.

---

## Reproducing the results

### Software and packages

This component requires **R** and an R Markdown rendering setup. The `.Rmd` loads `readxl`, `dplyr`, `tidyr`, `ggplot2`, `scales`, `patchwork`, `knitr`, `sandwich` and `lmtest`, and also calls `jsonlite::fromJSON()`; `rmarkdown` is required to render it.

Install packages once from an R session:

```r
install.packages(c(
  "rmarkdown", "knitr", "readxl", "dplyr", "tidyr",
  "ggplot2", "scales", "patchwork", "sandwich", "lmtest", "jsonlite"
))
```

### Render the analysis

From the `income-patterns/` folder, after making the inputs available at the paths specified above:

```r
rmarkdown::render("section4_calculations_5.Rmd", output_format = "html_document")
```

This produces `section4_calculations_5.html` containing the calculations, tables and figures. The source also declares a PDF output format using XeLaTeX; producing PDF additionally requires a suitable LaTeX installation:

```r
rmarkdown::render("section4_calculations_5.Rmd", output_format = "pdf_document")
```

The script contains a consistency check using `stopifnot()` to compare argument counts with the matched speech sample. It does **not** provide a separate automated test suite or a pinned R package environment; therefore these commands should not be described as a fully environment-locked reproduction.

**If rendering fails:** check that the three input files exist, their columns and income labels match those expected by the code, and that your working directory is the `.Rmd` directory. In particular, the World Bank workbook must contain a `list` sheet.

---

## What belongs in this folder

| File | Role |
|---|---|
| `README.md` | This guide to the income-patterns analysis. |
| `section4_calculations_5.Rmd` | Source code for the complete analysis, statistical tests, tables and plots. |
| `CLASS_hist_2026_11_11.xlsx` | Year-specific income group input, if the data can be shared. |

The two upstream CSV files are **dependencies of the broader extraction/clustering repository**, not outputs generated by this R Markdown file. Keep their source paths documented rather than duplicating large files unnecessarily. Rendered HTML/PDF outputs can be shared as convenient viewing copies but are not substitutes for the source code and required data.

## Limitations

- **Conditional analysis:** attention, diversity, prevalence and relative attention are mostly analysed among speeches with at least one verified AI argument; the probability of mentioning AI is assessed over all income-classified speeches.
- **Small low-income sample:** only nine low-income speeches contain AI arguments, so they are not included in the joint income-group tests.
- **Selected longer-speech threshold:** the 3+ argument cutoff was chosen after data inspection; inference from this subgroup should be treated as exploratory.
- **Model-derived upstream inputs:** the results depend on the verified arguments and their macroargument assignments produced by the preceding LLM and clustering stages.
- **Observational scope:** income groups are descriptive categories; associations cannot establish the causes of diplomatic language or actual government policy.
- **Reproduction dependencies:** the current script uses hard-coded relative paths and does not pin R package versions. Its output can only be checked end-to-end when the referenced CSV files and historical classification workbook are available.
