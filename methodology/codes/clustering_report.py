"""Phase 04C outputs: figures, final datasets, stability report, technical report, 3D view, README_results.

Every function reads the Context and the Analysis produced by ffs/clustering.py and writes into ctx.out.
No number is typed by hand: counts, thresholds and ranges come from the data and clustering_config.yaml.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ffs.clustering import Analysis, Context, hennig, steinley

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
STEINLEY = [(.90, "excellent"), (.80, "good"), (.65, "moderate")]
HENNIG = [(.75, "valid"), (.60, "uncertain"), (.50, "dissolves")]


def _counts(a: Analysis) -> tuple[int, int]:
    return a.dup["rows"], a.df.speech_id.nunique()


# ---------------------------------------------------------------------------- figures
def figures(ctx: Context, a: Analysis):
    cfg, grid, k_main, main = ctx.cfg, a.grid, a.k_main, a.main
    kmax = cfg["k_max"]
    curves = [(grid, "no instruction (standard)", "C0")] + [
        (gv, f"instruction: {vn}", c) for (vn, (_, gv, _)), c in zip(a.variants.items(), ["C1", "C2"])]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for gr, lab, col in curves:
        ax[0].plot(gr.k, gr.ari_mean, "o-", ms=3, color=col, label=lab)
        ax[0].fill_between(gr.k, gr.ari_p10, gr.ari_p90, color=col, alpha=.12)
        ax[1].plot(gr.k, gr.normalised_stability, "o-", ms=3, color=col, label=lab)
    ax[0].plot(grid.k, grid.null_ari_mean, "--", color="grey", label="random data, same spread")
    for y, t in STEINLEY:
        ax[0].axhline(y, color="red", lw=.6, ls=":")
        ax[0].text(kmax + .3, y, t, fontsize=7, va="center", color="red")
    ax[0].set(title="Stability: ARI over speech resamples (band = 10th-90th pct)", xlabel="number of groups k", ylim=(0, 1))
    ax[1].set(title="Stability above random data (normalised)", xlabel="number of groups k", ylim=(0, 1))
    for x in ax:
        x.axvline(k_main, color="black", lw=.8, ls=":")
        x.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ctx.out / "figures" / "k_selection.png", dpi=150)
    plt.close(fig)

    # Jaccard (Hennig 2007): weakest group by k, every group by k (heatmap)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.3]})
    for gr, lab, col in curves:
        ax[0].plot(gr.k, gr.weakest_group_jaccard, "o-", ms=3, color=col, label=lab)
    for y, t in HENNIG:
        ax[0].axhline(y, color="red", lw=.6, ls=":")
        ax[0].text(kmax + .3, y, t, fontsize=7, va="center", color="red")
    ax[0].axvline(k_main, color="black", lw=.8, ls=":")
    ax[0].set(title="Stability of the weakest group (Jaccard)", xlabel="number of groups k", ylim=(0, 1))
    ax[0].legend(fontsize=7)
    jk = grid.attrs["jaccard_by_k"]
    ks = [k for k in sorted(jk) if k <= 20]
    H = np.full((len(ks), max(ks)), np.nan)
    for i, k in enumerate(ks):
        H[i, :k] = jk[k]
    im = ax[1].imshow(H, aspect="auto", cmap="RdYlGn", vmin=.3, vmax=1, origin="lower",
                      extent=(.5, max(ks) + .5, ks[0] - .5, ks[-1] + .5))
    ax[1].set(title="Jaccard of every group, sorted from most to least stable (standard)",
              xlabel="groups, ranked by stability", ylabel="number of groups k")
    ax[1].set_xticks(range(1, max(ks) + 1, 2))
    ax[1].set_yticks(ks[::2])
    fig.colorbar(im, ax=ax[1], label="mean Jaccard")
    fig.tight_layout()
    fig.savefig(ctx.out / "figures" / "jaccard_by_k.png", dpi=150)
    plt.close(fig)

    # k = 2..10 in detail: how ARI falls and how the Jaccard of each group evolves
    ctx.save(pd.DataFrame([{"k": k, "group_rank": i + 1, "jaccard_mean": round(float(v), 3)}
                           for k, arr in jk.items() for i, v in enumerate(arr)]), "jaccard_by_k.csv")
    g10 = grid[grid.k <= 10]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    ax[0].fill_between(g10.k, g10.ari_p10, g10.ari_p90, color="C0", alpha=.18, label="10th-90th percentile")
    ax[0].plot(g10.k, g10.ari_mean, "o-", color="C0", label="mean ARI (data)")
    ax[0].plot(g10.k, g10.null_ari_mean, "s--", color="grey", ms=4, label="mean ARI (random data)")
    for k, v in zip(g10.k, g10.ari_mean):
        ax[0].annotate(f"{v:.2f}", (k, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    for y, t in STEINLEY:
        ax[0].axhline(y, color="red", lw=.6, ls=":")
        ax[0].text(10.25, y, t, fontsize=7, va="center", color="red")
    ax[0].set(title="How agreement (ARI) falls as k grows", xlabel="number of groups k", ylim=(0, 1.02), xticks=range(2, 11))
    ax[0].legend(fontsize=7, loc="lower left")
    rng = np.random.default_rng(0)
    for k in range(2, 11):
        v = jk[k]
        ax[1].scatter(k + rng.uniform(-.12, .12, len(v)), v, s=22, alpha=.75,
                      c=["C2" if x >= .75 else "C1" if x >= .5 else "C3" for x in v], edgecolors="none")
    ax[1].plot(range(2, 11), [jk[k].min() for k in range(2, 11)], "-", color="C3", lw=1, label="weakest group")
    ax[1].plot(range(2, 11), [jk[k].mean() for k in range(2, 11)], "-", color="black", lw=1, label="average over groups")
    for y, t in HENNIG:
        ax[1].axhline(y, color="red", lw=.6, ls=":")
        ax[1].text(10.25, y, t, fontsize=7, va="center", color="red")
    ax[1].set(title="Jaccard of every group at each k (one dot per group)", xlabel="number of groups k",
              ylim=(0, 1.02), xticks=range(2, 11))
    ax[1].legend(fontsize=7, loc="lower left")
    for x in ax:
        x.axvline(k_main, color="black", lw=.8, ls=":")
    fig.tight_layout()
    fig.savefig(ctx.out / "figures" / "stability_k2_10.png", dpi=150)
    plt.close(fig)

    J = a.stab[main]["jaccard_all"]
    order = sorted(a.jacs[main])
    g_to_c = {g: c for c, g in a.c_to_g.items()}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.boxplot([J[:, g_to_c[g]] for g in order], tick_labels=[f"{g}. {a.names[main][g]}"[:38] for g in order], vert=False)
    for y, _ in HENNIG:
        ax.axvline(y, color="red", lw=.6, ls=":")
    ax.set(title=f"Jaccard of each group over {cfg['bootstrap_reps']} speech resamples (k = {k_main})", xlim=(0, 1))
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(ctx.out / "figures" / "jaccard_groups.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    t = a.tab[a.tab.level == main].pivot(index="year", columns="group", values="speech_prevalence")
    for g in t.columns:
        ax.plot(t.index, t[g], "o-", label=f"{g}. {a.names[main][g]}"[:60])
    ax.set(title="Share of speeches with at least one argument in the group", xlabel="year", ylim=(0, 1), xticks=t.index)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ctx.out / "figures" / "prevalence_by_year.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------- final datasets
def final_datasets(ctx: Context, a: Analysis):
    """One CSV per exported k, in the same form as the input (same rows, columns, order and full texts) plus
    `macroargument` ("M01: name") right after `topic`; and stability_report.txt with ARI and Jaccard."""
    cfg, out = ctx.cfg, ctx.out / "final"
    out.mkdir(exist_ok=True)
    src = pd.read_csv(ctx.source)
    rows, speeches = _counts(a)
    files = ", ".join(f"topics_final_macroarguments_k{k}.csv" for k in a.levels.values())
    W = 100
    T = ["MACROARGUMENTS OF AI ARGUMENTS: STABILITY REPORT", "=" * W, "",
         f"Clustering: {ctx.run} (phase 04C of the speech-analysis pipeline; see clustering_manifest.json)",
         "Source: topics_final.csv, final output (after human adjudication) of the speech-analysis pipeline:",
         f"        {rows} validated AI arguments in {speeches} UN General Assembly speeches. All rows kept.",
         f"Method: the label of each argument is turned into a sentence embedding ({cfg['model']}, local,",
         f"        no instruction), reduced to {cfg['pca_dims']} dimensions (PCA) and grouped with k-means",
         f"        ({cfg['kmeans_n_init']} restarts, fixed seed).",
         f"Files:  {files}:",
         "        same columns as topics_final.csv plus `macroargument` (code and name, e.g. 'M01: ...') right after",
         "        `topic`. Codes are ordered by group size within each k: the same code does not mean the same",
         "        theme at different k.", "",
         "HOW STABILITY IS MEASURED",
         "-" * W,
         f"Each of {cfg['bootstrap_reps']} replicates draws {cfg['bootstrap_fraction']:.0%} of the {speeches} speeches "
         "(all their arguments together), refits",
         "k-means and compares it with the partition on all data.",
         "ARI     = agreement of the whole partition with each refit (1 = identical, 0 = chance).",
         "          Steinley (2004): >= 0.90 excellent, >= 0.80 good, >= 0.65 moderate, < 0.65 poor.",
         "Jaccard = for each group, its best overlap with a group of each refit.",
         "          Hennig (2007): >= 0.75 valid, 0.60-0.75 pattern but uncertain, < 0.50 the group dissolves.",
         "Reported: mean and 10th-90th percentile over the replicates.", "",
         f"Choice of k: mean ARI >= {cfg['min_stability']:.2f}, 10th-percentile ARI >= {cfg['min_stability_p10']:.2f}, "
         f"every group Jaccard >= {cfg['min_group_jaccard']:.2f},",
         f"smallest group >= {cfg['min_cluster_share']:.0%}; among admissible k, the most stable above random data. "
         "These criteria were defined",
         f"during the exploratory analysis and then applied unchanged; every k from {cfg['k_min']} to {cfg['k_max']} "
         "is reported in report.md.",
         f"The rule picks k = {a.k_main}. k = " + ", ".join(str(k) for k in a.levels.values() if k != a.k_main)
         + " are exported as more detailed, exploratory levels.", ""]
    for lv, k in a.levels.items():
        names = {g: a.cbs[lv].get(g, {}).get("name", "UNNAMED") for g in a.jacs[lv]}
        lab = a.df[f"group_{lv}"].map(lambda g: f"M{int(g):02d}: {names[int(g)]}")
        data = src.copy()
        data.insert(data.columns.get_loc("topic") + 1, "macroargument", lab.to_numpy())
        data.to_csv(out / f"topics_final_macroarguments_k{k}.csv", index=False)
        s, pr = a.stab[lv], a.prof[a.prof.level == lv].set_index("group")
        T += [f"k = {k}" + ("  (chosen by the rule)" if k == a.k_main else "  (exploratory)"), "=" * W,
              f"Partition ARI: {s['ari_mean']:.2f}  (10th-90th percentile {s['ari_p10']:.2f}-{s['ari_p90']:.2f})  -> {steinley(s['ari_mean'])}", "",
              f"{'code':<5} {'Jaccard':>7} {'10th-90th':>11}  {'stability':<10} {'args':>5} {'speeches':>8} {'countries':>9}  name",
              "-" * W]
        for g in sorted(a.jacs[lv]):
            jm, j10, j90 = a.jacs[lv][g]
            T.append(f"M{g:02d}  {jm:>7.2f} {j10:>5.2f}-{j90:<5.2f}  {hennig(jm):<10} {int(pr.loc[g, 'rows']):>5} "
                     f"{int(pr.loc[g, 'speeches']):>8} {int(pr.loc[g, 'countries']):>9}  {names[g]}")
        T += ["", "Definitions:"]
        for g in sorted(a.jacs[lv]):
            T.append(f"  M{g:02d}  {names[g]}")
            T.append(f"        {a.cbs[lv].get(g, {}).get('definition', '')}")
        T.append("")
    (out / "stability_report.txt").write_text("\n".join(T) + "\n")
    print(f"   final datasets: {sorted(f.name for f in out.iterdir())}")


# ---------------------------------------------------------------------------- technical report
def technical_report(ctx: Context, a: Analysis):
    cfg, dup, main, levels, stab = ctx.cfg, a.dup, a.main, a.levels, a.stab
    rows, speeches = _counts(a)
    L = [f"# Macroarguments with sentence embeddings + k-means: run `{ctx.run}`", "",
         "## Method", "",
         f"* **Input**: `topics_final.csv` (after human adjudication): {rows} validated arguments in {speeches} speeches. All kept.",
         "* **Text**: the argument label (at most 10 words). Control: label + claim sentences.",
         f"* **Embedding**: `{cfg['model']}` (local), label alone with **no instruction** (standard). "
         "Compared variants with an instruction: "
         + "; ".join(f"{n}: \"{t.splitlines()[0][10:]}\"" for n, t in cfg["instruction_variants"].items())
         + ". Vectors are normalised (cosine geometry).",
         f"* **k-means**: PCA to {cfg['pca_dims']} dimensions, n_init={cfg['kmeans_n_init']}, fixed seed.",
         f"* **Stability**: each replicate draws {cfg['bootstrap_fraction']:.0%} of the {speeches} speeches (all their arguments "
         "together, since arguments of one speech are not independent), refits k-means and compares it with the full "
         "partition: ARI (mean, 10th-90th percentile) and, per group, the Jaccard overlap (Hennig 2007). The same procedure "
         "on random data with the same spread gives the null; normalised stability = (ARI - null) / (1 - null).",
         "* **ARI bands** (Steinley 2004): >= 0.90 excellent, >= 0.80 good, >= 0.65 moderate, < 0.65 poor. "
         "**Group Jaccard** (Hennig 2007): >= 0.75 valid, 0.60-0.75 pattern but uncertain, < 0.50 dissolves.",
         f"* **Number of groups**: k = {cfg['k_min']}..{cfg['k_max']}. {cfg['selection_rule']}", "",
         "## Duplicate structure", "",
         f"* {dup['rows_sharing_claim_sentences']} rows share their claim sentences with another row of the same speech "
         f"({dup['evidence_units']} distinct claim-sentence units); {dup['identical_labels_same_speech']} have a label identical to another row of the same speech.",
         f"* {dup['rows_in_near_duplicate_groups']} rows fall in {dup['near_duplicate_groups']} groups of near-identical labels "
         f"within one speech (cosine >= {cfg['near_duplicate_cosine']}).",
         "* All are kept: the pipeline validated each as a distinct argument. Their effect is tested in the controls.", "",
         "## Choice of k (standard: label, no instruction)", "", a.grid.to_markdown(index=False), "",
         *sum([[f"### Same curve, instruction: {vn} (rule picks k = {kv})", "", gv.to_markdown(index=False), ""]
               for vn, (_, gv, kv) in a.variants.items()], []),
         f"The rule picks **k = {levels[main]}** (ARI {stab[main]['ari_mean']:.2f}, 10th-90th pct "
         f"{stab[main]['ari_p10']:.2f}-{stab[main]['ari_p90']:.2f}, {steinley(stab[main]['ari_mean'])}). Also exported, as exploratory levels: "
         + ", ".join(f"k = {levels[lv]} (ARI {stab[lv]['ari_mean']:.2f}, {steinley(stab[lv]['ari_mean'])})" for lv in levels if lv != main) + ".", "",
         "Final datasets (same columns as `topics_final.csv` plus `macroargument` after `topic`), "
         "`stability_report.txt`, `macroarguments_3d.html` and `README_results.md` are in `final/`.", "",
         "![k](figures/k_selection.png)", "",
         "## Group stability (Jaccard)", "",
         "Hennig (2007): >= 0.75 valid, 0.60-0.75 pattern but uncertain, < 0.50 the group dissolves.", "",
         "![k 2-10](figures/stability_k2_10.png)", "", "![jaccard by k](figures/jaccard_by_k.png)", "", "![jaccard groups](figures/jaccard_groups.png)", "",
         "## Groups", ""]
    for lv in levels:
        L += [f"### Level `{lv}` (k = {levels[lv]})", ""]
        for r in a.prof[a.prof.level == lv].itertuples():
            L += [f"**{r.group}. {r.name}** ({r.name_status}): {r.rows} rows, {r.speeches} speeches, {r.countries} countries; "
                  f"max {r.max_rows_one_speech} rows from one speech; {r.share_rows_in_near_duplicate_groups:.0%} rows in near-duplicate groups; "
                  f"{r.borderline_rows} borderline; group stability Jaccard {r.group_jaccard_mean:.2f} "
                  f"[{r.group_jaccard_p10:.2f}-{r.group_jaccard_p90:.2f}] ({r.group_stability}).  ",
                  f"Words: {r.distinctive_words}.  ", f"Central: {r.central_labels}.  ", f"Boundary: {r.boundary_labels}.", ""]
    L += ["## Controls", "", f"ARI with the k = {levels[main]} partition at the same k (1 = identical, 0 = chance); "
          "`k_chosen_by_same_rule` = the k the same selection rule picks under that variant.", "",
          a.ctrl.to_markdown(index=False), "",
          "## Speech prevalence by year (main level)", "",
          a.tab[a.tab.level == main].pivot(index="year", columns="macroargument", values="speech_prevalence").to_markdown(), "",
          "![prevalence](figures/prevalence_by_year.png)", "",
          "## Verification", "", pd.DataFrame(ctx.checks, columns=["check", "passed", "detail"]).to_markdown(index=False)]
    (ctx.out / "report.md").write_text("\n".join(L))


# ---------------------------------------------------------------------------- 3D view
def view_3d(ctx: Context, a: Analysis):
    """Interactive 3D view: PCA (3 components) of the k-means space, for display only; existing labels."""
    import plotly.graph_objects as go
    df, levels = a.df, a.levels
    pca = PCA(3, random_state=0).fit(a.Z)
    P = pca.transform(a.Z)
    var = pca.explained_variance_ratio_.sum()
    fig = go.Figure()
    owner = []
    ks = list(levels.values())
    for lv, k in levels.items():
        names = {g: a.cbs[lv].get(g, {}).get("name", "UNNAMED") for g in sorted(df[f"group_{lv}"].unique())}
        g = df[f"group_{lv}"].to_numpy()
        for i in sorted(names):
            m = g == i
            code = f"M{i:02d}: {names[i]}"
            fig.add_trace(go.Scatter3d(
                x=P[m, 0], y=P[m, 1], z=P[m, 2], mode="markers", name=f"{code} ({int(m.sum())})",
                marker=dict(size=4, color=PALETTE[(i - 1) % len(PALETTE)], opacity=0.85, line=dict(width=0)),
                customdata=np.stack([df.loc[m, "topic"], np.full(m.sum(), code), df.loc[m, "speech_id"],
                                     df.loc[m, "country_code"], df.loc[m, "year"].astype(str)], axis=1),
                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>"
                              "%{customdata[2]} · %{customdata[3]} · %{customdata[4]}<extra></extra>",
                visible=(k == ks[0])))
            owner.append(k)

    def title(lv, k):
        s = a.stab[lv]
        tag = "chosen by the stability rule" if k == a.k_main else "exploratory level"
        return (f"Macroarguments of AI arguments: k = {k} ({tag})"
                f"<br><sup>Partition ARI {s['ari_mean']:.2f} (10th-90th pct {s['ari_p10']:.2f}-{s['ari_p90']:.2f}). "
                f"Axes: PCA of the {ctx.cfg['pca_dims']}-D space used by k-means ({var:.0%} of its variance), for display only; "
                "clusters were not computed on these coordinates.</sup>")

    first = list(levels)[0]
    fig.update_layout(
        title=dict(text=title(first, levels[first]), x=0.01, y=0.985, yref="container", yanchor="top", font=dict(size=17)),
        updatemenus=[dict(
            type="buttons", direction="right", x=0.01, y=1.0, xanchor="left", yanchor="bottom", pad=dict(t=4, b=4),
            buttons=[dict(label=f"k = {k}", method="update",
                          args=[{"visible": [o == k for o in owner]}, {"title.text": title(lv, k)}])
                     for lv, k in levels.items()])],
        legend=dict(title=dict(text="Cluster (click to hide/show, double-click to isolate)"), itemsizing="constant",
                    x=1.0, xanchor="right", y=0.98, bgcolor="rgba(255,255,255,0.85)", font=dict(size=11)),
        scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3", aspectmode="cube"),
        margin=dict(l=0, r=0, t=135, b=0), height=840, template="plotly_white",
        font=dict(family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"))
    html = fig.to_html(include_plotlyjs=True, full_html=True, div_id="macroarguments-3d",
                       config={"displaylogo": False, "responsive": True}, default_width="100%")
    (ctx.out / "final" / "macroarguments_3d.html").write_text(html, encoding="utf-8")
    print(f"   3D view: {var:.0%} of the clustering space's variance in the 3 displayed components")


# ---------------------------------------------------------------------------- README_results
def readme_results(ctx: Context, a: Analysis):
    """Every number of the delivery README, generated from this run (no hand-typed figures)."""
    rows, speeches = _counts(a)
    L = [f"# Results of {ctx.run}", "",
         "Generated by phase 04C of the speech-analysis pipeline. Do not edit: re-run the phase instead.", "",
         f"Input: {rows} validated AI arguments in {speeches} speeches; all rows kept.", "",
         "## Stability by number of groups (k = 2..10)", "",
         "| k | ARI mean | ARI 10th-90th pct | Rating | Random data | Weakest group Jaccard |",
         "|---|---|---|---|---|---|"]
    for r in a.grid[a.grid.k <= 10].itertuples():
        L.append(f"| {r.k}{' (chosen)' if r.k == a.k_main else ''} | {r.ari_mean:.2f} | {r.ari_p10:.2f}-{r.ari_p90:.2f} "
                 f"| {r.steinley} | {r.null_ari_mean:.2f} | {r.weakest_group_jaccard:.2f} |")
    L += ["", "Grid values use the grid replicates; the exported levels below use the full number of replicates.", ""]
    for lv, k in a.levels.items():
        s = a.stab[lv]
        L += [f"## k = {k}" + (" (chosen by the rule)" if k == a.k_main else " (exploratory)"), "",
              f"Partition ARI {s['ari_mean']:.2f} (10th-90th pct {s['ari_p10']:.2f}-{s['ari_p90']:.2f}): {steinley(s['ari_mean'])}.", "",
              "| Code | Macroargument | Arguments | Speeches | Countries | Jaccard (10th-90th) | Stability |",
              "|---|---|---|---|---|---|---|"]
        for r in a.prof[a.prof.level == lv].itertuples():
            L.append(f"| M{r.group:02d} | {a.cbs[lv].get(r.group, {}).get('name', 'UNNAMED')} | {r.rows} | {r.speeches} | "
                     f"{r.countries} | {r.group_jaccard_mean:.2f} ({r.group_jaccard_p10:.2f}-{r.group_jaccard_p90:.2f}) | {r.group_stability} |")
        L.append("")
    L += ["## Controls", "", "ARI with the chosen partition (1 = identical, 0 = chance) and the k the same rule picks.", "",
          "| Family | Variant | ARI | k picked |", "|---|---|---|---|"]
    for r in a.ctrl.itertuples():
        kp = "" if pd.isna(r.k_chosen_by_same_rule) else int(r.k_chosen_by_same_rule)
        L.append(f"| {r.family} | {r.variant} | {r.ari_with_main:.2f} | {kp} |")
    L += ["", "## Verification", "", "| Check | Passed | Detail |", "|---|---|---|"]
    L += [f"| {c} | {p} | {d} |" for c, p, d in ctx.checks]
    (ctx.out / "final" / "README_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
