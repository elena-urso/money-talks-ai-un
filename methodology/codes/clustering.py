"""Phase 04C: macroarguments of the validated AI arguments (sentence embeddings + k-means).

Input : <validation>/verification/<tag>/topics_final.csv, the dataset written by the human verification of phase
        04V (never modified), accepted only if its run_summary.json is complete and lists the same sha256.
Method: each argument label -> sentence embedding (local model, cached and offline by default: ffs/embedding.py)
        -> PCA to 20 dimensions, normalised -> standard k-means (each row keeps its k-means label).
        k is chosen by stability over speech resamples (ARI, per-group Jaccard) against random data; controls
        test duplicates, text, embedding model, instruction and technical choices.
Names : groups get names only from the versioned human decision file adjudication/macroarguments.yaml, applied
        where each group's fingerprint (hash of its member rows) matches.
Output: <validation>/verification/<tag>/clustering_<id>/, write-once. The id is a digest of the input, the
        code (this file, ffs/clustering_report.py, ffs/embedding.py), clustering_config.yaml,
        requirements-clustering.txt, the names file and the embedding matrices. clustering_manifest.json lists
        the sha256 of every output; provenance/ records the Git commit, the package versions and the embedding
        server of each execution. Tables, reports, figures and the 3D view are written by ffs/clustering_report.py.

All state of one execution lives in a Context passed explicitly; the method functions below are pure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import silhouette_score

from ffs.core import digest, read_json, sha256_file, write_json, write_once
from ffs.embedding import EmbeddingCache, matrix_digest, server_models

ROOT = Path(__file__).resolve().parents[1]
CODE_FILES = ["ffs/clustering.py", "ffs/clustering_report.py", "ffs/embedding.py"]
PACKAGES = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "plotly", "PyYAML", "requests", "tabulate"]
MARKER = re.compile(r"\[[A-Za-z]\d+-\d+#\d+\]")


# ---------------------------------------------------------------------------- execution context
@dataclass
class Context:
    """Everything one execution of 04C depends on or produces, passed explicitly to the steps."""
    cfg: dict
    source: Path
    source_sha256: str
    names: dict | None
    cache: EmbeddingCache
    run: str = ""
    out: Path = Path()
    checks: list = field(default_factory=list)
    memo: dict = field(default_factory=dict)

    @property
    def control_ks(self) -> list[int]:
        return list(range(self.cfg["k_min"], self.cfg["control_k_max"] + 1))

    def embed(self, texts_: list[str], model: str) -> np.ndarray:
        key = (model, tuple(texts_))
        if key not in self.memo:
            self.memo[key] = self.cache.embed(list(texts_), model)
        return self.memo[key]

    def check(self, name: str, ok, detail: str = ""):
        self.checks.append((name, bool(ok), detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")

    def save(self, df: pd.DataFrame, name: str):
        df.to_csv(self.out / name, index=False)


@dataclass
class Analysis:
    """Results of analyse(), handed to the report writers."""
    df: pd.DataFrame
    Z: np.ndarray
    grid: pd.DataFrame
    variants: dict
    k_main: int
    main: str
    levels: dict
    stab: dict
    jacs: dict
    c_to_g: dict
    ctrl: pd.DataFrame
    prof: pd.DataFrame
    cbs: dict
    names: dict
    tab: pd.DataFrame
    dup: dict


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["k_candidates"] = list(range(cfg["k_min"], cfg["k_max"] + 1))
    return cfg


# ---------------------------------------------------------------------------- 1. source and duplicates
def strip(t):
    return re.sub(r"\s+", " ", MARKER.sub("", str(t))).strip()


def load_source(path: Path, expected_sha256: str) -> pd.DataFrame:
    if sha256_file(path) != expected_sha256:
        raise SystemExit(f"{path} changed while reading it")
    df = pd.read_csv(path)
    df.insert(0, "source_row_number", np.arange(1, len(df) + 1))
    df["extraction_pass"] = df["topic_id"].str.extract(r"S\d+-([DBR])", expand=False)
    df["claim_clean"] = df["claim_text"].map(strip)
    key = df["speech_id"] + "|" + df["claim_sentence_ids"].map(lambda s: ";".join(sorted(str(s).split(";"))))
    codes = {k: f"U{i:03d}" for i, k in enumerate(dict.fromkeys(key), start=1)}
    df["evidence_unit_id"] = key.map(codes)                     # same speech + same claim sentences
    df["rows_in_unit"] = df.groupby("evidence_unit_id")["evidence_unit_id"].transform("size")
    df["unit_representative"] = ~key.duplicated()
    return df


def near_duplicate_groups(df: pd.DataFrame, X: np.ndarray, threshold: float) -> pd.Series:
    """Union of rows of the same speech whose label embeddings have cosine >= threshold."""
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for _, idx in df.groupby("speech_id").indices.items():
        S = X[idx] @ X[idx].T
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if S[a, b] >= threshold:
                    parent[find(idx[a])] = find(idx[b])
    roots = [find(i) for i in range(len(df))]
    names = {r: f"N{j:03d}" for j, r in enumerate(dict.fromkeys(roots), start=1)}
    return pd.Series([names[r] for r in roots], index=df.index)


# ---------------------------------------------------------------------------- 2. representation
def texts(df, kind, instruction=None, prefix=""):
    body = {"label": df["topic"].str.strip(),
            "label+claim": df["topic"].str.strip() + ". " + df["claim_clean"]}[kind]
    head = instruction if instruction else prefix
    return [head + t for t in body]


def reduce(X, dims, seed, fit_rows=None):
    pca = PCA(dims, random_state=seed).fit(X if fit_rows is None else X[fit_rows])
    Z = pca.transform(X)
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


# ---------------------------------------------------------------------------- 3. k-means and stability
def kmeans(Z, k, cfg, seed=None, w=None, n_init=None):
    return KMeans(k, n_init=n_init or cfg["kmeans_n_init"],
                  random_state=cfg["seed"] if seed is None else seed).fit(Z, sample_weight=w)


def align(ref, other, k):
    M = np.zeros((k, k))
    np.add.at(M, (ref, other), 1)
    r, c = linear_sum_assignment(-M)
    m = dict(zip(c, r))
    return np.array([m.get(x, -1) for x in other])


def steinley(a):
    """ARI agreement bands (Steinley 2004)."""
    return "excellent" if a >= .90 else "good" if a >= .80 else "moderate" if a >= .65 else "poor"


def hennig(j):
    """Group stability bands (Hennig 2007)."""
    return "valid" if j >= .75 else "uncertain" if j >= .6 else "dissolves"


def replicate_rows(rng, groups, speeches, pool, fraction):
    """Rows of one replicate: a random share of the SPEECHES, each with all its (fitting) rows."""
    keep = rng.choice(speeches, int(round(fraction * len(speeches))), replace=False)
    return np.where(np.isin(groups, keep) & pool)[0]


def bootstrap(Z, k, ref_model, reps, groups, fraction, w=None, fit_rows=None, seed=2024):
    """Stability by resampling speeches. Each replicate refits k-means on the rows of the drawn speeches and
    predicts every row. Returns the ARI with the reference partition (mean, 10th and 90th percentile), the
    per-group Jaccard (Hennig 2007: best overlap of each reference group with a replicate group) and, for
    each row, the share of replicates that keep it in its reference group."""
    rng = np.random.default_rng(seed)
    n = len(Z)
    pool = np.ones(n, bool) if fit_rows is None else fit_rows.astype(bool)
    speeches = np.unique(groups)
    ref = ref_model.predict(Z)
    aris, jac, agree = [], np.zeros((reps, k)), np.zeros(n)
    for b in range(reps):
        idx = replicate_rows(rng, groups, speeches, pool, fraction)
        m = KMeans(k, n_init=10, random_state=b).fit(Z[idx], sample_weight=None if w is None else w[idx])
        pred = m.predict(Z)
        aris.append(ari(ref[pool], pred[pool]))
        M = np.zeros((k, k))
        np.add.at(M, (ref[pool], pred[pool]), 1)
        union = M.sum(axis=1)[:, None] + M.sum(axis=0)[None, :] - M
        jac[b] = np.max(np.divide(M, union, out=np.zeros_like(M), where=union > 0), axis=1)
        agree += align(ref, pred, k) == ref
    aris = np.array(aris)
    return {"ari_mean": float(aris.mean()), "ari_p10": float(np.percentile(aris, 10)), "ari_p90": float(np.percentile(aris, 90)),
            "jaccard_mean": jac.mean(axis=0), "jaccard_p10": np.percentile(jac, 10, axis=0),
            "jaccard_p90": np.percentile(jac, 90, axis=0), "jaccard_all": jac, "agree": agree / reps}


def null_like(Z):
    """Random data with the same mean and spread per dimension and no structure."""
    rng = np.random.default_rng(7)
    N = rng.normal(size=Z.shape) * Z.std(0) + Z.mean(0)
    return N / np.linalg.norm(N, axis=1, keepdims=True)


def grid_k(Z, reps, cfg, groups, w=None, fit_rows=None, null_reps=20, ks=None):
    """Stability curve over k. Admissible k: mean ARI >= min_stability, 10th percentile >= min_stability_p10,
    every group Jaccard >= min_group_jaccard, smallest group >= min_cluster_share. Chosen: highest
    null-normalised stability; ties (2 decimals) go to the larger k."""
    rows, jac_by_k = [], {}
    frac = cfg["bootstrap_fraction"]
    Zf = Z if fit_rows is None else Z[fit_rows]
    wf = w if (w is None or fit_rows is None) else w[fit_rows]
    N = null_like(Z)
    Nf = N if fit_rows is None else N[fit_rows]
    for k in ks or cfg["k_candidates"]:
        m = kmeans(Zf, k, cfg, w=wf, n_init=20)
        s = bootstrap(Z, k, m, reps, groups, frac, w=w, fit_rows=fit_rows)
        sn = bootstrap(N, k, kmeans(Nf, k, cfg, n_init=20), null_reps, groups, frac, fit_rows=fit_rows)
        lab = m.predict(Zf)
        sizes = np.bincount(lab, minlength=k)
        norm = (s["ari_mean"] - sn["ari_mean"]) / (1 - sn["ari_mean"])
        jac_by_k[k] = np.sort(s["jaccard_mean"])[::-1]
        rows.append({"k": k, "ari_mean": round(s["ari_mean"], 3), "ari_p10": round(s["ari_p10"], 3),
                     "ari_p90": round(s["ari_p90"], 3), "steinley": steinley(s["ari_mean"]),
                     "null_ari_mean": round(sn["ari_mean"], 3), "normalised_stability": round(norm, 3),
                     "weakest_group_jaccard": round(float(s["jaccard_mean"].min()), 3),
                     "silhouette": round(silhouette_score(Zf, lab, metric="cosine"), 3),
                     "smallest_group": int(sizes.min()), "sizes": ";".join(map(str, sorted(sizes, reverse=True)))})
    g = pd.DataFrame(rows)
    g["admissible"] = ((g.ari_mean >= cfg["min_stability"]) & (g.ari_p10 >= cfg["min_stability_p10"])
                       & (g.weakest_group_jaccard >= cfg["min_group_jaccard"])
                       & (g.smallest_group >= cfg["min_cluster_share"] * len(Zf)))
    adm = g[g.admissible].assign(_n=lambda d: d.normalised_stability.round(2))
    k_main = int(adm.sort_values(["_n", "k"], ascending=False).iloc[0]["k"]) if len(adm) else None
    g.attrs["jaccard_by_k"] = jac_by_k
    return g, k_main


# ---------------------------------------------------------------------------- 4. partitions and names
def ordered_labels(model, Z):
    """Standard k-means assignment: each row keeps the label k-means gave it (nearest centre in Euclidean
    distance, the same metric k-means minimises). Groups are renumbered by size only. The second-nearest
    centre and the margin (distance to second centre minus distance to own centre) use the same distance."""
    lab = model.predict(Z)
    if not np.array_equal(lab, model.labels_) and len(lab) == len(model.labels_):
        raise SystemExit("k-means labels and nearest-centre assignment disagree")
    order = np.argsort(-np.bincount(lab, minlength=model.n_clusters), kind="stable")
    remap = {old: new for new, old in enumerate(order)}
    D = np.sqrt(((Z[:, None, :] - model.cluster_centers_[None]) ** 2).sum(-1))
    rank = np.argsort(D, axis=1)
    if not np.array_equal(rank[:, 0], lab):
        raise SystemExit("own label is not the nearest centre")
    first = np.array([remap[x] for x in lab])
    second = np.array([remap[x] for x in rank[:, 1]])
    margin = D[np.arange(len(D)), rank[:, 1]] - D[np.arange(len(D)), rank[:, 0]]
    return first + 1, second + 1, margin, remap


def fingerprint(df, col):
    return {int(g): hashlib.sha256(";".join(sorted(sub["source_row_number"].astype(str))).encode()).hexdigest()[:12]
            for g, sub in df.groupby(col)}


def codebook_names(names: dict | None, fp: dict, level: str) -> dict:
    """Names of the groups of one level, applied only where the group's fingerprint matches the decision file."""
    cb = names or {}
    return {int(e["group"]): e for e in cb.get(level, []) if fp.get(int(e["group"])) == e["fingerprint"]}


def distinctive_words(df, col, n=12):
    cv = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]+\b")
    M = cv.fit_transform(df["topic"] + " " + df["claim_clean"])
    vocab = np.array(cv.get_feature_names_out())
    groups = sorted(df[col].unique())
    C = np.vstack([np.asarray(M[(df[col] == g).to_numpy()].sum(axis=0)).ravel() for g in groups])
    tf = C / C.sum(axis=1, keepdims=True)
    idf = np.log(1 + C.sum(axis=1).mean() / np.maximum(C.sum(axis=0), 1))
    drop = {"ai", "artificial", "intelligence", "artificial intelligence"}
    return {g: ", ".join([w for w in vocab[np.argsort(-(tf[i] * idf))] if w not in drop][:n]) for i, g in enumerate(groups)}


def profiles(df, Z, level, jac):
    col = f"group_{level}"
    words = distinctive_words(df, col)
    rows = []
    for g in sorted(df[col].unique()):
        mask = (df[col] == g).to_numpy()
        sub = df[mask]
        idx = np.where(mask)[0]
        cen = Z[idx].mean(axis=0)
        central = idx[np.argsort(-(Z[idx] @ cen))[:6]]
        boundary = sub.nsmallest(4, f"margin_{level}")
        per_speech = sub.groupby("speech_id").size()
        rows.append({
            "level": level, "group": g, "rows": len(sub), "speeches": sub["speech_id"].nunique(),
            "countries": sub["country_code"].nunique(),
            "rows_per_speech": round(len(sub) / sub["speech_id"].nunique(), 2),
            "max_rows_one_speech": int(per_speech.max()),
            "share_rows_in_shared_claim_units": round(float((sub["rows_in_unit"] > 1).mean()), 3),
            "share_rows_in_near_duplicate_groups": round(float((sub["near_dup_size"] > 1).mean()), 3),
            "borderline_rows": int(sub[f"borderline_{level}"].sum()),
            "group_jaccard_mean": round(jac[g][0], 3), "group_jaccard_p10": round(jac[g][1], 3),
            "group_jaccard_p90": round(jac[g][2], 3), "group_stability": hennig(jac[g][0]),
            "distinctive_words": words[g],
            "central_labels": " | ".join(df["topic"].iloc[central]),
            "boundary_labels": " | ".join(boundary["topic"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- 5. the analysis
def analyse(ctx: Context) -> tuple[Analysis, dict]:
    """All computations of phase 04C; tables go to ctx.out, then the report writers add the rest."""
    from ffs import clustering_report as report
    cfg = ctx.cfg
    (ctx.out / "figures").mkdir(parents=True, exist_ok=True)
    print(f"04C {ctx.run}")
    df = load_source(ctx.source, ctx.source_sha256)
    groups = df["speech_id"].to_numpy()
    X = ctx.embed(texts(df, "label", cfg["instruction_main"]), cfg["model"])
    df["near_dup_group"] = near_duplicate_groups(df, X, cfg["near_duplicate_cosine"])
    df["near_dup_size"] = df.groupby("near_dup_group")["near_dup_group"].transform("size")
    Z = reduce(X, cfg["pca_dims"], cfg["seed"])
    dup = {"rows": len(df), "evidence_units": int(df["unit_representative"].sum()),
           "rows_sharing_claim_sentences": int((df["rows_in_unit"] > 1).sum()),
           "identical_labels_same_speech": int(df.duplicated(["speech_id", "topic"]).sum()),
           "near_duplicate_groups": int((df.groupby("near_dup_group").size() > 1).sum()),
           "rows_in_near_duplicate_groups": int((df["near_dup_size"] > 1).sum())}
    print("1. duplicate structure", dup)

    print(f"2. number of groups (k = {cfg['k_min']}..{cfg['k_max']}), resampling speeches")
    grid, k_main = grid_k(Z, cfg["bootstrap_reps_grid"], cfg, groups)
    variants = {}
    for vname, instr in cfg["instruction_variants"].items():
        Zv = reduce(ctx.embed(texts(df, "label", instr), cfg["model"]), cfg["pca_dims"], cfg["seed"])
        gv, kv = grid_k(Zv, cfg["bootstrap_reps_grid"], cfg, groups)
        ctx.save(gv, f"k_selection_instruction_{vname.split()[0].replace('-', '_')}.csv")
        variants[vname] = (Zv, gv, kv)
        print(f"   instruction '{vname}': rule picks k = {kv}")
    if k_main is None:
        ctx.save(grid, "k_selection.csv")
        raise SystemExit("no admissible k: the data do not support a stable partition")
    out_ks = cfg["output_levels"]
    if k_main not in out_ks:
        raise SystemExit(f"the rule picks k = {k_main}, which is not among output_levels {out_ks}")
    main = f"k{k_main}"
    grid["selected"] = np.where(grid.k == k_main, "chosen by the rule", np.where(grid.k.isin(out_ks), "exported (exploratory)", ""))
    ctx.save(grid, "k_selection.csv")
    print(grid.to_string(index=False))

    print("3. partitions")
    levels, stab, jacs, c_to_g = {}, {}, {}, {}
    for level, k in [(f"k{k}", k) for k in out_ks]:
        m = kmeans(Z, k, cfg)
        s = bootstrap(Z, k, m, cfg["bootstrap_reps"], groups, cfg["bootstrap_fraction"])
        g1, g2, mg, remap = ordered_labels(m, Z)
        df[f"group_{level}"], df[f"second_group_{level}"], df[f"margin_{level}"] = g1, g2, mg.round(4)
        df[f"row_stability_{level}"] = s["agree"].round(3)
        df[f"borderline_{level}"] = s["agree"] < cfg["borderline_row_stability"]
        jacs[level] = {remap[c] + 1: (s["jaccard_mean"][c], s["jaccard_p10"][c], s["jaccard_p90"][c]) for c in range(k)}
        if k == k_main:
            c_to_g = {c: remap[c] + 1 for c in range(k)}
        levels[level], stab[level] = k, s
    for lv in levels:
        if lv != main:
            ctx.save(pd.crosstab(df[f"group_{lv}"], df[f"group_{main}"]).reset_index(), f"crosstab_{lv}_vs_{main}.csv")
    ref = df[f"group_{main}"].to_numpy()

    print("4. controls")
    ctrl = []

    def add(family, variant, labels, k_chosen=None, note=""):
        ctrl.append({"family": family, "variant": variant, "ari_with_main": round(ari(ref, labels), 3),
                     "k_chosen_by_same_rule": k_chosen, "note": note})

    # duplicates: three ways of neutralising repeated content, nothing discarded
    w_unit = 1.0 / df["rows_in_unit"].to_numpy()
    w_near = 1.0 / df["near_dup_size"].to_numpy()
    rep = df["unit_representative"].to_numpy()
    for name, w, fr in [("weight 1/rows sharing the same claim sentences", w_unit, None),
                        ("fit on one row per claim-sentence unit, assign all rows", None, rep),
                        (f"weight 1/size of near-duplicate label group (cos >= {cfg['near_duplicate_cosine']})", w_near, None)]:
        Zf = Z if fr is None else Z[fr]
        wf = w if fr is None else None
        labels = kmeans(Zf, k_main, cfg, w=wf).predict(Z)
        _, kc = grid_k(Z, 30, cfg, groups, w=w, fit_rows=fr, null_reps=10, ks=ctx.control_ks)
        add("duplicates", name, labels, kc)
    # text
    Zlc = reduce(ctx.embed(texts(df, "label+claim", cfg["instruction_main"]), cfg["model"]), cfg["pca_dims"], cfg["seed"])
    _, kc = grid_k(Zlc, 30, cfg, groups, null_reps=10, ks=ctx.control_ks)
    add("text", "label + claim sentences", kmeans(Zlc, k_main, cfg).labels_, kc)
    # embedding model and instruction
    Zn = reduce(ctx.embed(texts(df, "label", prefix="clustering: "), cfg["control_model"]), cfg["pca_dims"], cfg["seed"])
    _, kc = grid_k(Zn, 30, cfg, groups, null_reps=10, ks=ctx.control_ks)
    add("embedding", "other model: nomic-embed-text v1.5", kmeans(Zn, k_main, cfg).labels_, kc)
    for vname, (Zv, gv, kv) in variants.items():
        add("instruction", f"same model, instruction '{vname}'", kmeans(Zv, k_main, cfg).labels_, kv)
    # technical choices
    for d in (10, 50):
        add("technical", f"PCA {d} dimensions", kmeans(reduce(X, d, cfg["seed"]), k_main, cfg).labels_)
    for sd in (1, 2, 3):
        add("technical", f"k-means seed {sd}", kmeans(Z, k_main, cfg, seed=sd).labels_)
    ctrl = pd.DataFrame(ctrl)
    ctx.save(ctrl, "controls.csv")
    print(ctrl.to_string(index=False))

    print("5. profiles, names, prevalence")
    prof = pd.concat([profiles(df, Z, lv, jacs[lv]) for lv in levels])
    names, cbs = {}, {}
    for lv in levels:
        fp = fingerprint(df, f"group_{lv}")
        cb = codebook_names(ctx.names, fp, lv)
        sel = prof.level == lv
        prof.loc[sel, "fingerprint"] = prof.loc[sel, "group"].map(fp)
        prof.loc[sel, "name"] = prof.loc[sel, "group"].map(lambda g: cb.get(g, {}).get("name", "UNNAMED"))
        prof.loc[sel, "name_status"] = prof.loc[sel, "group"].map(lambda g: cb.get(g, {}).get("status", "none"))
        names[lv] = {g: cb.get(g, {}).get("name", f"Group {g}") for g in fp}
        cbs[lv] = cb
        df[f"macroargument_{lv}"] = df[f"group_{lv}"].map(names[lv])
    ctx.save(prof, "group_profiles.csv")

    tab = []
    for lv in levels:
        for y in sorted(df.year.unique()):
            dy = df[df.year == y]
            for g in sorted(df[f"group_{lv}"].unique()):
                sub = dy[dy[f"group_{lv}"] == g]
                tab.append({"level": lv, "year": y, "group": g, "macroargument": names[lv][g],
                            "speeches_with_group": sub.speech_id.nunique(), "speeches_in_year": dy.speech_id.nunique(),
                            "rows": len(sub), "rows_in_year": len(dy)})
    tab = pd.DataFrame(tab)
    tab["speech_prevalence"] = (tab.speeches_with_group / tab.speeches_in_year).round(3)
    tab["row_share"] = (tab.rows / tab.rows_in_year).round(3)
    ctx.save(tab, "prevalence_by_year.csv")

    a = Analysis(df=df, Z=Z, grid=grid, variants=variants, k_main=k_main, main=main, levels=levels, stab=stab,
                 jacs=jacs, c_to_g=c_to_g, ctrl=ctrl, prof=prof, cbs=cbs, names=names, tab=tab, dup=dup)
    report.figures(ctx, a)

    print("6. verification")
    source_rows = pd.read_csv(ctx.source, usecols=["speech_id"])
    ctx.check("source unchanged (sha256)", sha256_file(ctx.source) == ctx.source_sha256)
    ctx.check(f"all {len(source_rows)} rows kept and assigned", len(df) == len(source_rows) and df[f"group_{main}"].notna().all())
    ctx.check(f"all {source_rows.speech_id.nunique()} speeches represented", df.speech_id.nunique() == source_rows.speech_id.nunique())
    ctx.check("main level admissible", bool(grid.loc[grid.k == k_main, "admissible"].iloc[0]),
              f"k={k_main}, ARI {stab[main]['ari_mean']:.2f} [{stab[main]['ari_p10']:.2f}-{stab[main]['ari_p90']:.2f}]")
    ctx.check("data clearly more stable than random data at chosen k (normalised stability >= 0.5)",
              float(grid.loc[grid.k == k_main, "normalised_stability"].iloc[0]) >= 0.5)
    ctx.check(f"every main group valid (mean Jaccard >= {cfg['min_group_jaccard']})",
              all(v[0] >= cfg["min_group_jaccard"] for v in jacs[main].values()),
              ", ".join(f"{g}: {v[0]:.2f}" for g, v in sorted(jacs[main].items())))
    dmin = float(ctrl.loc[ctrl.family == "duplicates", "ari_with_main"].min())
    ctx.check("duplicates do not drive the partition (all duplicate controls ARI >= 0.8)", dmin >= 0.8, f"min ARI {dmin:.2f}")
    ctx.check("every group of every exported level named and approved", (prof["name_status"] == "approved").all(),
              "names are set in adjudication/macroarguments.yaml")
    ctx.save(pd.DataFrame(ctx.checks, columns=["check", "passed", "detail"]), "verification.csv")

    cols = ["source_row_number", "speech_id", "topic_id", "country_code", "year", "extraction_pass", "topic",
            "claim_sentence_ids", "claim_text", "ai_anchor_sentence_ids", "anchor_text",
            "evidence_unit_id", "rows_in_unit", "near_dup_group", "near_dup_size"]
    for lv in levels:
        cols += [f"group_{lv}", f"macroargument_{lv}", f"second_group_{lv}", f"margin_{lv}", f"row_stability_{lv}", f"borderline_{lv}"]
    ctx.save(df[cols], "assignments.csv")
    report.final_datasets(ctx, a)
    report.technical_report(ctx, a)
    report.view_3d(ctx, a)
    report.readme_results(ctx, a)
    assignment_hash = hashlib.sha256(
        df[["source_row_number"] + [f"group_{lv}" for lv in levels]].to_csv(index=False).encode()).hexdigest()[:16]
    return a, {"k_main": k_main, "levels": dict(levels), "duplicate_structure": dup,
               "checks": [{"check": c, "passed": p, "detail": d} for c, p, d in ctx.checks],
               "assignment_hash": assignment_hash,
               "partition_ari": {lv: round(stab[lv]["ari_mean"], 3) for lv in levels}}


# ---------------------------------------------------------------------------- 6. identity, outputs, provenance
def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def prepare(validation_dir: Path, tag: str, config_path: Path, names_path: Path | None,
            allow_embedding_calls: bool = False):
    """Check the input, load configuration, names and every embedding matrix; return the context and identity.
    No analysis is done here: the reference test uses it to recompute the clustering ID from the code."""
    input_dir = validation_dir / "verification" / tag
    source = input_dir / "topics_final.csv"
    summary = read_json(input_dir / "run_summary.json")
    source_sha256 = sha256_file(source)
    if not summary.get("complete") or summary.get("topics_sha256") != source_sha256:
        raise SystemExit(f"{input_dir} is not a complete 04V verification with this topics_final.csv")
    names = yaml.safe_load(Path(names_path).read_text()) if names_path else None
    if names and names.get("source_topics_sha256") != source_sha256:
        raise SystemExit("the names file was approved for another topics_final.csv")
    cfg = load_config(config_path)
    ctx = Context(cfg=cfg, source=source, source_sha256=source_sha256, names=names,
                  cache=EmbeddingCache(ROOT / "runs" / "shared_embedding_cache", offline=not allow_embedding_calls))
    df = load_source(source, source_sha256)
    matrices = {"label": (texts(df, "label", cfg["instruction_main"]), cfg["model"]),
                "label+claim": (texts(df, "label+claim", cfg["instruction_main"]), cfg["model"]),
                "control_model": (texts(df, "label", prefix="clustering: "), cfg["control_model"])}
    for vname, instr in cfg["instruction_variants"].items():
        matrices[f"instruction: {vname}"] = (texts(df, "label", instr), cfg["model"])
    identity = {
        "phase": "04C", "validation_id": read_json(validation_dir / "validation_manifest.json")["validation_id"],
        "input": f"verification/{tag}", "source_sha256": source_sha256,
        "code_sha256": {f: sha256_file(ROOT / f) for f in CODE_FILES},
        "config_sha256": sha256_file(Path(config_path)),
        "requirements_sha256": sha256_file(ROOT / "requirements-clustering.txt"),
        "names_sha256": sha256_file(Path(names_path)) if names_path else None,
        "embedding_matrix_sha256": {name: matrix_digest(ctx.embed(t, m)) for name, (t, m) in matrices.items()},
    }
    clustering_id = digest(identity)
    ctx.run = f"clustering_{clustering_id[:12]}"
    return input_dir, ctx, identity, clustering_id, matrices


def run(validation_dir: Path, tag: str, config_path: Path, names_path: Path,
        allow_embedding_calls: bool = False, verify_embeddings: int = 0) -> dict:
    input_dir, ctx, identity, clustering_id, matrices = prepare(validation_dir, tag, config_path, names_path,
                                                               allow_embedding_calls)
    final = input_dir / ctx.run
    staging = Path(tempfile.mkdtemp(dir=input_dir, prefix=".staging-04C-"))
    try:
        ctx.out = staging
        _, result = analyse(ctx)
        outputs = {}
        for f in sorted(p for p in staging.rglob("*") if p.is_file()):
            rel = f.relative_to(staging).as_posix()
            data = f.read_bytes()
            write_once(final / rel, data)
            outputs[rel] = hashlib.sha256(data).hexdigest()
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    manifest = {"clustering_id": clustering_id, "identity": identity, "config": dict(ctx.cfg),
                **result, "outputs_sha256": outputs}
    write_json(final / "clustering_manifest.json", manifest)
    status = _git("status", "--porcelain")
    provenance = {"clustering_id": clustering_id, "git_commit": _git("rev-parse", "HEAD"),
                  "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
                  "git_working_tree_clean": status == "" if status is not None else None,
                  "python": sys.version.split()[0],
                  "packages": {p: metadata.version(p) for p in PACKAGES},
                  "embedding_server_models": server_models(), "embedding_calls_allowed": allow_embedding_calls,
                  "manifest_sha256": sha256_file(final / "clustering_manifest.json")}
    write_json(final / "provenance" / f"execution_{digest(provenance)[:12]}.json", provenance)
    if verify_embeddings:
        rng = np.random.default_rng(0)
        t, m = matrices["label"]
        sample = [t[i] for i in sorted(rng.choice(len(t), min(verify_embeddings, len(t)), replace=False))]
        result_ = EmbeddingCache(ctx.cache.root, offline=False).verify(sample, m)
        write_json(final / "provenance" / f"embedding_verification_{digest(result_)[:12]}.json", result_)
        print("embedding verification:", json.dumps(result_))
    failed = [c for c in result["checks"] if not c["passed"]]
    print(json.dumps({"output": str(final), "clustering_id": clustering_id, "k_main": result["k_main"],
                      "partition_ari": result["partition_ari"], "failed_checks": [c["check"] for c in failed]},
                     ensure_ascii=False))
    return {"final": final, "manifest": manifest, "failed": failed}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 04C: macroarguments (embeddings + k-means)")
    ap.add_argument("--workflow-config", default="refinement_config.yaml")
    ap.add_argument("--source-run")
    ap.add_argument("--validation", required=True, help="validation folder name under <run>/03/ or a path")
    ap.add_argument("--verification", dest="tag", default="r1",
                    help="04V verification whose dataset is clustered (default r1)")
    ap.add_argument("--clustering-config", default="clustering_config.yaml")
    ap.add_argument("--names", default="adjudication/macroarguments.yaml")
    ap.add_argument("--allow-embedding-calls", action="store_true",
                    help="fetch missing embeddings from the local server (default: offline, cache only)")
    ap.add_argument("--verify-embeddings", type=int, default=0, metavar="N",
                    help="re-embed N cached labels on the server and record whether they are identical")
    args = ap.parse_args(argv)
    validation_dir = Path(args.validation)
    if not validation_dir.is_dir():
        source_run = args.source_run or yaml.safe_load((ROOT / args.workflow_config).read_text())["source_run"]
        validation_dir = ROOT / "runs" / source_run / "03" / args.validation
    names = ROOT / args.names if args.names and not Path(args.names).is_absolute() else args.names
    out = run(validation_dir, args.tag, ROOT / args.clustering_config, names,
              args.allow_embedding_calls, args.verify_embeddings)
    if out["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
