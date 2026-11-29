"""Phase 04C: structural guarantees of the clustering code on small synthetic data (no run needed)."""
import json

import numpy as np
import pandas as pd
import pytest

from ffs import clustering as c
from ffs.embedding import EmbeddingCache, cache_key, matrix_digest


CFG = c.load_config(c.ROOT / "clustering_config.yaml")


def blobs(n_per=30, k=3, d=5, seed=1):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(k, d)) * 5
    return np.vstack([centres[i] + rng.normal(size=(n_per, d)) for i in range(k)])


def test_config_expands_k_range():
    assert CFG["k_candidates"] == list(range(2, 41))
    assert CFG["output_levels"] == [4, 5, 6] and CFG["instruction_main"] is None


def test_exported_groups_are_the_kmeans_labels_renumbered_by_size():
    Z = blobs(n_per=40)
    Z[:5] += 0.01                                   # unequal sizes are irrelevant; labels must be k-means'
    m = c.kmeans(Z, 3, CFG)
    first, second, margin, remap = c.ordered_labels(m, Z)
    assert np.array_equal(first - 1, np.array([remap[x] for x in m.labels_]))
    D = ((Z[:, None, :] - m.cluster_centers_[None]) ** 2).sum(-1)
    assert np.array_equal(np.argmin(D, axis=1), m.labels_)          # own label = nearest centre (Euclidean)
    assert (margin >= 0).all() and (first != second).all()
    sizes = np.bincount(first)[1:]
    assert list(sizes) == sorted(sizes, reverse=True)               # group 1 is the largest


def test_replicates_draw_whole_speeches():
    groups = np.repeat(np.array([f"S{i:03d}" for i in range(20)]), 3)   # 20 speeches x 3 rows
    rng = np.random.default_rng(0)
    pool = np.ones(len(groups), bool)
    for _ in range(10):
        idx = c.replicate_rows(rng, groups, np.unique(groups), pool, CFG["bootstrap_fraction"])
        drawn = set(groups[idx])
        assert len(drawn) == 16                                     # 80% of the speeches
        assert len(idx) == 3 * len(drawn)                           # every drawn speech enters with all its rows


def test_names_apply_only_to_the_group_with_the_same_fingerprint():
    df = pd.DataFrame({"source_row_number": [1, 2, 3, 4], "group_k4": [1, 1, 2, 2]})
    fp = c.fingerprint(df, "group_k4")
    decisions = {"k4": [{"group": 1, "fingerprint": fp[1], "name": "A"},
                        {"group": 2, "fingerprint": "000000000000", "name": "B"}]}
    names = c.codebook_names(decisions, fp, "k4")
    assert names[1]["name"] == "A" and 2 not in names
    df.loc[0, "group_k4"] = 2                                       # a changed partition loses its name
    assert 1 not in c.codebook_names(decisions, c.fingerprint(df, "group_k4"), "k4")


def test_offline_cache_refuses_to_call_the_server(tmp_path):
    cache = EmbeddingCache(tmp_path, offline=True)
    with pytest.raises(SystemExit, match="offline"):
        cache.embed(["never embedded"], "some-model")


def test_cache_returns_normalised_stored_vectors_and_checks_their_text(tmp_path):
    cache = EmbeddingCache(tmp_path, offline=True)
    p = cache.path("m", "hello")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"model": "m", "text": "hello", "embedding": [3.0, 4.0]}))
    assert np.allclose(cache.embed(["hello"], "m"), [[0.6, 0.8]])
    p.write_text(json.dumps({"model": "m", "text": "other", "embedding": [3.0, 4.0]}))
    with pytest.raises(SystemExit, match="does not match"):
        cache.embed(["hello"], "m")
    assert cache_key("m", "hello") == p.stem


def test_matrix_digest_depends_on_values_and_row_order():
    X = np.arange(6, dtype=float).reshape(3, 2)
    assert matrix_digest(X) == matrix_digest(X.copy())
    assert matrix_digest(X) != matrix_digest(X[::-1])


def test_bootstrap_is_deterministic_and_high_on_clear_groups():
    Z = blobs()
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    groups = np.repeat(np.arange(len(Z) // 3), 3)
    m = c.kmeans(Z, 3, CFG)
    a = c.bootstrap(Z, 3, m, 10, groups, CFG["bootstrap_fraction"])
    b = c.bootstrap(Z, 3, m, 10, groups, CFG["bootstrap_fraction"])
    assert a["ari_mean"] == b["ari_mean"] and a["ari_mean"] > 0.9
    assert (a["jaccard_mean"] > 0.9).all()


def test_identity_covers_method_report_and_embedding_code():
    assert c.CODE_FILES == ["ffs/clustering.py", "ffs/clustering_report.py", "ffs/embedding.py"]


def test_no_module_level_run_state():
    import ffs.clustering as m
    for name in ("CONFIG", "OUT", "CHECKS", "GROUPS", "NAMES", "RUN", "SOURCE", "SOURCE_SHA256", "_EMB", "_MEMO"):
        assert not hasattr(m, name), name
