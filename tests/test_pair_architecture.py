"""Algorithm checks on synthetic examples; none are biological evidence."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("architecture", Path(__file__).parents[1] / "src/pair_architecture.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)

SELF = ["ACDEFGHIK", "LMNEFGHPQ"]
VIRAL = ["RSTEFGHVW", "AYAEFGHAA"]


def toy_mapping(peptides, proteins, species):
    return pd.DataFrame({"peptide": peptides, "protein_id": proteins, "species": species,
                         "position": np.arange(len(peptides)) + 1})


def test_indexed_retrieval_equals_bruteforce_and_deduplicates_identity():
    sr = np.array([[.1, 10], [10, .1]], dtype=np.float32)
    vr = np.array([[.2, 10], [10, .2]], dtype=np.float32)
    ii, jj, report = a.enumerate_pairs(SELF, VIRAL, sr, vr)
    expected = {(i, j) for i, s in enumerate(SELF) for j, v in enumerate(VIRAL)
                if s[3:7] == v[3:7] and np.any(np.maximum(sr[i], vr[j]) <= 2)}
    assert set(zip(ii, jj)) == expected == {(0, 0), (1, 1)}
    assert report["similarity_pairs_before_joint_filter"] == 4
    assert report["pairs_after_joint_filter"] == 2
    with pytest.raises(ValueError, match="distinct"):
        a.enumerate_pairs(SELF + [SELF[0]], VIRAL, np.vstack([sr, sr[0]]), vr)


def test_source_union_requires_replacement_and_repeated_positions_do_not_inflate():
    sr = np.array([[.1, 10], [10, .1]], dtype=np.float32)
    vr = np.array([[.2, 10], [10, .2]], dtype=np.float32)
    sm0 = toy_mapping(SELF + [SELF[0]], ["U", "U", "U"], ["human"] * 3)
    vm0 = toy_mapping(VIRAL, ["V", "V"], ["HSV1"] * 2)
    sm = a.prepare_mapping(sm0, SELF, sr)
    vm = a.prepare_mapping(vm0, VIRAL, vr)
    assert len(sm) == 2
    ii, jj, _ = a.enumerate_pairs(SELF, VIRAL, sr, vr)
    source, matrix, summary = a.source_architecture(ii, jj, np.maximum(sr[ii], vr[jj]), sm, vm)
    assert len(source) == 1
    assert source.loc[0, "source_breadth"] == 2
    assert source.loc[0, "best_exact_breadth"] == 1
    assert source.loc[0, "replacement_gap"] == 1
    assert source.loc[0, "molecular_pair_count"] == 2
    assert summary["replacement_burden"] == .5
    np.testing.assert_allclose(matrix, [[.2, .2]])


def test_missing_ranks_are_not_zeros_and_primary_null_rejects_incomplete():
    pred = pd.DataFrame({"peptide": [SELF[0]], "allele": ["A"], "rank": [.2]})
    ps, hs, matrix = a.rank_matrix(pred, SELF, ["A", "B"])
    assert matrix[0, 0] == pytest.approx(.2)
    assert np.isnan(matrix[0, 1]) and np.isnan(matrix[1]).all()
    assert a.compatibility_masks(matrix, 2).tolist() == [1, 0]
    sm = a.prepare_mapping(toy_mapping(SELF, ["U", "U"], ["human"] * 2), SELF, matrix)
    vm = a.prepare_mapping(toy_mapping(VIRAL, ["V", "V"], ["HSV1"] * 2), VIRAL, matrix)
    with pytest.raises(ValueError, match="complete"):
        a.randomization_test(np.array([0]), np.array([0]), matrix[:1], sm, vm, replicates=1)


def test_conflicting_duplicate_predictions_fail():
    pred = pd.DataFrame({"peptide": [SELF[0]] * 2, "allele": ["A"] * 2, "rank": [.1, .2]})
    with pytest.raises(ValueError, match="Conflicting"):
        a.rank_matrix(pred)


def test_uniform_bundle_null_preserves_profiles_degrees_and_all_aliases_together():
    peptides = SELF + ["AAAEFGHAA", "CCCEFGHCC"]
    # All share a binding profile, and all have two source mappings. Complete
    # bundles must move together; independently reassigned aliases would fail.
    sources = [["U1", "U2"], ["U2", "U3"], ["U3", "U4"], ["U4", "U1"]]
    rows = [(p, u, "human", 1) for p, us in zip(peptides, sources) for u in us]
    raw = pd.DataFrame(rows, columns=["peptide", "protein_id", "species", "position"])
    matrix = np.full((4, 2), .1)
    mapped = a.prepare_mapping(raw, peptides, matrix)
    mapped, diagnostics = a.add_null_strata(mapped)
    shuffled, moved = a.permute_source_mapping(mapped, np.random.default_rng(2))
    assert not shuffled.duplicated(["peptide_index", "source_id"]).any()
    assert diagnostics["permutable_molecular_bundles"] == 4
    assert moved["moved_bundle_fraction"] > 0
    before_degree = mapped.groupby("peptide_index").size().sort_index()
    after_degree = shuffled.groupby("peptide_index").size().sort_index()
    pd.testing.assert_series_equal(before_degree, after_degree)
    before_profiles = mapped.groupby(["source_id", "binding_mask"]).size().sort_index()
    after_profiles = shuffled.groupby(["source_id", "binding_mask"]).size().sort_index()
    pd.testing.assert_series_equal(before_profiles, after_profiles)
    # Compare source-neighborhood multisets directly, independent of peptide ID.
    bundles_before = sorted(tuple(sorted(g.source_id)) for _, g in mapped.groupby("peptide_index"))
    bundles_after = sorted(tuple(sorted(g.source_id)) for _, g in shuffled.groupby("peptide_index"))
    assert bundles_before == bundles_after
    assert "position" not in shuffled and "null_recipient_slot_position" in shuffled


def test_safety_guard_aborts_instead_of_truncating():
    ranks = np.full((2, 2), .1)
    with pytest.raises(MemoryError, match="No pairs were truncated"):
        a.enumerate_pairs(SELF, VIRAL, ranks, ranks, max_candidate_pairs=1)


def test_bitmask_63_alleles_and_boundary_threshold():
    ranks = np.full((1, 63), 2.)
    mask = a.compatibility_masks(ranks, 2)
    assert int(mask[0]) == 2**63 - 1
    assert a.popcounts(mask).tolist() == [63]
    ranks[0, 2] = 2.01
    assert a.popcounts(a.compatibility_masks(ranks, 2)).tolist() == [62]


def test_degenerate_null_is_labeled_and_no_replacement_from_one_pair():
    sr = np.array([[.1, .1], [10, 10]], dtype=np.float32)
    vr = np.array([[.2, .2], [10, 10]], dtype=np.float32)
    sm = a.prepare_mapping(toy_mapping(SELF, ["U", "U"], ["human"] * 2), SELF, sr)
    vm = a.prepare_mapping(toy_mapping(VIRAL, ["V", "V"], ["HSV1"] * 2), VIRAL, vr)
    ii, jj, _ = a.enumerate_pairs(SELF, VIRAL, sr, vr)
    frame, report = a.randomization_test(ii, jj, np.maximum(sr[ii], vr[jj]), sm, vm, replicates=3)
    assert report["degenerate_null"]
    assert report["mean_self_moved_bundle_fraction"] == 0
    assert report["statistics"]["replacement_burden"]["upper_tail_mc_fraction"] == 1


def test_npz_cli_keeps_auxiliary_predictions_and_complete_matrices(tmp_path, monkeypatch):
    sm = toy_mapping(SELF, ["U", "U"], ["human"] * 2)
    vm = toy_mapping(VIRAL, ["V", "V"], ["HSV1"] * 2)
    mapping = pd.concat([sm, vm], ignore_index=True)
    mapping["selection_rank"] = [1., 1., np.nan, np.nan]
    mapping.to_parquet(tmp_path / "mapping.parquet")
    peptides = SELF + VIRAL
    ranks = np.array([[.1, 10], [10, .1], [.2, 10], [10, .2]], dtype=np.float32)
    np.savez_compressed(tmp_path / "prediction.npz", peptides=np.asarray(peptides),
                        alleles=np.asarray(["A", "B"]), rank=ranks,
                        ba_rank=ranks * 2, affinity=ranks * 100)
    output = tmp_path / "result"
    import sys
    monkeypatch.setattr(sys, "argv", ["architecture", "--mapping", str(tmp_path / "mapping.parquet"),
                                     "--predictions", str(tmp_path / "prediction.npz"), "--output", str(output),
                                     "--top-genes", "1", "--rank-description", "Synthetic test scores, not biological evidence"])
    a.main()
    with np.load(output / "pair_matrices.npz") as result:
        assert result["max_rank"].shape == (2, 2)
        assert not np.isnan(result["max_rank"]).any()
    with np.load(output / "pair_binding_affinity.npz") as result:
        assert "self_ba_rank" in result and "viral_affinity" in result
    assert len(pd.read_parquet(output / "sources_tau2p0.parquet")) == 1
