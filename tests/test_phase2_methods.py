import collections
import itertools
import numpy as np
import pandas as pd
import pytest

from src.phase2_engine import (
    DiploidPopulationEvaluator,
    TCR_CONTACT_WEIGHTS_9MER,
    breadth_matched_conditional_null,
    build_blosum62_dissimilarity,
    curveball_step_inplace,
    enumerate_pairs_general,
    exact_ratio_decomposition,
    solve_submodular_min_panel,
    source_pair_decomposition_general,
)


def test_exact_ratio_decomposition_simpson_sign_flip():
    # Observed rate is LOWER in every stratum (0.38 < 0.40, 0.09 < 0.10),
    # yet observed aggregate is HIGHER (0.351 vs 0.130) purely due to composition!
    b_obs = np.array([900.0, 100.0])
    r_obs = np.array([342.0, 9.0])  # rates 0.38, 0.09 -> T_obs = 0.351
    b_nul = np.array([100.0, 900.0])
    r_nul = np.array([40.0, 90.0])  # rates 0.40, 0.10 -> T_nul = 0.130

    df, summary = exact_ratio_decomposition(r_obs, b_obs, r_nul, b_nul, ["multi_high", "multi_low"])
    assert abs(summary["t_obs"] - 0.351) < 1e-12
    assert abs(summary["t_null_pooled"] - 0.130) < 1e-12
    assert abs(summary["identity_remainder"]) < 1e-14
    assert summary["composition_total"] > 0.23
    assert summary["rate_total"] < -0.01
    assert (df["delta_t"] < 0).all()


def test_130_allele_retrieval_and_blosum_brute_force_equivalence():
    rng = np.random.default_rng(42)
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")
    self_peps = ["".join(rng.choice(alphabet, size=9)) for _ in range(90)]
    viral_peps = ["".join(rng.choice(alphabet, size=9)) for _ in range(70)]
    # Inject guaranteed matches & near-matches across >126 HLA columns (130 columns)
    self_peps[0] = "ALQKRKTAL"
    viral_peps[0] = "SLQKRKTAV"  # identical p3-p8 (QKRKTA) -> central_blosum dist = 0.0
    viral_peps[1] = "SLQKIKTAV"
    self_peps[1] = "ALQKVKTAL"

    n_alleles = 130
    s_compat = rng.random((len(self_peps), n_alleles)) < 0.08
    v_compat = rng.random((len(viral_peps), n_alleles)) < 0.08
    s_compat[0, 128] = True
    s_compat[1, 128] = True
    v_compat[0, 128] = True
    v_compat[1, 128] = True

    # 1. Check central47 against brute force on 130 columns
    ii, jj, _, _ = enumerate_pairs_general(self_peps, viral_peps, s_compat, v_compat, mode="central47")
    got_c47 = set(zip(ii.tolist(), jj.tolist()))
    exp_c47 = {
        (i, j)
        for i, s in enumerate(self_peps)
        for j, v in enumerate(viral_peps)
        if s[3:7] == v[3:7] and bool((s_compat[i] & v_compat[j]).any())
    }
    assert got_c47 == exp_c47
    assert (0, 0) in got_c47

    # 2. Check central_blosum against brute force across all 90 x 70 pairs!
    dmat = build_blosum62_dissimilarity()
    w = TCR_CONTACT_WEIGHTS_9MER[2:8]
    aa_idx = {a: k for k, a in enumerate("ACDEFGHIKLMNPQRSTVWY")}
    cutoff = 5.0
    ii_b, jj_b, dd_b, _ = enumerate_pairs_general(
        self_peps, viral_peps, s_compat, v_compat, mode="central_blosum", blosum_cutoff=cutoff
    )
    got_blosum = set(zip(ii_b.tolist(), jj_b.tolist()))
    exp_blosum = set()
    for i, s in enumerate(self_peps):
        for j, v in enumerate(viral_peps):
            if not (s_compat[i] & v_compat[j]).any():
                continue
            dist = sum(float(w[pos]) * float(dmat[aa_idx[v[2 + pos]], aa_idx[s[2 + pos]]]) for pos in range(6))
            if dist <= cutoff + 1e-6:
                exp_blosum.add((i, j))
    assert got_blosum == exp_blosum
    assert (0, 0) in got_blosum and (1, 1) in got_blosum


def test_curveball_uniformity_on_90_4x4_matrices():
    # Enumerate all binary 4x4 matrices with row sums = 2 and col sums = 2 (exact count = 90)
    two_subsets = list(itertools.combinations(range(4), 2))
    valid_mats = []
    for rows in itertools.product(two_subsets, repeat=4):
        col_counts = collections.Counter(c for r in rows for c in r)
        if all(col_counts[c] == 2 for c in range(4)):
            valid_mats.append(tuple(frozenset(r) for r in rows))
    assert len(valid_mats) == 90

    adj = [set(r) for r in valid_mats[0]]
    blocks = [np.arange(4, dtype=np.int32)]
    rng = np.random.default_rng(20261116)
    visits = collections.Counter()
    n_samples = 45000
    for _ in range(n_samples):
        curveball_step_inplace(adj, blocks, rng, n_trades=12)
        key = tuple(frozenset(s) for s in adj)
        visits[key] += 1

    assert len(visits) == 90, f"Visited {len(visits)} of 90 states"
    expected = n_samples / 90.0
    rel_freqs = [v / expected for v in visits.values()]
    assert min(rel_freqs) > 0.80 and max(rel_freqs) < 1.20


def test_breadth_matched_null_detects_compositional_redundancy():
    # Construct 100 multi-candidate source pairs where candidates within a source pair
    # share identical HLA columns (maximal redundancy), vs diverse global pool!
    n_alleles = 40
    pair_compat = np.zeros((200, n_alleles), dtype=bool)
    member_lists = []
    rows = []
    for g in range(50):
        col_a = (2 * g) % n_alleles
        col_b = (2 * g + 1) % n_alleles
        p1, p2 = 4 * g, 4 * g + 1
        # Redundant pair: both cover exact same 2 alleles!
        pair_compat[p1, [col_a, col_b]] = True
        pair_compat[p2, [col_a, col_b]] = True
        member_lists.append([p1, p2])
        rows.append((f"H:{g}", f"V:{g}", 2, 2, 0, 0.0, 2, p1))
        # Add two single-candidate pairs to diversify global pool
        p3, p4 = 4 * g + 2, 4 * g + 3
        pair_compat[p3, [(col_a + 5) % n_alleles, (col_b + 7) % n_alleles]] = True
        pair_compat[p4, [(col_a + 13) % n_alleles, (col_b + 19) % n_alleles]] = True
        member_lists.append([p3])
        rows.append((f"Hs:{g}", f"Vs:{g}", 2, 2, 0, 0.0, 1, p3))

    src_df = pd.DataFrame(
        rows,
        columns=[
            "self_source", "viral_source", "source_breadth", "best_exact_breadth",
            "replacement_gap", "replacement_fraction", "molecular_pair_count", "best_pair_idx",
        ],
    )
    res = breadth_matched_conditional_null(src_df, member_lists, pair_compat, replicates=299, seed=7)
    assert res["obs_union_sum"] == 100.0
    assert res["null_union_mean"] > 180.0
    assert res["union_ratio_obs_over_null"] < 0.60
    assert res["lower_tail_mc_p"] < 0.01


def test_diploid_bounds_submodularity_and_exact_milp():
    # Donor 0: certain [0, 1], no untyped
    # Donor 1: certain [2], has_untyped=True (so upper bound is always True!)
    # Donor 2: ambiguous [1, 3] (certain=[], possible=[1, 3], has_untyped=False)
    geno_df = pd.DataFrame(
        [
            {"region": "AFR", "population": "YRI", "certain_indices": [0, 1], "possible_indices": [0, 1], "has_untyped_or_out_of_panel": False},
            {"region": "AFR", "population": "YRI", "certain_indices": [2], "possible_indices": [2], "has_untyped_or_out_of_panel": True},
            {"region": "EUR", "population": "CEU", "certain_indices": [], "possible_indices": [1, 3], "has_untyped_or_out_of_panel": False},
        ]
    )
    ev = DiploidPopulationEvaluator(geno_df, n_alleles=5)
    sets = np.array(
        [
            [True, False, False, False, False],  # covers D0 certain; D1 upper via untyped; D2 neither
            [False, True, False, False, False],  # covers D0 certain; D1 upper via untyped; D2 possible!
        ]
    )
    lo, hi = ev.coverage_bounds_for_sets(sets)
    assert np.allclose(lo["ALL"], [1 / 3, 1 / 3])
    assert np.allclose(hi["ALL"], [2 / 3, 3 / 3])
    assert (lo["ALL"] <= hi["ALL"] + 1e-12).all()

    # Classic greedy-suboptimal set cover instance on 6 donors:
    # Pair 0 covers 4 donors {0,1,2,3}
    # Pair 1 covers 3 donors {0,1,4}
    # Pair 2 covers 3 donors {2,3,5}
    # Greedy picks Pair 0 first (4 donors), then needs BOTH Pair 1 and Pair 2 -> greedy k*(1.0) = 3!
    # Exact MILP picks {Pair 1, Pair 2} covering all 6 donors -> exact k*(1.0) = 2!
    hits = np.array(
        [
            [True, True, True, True, False, False],
            [True, True, False, False, True, False],
            [False, False, True, True, False, True],
        ],
        dtype=bool,
    )
    sol = solve_submodular_min_panel(hits, target_fractions=(0.80, 1.00))
    assert sol["greedy_k"]["1.00"] == 3
    assert sol["exact_k"]["1.00"] == 2
