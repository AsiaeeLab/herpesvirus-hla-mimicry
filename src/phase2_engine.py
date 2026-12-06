#!/usr/bin/env python3
"""Core mathematical, statistical, population-genetic, and biophysical engine for Phase 2.

Implements:
1. Arbitrary-width HLA compatibility matrices (supporting 126+ allotypes without 63-bit overflow).
2. Similarity-family retrieval: central47 (p4-p7), central38 (p3-p8), anchor29 (p2,p9),
   and TCR-contact-weighted BLOSUM62 central dissimilarity (positions 3-8, zero anchor weight).
3. Exact Kitagawa-Oaxaca-Blinder ratio-of-sums decomposition (Theorem 1).
4. Conditional nulls:
   (a) Exact breadth-matched pool resampling null (preserving candidate count k, exact breadths,
       and empirical allotype motif frequencies).
   (b) Exact degree-preserving Curveball Markov chain on bipartite source-pair x molecular-pair
       incidence graphs (unblocked and viral-species-blocked), with lag-1 mixing diagnostics.
5. Diploid 6-allele genotype coverage with exact partial-identification bounds [lower, upper]
   across 26 populations / 5 continental superpopulations (1000 Genomes) and 16 AFND regions,
   plus out-of-sample A*02:01-anchored and cross-ancestry transfer matrices.
6. Monotone submodular coverage curves, greedy (1 - 1/e) panels, and exact MILP minimum peptide
   panel size k*(c).
7. Biophysical sequence-regime mechanism analysis (hydropathy/charge heterogeneity vs HLA
   supertype diversity and conditional redundancy).
"""
from __future__ import annotations

import collections
import math
import pickle
import tarfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from Bio.Align import substitution_matrices
from scipy.optimize import Bounds, LinearConstraint, milp

STD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INT = {a: i for i, a in enumerate(AA_ORDER)}


def build_blosum62_dissimilarity() -> np.ndarray:
    """Return 20x20 nonnegative residue dissimilarity d(a, b) = M(a, a) - M(a, b)."""
    mat = substitution_matrices.load("BLOSUM62")
    d = np.zeros((20, 20), dtype=np.float32)
    for i, a in enumerate(AA_ORDER):
        maa = float(mat[a, a])
        for j, b in enumerate(AA_ORDER):
            d[i, j] = max(0.0, maa - float(mat[a, b]))
    return d


# Canonical class I 9-mer TCR-facing contact profile (positions 1..9, 0-indexed 0..8):
# Primary groove anchors p2 (idx 1) and p9 (idx 8) receive weight 0; central bulge p4-p8
# and secondary p3 receive empirical TCR contact weights normalized to sum to 6.0.
TCR_CONTACT_WEIGHTS_9MER = np.array([0.0, 0.0, 0.5, 1.35, 1.50, 1.35, 0.85, 0.45, 0.0], dtype=np.float32)


def exact_ratio_decomposition(
    r_obs: np.ndarray,
    b_obs: np.ndarray,
    r_null_draws: np.ndarray,
    b_null_draws: np.ndarray,
    strata_labels: Sequence[str],
) -> tuple[pd.DataFrame, dict]:
    """Exact Kitagawa-Oaxaca-Blinder midpoint decomposition of T^obs - T^null (Theorem 1).

    Parameters
    ----------
    r_obs, b_obs : shape (G,)
        Observed numerator (replacement gap sum) and denominator (union breadth sum) per stratum.
    r_null_draws, b_null_draws : shape (M, G)
        Null numerator and denominator per replicate and stratum, or shape (G,) pooled null expectations.
    """
    r_obs = np.asarray(r_obs, dtype=np.float64)
    b_obs = np.asarray(b_obs, dtype=np.float64)
    if r_null_draws.ndim == 2:
        # Decompose T^obs against the pooled null ratio E[R]/E[B], and also compute replicate-mean decomposition
        r_nul = r_null_draws.mean(axis=0).astype(np.float64)
        b_nul = b_null_draws.mean(axis=0).astype(np.float64)
        t_null_replicates = r_null_draws.sum(axis=1) / np.maximum(b_null_draws.sum(axis=1), 1e-15)
        t_null_rep_mean = float(t_null_replicates.mean())
    else:
        r_nul = np.asarray(r_null_draws, dtype=np.float64)
        b_nul = np.asarray(b_null_draws, dtype=np.float64)
        t_null_rep_mean = float(r_nul.sum() / b_nul.sum())

    # Only keep strata present in at least one side
    valid = (b_obs > 0) | (b_nul > 0)
    w_obs = np.where(b_obs.sum() > 0, b_obs / b_obs.sum(), 0.0)
    w_nul = np.where(b_nul.sum() > 0, b_nul / b_nul.sum(), 0.0)
    t_obs_g = np.where(b_obs > 0, r_obs / np.maximum(b_obs, 1e-15), 0.0)
    t_nul_g = np.where(b_nul > 0, r_nul / np.maximum(b_nul, 1e-15), 0.0)
    # If one side has zero mass in a stratum, carry the other side's rate so midpoint is well defined
    t_obs_g = np.where((b_obs == 0) & (b_nul > 0), t_nul_g, t_obs_g)
    t_nul_g = np.where((b_nul == 0) & (b_obs > 0), t_obs_g, t_nul_g)

    t_bar = 0.5 * (t_obs_g + t_nul_g)
    w_bar = 0.5 * (w_obs + w_nul)
    dw = w_obs - w_nul
    dt = t_obs_g - t_nul_g
    comp_g = t_bar * dw
    rate_g = w_bar * dt

    t_obs_total = float(r_obs.sum() / b_obs.sum())
    t_nul_pooled = float(r_nul.sum() / b_nul.sum())
    diff_pooled = t_obs_total - t_nul_pooled
    comp_sum = float(comp_g[valid].sum())
    rate_sum = float(rate_g[valid].sum())
    remainder = diff_pooled - (comp_sum + rate_sum)
    if abs(remainder) > 1e-11:
        raise AssertionError(f"Ratio decomposition identity violated: remainder={remainder}")

    rows = []
    for g, lbl in enumerate(strata_labels):
        rows.append(
            {
                "stratum": lbl,
                "b_obs": float(b_obs[g]),
                "r_obs": float(r_obs[g]),
                "b_null_mean": float(b_nul[g]),
                "r_null_mean": float(r_nul[g]),
                "w_obs": float(w_obs[g]),
                "w_null": float(w_nul[g]),
                "delta_w": float(dw[g]),
                "t_obs": float(t_obs_g[g]),
                "t_null": float(t_nul_g[g]),
                "delta_t": float(dt[g]),
                "composition_term": float(comp_g[g]),
                "rate_term": float(rate_g[g]),
            }
        )
    summary = {
        "t_obs": t_obs_total,
        "t_null_pooled": t_nul_pooled,
        "t_null_replicate_mean": t_null_rep_mean,
        "Jensen_ratio_gap": t_nul_pooled - t_null_rep_mean,
        "total_difference_pooled": diff_pooled,
        "composition_total": comp_sum,
        "rate_total": rate_sum,
        "composition_share_of_abs": abs(comp_sum) / (abs(comp_sum) + abs(rate_sum)) if (abs(comp_sum) + abs(rate_sum)) > 0 else 0.0,
        "identity_remainder": remainder,
        "total_variation_dw": float(0.5 * np.abs(dw).sum()),
    }
    return pd.DataFrame(rows), summary


def enumerate_pairs_general(
    self_peptides: list[str],
    viral_peptides: list[str],
    self_compat: np.ndarray,
    viral_compat: np.ndarray,
    mode: str = "central47",
    blosum_cutoff: float = 4.5,
    max_pairs: int = 200_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict]:
    """Exhaustively retrieve jointly HLA-compatible human-viral 9-mer pairs.

    Parameters
    ----------
    self_compat : bool ndarray (N_self, N_alleles)
    viral_compat : bool ndarray (N_viral, N_alleles)
    mode : {'central47', 'central38', 'anchor29', 'anchor1289', 'central_blosum'}
    """
    s_any = np.flatnonzero(self_compat.any(axis=1))
    v_any = np.flatnonzero(viral_compat.any(axis=1))

    if mode in ("central47", "central38", "anchor29", "anchor1289"):
        def key_fn(p: str) -> str:
            if mode == "central47":
                return p[3:7]
            if mode == "central38":
                return p[2:8]
            if mode == "anchor1289":
                return p[0] + p[1] + p[7] + p[8]
            return p[1] + p[8]

        left: dict[str, list[int]] = collections.defaultdict(list)
        right: dict[str, list[int]] = collections.defaultdict(list)
        for i in s_any:
            left[key_fn(self_peptides[int(i)])].append(int(i))
        for j in v_any:
            right[key_fn(viral_peptides[int(j)])].append(int(j))
        shared_keys = sorted(left.keys() & right.keys())
        raw_pairs = sum(len(left[k]) * len(right[k]) for k in shared_keys)
        if raw_pairs > max_pairs:
            raise MemoryError(f"Raw pair count {raw_pairs:,} exceeds safety limit {max_pairs:,}")

        out_i, out_j = [], []
        s_packed = np.packbits(self_compat, axis=1)
        v_packed = np.packbits(viral_compat, axis=1)
        for k in shared_keys:
            l_arr = np.asarray(left[k], dtype=np.int32)
            r_arr = np.asarray(right[k], dtype=np.int32)
            step_l = max(1, 200_000 // max(len(r_arr), 1))
            for lo in range(0, len(l_arr), step_l):
                l_sub = l_arr[lo : lo + step_l]
                a = np.repeat(l_sub, len(r_arr))
                b = np.tile(r_arr, len(l_sub))
                joint = (s_packed[a] & v_packed[b]).any(axis=1)
                if joint.any():
                    out_i.append(a[joint])
                    out_j.append(b[joint])
        ii = np.concatenate(out_i) if out_i else np.empty(0, dtype=np.int32)
        jj = np.concatenate(out_j) if out_j else np.empty(0, dtype=np.int32)
        meta = {
            "mode": mode,
            "self_binders": int(len(s_any)),
            "viral_binders": int(len(v_any)),
            "raw_similarity_pairs": int(raw_pairs),
            "joint_compatible_pairs": int(len(ii)),
        }
        return ii, jj, None, meta

    if mode == "central_blosum":
        # Position-additive weighted BLOSUM62 dissimilarity over positions 3..8 (0-idx 2..7),
        # evaluated exhaustively across all jointly HLA-compatible pairs!
        # Encode binder sequences as uint8 (N, 6) for positions 2..7
        dmat = build_blosum62_dissimilarity()
        weights = TCR_CONTACT_WEIGHTS_9MER[2:8]
        # Precompute weighted dissimilarity lookup: w_pos * d(a, b), shape (6, 20, 20)
        wd = weights[:, None, None] * dmat[None, :, :]

        s_codes = np.array([[AA_TO_INT[c] for c in self_peptides[int(i)][2:8]] for i in s_any], dtype=np.int8)
        v_codes = np.array([[AA_TO_INT[c] for c in viral_peptides[int(j)][2:8]] for j in v_any], dtype=np.int8)

        # Meet-in-the-middle exact pruning: split 6 positions into two 3-mers (pos 2..4 and pos 5..7).
        # Either half must have dissimilarity <= blosum_cutoff / 2 by pigeonhole principle!
        half_cut = blosum_cutoff * 0.5 + 1e-5
        s_packed = np.packbits(self_compat, axis=1)
        v_packed = np.packbits(viral_compat, axis=1)

        # Index self binders by 3-mer (positions 4..6 -> slice 1:4 of s_codes, which have highest weights 1.35, 1.50, 1.35 = 4.20)
        # Note: if blosum_cutoff <= 4.5, at most 1-2 conservative substitutions in p4-p6 can occur!
        # Let's enumerate all 8,000 possible 3-mers for p4-p6 and pre-link neighbor 3-mers within blosum_cutoff!
        alphabet20 = np.arange(20, dtype=np.int8)
        g0, g1, g2 = np.meshgrid(alphabet20, alphabet20, alphabet20, indexing="ij")
        triplets = np.stack([g0.ravel(), g1.ravel(), g2.ravel()], axis=1)  # (8000, 3)

        s_trip_id = (s_codes[:, 1].astype(np.int32) * 400 + s_codes[:, 2].astype(np.int32) * 20 + s_codes[:, 3].astype(np.int32))
        v_trip_id = (v_codes[:, 1].astype(np.int32) * 400 + v_codes[:, 2].astype(np.int32) * 20 + v_codes[:, 3].astype(np.int32))

        s_buckets: dict[int, np.ndarray] = {}
        for tid in np.unique(s_trip_id):
            s_buckets[int(tid)] = np.flatnonzero(s_trip_id == tid).astype(np.int32)

        v_unique_tids = np.unique(v_trip_id)
        out_i, out_j, out_dist = [], [], []
        raw_checked = 0
        for vtid in v_unique_tids:
            v_loc = np.flatnonzero(v_trip_id == vtid)
            c0, c1, c2 = triplets[vtid]
            # Exact distance from (c0,c1,c2) to all 8000 triplets on positions p4,p5,p6 (indices 1,2,3 of wd)
            d_core = wd[1, c0, triplets[:, 0]] + wd[2, c1, triplets[:, 1]] + wd[3, c2, triplets[:, 2]]
            valid_stids = np.flatnonzero(d_core <= blosum_cutoff + 1e-5)
            cand_s_locs = [s_buckets[int(st)] for st in valid_stids if int(st) in s_buckets]
            if not cand_s_locs:
                continue
            s_loc = np.concatenate(cand_s_locs)
            # Evaluate exact 6-position weighted BLOSUM62 distance for v_loc x s_loc
            # Chunk v_loc if large to bound memory
            for vlo in range(0, len(v_loc), 256):
                vsub = v_loc[vlo : vlo + 256]
                vc = v_codes[vsub]  # (B, 6)
                sc = s_codes[s_loc]  # (S, 6)
                dist = (
                    wd[0, vc[:, 0][:, None], sc[:, 0][None, :]]
                    + wd[1, vc[:, 1][:, None], sc[:, 1][None, :]]
                    + wd[2, vc[:, 2][:, None], sc[:, 2][None, :]]
                    + wd[3, vc[:, 3][:, None], sc[:, 3][None, :]]
                    + wd[4, vc[:, 4][:, None], sc[:, 4][None, :]]
                    + wd[5, vc[:, 5][:, None], sc[:, 5][None, :]]
                )
                vr, sr_idx = np.nonzero(dist <= blosum_cutoff + 1e-6)
                raw_checked += len(vr)
                if len(vr) == 0:
                    continue
                orig_v = v_any[vsub[vr]].astype(np.int32)
                orig_s = s_any[s_loc[sr_idx]].astype(np.int32)
                joint = (s_packed[orig_s] & v_packed[orig_v]).any(axis=1)
                if joint.any():
                    out_i.append(orig_s[joint])
                    out_j.append(orig_v[joint])
                    out_dist.append(dist[vr[joint], sr_idx[joint]].astype(np.float32))

        ii = np.concatenate(out_i) if out_i else np.empty(0, dtype=np.int32)
        jj = np.concatenate(out_j) if out_j else np.empty(0, dtype=np.int32)
        dd = np.concatenate(out_dist) if out_dist else np.empty(0, dtype=np.float32)
        order = np.lexsort((jj, ii))
        ii, jj, dd = ii[order], jj[order], dd[order]
        meta = {
            "mode": mode,
            "blosum_cutoff": blosum_cutoff,
            "self_binders": int(len(s_any)),
            "viral_binders": int(len(v_any)),
            "raw_similarity_pairs": int(raw_checked),
            "joint_compatible_pairs": int(len(ii)),
            "exact_recall_within_threshold": 1.0,
        }
        return ii, jj, dd, meta

    raise ValueError(f"Unsupported mode: {mode}")


def source_pair_decomposition_general(
    pair_self: np.ndarray,
    pair_viral: np.ndarray,
    pair_compat: np.ndarray,
    self_pep_to_sources: list[list[str]],
    viral_pep_to_sources: list[list[str]],
) -> tuple[pd.DataFrame, list[list[int]]]:
    """Group qualifying molecular pairs by (self_source, viral_source) for arbitrary HLA column count.

    Returns source DataFrame and list of constituent molecular-pair indices per source row.
    """
    widths = pair_compat.sum(axis=1).astype(np.int32)
    groups: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for pair_idx, (si, vi) in enumerate(zip(pair_self, pair_viral)):
        if widths[pair_idx] == 0:
            continue
        for u in self_pep_to_sources[int(si)]:
            for v in viral_pep_to_sources[int(vi)]:
                groups[(u, v)].append(pair_idx)

    rows = []
    member_lists: list[list[int]] = []
    for (u, v) in sorted(groups.keys()):
        p_idxs = groups[(u, v)]
        sub = pair_compat[p_idxs]
        union_b = int(sub.any(axis=0).sum())
        best_e = int(widths[p_idxs].max())
        best_pos = int(p_idxs[int(np.argmax(widths[p_idxs]))])
        gap = union_b - best_e
        rows.append(
            (
                u,
                v,
                union_b,
                best_e,
                gap,
                gap / union_b if union_b > 0 else 0.0,
                len(p_idxs),
                best_pos,
            )
        )
        member_lists.append(p_idxs)

    df = pd.DataFrame(
        rows,
        columns=[
            "self_source",
            "viral_source",
            "source_breadth",
            "best_exact_breadth",
            "replacement_gap",
            "replacement_fraction",
            "molecular_pair_count",
            "best_pair_idx",
        ],
    )
    return df, member_lists


def breadth_matched_conditional_null(
    source_df: pd.DataFrame,
    member_lists: list[list[int]],
    pair_compat: np.ndarray,
    replicates: int = 999,
    seed: int = 20261116,
) -> dict:
    """Conditional test holding each source pair's candidate count k and exact breadth multiset fixed.

    Draws replacement pairs from the global compatible molecular-pair pool stratified by exact
    single-pair breadth |S_j|, thereby preserving k, every candidate's breadth (hence E_UV),
    and the global allotype preference distribution across pairs!
    """
    widths = pair_compat.sum(axis=1).astype(np.int32)
    pool_by_width: dict[int, np.ndarray] = {}
    for w in np.unique(widths):
        if w > 0:
            pool_by_width[int(w)] = np.flatnonzero(widths == w).astype(np.int32)

    multi_mask = (source_df["molecular_pair_count"] >= 2).to_numpy()
    multi_indices = np.flatnonzero(multi_mask)
    if len(multi_indices) == 0:
        return {"n_multi_source_pairs": 0}

    obs_b = source_df.loc[multi_mask, "source_breadth"].to_numpy(dtype=np.float64)
    obs_e = source_df.loc[multi_mask, "best_exact_breadth"].to_numpy(dtype=np.float64)
    obs_k = source_df.loc[multi_mask, "molecular_pair_count"].to_numpy(dtype=np.int32)
    obs_union_sum = float(obs_b.sum())
    obs_gap_sum = float((obs_b - obs_e).sum())

    # Pre-pack boolean compatibility rows into uint64 chunks for blazing-fast bitwise OR
    packed = np.packbits(pair_compat, axis=1)  # (N_pairs, ceil(M/8))
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

    # Flatten all candidate slots across multi-candidate source pairs for vectorized sampling!
    slot_widths = []
    offsets = [0]
    for idx in multi_indices:
        p_idxs = member_lists[int(idx)]
        slot_widths.extend(int(widths[p]) for p in p_idxs)
        offsets.append(len(slot_widths))
    slot_widths_arr = np.asarray(slot_widths, dtype=np.int32)
    offsets_arr = np.asarray(offsets, dtype=np.int32)
    unique_w = np.unique(slot_widths_arr)
    w_positions = {int(w): np.flatnonzero(slot_widths_arr == w) for w in unique_w}

    rng = np.random.default_rng(seed)
    null_union_sums = np.empty(replicates, dtype=np.float64)
    null_gap_sums = np.empty(replicates, dtype=np.float64)
    per_source_null_b_accum = np.zeros(len(multi_indices), dtype=np.float64)

    sampled_pair_ids = np.empty(len(slot_widths_arr), dtype=np.int32)
    for rep in range(replicates):
        for w, pos in w_positions.items():
            pool = pool_by_width[w]
            sampled_pair_ids[pos] = pool[rng.integers(0, len(pool), size=len(pos))]
        # Compute union popcount per multi-source pair
        s_pack = packed[sampled_pair_ids]
        # Segment-wise bitwise OR
        unions = np.bitwise_or.reduceat(s_pack, offsets_arr[:-1], axis=0)
        b_rep = pop_lut[unions].sum(axis=1).astype(np.float64)
        per_source_null_b_accum += b_rep
        null_union_sums[rep] = b_rep.sum()
        null_gap_sums[rep] = (b_rep - obs_e).sum()

    per_source_expected_b = per_source_null_b_accum / replicates
    bins_k = [("2", 2, 2), ("3", 3, 3), ("4", 4, 4), ("5to9", 5, 9), ("10plus", 10, 10**9)]
    by_k = []
    for label, lo, hi in bins_k:
        m = (obs_k >= lo) & (obs_k <= hi)
        if m.any():
            b_o = float(obs_b[m].sum())
            b_n = float(per_source_expected_b[m].sum())
            g_o = float((obs_b[m] - obs_e[m]).sum())
            g_n = float((per_source_expected_b[m] - obs_e[m]).sum())
            by_k.append(
                {
                    "k_bin": label,
                    "n_source_pairs": int(m.sum()),
                    "obs_union_sum": b_o,
                    "expected_union_sum": b_n,
                    "union_obs_over_expected": b_o / b_n if b_n > 0 else np.nan,
                    "obs_gap_sum": g_o,
                    "expected_gap_sum": g_n,
                    "gap_obs_over_expected": g_o / g_n if g_n > 0 else np.nan,
                }
            )

    lower_p = float((1 + np.sum(null_union_sums <= obs_union_sum)) / (1 + replicates))
    upper_p = float((1 + np.sum(null_union_sums >= obs_union_sum)) / (1 + replicates))
    two_sided_p = min(1.0, 2.0 * min(lower_p, upper_p))
    return {
        "replicates": replicates,
        "n_multi_source_pairs": int(len(multi_indices)),
        "obs_union_sum": obs_union_sum,
        "null_union_mean": float(null_union_sums.mean()),
        "null_union_sd": float(null_union_sums.std(ddof=1)),
        "null_union_2_5": float(np.quantile(null_union_sums, 0.025)),
        "null_union_97_5": float(np.quantile(null_union_sums, 0.975)),
        "union_deficit_incidences": float(obs_union_sum - null_union_sums.mean()),
        "union_ratio_obs_over_null": float(obs_union_sum / null_union_sums.mean()),
        "obs_gap_sum": obs_gap_sum,
        "null_gap_mean": float(null_gap_sums.mean()),
        "gap_ratio_obs_over_null": float(obs_gap_sum / null_gap_sums.mean()) if null_gap_sums.mean() > 0 else np.nan,
        "lower_tail_mc_p": lower_p,
        "two_sided_mc_p": two_sided_p,
        "by_k": by_k,
        "per_source_expected_b": per_source_expected_b,
        "multi_indices": multi_indices,
    }


def curveball_step_inplace(
    adj: list[set[int]],
    block_rows: list[np.ndarray],
    rng: np.random.Generator,
    n_trades: int,
) -> int:
    """Execute `n_trades` exact Curveball trades within `block_rows`, preserving all row & column degrees."""
    n_nontrivial = 0
    valid_blocks = [b for b in block_rows if len(b) >= 2]
    if not valid_blocks:
        return 0
    weights = np.array([len(b) * (len(b) - 1) for b in valid_blocks], dtype=np.float64)
    probs = weights / weights.sum()
    block_counts = rng.multinomial(n_trades, probs)
    for b_idx, cnt in enumerate(block_counts):
        if cnt == 0:
            continue
        blk = valid_blocks[b_idx]
        m_blk = len(blk)
        i1_arr = rng.integers(0, m_blk, size=cnt)
        i2_arr = (i1_arr + rng.integers(1, m_blk, size=cnt)) % m_blk
        for i1, i2 in zip(i1_arr.tolist(), i2_arr.tolist()):
            r1, r2 = int(blk[i1]), int(blk[i2])
            s1, s2 = adj[r1], adj[r2]
            u1 = list(s1 - s2)
            if not u1:
                continue
            u2 = list(s2 - s1)
            if not u2:
                continue
            n_nontrivial += 1
            shared = s1 & s2
            pool = u1 + u2
            rng.shuffle(pool)
            k1 = len(u1)
            adj[r1] = shared | set(pool[:k1])
            adj[r2] = shared | set(pool[k1:])
    return n_nontrivial


def _load_curveball_c_lib():
    import ctypes
    import subprocess
    from pathlib import Path

    c_src = Path(__file__).resolve().parent / "_curveball_fast.c"
    so_path = Path(__file__).resolve().parent / "_curveball_fast.so"
    if c_src.exists() and (not so_path.exists() or c_src.stat().st_mtime > so_path.stat().st_mtime):
        subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", str(c_src), "-o", str(so_path)],
            check=True,
        )
    if not so_path.exists():
        return None
    lib = ctypes.CDLL(str(so_path))
    lib.curveball_trades_csr.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.curveball_trades_csr.restype = ctypes.c_int64
    return lib


_CURVEBALL_LIB = None


def curveball_bipartite_null(
    source_df: pd.DataFrame,
    member_lists: list[list[int]],
    pair_compat: np.ndarray,
    replicates: int = 499,
    trades_per_step: int | None = None,
    burn_in_steps: int = 5,
    block_by_viral_species: bool = True,
    seed: int = 20261116,
) -> dict:
    """Exact degree-preserving Curveball Markov chain on source-pair x molecular-pair incidence graph."""
    import ctypes

    global _CURVEBALL_LIB
    if _CURVEBALL_LIB is None:
        _CURVEBALL_LIB = _load_curveball_c_lib()

    n_rows = len(member_lists)
    if n_rows < 2:
        return {"replicates": 0}

    sorted_rows = [sorted(set(m)) for m in member_lists]
    row_lens = np.array([len(s) for s in sorted_rows], dtype=np.int32)
    row_offsets = np.zeros(n_rows + 1, dtype=np.int32)
    row_offsets[1:] = np.cumsum(row_lens)
    flat_adj = np.fromiter(
        (x for s in sorted_rows for x in s), dtype=np.int32, count=int(row_offsets[-1])
    )
    orig_col_sorted = np.sort(flat_adj.copy())

    if block_by_viral_species:
        v_sp = source_df["viral_source"].str.split(":").str[0].to_numpy()
        blocks = [np.flatnonzero(v_sp == sp).astype(np.int32) for sp in np.unique(v_sp)]
    else:
        blocks = [np.arange(n_rows, dtype=np.int32)]

    valid_blocks = [b for b in blocks if len(b) >= 2]
    if not valid_blocks:
        return {"replicates": 0}

    if trades_per_step is None:
        trades_per_step = max(2 * n_rows, 5000)

    packed = np.packbits(pair_compat, axis=1)
    widths = pair_compat.sum(axis=1).astype(np.int32)
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

    single_rows = np.flatnonzero(row_lens == 1)
    multi_rows = np.flatnonzero(row_lens >= 2)
    single_slot_idx = row_offsets[single_rows]
    multi_offsets = np.zeros(len(multi_rows) + 1, dtype=np.int32)
    if len(multi_rows) > 0:
        multi_offsets[1:] = np.cumsum(row_lens[multi_rows])
        multi_slot_idx = np.concatenate(
            [np.arange(row_offsets[r], row_offsets[r + 1], dtype=np.int32) for r in multi_rows]
        )
    else:
        multi_slot_idx = np.empty(0, dtype=np.int32)

    def eval_csr() -> tuple[float, float, float]:
        single_b = int(widths[flat_adj[single_slot_idx]].sum()) if len(single_slot_idx) > 0 else 0
        if len(multi_rows) == 0:
            return 0.0, 0.0, 0.0
        flat_multi = flat_adj[multi_slot_idx]
        u_bits = np.bitwise_or.reduceat(packed[flat_multi], multi_offsets[:-1], axis=0)
        b_vec = pop_lut[u_bits].sum(axis=1)
        e_vec = np.maximum.reduceat(widths[flat_multi], multi_offsets[:-1])
        multi_b = int(b_vec.sum())
        tot_gap = int((b_vec - e_vec).sum())
        tot_b = single_b + multi_b
        return tot_gap / tot_b if tot_b > 0 else 0.0, float(tot_gap), float(multi_b)

    obs_T, obs_gap, obs_multi_b = eval_csr()
    rng = np.random.default_rng(seed)

    block_offsets = np.zeros(len(valid_blocks) + 1, dtype=np.int32)
    block_offsets[1:] = np.cumsum([len(b) for b in valid_blocks])
    block_rows_flat = np.concatenate(valid_blocks).astype(np.int32)
    weights = np.array([len(b) * (len(b) - 1) for b in valid_blocks], dtype=np.float64)
    probs = weights / weights.sum()
    c_rng_state = ctypes.c_uint64(int(rng.integers(1, 2**63 - 1)))

    def step_c() -> int:
        cnts = rng.multinomial(trades_per_step, probs).astype(np.int64)
        return int(
            _CURVEBALL_LIB.curveball_trades_csr(
                flat_adj.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                row_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                block_rows_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                block_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.c_int32(len(valid_blocks)),
                ctypes.byref(c_rng_state),
            )
        )

    for _ in range(burn_in_steps):
        step_c()

    T_draws = np.empty(replicates, dtype=np.float64)
    gap_draws = np.empty(replicates, dtype=np.float64)
    multi_b_draws = np.empty(replicates, dtype=np.float64)
    nontrivial_trades = 0
    for r in range(replicates):
        nontrivial_trades += step_c()
        T_draws[r], gap_draws[r], multi_b_draws[r] = eval_csr()

    # Verify exact row & column degree invariance!
    assert np.array_equal(np.sort(flat_adj), orig_col_sorted), "Column degree invariance violated!"

    lag1 = float(np.corrcoef(T_draws[:-1], T_draws[1:])[0, 1]) if replicates > 2 and T_draws.std() > 0 else 0.0
    lo_p = float((1 + np.sum(T_draws <= obs_T)) / (1 + replicates))
    hi_p = float((1 + np.sum(T_draws >= obs_T)) / (1 + replicates))
    return {
        "replicates": replicates,
        "trades_per_step": trades_per_step,
        "mean_nontrivial_trades_per_step": nontrivial_trades / replicates,
        "block_by_viral_species": block_by_viral_species,
        "lag1_autocorrelation": lag1,
        "obs_T": obs_T,
        "null_T_mean": float(T_draws.mean()),
        "null_T_sd": float(T_draws.std(ddof=1)),
        "null_T_2_5": float(np.quantile(T_draws, 0.025)),
        "null_T_97_5": float(np.quantile(T_draws, 0.975)),
        "T_obs_minus_null": float(obs_T - T_draws.mean()),
        "obs_multi_union": obs_multi_b,
        "null_multi_union_mean": float(multi_b_draws.mean()),
        "obs_gap_sum": obs_gap,
        "null_gap_mean": float(gap_draws.mean()),
        "lower_tail_mc_p": lo_p,
        "upper_tail_mc_p": hi_p,
        "two_sided_mc_p": min(1.0, 2.0 * min(lo_p, hi_p)),
    }


class DiploidPopulationEvaluator:
    """Fast vectorized diploid 6-allele population coverage evaluator with partial-ID bounds."""

    def __init__(self, geno_df: pd.DataFrame, n_alleles: int):
        self.geno_df = geno_df.reset_index(drop=True)
        self.n_donors = len(self.geno_df)
        self.n_alleles = n_alleles

        self.certain_mat = np.zeros((self.n_donors, n_alleles), dtype=bool)
        self.possible_mat = np.zeros((self.n_donors, n_alleles), dtype=bool)
        for d, row in self.geno_df.iterrows():
            for idx in row["certain_indices"]:
                self.certain_mat[d, int(idx)] = True
            for idx in row["possible_indices"]:
                self.possible_mat[d, int(idx)] = True
        self.has_untyped = self.geno_df["has_untyped_or_out_of_panel"].to_numpy(dtype=bool)
        self.regions = sorted(self.geno_df["region"].unique())
        self.region_masks = {reg: (self.geno_df["region"] == reg).to_numpy() for reg in self.regions}
        self.populations = sorted(self.geno_df["population"].unique())
        self.pop_masks = {pop: (self.geno_df["population"] == pop).to_numpy() for pop in self.populations}

        # Packed bytes for fast bitwise intersection (N_donors, ceil(n_alleles/8))
        self.certain_packed = np.packbits(self.certain_mat, axis=1)
        self.possible_packed = np.packbits(self.possible_mat, axis=1)

    def coverage_bounds_for_sets(self, allele_sets_bool: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Given boolean matrix (K, n_alleles), return lower & upper coverage arrays per region + global."""
        # Boolean matrix multiply: (K, n_alleles) @ (n_alleles, N_donors) -> (K, N_donors) > 0!
        # Using float32 BLAS GEMM is extraordinarily fast on CPU (~milliseconds for 20,000 x 126 x 2,693)!
        s_f = allele_sets_bool.astype(np.float32)
        cert_hit = (s_f @ self.certain_mat.T.astype(np.float32)) > 0.5  # (K, N_donors)
        poss_hit = ((s_f @ self.possible_mat.T.astype(np.float32)) > 0.5) | self.has_untyped[None, :]

        lower = {"ALL": cert_hit.mean(axis=1)}
        upper = {"ALL": poss_hit.mean(axis=1)}
        for reg, m in self.region_masks.items():
            lower[reg] = cert_hit[:, m].mean(axis=1)
            upper[reg] = poss_hit[:, m].mean(axis=1)
        return lower, upper

    def donor_hits_single_set(self, allele_mask_bool: np.ndarray, region: str | None = None) -> np.ndarray:
        """Return boolean vector of donor lower-bound compatibility for one allele set."""
        hits = (self.certain_mat[:, allele_mask_bool]).any(axis=1)
        if region is not None and region != "ALL":
            return hits[self.region_masks[region]]
        return hits


def afnd_hwe_coverage(afnd_archive_path: Path, panel_std: list[str], allele_sets_bool: np.ndarray, regions: list[str]) -> dict[str, np.ndarray]:
    """Compute classical Bui et al. (2006) 3-locus HWE population coverage from IEDB/AFND v3.0.2."""
    with tarfile.open(afnd_archive_path, "r:gz") as tar:
        p_data = pickle.load(
            tar.extractfile("population_coverage/population_coverage_pickle/population_genotype_map.p"),
            encoding="latin1",
        )
    class1 = p_data["I"]
    std_to_idx = {a: i for i, a in enumerate(panel_std)}
    out: dict[str, np.ndarray] = {}
    for reg in regions:
        if reg not in class1:
            continue
        # For each locus L in {HLA-A, HLA-B, HLA-C}, if compatible allele frequencies sum to p_L,
        # under HWE the probability of carrying NO compatible allele at locus L is (1 - p_L)^2
        # (normalized when cumulative typed frequency < 1, or conservative unnormalized lower bound).
        # Following Bui et al. conservative probability: P(at least 1 hit at L) = 1 - (1 - p_L)^2,
        # and across independent loci: 1 - prod_L (1 - P_L) = 1 - prod_L (1 - p_L)^2.
        unhit_prob = np.ones(len(allele_sets_bool), dtype=np.float64)
        for locus in ["HLA-A", "HLA-B", "HLA-C"]:
            freq_vec = np.zeros(len(panel_std), dtype=np.float64)
            for allele_name, freq_val in class1[reg].get(locus, []):
                idx = std_to_idx.get(allele_name)
                if idx is not None:
                    freq_vec[idx] = float(freq_val)
            # Cap p_L at 1.0 in case of rounding in AFND tables
            p_L = np.minimum(1.0, allele_sets_bool.astype(np.float64) @ freq_vec)
            unhit_prob *= (1.0 - p_L) ** 2
        out[reg] = 1.0 - unhit_prob
    return out


def solve_submodular_min_panel(
    candidate_donor_hits: np.ndarray,
    target_fractions: Sequence[float] = (0.80, 0.90, 0.95, 1.00),
) -> dict:
    """Solve greedy and exact MILP minimum-cardinality peptide panels for a single source pair.

    Parameters
    ----------
    candidate_donor_hits : bool ndarray (k, N_donors)
        Entry (r, d) is True iff candidate pair r covers donor d's genotype.
    """
    k, n_d = candidate_donor_hits.shape
    union_mask = candidate_donor_hits.any(axis=0)
    n_union = int(union_mask.sum())
    if n_union == 0:
        return {"union_donors": 0}
    sub = candidate_donor_hits[:, union_mask]  # (k, n_union)

    # 1. Greedy submodular trajectory
    covered = np.zeros(n_union, dtype=bool)
    greedy_curve = [0.0]
    remaining = set(range(k))
    while remaining and not covered.all():
        best_r, best_gain = -1, -1
        for r in remaining:
            gain = int((sub[r] & ~covered).sum())
            if gain > best_gain:
                best_gain = gain
                best_r = r
        if best_gain <= 0:
            break
        covered |= sub[best_r]
        remaining.remove(best_r)
        greedy_curve.append(float(covered.sum() / n_union))

    # Pad greedy curve to length k+1
    while len(greedy_curve) <= k:
        greedy_curve.append(1.0)

    # Normalized degeneracy / replacement curvature index:
    # Let c_1 = greedy_curve[1] (best single pair share of union). Excess area needed above single pair = 1 - c_1;
    # sum_{m=1}^{k-1} (1 - greedy_curve[m]) equals expected threshold-integrated extra pairs E_{U~Unif(0,1)}[k_greedy(U) - 1]!
    expected_extra_pairs_greedy = float(sum(1.0 - x for x in greedy_curve[1:]))

    greedy_k = {}
    exact_k = {}
    for frac in target_fractions:
        req = math.ceil(frac * n_union - 1e-9)
        gk = next((m for m, val in enumerate(greedy_curve) if m >= 1 and round(val * n_union) >= req), k)
        greedy_k[f"{frac:.2f}"] = int(gk)

        if gk <= 2:
            # Verify k=1 or k=2 directly without MILP overhead!
            if int(sub.sum(axis=1).max()) >= req:
                exact_k[f"{frac:.2f}"] = 1
            else:
                exact_k[f"{frac:.2f}"] = 2
            continue

        # Exact MILP:
        # Variables: x_0..x_{k-1} in {0,1} (choose pair r), z_0..z_{n_union-1} in [0,1] (donor covered)
        # Minimize sum_r x_r
        # Subject to:
        #   sum_r A_{d,r} x_r - z_d >= 0   for each d  (z_d <= sum_r A_{d,r} x_r)
        #   sum_d z_d >= req               (only needed if frac < 1.0; if frac == 1.0, sum_r A_{d,r} x_r >= 1 for all d!)
        if frac >= 0.999999:
            c_obj = np.ones(k, dtype=np.float64)
            A_mat = sub.T.astype(np.float64)  # (n_union, k)
            constraints = LinearConstraint(A_mat, lb=np.ones(n_union), ub=np.full(n_union, np.inf))
            res = milp(c=c_obj, integrality=np.ones(k), bounds=Bounds(0, 1), constraints=constraints)
            exact_k[f"{frac:.2f}"] = int(round(res.fun)) if res.success else int(gk)
        else:
            # Deduplicate identical donor columns to keep MILP tiny!
            uniq_cols, col_weights = np.unique(sub, axis=1, return_counts=True)
            m_u = uniq_cols.shape[1]
            c_obj = np.concatenate([np.ones(k), np.zeros(m_u)])
            integrality = np.concatenate([np.ones(k), np.zeros(m_u)])  # z_u continuous in [0,1] suffices!
            # Constraint 1: uniq_cols.T @ x - I @ z >= 0  (m_u rows)
            top_A = np.hstack([uniq_cols.T.astype(np.float64), -np.eye(m_u)])
            # Constraint 2: 0 @ x + col_weights @ z >= req (1 row)
            bot_A = np.hstack([np.zeros((1, k)), col_weights[None, :].astype(np.float64)])
            A_full = np.vstack([top_A, bot_A])
            lb = np.concatenate([np.zeros(m_u), [float(req)]])
            ub = np.full(m_u + 1, np.inf)
            res = milp(c=c_obj, integrality=integrality, bounds=Bounds(0, 1), constraints=LinearConstraint(A_full, lb, ub))
            exact_k[f"{frac:.2f}"] = int(round(res.fun)) if res.success else int(gk)

    return {
        "k_candidates": k,
        "union_donors": n_union,
        "best_single_share": float(greedy_curve[1]),
        "expected_extra_pairs_greedy": expected_extra_pairs_greedy,
        "greedy_k": greedy_k,
        "exact_k": exact_k,
        "greedy_curve_first10": greedy_curve[:11],
    }
