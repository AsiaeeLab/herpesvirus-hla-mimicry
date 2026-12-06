#!/usr/bin/env python3
"""Exact molecular-pair reuse and source-protein replacement.

Predictions are input data. This module neither calls a predictor nor equates a
rank/similarity score with recognition or disease probability. All sequence
coordinates in public input/output tables are one based; Python slices are
zero based. Missing ranks remain NaN.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
CENTRAL_SLICES = {"central47": slice(3, 7), "central38": slice(2, 8)}


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, sep="\t")


def write_table(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        frame.to_parquet(path, index=False, compression="zstd")
    else:
        frame.to_csv(path, sep="\t", index=False)


def validate_peptides(peptides: Iterable[str]) -> None:
    invalid = [p for p in peptides if not isinstance(p, str) or len(p) != 9 or not set(p) <= AMINO_ACIDS]
    if invalid:
        raise ValueError(f"Expected unmodified canonical nine-mers; invalid examples: {invalid[:5]}")


def rank_matrix(predictions: pd.DataFrame, peptides: list[str] | None = None,
                alleles: list[str] | None = None, rank_column: str = "rank") -> tuple[list[str], list[str], np.ndarray]:
    """Pivot with explicit NaNs; conflicting duplicate predictions are errors."""
    required = {"peptide", "allele", rank_column}
    if not required <= set(predictions):
        raise ValueError(f"Missing prediction columns {required - set(predictions)}")
    frame = predictions[["peptide", "allele", rank_column]].copy()
    validate_peptides(frame.peptide.unique())
    frame[rank_column] = pd.to_numeric(frame[rank_column], errors="raise")
    if (frame[rank_column].dropna() < 0).any():
        raise ValueError("Percentile ranks must be nonnegative")
    groups = frame.groupby(["peptide", "allele"], sort=False)[rank_column]
    if (groups.nunique(dropna=False) > 1).any():
        raise ValueError("Conflicting duplicate peptide/allele predictions")
    frame = frame.drop_duplicates(["peptide", "allele"])
    peptides = sorted(frame.peptide.unique()) if peptides is None else list(peptides)
    alleles = sorted(frame.allele.unique()) if alleles is None else list(alleles)
    if len(alleles) > 63:
        raise ValueError("Bitmask implementation supports at most 63 HLA columns")
    wide = frame.pivot(index="peptide", columns="allele", values=rank_column)
    ranks = wide.reindex(index=peptides, columns=alleles).to_numpy(dtype=np.float32)
    return peptides, alleles, ranks


def compatibility_masks(ranks: np.ndarray, threshold: float) -> np.ndarray:
    if ranks.ndim != 2 or ranks.shape[1] > 63:
        raise ValueError("Expected peptide/pair x HLA matrix with <=63 HLA columns")
    bits = np.left_shift(np.uint64(1), np.arange(ranks.shape[1], dtype=np.uint64))
    return ((np.isfinite(ranks) & (ranks <= threshold)).astype(np.uint64) * bits).sum(axis=1, dtype=np.uint64)


def popcounts(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.uint64)
    return np.unpackbits(values.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1).astype(np.int16)


def _matching_key(peptide: str, mode: str) -> str:
    if mode in CENTRAL_SLICES:
        return peptide[CENTRAL_SLICES[mode]]
    if mode == "full":
        return peptide
    if mode == "anchor29":
        return peptide[1] + peptide[8]
    raise ValueError(f"Unknown similarity mode {mode}")


def enumerate_pairs(self_peptides: list[str], viral_peptides: list[str],
                    self_ranks: np.ndarray, viral_ranks: np.ndarray,
                    mode: str = "central47", threshold: float = 2.,
                    max_candidate_pairs: int = 30_000_000,
                    require_joint: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
    """Exhaustive indexed equality search, without a top-k biological filter.

    Inputs must be unique molecular sequences on each side. Only peptides that
    bind at least one HLA at `threshold` can participate in a jointly compatible
    pair. Removing the others is exact for breadth at this threshold or below.
    The safety guard aborts rather than retaining an arbitrary subset.
    """
    validate_peptides(self_peptides)
    validate_peptides(viral_peptides)
    if len(set(self_peptides)) != len(self_peptides) or len(set(viral_peptides)) != len(viral_peptides):
        raise ValueError("Peptide lists must contain distinct molecular sequences")
    if self_ranks.shape[0] != len(self_peptides) or viral_ranks.shape[0] != len(viral_peptides):
        raise ValueError("Rank row count and peptide count differ")
    if self_ranks.shape[1] != viral_ranks.shape[1]:
        raise ValueError("HLA columns differ")
    sm = compatibility_masks(self_ranks, threshold)
    vm = compatibility_masks(viral_ranks, threshold)
    left: dict[str, list[int]] = defaultdict(list)
    right: dict[str, list[int]] = defaultdict(list)
    for i in np.flatnonzero(sm):
        left[_matching_key(self_peptides[i], mode)].append(int(i))
    for i in np.flatnonzero(vm):
        right[_matching_key(viral_peptides[i], mode)].append(int(i))
    keys = sorted(left.keys() & right.keys())
    raw_count = sum(len(left[k]) * len(right[k]) for k in keys)
    if raw_count > max_candidate_pairs:
        raise MemoryError(f"Exact retrieval has {raw_count:,} pairs, exceeding explicit safety limit "
                          f"{max_candidate_pairs:,}; increase resources or change the stated study scope. No pairs were truncated.")
    ix, iy = [], []
    for key in keys:
        a = np.repeat(np.asarray(left[key], dtype=np.int32), len(right[key]))
        b = np.tile(np.asarray(right[key], dtype=np.int32), len(left[key]))
        if require_joint:
            keep = (sm[a] & vm[b]) != 0
            a, b = a[keep], b[keep]
        if len(a):
            ix.append(a)
            iy.append(b)
    ii = np.concatenate(ix) if ix else np.array([], dtype=np.int32)
    jj = np.concatenate(iy) if iy else np.array([], dtype=np.int32)
    counts = {"self_sequences": len(self_peptides), "viral_sequences": len(viral_peptides),
              "self_union_binders": int(np.count_nonzero(sm)), "viral_union_binders": int(np.count_nonzero(vm)),
              "matched_sequence_keys": len(keys), "similarity_pairs_before_joint_filter": raw_count,
              "pairs_after_joint_filter": len(ii), "mode": mode, "retrieval_threshold": threshold,
              "require_joint": require_joint, "retrieval_recall_within_defined_equality_rule": 1.0,
              "retrieval_recall_note": "Exact by construction; does not quantify recall of functional cross-reactivity."}
    return ii, jj, counts


def sequence_entropy(sequence: str) -> float:
    counts = np.asarray(list(Counter(sequence).values()), dtype=float)
    probabilities = counts/counts.sum()
    return float(-(probabilities*np.log2(probabilities)).sum())


def pair_features(self_sequences: list[str], viral_sequences: list[str]) -> pd.DataFrame:
    if len(self_sequences) != len(viral_sequences):
        raise ValueError("Pair sequence arrays differ in length")
    rows = []
    try:
        from Bio.Align import substitution_matrices
        blosum = substitution_matrices.load("BLOSUM62")
    except ImportError:
        blosum = None
    for s, v in zip(self_sequences, viral_sequences):
        same = [a == b for a, b in zip(s, v)]
        row = {"self_peptide": s, "viral_peptide": v,
               "full_identity": sum(same), "central47_identity": sum(same[3:7]),
               "central38_identity": sum(same[2:8]), "anchor29_identity": int(same[1]) + int(same[8]),
               "identical_sequences": s == v,
               "self_entropy9": sequence_entropy(s), "viral_entropy9": sequence_entropy(v),
               "central47_distinct_amino_acids": len(set(s[3:7]))}
        if blosum is not None:
            scores = [float(blosum[a, b]) for a, b in zip(s, v)]
            row.update(full_blosum62=sum(scores), central47_blosum62=sum(scores[3:7]),
                       central38_blosum62=sum(scores[2:8]))
        rows.append(row)
    return pd.DataFrame(rows, columns=None if rows else ["self_peptide", "viral_peptide", "full_identity",
                                                        "central47_identity", "central38_identity", "anchor29_identity",
                                                        "identical_sequences"])


def prepare_mapping(frame: pd.DataFrame, peptides: list[str], ranks: np.ndarray,
                    threshold: float = 2.) -> pd.DataFrame:
    """One graph edge per peptide/source, retaining multi-source peptides.

    Position-level mappings are not changed in the original input. Repeated
    occurrences within the same source do not enlarge the molecular search.
    """
    need = {"peptide", "protein_id", "species"}
    if not need <= set(frame):
        raise ValueError(f"Missing mapping columns {need - set(frame)}")
    p_to_i = {p: i for i, p in enumerate(peptides)}
    out = frame.loc[frame.peptide.isin(p_to_i)].copy()
    out["peptide_index"] = out.peptide.map(p_to_i).astype(np.int32)
    out["protein_id"] = out.protein_id.astype(str)
    # Species-qualified source identities protect against accession collisions.
    out["source_id"] = out.species.astype(str) + ":" + out.protein_id
    out = out.drop_duplicates(["peptide_index", "source_id"]).reset_index(drop=True)
    masks = compatibility_masks(ranks, threshold)
    out["binding_mask"] = masks[out.peptide_index.to_numpy()]
    out = out.loc[out.binding_mask != 0].reset_index(drop=True)
    out.attrs["binding_threshold"] = float(threshold)
    return out


def mapping_lists(mapping: pd.DataFrame, n_peptides: int) -> tuple[list[list[str]], dict[str, dict]]:
    lists: list[list[str]] = [[] for _ in range(n_peptides)]
    metadata = {}
    for row in mapping.itertuples(index=False):
        lists[int(row.peptide_index)].append(row.source_id)
        metadata[row.source_id] = {"protein_id": row.protein_id, "species": row.species}
    return lists, metadata


def source_architecture(pair_self: np.ndarray, pair_viral: np.ndarray, pair_ranks: np.ndarray,
                        self_mapping: pd.DataFrame, viral_mapping: pd.DataFrame,
                        threshold: float = 2., continuous: bool = True) -> tuple[pd.DataFrame, np.ndarray | None, dict]:
    """Re-run source grouping and source selection for observed or null maps.

    B is source union breadth, E the greatest breadth of a single constituent
    molecular pair, and B-E the minimum number of compatible HLA columns that
    cannot be covered by any one fixed pair. The gap is not itself evidence of
    enrichment: source-selection nulls are required.
    """
    n_self = max(int(self_mapping.peptide_index.max()) + 1 if len(self_mapping) else 0,
                 int(pair_self.max()) + 1 if len(pair_self) else 0)
    n_viral = max(int(viral_mapping.peptide_index.max()) + 1 if len(viral_mapping) else 0,
                  int(pair_viral.max()) + 1 if len(pair_viral) else 0)
    smap, _ = mapping_lists(self_mapping, n_self)
    vmap, _ = mapping_lists(viral_mapping, n_viral)
    masks = compatibility_masks(pair_ranks, threshold)
    widths = popcounts(masks)
    # Dict values are mask union, largest exact breadth, number of molecular
    # pairs, and (optional) per-HLA selected-pair minimum continuous score.
    result: dict[tuple[str, str], list] = {}
    for j, (si, vi) in enumerate(zip(pair_self, pair_viral)):
        if masks[j] == 0:
            continue
        for u in smap[int(si)]:
            for v in vmap[int(vi)]:
                key = (u, v)
                if key not in result:
                    result[key] = [int(masks[j]), int(widths[j]), 1,
                                   pair_ranks[j].copy() if continuous else None]
                else:
                    entry = result[key]
                    entry[0] |= int(masks[j])
                    entry[1] = max(entry[1], int(widths[j]))
                    entry[2] += 1
                    if continuous:
                        # fmin keeps a measured competitor where another pair is
                        # missing; NaN remains only if every competitor is missing.
                        np.fmin(entry[3], pair_ranks[j], out=entry[3])
    rows, score_rows = [], []
    for (u, v), (mask, exact, count, scores) in sorted(result.items()):
        breadth = mask.bit_count()
        rows.append((u, v, breadth, exact, breadth - exact, (breadth - exact) / breadth,
                     count, mask))
        if continuous:
            score_rows.append(scores)
    out = pd.DataFrame(rows, columns=["self_source", "viral_source", "source_breadth", "best_exact_breadth",
                                      "replacement_gap", "replacement_fraction", "molecular_pair_count", "hla_mask"])
    if len(out):
        out["hla_mask"] = out.hla_mask.astype(np.uint64)
    all_source_pairs = self_mapping.source_id.nunique() * viral_mapping.source_id.nunique()
    total_breadth = int(out.source_breadth.sum())
    total_gap = int(out.replacement_gap.sum())
    broad = out.source_breadth >= 2
    summary = {"threshold": threshold, "eligible_self_sources": int(self_mapping.source_id.nunique()),
               "eligible_viral_sources": int(viral_mapping.source_id.nunique()),
               "eligible_source_pair_denominator": int(all_source_pairs),
               "source_pairs_with_joint_compatibility": len(out),
               "source_pairs_with_breadth_at_least_2": int(broad.sum()),
               "source_pairs_requiring_replacement": int((out.replacement_gap > 0).sum()),
               "source_hla_incidence": total_breadth, "replacement_hla_incidence": total_gap,
               "replacement_burden": total_gap / total_breadth if total_breadth else float("nan"),
               "replacement_source_fraction_among_broad": float((out.loc[broad, "replacement_gap"] > 0).mean()) if broad.any() else float("nan"),
               "mean_gap_all_eligible_source_pairs": total_gap / all_source_pairs if all_source_pairs else float("nan"),
               "mean_gap_among_compatible_source_pairs": float(out.replacement_gap.mean()) if len(out) else float("nan"),
               "replacement_source_fraction_among_compatible": float((out.replacement_gap > 0).mean()) if len(out) else float("nan"),
               "mean_source_union_breadth": float(out.source_breadth.mean()) if len(out) else float("nan"),
               "mean_molecular_pairs_per_compatible_source": float(out.molecular_pair_count.mean()) if len(out) else float("nan"),
               "missing_pair_hla_cells": int(np.isnan(pair_ranks).sum()),
               "breadth_interpretation": "lower bound if any relevant ranks are missing"}
    bins = {"1": (1, 1), "2": (2, 2), "3to4": (3, 4), "5to9": (5, 9), "10plus": (10, np.inf)}
    for label, (low, high) in bins.items():
        subset = out.loc[out.molecular_pair_count.between(low, high)]
        denom = int(subset.source_breadth.sum())
        summary[f"pair_count_bin_{label}_source_pairs"] = len(subset)
        summary[f"pair_count_bin_{label}_replacement_burden"] = float(subset.replacement_gap.sum()/denom) if denom else float("nan")
        summary[f"pair_count_bin_{label}_mean_gap"] = float(subset.replacement_gap.mean()) if len(subset) else float("nan")
    if len(out) > 2:
        # Descriptive dependence only. Source pairs are dependent; no nominal
        # row-wise correlation p-values are reported.
        summary["descriptive_spearman_gap_vs_pair_count"] = float(out.replacement_gap.corr(out.molecular_pair_count, method="spearman"))
        summary["descriptive_spearman_gap_vs_union_breadth"] = float(out.replacement_gap.corr(out.source_breadth, method="spearman"))
    matrix = np.vstack(score_rows).astype(np.float32) if continuous and score_rows else np.empty((0, pair_ranks.shape[1]), dtype=np.float32) if continuous else None
    return out, matrix, summary


def _quantile_bins(values: pd.Series, n_bins: int = 3) -> pd.Series:
    """Equal values stay together; missing is its own stratum."""
    values = pd.to_numeric(values, errors="coerce")
    out = pd.Series("missing", index=values.index, dtype=object)
    good = values.notna()
    if good.any():
        cuts = np.unique(np.nanquantile(values[good], np.linspace(0, 1, n_bins + 1)[1:-1]))
        out.loc[good] = np.searchsorted(cuts, values[good], side="right").astype(str)
    return out


def add_null_strata(mapping: pd.DataFrame, matched: bool = False) -> tuple[pd.DataFrame, dict]:
    """Freeze molecular bundle strata, keeping complete source neighborhoods.

    Basic strata fix the complete cross-HLA binding bitmask and the multiset of
    source species (therefore also mapping multiplicity). Matched strata add the
    multiset of joint source-feature bins. Missing features form explicit bins.
    """
    out = mapping.copy()
    parts = [out.species.astype(str)]
    used, absent = [], []
    if matched:
        fields = ["protein_length", "abundance", "composition_pc1", "low_complexity_fraction"]
        for field in fields:
            if field not in out:
                absent.append(field)
                continue
            conflict = out.groupby("source_id")[field].nunique(dropna=False)
            if (conflict > 1).any():
                raise ValueError(f"Inconsistent source metadata: {field}")
            source_values = out.drop_duplicates("source_id").set_index("source_id")[field]
            binned = _quantile_bins(source_values, 3 if field != "low_complexity_fraction" else 2)
            parts.append(out.source_id.map(binned))
            used.append(field)
    key = parts[0]
    for item in parts[1:]:
        key = key.str.cat(item, sep="|")
    out["_slot_stratum"] = key
    bundles = out.groupby("peptide_index", sort=False)._slot_stratum.agg(lambda x: ";".join(sorted(x)))
    masks = out.groupby("peptide_index", sort=False).binding_mask.first().astype(str)
    bundle_keys = masks.str.cat(bundles, sep="::")
    out["null_stratum"] = out.peptide_index.map(bundle_keys)
    out = out.drop(columns="_slot_stratum")
    sizes = bundle_keys.value_counts()
    return out, {"matching_fields_used": used, "matching_fields_absent": absent,
                 "strata": int(len(sizes)), "molecular_bundles": int(len(bundle_keys)),
                 "permutable_molecular_bundles": int(sizes[sizes > 1].sum()),
                 "permutable_bundle_fraction": float(sizes[sizes > 1].sum()/len(bundle_keys)) if len(bundle_keys) else 0.,
                 "singleton_strata": int((sizes == 1).sum()),
                 "maximum_stratum_size": int(sizes.max()) if len(sizes) else 0,
                 "median_stratum_size": float(sizes.median()) if len(sizes) else 0.}


def permute_source_mapping(mapping: pd.DataFrame, rng: np.random.Generator,
                           sweeps: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Uniform within-stratum permutation of complete source-mapping bundles.

    Every molecular peptide's mappings move together. Every source retains its
    total eligible binder count and its count for every cross-HLA binding mask.
    Multi-source neighborhood patterns and molecular mapping degree are retained.
    No finite-switch mixing approximation is used. `sweeps` is ignored and kept
    only for compatibility with early orchestration scripts.
    """
    if "null_stratum" not in mapping:
        raise ValueError("Call add_null_strata before permuting")
    out = mapping.reset_index(drop=True).copy()
    if out.duplicated(["peptide_index", "source_id"]).any():
        raise ValueError("Input map has duplicate molecular peptide/source memberships")
    bundle = out.drop_duplicates("peptide_index").set_index("peptide_index")
    replacement = {}
    for indices in bundle.groupby("null_stratum", sort=False).groups.values():
        indices = np.asarray(indices, dtype=np.int32)
        replacement.update(zip(indices.tolist(), rng.permutation(indices).tolist()))
    old = out.peptide_index.to_numpy(dtype=np.int32)
    new = out.peptide_index.map(replacement).to_numpy(dtype=np.int32)
    out["peptide_index"] = new
    for column in ["peptide", "binding_mask"]:
        out[column] = out.peptide_index.map(bundle[column])
    # Coordinates are the recipient source slot, not a literal position of a
    # naturally occurring shuffled peptide. Rename to avoid a false mapping.
    if "position" in out:
        out = out.rename(columns={"position": "null_recipient_slot_position"})
    unchanged_bundles = sum(int(k == v) for k, v in replacement.items())
    return out, {"molecular_bundles": len(replacement),
                 "moved_molecular_bundles": len(replacement)-unchanged_bundles,
                 "moved_bundle_fraction": 1-unchanged_bundles/len(replacement) if replacement else 0.,
                 "moved_mapping_fraction": float(np.mean(old != new)) if len(old) else 0.,
                 "acceptance_fraction": 1., "method": "uniform within-stratum bundle permutation"}


def randomization_test(pair_self: np.ndarray, pair_viral: np.ndarray, pair_ranks: np.ndarray,
                       self_mapping: pd.DataFrame, viral_mapping: pd.DataFrame,
                       threshold: float = 2., replicates: int = 199, seed: int = 20261110,
                       matched: bool = False, sweeps: int = 5,
                       permute_viral: bool = True) -> tuple[pd.DataFrame, dict]:
    """Monte Carlo conditional source-organization null, with full reselection.

    Permutations are uniform within the prespecified bundle strata. Validity
    is conditional on the source-bundle exchangeability assumption; local
    overlapping-window dependence is not fully preserved by this null.
    """
    if np.isnan(pair_ranks).any():
        raise ValueError("Primary randomization requires complete pair/HLA predictions; audit or restrict missing cases explicitly")
    for name, mapping in [("human", self_mapping), ("viral", viral_mapping)]:
        stored = mapping.attrs.get("binding_threshold")
        if stored is not None and stored != threshold:
            raise ValueError(f"{name} mapping binding masks use threshold {stored}, but null test requests {threshold}")
    sm, sd = add_null_strata(self_mapping, matched)
    vm, vd = add_null_strata(viral_mapping, matched)
    _, _, observed = source_architecture(pair_self, pair_viral, pair_ranks, sm, vm, threshold, False)
    rng = np.random.default_rng(seed)
    rows = []
    for replicate in range(replicates):
        start = time.monotonic()
        sp, sx = permute_source_mapping(sm, rng, sweeps)
        if permute_viral:
            vp, vx = permute_source_mapping(vm, rng, sweeps)
        else:
            vp, vx = vm, {"moved_mapping_fraction": 0., "acceptance_fraction": 0.}
        _, _, stats = source_architecture(pair_self, pair_viral, pair_ranks, sp, vp, threshold, False)
        rows.append({"replicate": replicate, **stats,
                     "self_moved_fraction": sx["moved_mapping_fraction"],
                     "viral_moved_fraction": vx["moved_mapping_fraction"],
                     "self_moved_bundle_fraction": sx.get("moved_bundle_fraction", 0.),
                     "viral_moved_bundle_fraction": vx.get("moved_bundle_fraction", 0.),
                     "wall_seconds": time.monotonic() - start})
        if (replicate + 1) % 25 == 0:
            print(json.dumps({"event": "null_progress", "matched": matched,
                              "replicates_done": replicate+1, "replicates_planned": replicates,
                              "last_replicate_seconds": rows[-1]["wall_seconds"]}), flush=True)
    frame = pd.DataFrame(rows)
    comparisons = {}
    comparison_statistics = ["replacement_burden", "replacement_source_fraction_among_broad", "mean_gap_all_eligible_source_pairs",
                             "source_pairs_requiring_replacement", "source_pairs_with_joint_compatibility",
                             "mean_gap_among_compatible_source_pairs", "replacement_source_fraction_among_compatible"]
    comparison_statistics += [f"pair_count_bin_{b}_replacement_burden" for b in ["1", "2", "3to4", "5to9", "10plus"]]
    for statistic in comparison_statistics:
        null = frame[statistic].to_numpy(dtype=float) if len(frame) else np.array([])
        null = null[np.isfinite(null)]
        obs = observed[statistic]
        comparisons[statistic] = {"observed": obs,
                                 "null_mean": float(null.mean()) if len(null) else None,
                                 "null_2_5_percentile": float(np.quantile(null, .025)) if len(null) else None,
                                 "null_97_5_percentile": float(np.quantile(null, .975)) if len(null) else None,
                                 "observed_minus_null_mean": float(obs-null.mean()) if len(null) else None,
                                 "upper_tail_mc_fraction": float((1+np.sum(null >= obs))/(1+len(null))) if len(null) else None,
                                 "lower_tail_mc_fraction": float((1+np.sum(null <= obs))/(1+len(null))) if len(null) else None,
                                 "two_sided_mc_fraction": min(1., float(2*(1+min(np.sum(null >= obs), np.sum(null <= obs)))/(1+len(null)))) if len(null) else None}
    report = {"null": "binding_profile_and_source_matched" if matched else "binding_profile_matched",
              "replicates": replicates, "seed": seed, "permutation_method": "uniform within-stratum molecular bundle permutation", "permute_viral": permute_viral,
              "self_strata": sd, "viral_strata": vd, "statistics": comparisons,
              "tail_interpretation": "Conditional randomization tail fractions under within-stratum bundle exchangeability; not biological probabilities.",
              "window_dependence_limitation": "Complete mappings of a molecular sequence move together, but contiguous overlapping peptide windows are not jointly permuted. Low-complexity and repeated-core sensitivities are required.",
              "fixed_during_null": "Sequences, pair similarity edges, all predicted ranks, peptide degrees, source binder counts per exact cross-HLA profile, species, and optional source bins.",
              "reselected_during_null": "All source-protein pairs, constituent molecular pairs, best fixed pair, source union, eligible broad-source cohort.",
              "degenerate_null": bool(len(frame) == 0 or frame.replacement_burden.nunique(dropna=False) <= 1),
              "mean_self_moved_bundle_fraction": float(frame.self_moved_bundle_fraction.mean()) if len(frame) else 0.,
              "mean_viral_moved_bundle_fraction": float(frame.viral_moved_bundle_fraction.mean()) if len(frame) else 0.}
    return frame, report


def source_bootstrap(source_frame: pd.DataFrame, replicates: int = 2000,
                     seed: int = 20261110, family_map: dict[str, str] | None = None,
                     source_universe: Iterable[str] | None = None) -> dict:
    """Human-source cluster bootstrap, conditional on the finite viral panel.

    Supply families to resample source families rather than individual proteins.
    This interval does not extrapolate to unobserved pathogen species.
    """
    if len(source_frame) == 0:
        return {"replicates": replicates, "lower": None, "upper": None}
    frame = source_frame.copy()
    frame["cluster"] = frame.self_source.map(family_map).fillna(frame.self_source) if family_map else frame.self_source
    sums_frame = frame.groupby("cluster")[["replacement_gap", "source_breadth"]].sum()
    if source_universe is not None:
        clusters = sorted({family_map.get(s, s) if family_map else s for s in source_universe})
        sums_frame = sums_frame.reindex(clusters, fill_value=0.)
    sums = sums_frame.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    stats = np.empty(replicates)
    for i in range(replicates):
        sample = sums[rng.integers(0, len(sums), size=len(sums))].sum(axis=0)
        stats[i] = sample[0] / sample[1] if sample[1] else np.nan
    return {"replicates": replicates, "clusters": len(sums), "cluster_unit": "source_family" if family_map else "human_source_protein",
            "conditional_on": "Observed viral protein/species panel and predictor.", "statistic": "replacement_burden",
            "zero_incidence_clusters": int(np.sum(sums[:, 1] == 0)),
            "lower": float(np.nanquantile(stats, .025)), "upper": float(np.nanquantile(stats, .975)), "seed": seed}


def _json_dump(data: dict, path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=True) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mapping", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rank-column", default="rank")
    p.add_argument("--top-genes", type=int, default=None)
    p.add_argument("--minimum-entropy", type=float, default=0.)
    p.add_argument("--minimum-core-distinct", type=int, default=1)
    p.add_argument("--exclude-identical", action="store_true")
    p.add_argument("--human-species", default="human")
    p.add_argument("--mode", choices=["central47", "central38", "full", "anchor29"], default="central47")
    p.add_argument("--retrieval-threshold", type=float, default=2.)
    p.add_argument("--thresholds", default="0.5,1,2")
    p.add_argument("--null-replicates", type=int, default=0)
    p.add_argument("--null-sweeps", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261110)
    p.add_argument("--max-candidate-pairs", type=int, default=30_000_000)
    p.add_argument("--rank-description", required=True, help="E.g. NetMHCpan4.2 EL percentile; never substitute another model's scale silently")
    args = p.parse_args()
    start = time.monotonic()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    mapping = read_table(args.mapping)
    if args.top_genes is not None:
        if "selection_rank" not in mapping:
            raise ValueError("--top-genes requires gene selection_rank in source map")
        mapping = mapping.loc[(mapping.species != args.human_species) | (mapping.selection_rank <= args.top_genes)].copy()
    self_peptides = sorted(mapping.loc[mapping.species == args.human_species, "peptide"].unique())
    viral_peptides = sorted(mapping.loc[mapping.species != args.human_species, "peptide"].unique())
    all_peptides = sorted(set(self_peptides) | set(viral_peptides))
    prediction_auxiliary = {}
    if Path(args.predictions).suffix == ".npz":
        with np.load(args.predictions, allow_pickle=False) as data:
            peptide = data["peptides"].astype(str).tolist()
            allele = data["alleles"].astype(str).tolist()
            ranks = np.asarray(data[args.rank_column], dtype=np.float32)
            for name in ["ba_rank", "affinity"]:
                if name in data:
                    prediction_auxiliary[name] = np.asarray(data[name], dtype=np.float32)
        validate_peptides(peptide)
        if len(set(peptide)) != len(peptide):
            raise ValueError("NPZ prediction peptide identities are duplicated")
        if ranks.shape != (len(peptide), len(allele)):
            raise ValueError("NPZ rank shape differs from peptide/HLA arrays")
        if not set(all_peptides) <= set(peptide):
            missing = sorted(set(all_peptides)-set(peptide))
            raise ValueError(f"NPZ missing {len(missing)} mapped peptides, e.g. {missing[:5]}")
    else:
        prediction = read_table(args.predictions)
        peptide, allele, ranks = rank_matrix(prediction, all_peptides, rank_column=args.rank_column)
    pidx = {p: i for i, p in enumerate(peptide)}
    sr = ranks[[pidx[x] for x in self_peptides]]
    vr = ranks[[pidx[x] for x in viral_peptides]]
    ii, jj, counts = enumerate_pairs(self_peptides, viral_peptides, sr, vr, args.mode,
                                     args.retrieval_threshold, args.max_candidate_pairs)
    pair_ranks = np.maximum(sr[ii], vr[jj])
    features = pair_features([self_peptides[i] for i in ii], [viral_peptides[j] for j in jj])
    keep = np.ones(len(features), dtype=bool)
    if len(features):
        keep &= (features.self_entropy9 >= args.minimum_entropy).to_numpy()
        keep &= (features.viral_entropy9 >= args.minimum_entropy).to_numpy()
        keep &= (features.central47_distinct_amino_acids >= args.minimum_core_distinct).to_numpy()
        if args.exclude_identical:
            keep &= ~features.identical_sequences.to_numpy()
    ii, jj, pair_ranks = ii[keep], jj[keep], pair_ranks[keep]
    features = features.loc[keep].reset_index(drop=True)
    counts["pairs_after_prespecified_sensitivity_filters"] = len(features)
    counts["filters"] = {"minimum_entropy9": args.minimum_entropy,
                         "minimum_central47_distinct_amino_acids": args.minimum_core_distinct,
                         "exclude_identical_full_sequences": args.exclude_identical,
                         "top_expression_genes": args.top_genes}
    features.insert(0, "pair_id", np.arange(len(features), dtype=np.int32))
    features["self_index"] = ii
    features["viral_index"] = jj
    features["complete_hla_predictions"] = np.isfinite(pair_ranks).all(axis=1)
    write_table(features, out / "pairs.parquet")
    global_self = np.asarray([pidx[x] for x in self_peptides], dtype=np.int32)[ii]
    global_viral = np.asarray([pidx[x] for x in viral_peptides], dtype=np.int32)[jj]
    np.savez_compressed(out / "pair_matrices.npz", self_rank=sr[ii], viral_rank=vr[jj], max_rank=pair_ranks,
                        alleles=np.asarray(allele), self_index=ii, viral_index=jj,
                        prediction_self_index=global_self, prediction_viral_index=global_viral)
    if prediction_auxiliary:
        auxiliary = {}
        for name, values in prediction_auxiliary.items():
            if values.shape != ranks.shape:
                raise ValueError(f"Auxiliary matrix {name} shape differs from rank matrix")
            auxiliary["self_"+name] = values[global_self]
            auxiliary["viral_"+name] = values[global_viral]
        np.savez_compressed(out / "pair_binding_affinity.npz", alleles=np.asarray(allele), **auxiliary)
    _json_dump({**counts, "rank_description": args.rank_description,
                "all_input_peptides": len(all_peptides), "alleles": allele,
                "missing_peptide_hla_cells": int(np.isnan(ranks).sum()),
                "complete_pair_count": int(features.complete_hla_predictions.sum()),
                "matrix_scope": "Continuous ranks for molecular pairs jointly compatible somewhere at the retrieval threshold.",
                "source_continuous_scope": "At each summary threshold, minimum over pairs compatible somewhere at that summary threshold; values above it are not claimed exhaustive proteome optima."}, out / "retrieval.json")
    print(json.dumps({"event": "retrieval_complete", **counts}), flush=True)
    primary_sm = prepare_mapping(mapping.loc[mapping.species == args.human_species], self_peptides, sr, args.retrieval_threshold)
    primary_vm = prepare_mapping(mapping.loc[mapping.species != args.human_species], viral_peptides, vr, args.retrieval_threshold)
    summaries = {}
    for threshold in [float(x) for x in args.thresholds.split(",")]:
        if threshold > args.retrieval_threshold:
            raise ValueError("Summary threshold cannot exceed retrieval threshold")
        label = str(threshold).replace(".", "p")
        source, source_ranks, summary = source_architecture(ii, jj, pair_ranks, primary_sm, primary_vm, threshold)
        write_table(source, out / f"sources_tau{label}.parquet")
        np.savez_compressed(out / f"source_matrices_tau{label}.npz", min_selected_pair_rank=source_ranks, alleles=np.asarray(allele))
        families = None
        if "source_family" in primary_sm:
            families = primary_sm.drop_duplicates("source_id").set_index("source_id").source_family.dropna().to_dict()
        summary["bootstrap"] = source_bootstrap(source, family_map=families,
                                                source_universe=primary_sm.source_id.unique())
        summaries[label] = summary
        print(json.dumps({"event": "source_summary", **summary}), flush=True)
    if args.null_replicates:
        threshold = args.retrieval_threshold
        for matched in [True, False]:
            label = "source_matched" if matched else "binding_matched"
            frame, report = randomization_test(ii, jj, pair_ranks, primary_sm, primary_vm, threshold,
                                               args.null_replicates, args.seed, matched, args.null_sweeps)
            write_table(frame, out / f"null_{label}.tsv")
            _json_dump(report, out / f"null_{label}.json")
    _json_dump({"summaries": summaries, "wall_seconds": time.monotonic()-start,
                "arguments": vars(args)}, out / "summary.json")


if __name__ == "__main__":
    main()
