#!/usr/bin/env python3
"""Phase 3 audit-driven experiments addressing all four methodological and biological audit challenges:

1. Exp 3A: Origin of intra-protein HLA redundancy (5-rung non-overlapping / sequence-divergent /
   homology-deduplicated / supertype ladder) + synthetic null calibration + multi-chain Curveball R-hat & ESS.
2. Exp 3B: Direct replication of intra-protein HLA motif redundancy in EXPERIMENTALLY MEASURED
   peptide-HLA presentation (monoallelic MS across single-HLA cell lines + Shi et al. 2025 ESCAPE-seq
   50-allele combinatorial screen), with zero neural-network predictor in the loop.
3. Exp 3C: Blinded equal-budget (m = 1, 2, 3, 4) candidate panel selection benchmark comparing
   Top-Score, HLA-A*02:01-Priority, Sequence-Diverse, Unweighted Allele-Greedy, and Diploid
   Submodular Coverage-Aware selection on independent experimental outcomes (ESCAPE-seq 50-HLA,
   strictly 8-mer training-disjoint PXD019643 donor immunopeptidomics, and IEDB assayed viral T-cell pools).
4. Exp 3D: Clone- and restriction-verified IEDB TCR cross-reactivity benchmark (tcr_full_v3.csv:
   exact CDR3b and paired CDR3ab, natural vs synthetic, verified per-epitope organism, study/receptor
   cluster bootstrap) with head-to-head CrossDome physicochemical comparator.
"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import math
import os
import re
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.phase2_engine import (
    AA_ORDER,
    AA_TO_INT,
    TCR_CONTACT_WEIGHTS_9MER,
    DiploidPopulationEvaluator,
    breadth_matched_conditional_null,
    build_blosum62_dissimilarity,
    curveball_bipartite_null,
    enumerate_pairs_general,
    source_pair_decomposition_general,
)
from src.tissue_expression_control import read_peripheral_ligands
from src.run_predictions import run_netmhcpan_multi_file

from src.paths import get_config_dir, get_data_dir, get_netmhcpan_bin, get_netmhcpan_train_archive, get_results_dir, get_scratch_dir
DATA_DIR = get_data_dir()
CONFIG_DIR = get_config_dir()
RESULTS_DIR = get_results_dir()
RAW1 = DATA_DIR / "public"
PROC2 = DATA_DIR / "processed/phase2"
RAW2 = DATA_DIR / "public/phase2"
RAW3 = DATA_DIR / "public/phase3"
EXP2_DIR = RESULTS_DIR / "phase2_experimental"
OUT = RESULTS_DIR / "phase3_audit"

STD_AA_SET = set(AA_ORDER)

# Standardized 12-dimensional amino-acid physicochemical vector (CrossDome / AAindex canonical descriptors:
# hydropathy, volume, polarity, polarizability, charge, pI, helix, sheet, turn,burial, H-bond, aromaticity)
_RAW_PHYSCHEM = {
    "A": [ 1.8,  88.6,  8.1, 0.046,  0.0,  6.00, 1.42, 0.83, 0.66, 0.74, 0, 0],
    "C": [ 2.5, 108.5,  5.5, 0.128,  0.0,  5.07, 0.70, 1.19, 1.19, 0.91, 0, 0],
    "D": [-3.5, 111.1, 13.0, 0.105, -1.0,  2.77, 1.01, 0.54, 1.46, 0.62, 4, 0],
    "E": [-3.5, 138.4, 12.3, 0.151, -1.0,  3.22, 1.51, 0.37, 0.74, 0.62, 4, 0],
    "F": [ 2.8, 189.9,  5.2, 0.290,  0.0,  5.48, 1.13, 1.38, 0.60, 0.88, 0, 1],
    "G": [-0.4,  60.1,  9.0, 0.000,  0.0,  5.97, 0.57, 0.75, 1.56, 0.72, 0, 0],
    "H": [-3.2, 153.2, 10.4, 0.230,  0.5,  7.59, 1.00, 0.87, 0.95, 0.78, 2, 1],
    "I": [ 4.5, 166.7,  5.2, 0.186,  0.0,  6.02, 1.08, 1.60, 0.47, 0.88, 0, 0],
    "K": [-3.9, 168.6, 11.3, 0.219,  1.0,  9.74, 1.16, 0.74, 1.01, 0.52, 2, 0],
    "L": [ 3.8, 166.7,  4.9, 0.186,  0.0,  5.98, 1.21, 1.30, 0.59, 0.85, 0, 0],
    "M": [ 1.9, 162.9,  5.7, 0.221,  0.0,  5.74, 1.45, 1.05, 0.60, 0.85, 0, 0],
    "N": [-3.5, 114.1, 11.6, 0.134,  0.0,  5.41, 0.67, 0.89, 1.56, 0.63, 4, 0],
    "P": [-1.6, 112.7,  8.0, 0.131,  0.0,  6.30, 0.57, 0.55, 1.52, 0.64, 0, 0],
    "Q": [-3.5, 143.8, 10.5, 0.180,  0.0,  5.65, 1.11, 1.10, 0.98, 0.62, 4, 0],
    "R": [-4.5, 173.4, 10.5, 0.291,  1.0, 10.76, 0.98, 0.93, 0.95, 0.64, 5, 0],
    "S": [-0.8,  89.0,  9.2, 0.062,  0.0,  5.68, 0.77, 0.75, 1.43, 0.66, 2, 0],
    "T": [-0.7, 116.1,  8.6, 0.108,  0.0,  5.60, 0.83, 1.19, 0.96, 0.70, 2, 0],
    "V": [ 4.2, 140.0,  5.9, 0.140,  0.0,  5.96, 1.06, 1.70, 0.50, 0.86, 0, 0],
    "W": [-0.9, 227.8,  5.4, 0.409,  0.0,  5.89, 1.08, 1.37, 0.96, 0.85, 1, 1],
    "Y": [-1.3, 193.6,  6.2, 0.298,  0.0,  5.66, 0.69, 1.47, 1.14, 0.76, 2, 1],
}
_PC_MAT = np.array([_RAW_PHYSCHEM[a] for a in AA_ORDER], dtype=np.float64)
_PC_Z = (_PC_MAT - _PC_MAT.mean(axis=0)) / np.maximum(_PC_MAT.std(axis=0), 1e-12)
# Pairwise 20x20 squared Euclidean physicochemical distance per residue
PHYSCHEM_SQ_DIST = np.sum((_PC_Z[:, None, :] - _PC_Z[None, :, :]) ** 2, axis=2).astype(np.float32)


def hamming9(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def greedy_disjoint_subset(
    items: list[tuple[int, str]],
    min_pos_sep: int = 9,
    min_hamming: int = 0,
) -> list[int]:
    """Given list of (pos, seq) in deterministic order, return indices of maximal non-overlapping subset."""
    kept_idx: list[int] = []
    kept_pos: list[int] = []
    kept_seq: list[str] = []
    for idx, (pos, seq) in enumerate(items):
        if any(abs(pos - kp) < min_pos_sep for kp in kept_pos):
            continue
        if min_hamming > 0 and any(hamming9(seq, ks) < min_hamming for ks in kept_seq):
            continue
        kept_idx.append(idx)
        kept_pos.append(pos)
        kept_seq.append(seq)
    return kept_idx


def split_rhat_and_ess(chains: np.ndarray) -> tuple[float, float]:
    """Compute Gelman-Rubin split-Rhat and effective sample size (ESS) for shape (n_chains, n_draws)."""
    m0, n0 = chains.shape
    half = n0 // 2
    split = np.concatenate([chains[:, :half], chains[:, half : 2 * half]], axis=0)
    m, n = split.shape
    chain_means = split.mean(axis=1)
    chain_vars = split.var(axis=1, ddof=1)
    W = float(chain_vars.mean())
    B = float(n * chain_means.var(ddof=1))
    var_plus = ((n - 1.0) / n) * W + (1.0 / n) * B
    rhat = math.sqrt(var_plus / W) if W > 0 else 1.0

    # Autocorrelation-based ESS summed up to first negative paired lag
    centered = split - chain_means[:, None]
    fft_len = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(centered, n=fft_len, axis=1)
    acov = np.fft.irfft(spec * np.conj(spec), n=fft_len, axis=1)[:, :n] / n
    mean_acov = acov.mean(axis=0)
    rho = 1.0 - (W - mean_acov * (n / (n - 1.0))) / max(var_plus, 1e-15)
    rho[0] = 1.0
    tau = -1.0
    for t in range(0, n // 2):
        pair_sum = float(rho[2 * t] + (rho[2 * t + 1] if 2 * t + 1 < n else 0.0))
        if pair_sum <= 0.0:
            break
        tau += 2.0 * pair_sum
    ess = (m * n) / max(tau, 1.0)
    return float(rhat), float(ess)


# =====================================================================
# EXPERIMENT 3A: Synthetic Null Calibration, Multi-Chain ESS, & 5-Rung Ladder
# =====================================================================
def run_exp3a_origin_and_calibration(
    pmap: pd.DataFrame,
    cohorts: pd.DataFrame,
    prots: pd.DataFrame,
    panel_df: pd.DataFrame,
) -> dict:
    print("\n=== [Exp 3A] Running Synthetic Null Calibration & 5-Rung Redundancy Ladder ===", flush=True)
    rng = np.random.default_rng(20261116)

    # 1. Synthetic Null Calibration across 3 known ground-truth worlds (60 trials per world)
    n_alleles = 120
    n_supertypes = 12
    st_cols = [np.arange(10 * g, 10 * (g + 1)) for g in range(n_supertypes)]

    calib_summary = {}
    for world in ("independent", "planted_redundancy", "planted_complementarity"):
        ratios = []
        pvals = []
        cb_diffs = []
        for trial in range(40):
            t_rng = np.random.default_rng(10000 + 100 * len(calib_summary) + trial)
            pair_rows = []
            members = []
            src_rows = []
            # Create 300 single-candidate sources + 150 multi-candidate (k=3) sources
            p_counter = 0
            for s_idx in range(450):
                k = 1 if s_idx < 300 else 3
                m_list = []
                preferred_st = int(t_rng.integers(0, n_supertypes))
                used_sts: list[int] = []
                for c_i in range(k):
                    vec = np.zeros(n_alleles, dtype=bool)
                    if world == "independent" or k == 1:
                        st = int(t_rng.integers(0, n_supertypes))
                    elif world == "planted_redundancy":
                        st = preferred_st if t_rng.random() < 0.70 else int(t_rng.integers(0, n_supertypes))
                    else:  # planted_complementarity
                        avail = [x for x in range(n_supertypes) if x not in used_sts]
                        st = int(t_rng.choice(avail))
                        used_sts.append(st)
                    # Activate 4 random alleles inside chosen supertype
                    chosen_cols = t_rng.choice(st_cols[st], size=4, replace=False)
                    vec[chosen_cols] = True
                    pair_rows.append(vec)
                    m_list.append(p_counter)
                    p_counter += 1
                sub = np.array([pair_rows[x] for x in m_list], dtype=bool)
                ub = int(sub.any(axis=0).sum())
                be = int(sub.sum(axis=1).max())
                src_rows.append((f"H:{s_idx}", f"V:{s_idx % 15}", ub, be, ub - be, (ub - be) / ub, k, m_list[0]))
                members.append(m_list)
            pc_mat = np.array(pair_rows, dtype=bool)
            s_df = pd.DataFrame(
                src_rows,
                columns=[
                    "self_source", "viral_source", "source_breadth", "best_exact_breadth",
                    "replacement_gap", "replacement_fraction", "molecular_pair_count", "best_pair_idx",
                ],
            )
            cond = breadth_matched_conditional_null(s_df, members, pc_mat, replicates=199, seed=trial + 1)
            ratios.append(cond["union_ratio_obs_over_null"])
            pvals.append(cond["two_sided_mc_p"])
            if trial < 15:
                cb = curveball_bipartite_null(
                    s_df, members, pc_mat, replicates=199, block_by_viral_species=False, seed=trial + 1
                )
                cb_diffs.append(cb["T_obs_minus_null"])
        calib_summary[world] = {
            "n_trials": 40,
            "mean_cond_union_ratio": float(np.mean(ratios)),
            "sd_cond_union_ratio": float(np.std(ratios, ddof=1)),
            "rejection_rate_alpha_0p05": float(np.mean(np.array(pvals) <= 0.05)),
            "mean_curveball_T_obs_minus_null": float(np.mean(cb_diffs)),
        }
        print(f"  [Calibration {world}] ratio={calib_summary[world]['mean_cond_union_ratio']:.4f}, reject@0.05={calib_summary[world]['rejection_rate_alpha_0p05']:.2f}, CB_diff={calib_summary[world]['mean_curveball_T_obs_minus_null']*100:+.2f} pp", flush=True)

    # 2. Build protein sequence lookup & homology clusters (proteins sharing any 6-mer -> connected components)
    # Read canonical human + viral sequences from Phase 1/2 public FASTAs
    seq_by_source: dict[str, str] = {}
    with gzip.open(RAW1 / "human_uniprot_reviewed_canonical.fasta.gz", "rt") as f:
        cur_id, buf = None, []
        for ln in f:
            if ln.startswith(">"):
                if cur_id:
                    seq_by_source[cur_id] = "".join(buf)
                parts = ln[1:].split("|")
                cur_id = f"human:{parts[1]}" if len(parts) >= 2 else None
                buf = []
            else:
                buf.append(ln.strip())
        if cur_id:
            seq_by_source[cur_id] = "".join(buf)

    for v_fasta in list((RAW1).glob("*_protein.fasta")) + list((RAW2 / "viruses").glob("*_protein.fasta")):
        v_tag = v_fasta.name.split("_")[0]
        if v_tag == "IAV":
            v_tag = "IAV_PR8"
        elif v_tag == "SARS":
            v_tag = "SARS_CoV_2"
        cur_id, buf = None, []
        for ln in v_fasta.read_text().splitlines():
            if ln.startswith(">"):
                if cur_id:
                    seq_by_source[cur_id] = "".join(buf)
                m = re.search(r"\[protein_id=([^\]]+)\]", ln)
                pid = m.group(1) if m else ln[1:].split()[0]
                cur_id = f"{v_tag}:{pid}"
                buf = []
            else:
                buf.append(ln.strip())
        if cur_id:
            seq_by_source[cur_id] = "".join(buf)

    # Homology clustering of human skin-1000 proteins via shared 6-mers (connected components)
    skin1000_genes = set(cohorts.loc[cohorts["top1000_skin"], "gene_id"])
    alpha3 = {"HSV1", "HSV2", "VZV"}
    sub_map = pmap.loc[
        ((pmap["species"] == "human") & pmap["gene_id"].isin(skin1000_genes))
        | (pmap["species"].isin(alpha3))
    ].copy()
    human_sources_skin = sorted(sub_map.loc[sub_map["species"] == "human", "source_id"].unique())
    parent_uf = {u: u for u in human_sources_skin}

    def find_uf(x: str) -> str:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    sixmer_owner: dict[str, str] = {}
    for u in human_sources_skin:
        s = seq_by_source.get(u, "")
        for idx6 in range(0, max(0, len(s) - 5)):
            k6 = s[idx6 : idx6 + 6]
            prev = sixmer_owner.get(k6)
            if prev is None:
                sixmer_owner[k6] = u
            elif prev != u:
                ru, rp = find_uf(u), find_uf(prev)
                if ru != rp:
                    parent_uf[ru] = rp
    fam_rep_set: set[str] = set()
    fam_by_u: dict[str, str] = {}
    for u in human_sources_skin:
        r = find_uf(u)
        fam_by_u[u] = r
        if r not in {fam_by_u[x] for x in fam_rep_set}:
            fam_rep_set.add(u)

    # Precompute exact first start position of (source_id, peptide)
    pos_cache: dict[tuple[str, str], int] = {}

    def get_pos(src: str, pep: str) -> int:
        key = (src, pep)
        val = pos_cache.get(key)
        if val is not None:
            return val
        s = seq_by_source.get(src, "")
        idx_p = s.find(pep)
        pos_cache[key] = idx_p if idx_p >= 0 else 0
        return pos_cache[key]

    # Supertype boolean projection matrix (126 -> N_supertypes)
    supertypes = panel_df["supertype"].astype(str).to_numpy()
    uniq_st = sorted(set(supertypes))
    st_proj = np.array([supertypes == st for st in uniq_st], dtype=bool)  # (N_st, 126)

    s_peps = sorted(sub_map.loc[sub_map["species"] == "human", "peptide"].unique())
    v_peps = sorted(sub_map.loc[sub_map["species"].isin(alpha3), "peptide"].unique())
    h_df = sub_map.loc[sub_map["species"] == "human", ["peptide", "source_id", "gene_id"]].drop_duplicates()
    v_df = sub_map.loc[sub_map["species"].isin(alpha3), ["peptide", "source_id"]].drop_duplicates()

    pep_gene_cnt = h_df.groupby("peptide")["gene_id"].nunique().to_dict()
    pep_vsrc_cnt = v_df.groupby("peptide")["source_id"].nunique().to_dict()
    s_srcs = {p: sorted(g["source_id"].unique()) for p, g in h_df.groupby("peptide")}
    v_srcs = {p: sorted(g["source_id"].unique()) for p, g in v_df.groupby("peptide")}
    s_src_lists = [s_srcs.get(p, []) for p in s_peps]
    v_src_lists = [v_srcs.get(p, []) for p in v_peps]

    ladder_rows = []
    multichain_diagnostics = {}

    for pred_name, npz_file in [
        ("netmhcpan", PROC2 / "netmhcpan_phase2_126.npz"),
        ("mhcflurry", PROC2 / "mhcflurry_phase2_126.npz"),
    ]:
        with np.load(npz_file, allow_pickle=False) as d:
            all_peps = d["peptides"].astype(str).tolist()
            ranks = d["rank"]
        p2i = {p: i for i, p in enumerate(all_peps)}
        s_comp = ranks[[p2i[p] for p in s_peps]] <= 2.0
        v_comp = ranks[[p2i[p] for p in v_peps]] <= 2.0

        ii, jj, _, _ = enumerate_pairs_general(s_peps, v_peps, s_comp, v_comp, mode="central47")
        p_comp = s_comp[ii] & v_comp[jj]
        src_df, members = source_pair_decomposition_general(ii, jj, p_comp, s_src_lists, v_src_lists)

        # Multi-chain Curveball convergence diagnostic (4 independent chains x 500 draws = 2,000 draws)
        chain_T = []
        for ch_idx, ch_seed in enumerate([101, 202, 303, 404]):
            # Capture draws via 4 independent Curveball runs of 500 steps
            cb_ch = curveball_bipartite_null(
                src_df, members, p_comp, replicates=499, burn_in_steps=8, seed=ch_seed
            )
            chain_T.append(cb_ch)
        # Also compute exact 4-chain R-hat & ESS on 400-step trace
        from src.phase2_engine import _load_curveball_c_lib
        import ctypes
        lib = _load_curveball_c_lib()
        n_rows = len(members)
        sorted_rows = [sorted(set(m)) for m in members]
        row_lens = np.array([len(s) for s in sorted_rows], dtype=np.int32)
        row_offsets = np.zeros(n_rows + 1, dtype=np.int32)
        row_offsets[1:] = np.cumsum(row_lens)
        v_sp = src_df["viral_source"].str.split(":").str[0].to_numpy()
        valid_blocks = [np.flatnonzero(v_sp == sp).astype(np.int32) for sp in np.unique(v_sp) if (v_sp == sp).sum() >= 2]
        b_offs = np.zeros(len(valid_blocks) + 1, dtype=np.int32)
        b_offs[1:] = np.cumsum([len(b) for b in valid_blocks])
        b_flat = np.concatenate(valid_blocks).astype(np.int32)
        b_probs = np.array([len(b) * (len(b) - 1) for b in valid_blocks], dtype=np.float64)
        b_probs /= b_probs.sum()
        packed = np.packbits(p_comp, axis=1)
        widths = p_comp.sum(axis=1).astype(np.int32)
        pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
        single_slot = row_offsets[np.flatnonzero(row_lens == 1)]
        multi_r = np.flatnonzero(row_lens >= 2)
        m_offs = np.zeros(len(multi_r) + 1, dtype=np.int32)
        m_offs[1:] = np.cumsum(row_lens[multi_r])
        m_slot = np.concatenate([np.arange(row_offsets[r], row_offsets[r + 1], dtype=np.int32) for r in multi_r])

        traces = np.empty((4, 400), dtype=np.float64)
        for c_id, sd in enumerate([1101, 2202, 3303, 4404]):
            f_adj = np.fromiter((x for s in sorted_rows for x in s), dtype=np.int32, count=int(row_offsets[-1]))
            crng = np.random.default_rng(sd)
            cst = ctypes.c_uint64(int(crng.integers(1, 2**63 - 1)))
            tps = max(2 * n_rows, 5000)
            for step_i in range(408):
                cnts = crng.multinomial(tps, b_probs).astype(np.int64)
                lib.curveball_trades_csr(
                    f_adj.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    row_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    b_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    b_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    ctypes.c_int32(len(valid_blocks)),
                    ctypes.byref(cst),
                )
                if step_i >= 8:
                    sb = int(widths[f_adj[single_slot]].sum())
                    fm = f_adj[m_slot]
                    ub = pop_lut[np.bitwise_or.reduceat(packed[fm], m_offs[:-1], axis=0)].sum(axis=1)
                    ev = np.maximum.reduceat(widths[fm], m_offs[:-1])
                    traces[c_id, step_i - 8] = float((ub - ev).sum() / (sb + ub.sum()))
        rhat, ess = split_rhat_and_ess(traces)
        multichain_diagnostics[pred_name] = {
            "n_chains": 4,
            "draws_per_chain": 400,
            "total_draws": 1600,
            "split_rhat": round(rhat, 5),
            "effective_sample_size": round(ess, 1),
            "chain_means_pct": [round(float(m * 100.0), 3) for m in traces.mean(axis=1)],
            "pooled_null_mean_pct": round(float(traces.mean() * 100.0), 3),
            "obs_T_pct": round(float(chain_T[0]["obs_T"] * 100.0), 3),
        }
        print(f"  [{pred_name} 4-Chain Curveball] split-Rhat={rhat:.4f}, ESS={ess:.1f}/1600, chain_means={multichain_diagnostics[pred_name]['chain_means_pct']}", flush=True)

        # Helper to evaluate a filtered member_lists configuration + homology-family bootstrap CI
        def eval_rung(rung_id: str, rung_desc: str, custom_members: list[list[int]], use_supertype: bool = False, keep_sources_mask: np.ndarray | None = None) -> dict:
            comp_mat = (p_comp[:, None, :] & st_proj[None, :, :]).any(axis=2) if use_supertype else p_comp
            widths_loc = comp_mat.sum(axis=1).astype(np.int32)
            rows_loc, mem_loc = [], []
            for idx_s, p_list in enumerate(custom_members):
                if keep_sources_mask is not None and not keep_sources_mask[idx_s]:
                    continue
                p_valid = [p for p in p_list if widths_loc[p] > 0]
                if not p_valid:
                    continue
                u = str(src_df.iloc[idx_s]["self_source"])
                v = str(src_df.iloc[idx_s]["viral_source"])
                sub = comp_mat[p_valid]
                ub = int(sub.any(axis=0).sum())
                be = int(widths_loc[p_valid].max())
                rows_loc.append((u, v, ub, be, ub - be, (ub - be) / ub, len(p_valid), p_valid[0]))
                mem_loc.append(p_valid)
            sdf_loc = pd.DataFrame(
                rows_loc,
                columns=[
                    "self_source", "viral_source", "source_breadth", "best_exact_breadth",
                    "replacement_gap", "replacement_fraction", "molecular_pair_count", "best_pair_idx",
                ],
            )
            cond = breadth_matched_conditional_null(sdf_loc, mem_loc, comp_mat, replicates=999, seed=20261116)
            # Homology-family cluster bootstrap 95% CI on union_ratio_obs_over_null!
            m_idx = cond["multi_indices"]
            exp_b = cond["per_source_expected_b"]
            obs_b_m = sdf_loc.iloc[m_idx]["source_breadth"].to_numpy(dtype=np.float64)
            fams_m = np.array([fam_by_u.get(str(u), str(u)) for u in sdf_loc.iloc[m_idx]["self_source"]])
            uniq_fams = np.unique(fams_m)
            fam_obs = np.array([obs_b_m[fams_m == f].sum() for f in uniq_fams])
            fam_exp = np.array([exp_b[fams_m == f].sum() for f in uniq_fams])
            brng = np.random.default_rng(20261116)
            boot_ratios = np.empty(1000, dtype=np.float64)
            for b_i in range(1000):
                pick = brng.integers(0, len(uniq_fams), size=len(uniq_fams))
                boot_ratios[b_i] = fam_obs[pick].sum() / max(fam_exp[pick].sum(), 1e-12)
            row_out = {
                "predictor": pred_name,
                "rung_id": rung_id,
                "rung_description": rung_desc,
                "n_multi_source_pairs": int(len(m_idx)),
                "n_homology_clusters": int(len(uniq_fams)),
                "hla_replacement_burden": float(sdf_loc["replacement_gap"].sum() / sdf_loc["source_breadth"].sum()),
                "cond_union_ratio": float(cond["union_ratio_obs_over_null"]),
                "family_boot_ci_low": float(np.quantile(boot_ratios, 0.025)),
                "family_boot_ci_high": float(np.quantile(boot_ratios, 0.975)),
                "two_sided_mc_p": float(cond["two_sided_mc_p"]),
            }
            print(
                f"  [{pred_name} {rung_id}] multi_pairs={row_out['n_multi_source_pairs']:,} (clusters={row_out['n_homology_clusters']}), "
                f"ratio={row_out['cond_union_ratio']:.4f} [{row_out['family_boot_ci_low']:.4f}, {row_out['family_boot_ci_high']:.4f}], p={row_out['two_sided_mc_p']:.4f}",
                flush=True,
            )
            return row_out

        # Rung 1: All compatible pairs
        ladder_rows.append(eval_rung("rung1_all_pairs", "All compatible 9-mer pairs", members))

        # Rung 2: Unique single-gene / single-viral-source peptides only
        mem_r2 = [
            [
                p for p in m
                if pep_gene_cnt.get(s_peps[int(ii[p])], 1) == 1
                and pep_vsrc_cnt.get(v_peps[int(jj[p])], 1) == 1
            ]
            for m in members
        ]
        ladder_rows.append(eval_rung("rung2_unique_source_peptides", "Unique single-gene & single-viral-protein peptides", mem_r2))

        # Rung 3: Strictly non-overlapping sequence windows (|d_pos| >= 9 in BOTH human and viral proteins!)
        mem_r3 = []
        for idx_s, m in enumerate(mem_r2):
            if len(m) <= 1:
                mem_r3.append(m)
                continue
            u = str(src_df.iloc[idx_s]["self_source"])
            v = str(src_df.iloc[idx_s]["viral_source"])
            # Sort deterministically by human position then viral position
            annotated = sorted(
                [(get_pos(u, s_peps[int(ii[p])]), get_pos(v, v_peps[int(jj[p])]), s_peps[int(ii[p])], v_peps[int(jj[p])], p) for p in m]
            )
            kept_p: list[int] = []
            kept_upos: list[int] = []
            kept_vpos: list[int] = []
            for upos, vpos, _, _, p in annotated:
                if any(abs(upos - ku) < 9 for ku in kept_upos) or any(abs(vpos - kv) < 9 for kv in kept_vpos):
                    continue
                kept_p.append(p)
                kept_upos.append(upos)
                kept_vpos.append(vpos)
            mem_r3.append(kept_p)
        ladder_rows.append(eval_rung("rung3_nonoverlapping_ge9", "Strictly non-overlapping windows (|Δpos| >= 9 in both proteins)", mem_r3))

        # Rung 4: Distant (>= 30 aa apart) AND sequence-divergent (Hamming >= 6 between sibling peptides!)
        mem_r4 = []
        for idx_s, m in enumerate(mem_r2):
            if len(m) <= 1:
                mem_r4.append(m)
                continue
            u = str(src_df.iloc[idx_s]["self_source"])
            v = str(src_df.iloc[idx_s]["viral_source"])
            annotated = sorted(
                [(get_pos(u, s_peps[int(ii[p])]), get_pos(v, v_peps[int(jj[p])]), s_peps[int(ii[p])], v_peps[int(jj[p])], p) for p in m]
            )
            kept_p, kept_u, kept_v, kept_ss, kept_vs = [], [], [], [], []
            for upos, vpos, ss, vs, p in annotated:
                if any(abs(upos - ku) < 30 for ku in kept_u) or any(abs(vpos - kv) < 30 for kv in kept_v):
                    continue
                if any(hamming9(ss, ks) < 6 for ks in kept_ss) or any(hamming9(vs, kv_s) < 6 for kv_s in kept_vs):
                    continue
                kept_p.append(p)
                kept_u.append(upos)
                kept_v.append(vpos)
                kept_ss.append(ss)
                kept_vs.append(vs)
            mem_r4.append(kept_p)
        ladder_rows.append(eval_rung("rung4_distant_ge30_dH6", "Distant (>=30 aa) & sequence-divergent (d_H >= 6) windows", mem_r4))

        # Rung 5: Distant + divergent + 1 protein per 6-mer homology cluster + 12 canonical HLA supertypes!
        homol_keep = src_df["self_source"].isin(fam_rep_set).to_numpy()
        ladder_rows.append(
            eval_rung(
                "rung5_nonhomologous_12supertypes",
                "Homology-deduplicated + distant (d_H >= 6) + 12 HLA supertypes",
                mem_r4,
                use_supertype=True,
                keep_sources_mask=homol_keep,
            )
        )

    pd.DataFrame(ladder_rows).to_csv(OUT / "exp3a_redundancy_ladder.tsv", sep="\t", index=False)
    return {
        "synthetic_calibration": calib_summary,
        "multichain_curveball_diagnostics": multichain_diagnostics,
        "redundancy_ladder": ladder_rows,
    }


# =====================================================================
# EXPERIMENT 3B: Direct Replication in Measured Presentation (No Predictor!)
# =====================================================================
def run_exp3b_measured_presentation(panel_df: pd.DataFrame) -> dict:
    print("\n=== [Exp 3B] Testing Intra-Protein HLA Redundancy in Experimentally Measured Presentation ===", flush=True)
    results_3b: dict = {}

    # Load human canonical protein sequences to map experimentally measured ligands to exact source proteins & positions
    human_seqs: list[tuple[str, str]] = []
    with gzip.open(RAW1 / "human_uniprot_reviewed_canonical.fasta.gz", "rt") as f:
        cur_id, buf = None, []
        for ln in f:
            if ln.startswith(">"):
                if cur_id:
                    human_seqs.append((cur_id, "".join(buf)))
                parts = ln[1:].split("|")
                cur_id = parts[1] if len(parts) >= 2 else None
                buf = []
            else:
                buf.append(ln.strip())
        if cur_id:
            human_seqs.append((cur_id, "".join(buf)))

    # 1. Monoallelic Class I MS Immunopeptidomics (single-allele cell lines)
    tar_p = get_netmhcpan_train_archive(DATA_DIR)
    if tar_p.exists():
        pep_to_alleles: dict[str, set[str]] = collections.defaultdict(set)
        allele_pos_counts: collections.Counter = collections.Counter()

        def norm_mono_allele(sample: str) -> str | None:
            # Match Sarkizova_2020__A0201 or HLA-A02:01 single-allele class I samples
            m1 = re.match(r"^HLA-([ABC])(\d{2}):(\d{2})$", sample)
            if m1:
                return f"HLA-{m1.group(1)}{m1.group(2)}:{m1.group(3)}"
            m2 = re.search(r"__([ABC])(\d{2})(\d{2})$", sample)
            if m2:
                return f"HLA-{m2.group(1)}{m2.group(2)}:{m2.group(3)}"
            return None

        with tarfile.open(tar_p, "r|gz") as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith("_el"):
                    continue
                fh = tar.extractfile(member)
                if fh is None:
                    continue
                for line in fh:
                    parts = line.decode("utf-8", errors="ignore").split()
                    if len(parts) < 3 or float(parts[1]) <= 0:
                        continue
                    pep = parts[0]
                    if len(pep) != 9 or any(c not in STD_AA_SET for c in pep):
                        continue
                    al = norm_mono_allele(parts[2])
                    if al is not None:
                        pep_to_alleles[pep].add(al)
                        allele_pos_counts[al] += 1

        # Deduplicate across CV folds: pep_to_alleles holds unique (peptide, allele) measured pairs!
        mono_alleles = sorted({al for s in pep_to_alleles.values() for al in s})
        al_idx = {a: i for i, a in enumerate(mono_alleles)}
        meas_peps = sorted(pep_to_alleles.keys())
        meas_set = set(meas_peps)
        p2m = {p: i for i, p in enumerate(meas_peps)}
        meas_compat = np.zeros((len(meas_peps), len(mono_alleles)), dtype=bool)
        for i, p in enumerate(meas_peps):
            for a in pep_to_alleles[p]:
                meas_compat[i, al_idx[a]] = True

        # Map measured 9-mers to canonical human proteins (retaining only unique-protein 9-mers to avoid paralog artifacts!)
        pep_prot_hits: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
        for uid, seq in human_seqs:
            for pos in range(0, max(0, len(seq) - 8)):
                w = seq[pos : pos + 9]
                if w in meas_set:
                    pep_prot_hits[w].append((uid, pos))

        prot_ligands_all: dict[str, list[tuple[int, str, int]]] = collections.defaultdict(list)
        for p, hits in pep_prot_hits.items():
            uniq_uids = {u for u, _ in hits}
            if len(uniq_uids) == 1 and len(hits) == 1:
                uid, pos = hits[0]
                prot_ligands_all[uid].append((pos, p, p2m[p]))

        def eval_mono_subset(tag: str, min_sep: int, min_ham: int, mat_in: np.ndarray) -> dict:
            widths_m = mat_in.sum(axis=1).astype(np.int32)
            rows_m, mem_m = [], []
            for uid, items in sorted(prot_ligands_all.items()):
                items_s = sorted(items)
                if min_sep > 0 or min_ham > 0:
                    keep = greedy_disjoint_subset([(pos, pep) for pos, pep, _ in items_s], min_pos_sep=min_sep, min_hamming=min_ham)
                    p_list = [items_s[k][2] for k in keep if widths_m[items_s[k][2]] > 0]
                else:
                    p_list = [midx for _, _, midx in items_s if widths_m[midx] > 0]
                if not p_list:
                    continue
                sub = mat_in[p_list]
                ub = int(sub.any(axis=0).sum())
                be = int(widths_m[p_list].max())
                rows_m.append((f"human:{uid}", "MS:monoallelic", ub, be, ub - be, (ub - be) / ub, len(p_list), p_list[0]))
                mem_m.append(p_list)
            sdf_m = pd.DataFrame(
                rows_m,
                columns=[
                    "self_source", "viral_source", "source_breadth", "best_exact_breadth",
                    "replacement_gap", "replacement_fraction", "molecular_pair_count", "best_pair_idx",
                ],
            )
            cond_m = breadth_matched_conditional_null(sdf_m, mem_m, mat_in, replicates=999, seed=20261116)
            out = {
                "condition": tag,
                "n_alleles_or_supertypes": int(mat_in.shape[1]),
                "n_unique_measured_9mers": int((mat_in.sum(axis=1) > 0).sum()),
                "n_multi_ligand_proteins": int(cond_m["n_multi_source_pairs"]),
                "cond_union_ratio": float(cond_m["union_ratio_obs_over_null"]),
                "two_sided_mc_p": float(cond_m["two_sided_mc_p"]),
                "obs_union_sum": float(cond_m["obs_union_sum"]),
                "null_union_mean": float(cond_m["null_union_mean"]),
            }
            print(f"  [Measured Monoallelic MS — {tag}] proteins(k>=2)={out['n_multi_ligand_proteins']:,}, ratio={out['cond_union_ratio']:.4f}, p={out['two_sided_mc_p']:.4f}", flush=True)
            return out

        # Map mono_alleles to high-depth subset (>= 500 unique 9-mers) and to 12 supertypes
        pep_per_al = meas_compat.sum(axis=0)
        deep_mask = pep_per_al >= 500
        st_map_126 = dict(zip(panel_df["allele_netmhcpan"], panel_df["supertype"]))
        mono_sts = [st_map_126.get(a, a[:5]) for a in mono_alleles]
        uniq_m_st = sorted(set(mono_sts))
        meas_st_compat = np.array(
            [meas_compat[:, [j for j, st in enumerate(mono_sts) if st == target_st]].any(axis=1) for target_st in uniq_m_st],
            dtype=bool,
        ).T

        results_3b["monoallelic_ms"] = [
            eval_mono_subset("all_unique_protein_9mers", 0, 0, meas_compat),
            eval_mono_subset("nonoverlapping_ge9_dH6", 9, 6, meas_compat),
            eval_mono_subset("distant_ge30_dH6", 30, 6, meas_compat),
            eval_mono_subset("high_depth_alleles_ge500_nonoverlapping", 9, 6, meas_compat[:, deep_mask]),
            eval_mono_subset("supertype_level_nonoverlapping_ge9_dH6", 9, 6, meas_st_compat),
        ]

    # 2. ESCAPE-seq Combinatorial 50-HLA Measured Presentation (Shi et al., Nature Genetics 2025)
    xl = pd.ExcelFile(RAW3 / "41588_2025_2268_MOESM10_ESM.xls")
    escape_rows = []
    for sheet_name, label_prefix in [("onco_wt", "ESCAPEseq_50HLA_wildtype"), ("oncogene", "ESCAPEseq_50HLA_mutant")]:
        df_e = xl.parse(sheet_name)
        hla_cols = [c for c in df_e.columns if "*" in str(c)]
        df_e["AA"] = df_e["AA"].astype(str).str.strip()
        df_e = df_e.loc[df_e["AA"].str.len() == 9].copy()
        df_e["base_gene"] = df_e["gene"].astype(str).str.split("-").str[0]
        # Deduplicate exact peptide sequences by averaging replicate rows if any
        score_df = df_e.groupby("AA")[hla_cols].mean()
        gene_map = df_e.groupby("AA")["base_gene"].first().to_dict()
        peps_e = score_df.index.tolist()
        smat = score_df.to_numpy(dtype=np.float32)

        for cutoff in (3.5, 3.8, 4.0):
            cmat = smat > cutoff
            widths_e = cmat.sum(axis=1).astype(np.int32)
            for disj_mode, min_h in [("all_peptides", 0), ("sequence_divergent_dH5", 5)]:
                by_g: dict[str, list[tuple[int, str, int]]] = collections.defaultdict(list)
                for idx_p, p in enumerate(peps_e):
                    if widths_e[idx_p] > 0:
                        by_g[gene_map[p]].append((idx_p * 100, p, idx_p))
                r_e, m_e = [], []
                for g, items in sorted(by_g.items()):
                    if min_h > 0:
                        keep = greedy_disjoint_subset([(0, p) for _, p, _ in items], min_pos_sep=0, min_hamming=min_h)
                        plist = [items[k][2] for k in keep]
                    else:
                        plist = [x[2] for x in items]
                    if not plist:
                        continue
                    sub = cmat[plist]
                    ub = int(sub.any(axis=0).sum())
                    be = int(widths_e[plist].max())
                    r_e.append((g, "ESCAPEseq", ub, be, ub - be, (ub - be) / ub, len(plist), plist[0]))
                    m_e.append(plist)
                sdf_e = pd.DataFrame(
                    r_e,
                    columns=[
                        "self_source", "viral_source", "source_breadth", "best_exact_breadth",
                        "replacement_gap", "replacement_fraction", "molecular_pair_count", "best_pair_idx",
                    ],
                )
                if (sdf_e["molecular_pair_count"] >= 2).sum() >= 5:
                    cond_e = breadth_matched_conditional_null(sdf_e, m_e, cmat, replicates=999, seed=20261116)
                    erow = {
                        "dataset": f"{label_prefix}_Egt{cutoff}_{disj_mode}",
                        "n_hla_alleles": len(hla_cols),
                        "n_multi_genes": int(cond_e["n_multi_source_pairs"]),
                        "measured_replacement_burden": float(sdf_e["replacement_gap"].sum() / sdf_e["source_breadth"].sum()),
                        "cond_union_ratio": float(cond_e["union_ratio_obs_over_null"]),
                        "two_sided_mc_p": float(cond_e["two_sided_mc_p"]),
                    }
                    escape_rows.append(erow)
                    if cutoff == 3.8:
                        print(f"  [{erow['dataset']}] multi_genes={erow['n_multi_genes']}, burden={erow['measured_replacement_burden']*100:.1f}%, ratio={erow['cond_union_ratio']:.4f}, p={erow['two_sided_mc_p']:.4f}", flush=True)

    results_3b["escapeseq_combinatorial"] = escape_rows
    pd.DataFrame(results_3b.get("monoallelic_ms", [])).to_csv(OUT / "exp3b_measured_monoallelic_ms.tsv", sep="\t", index=False)
    pd.DataFrame(escape_rows).to_csv(OUT / "exp3b_measured_escapeseq.tsv", sep="\t", index=False)
    return results_3b


# =====================================================================
# EXPERIMENT 3C: Equal-Budget Out-of-Sample Experimental Candidate Selection!
# =====================================================================
def select_panel_indices(
    peps: list[str],
    pred_ranks: np.ndarray,
    donor_hit_mat: np.ndarray,
    a02_col: int | None,
    budget: int,
    strategy: str,
) -> list[int]:
    """Select `budget` candidate indices using ONLY predicted ranks / sequences (strictly blinded to outcomes!)."""
    n_c = len(peps)
    if n_c <= budget:
        return list(range(n_c))

    best_any_rank = pred_ranks.min(axis=1)
    compat_pred = pred_ranks <= 2.0

    if strategy == "top_score":
        return np.argsort(best_any_rank, kind="stable")[:budget].tolist()

    if strategy == "a02_priority":
        if a02_col is not None:
            a02_r = pred_ranks[:, a02_col]
            # Prioritize predicted A*02:01 binders (<= 2.0) by A*02:01 rank, then remaining by best_any_rank
            key_a02 = np.where(a02_r <= 2.0, a02_r, 100.0 + best_any_rank)
            return np.argsort(key_a02, kind="stable")[:budget].tolist()
        return np.argsort(best_any_rank, kind="stable")[:budget].tolist()

    if strategy == "sequence_diverse":
        # Restrict to predicted binders if >= budget exist, else top 2*budget by score;
        # pick #1 by best_any_rank, then greedily maximize min Hamming distance (tie-break by best_any_rank)
        binder_idx = np.flatnonzero(compat_pred.any(axis=1)).tolist()
        if len(binder_idx) < budget:
            binder_idx = np.argsort(best_any_rank, kind="stable")[: max(budget * 2, budget)].tolist()
        first = min(binder_idx, key=lambda idx: (float(best_any_rank[idx]), peps[idx]))
        chosen = [first]
        rem = [x for x in binder_idx if x != first]
        while len(chosen) < budget and rem:
            best_next = max(
                rem,
                key=lambda idx: (
                    min(hamming9(peps[idx], peps[c]) for c in chosen),
                    -float(best_any_rank[idx]),
                ),
            )
            chosen.append(best_next)
            rem.remove(best_next)
        return chosen

    if strategy == "allele_greedy":
        covered = np.zeros(compat_pred.shape[1], dtype=bool)
        chosen: list[int] = []
        rem = list(range(n_c))
        while len(chosen) < budget and rem:
            best_next = max(
                rem,
                key=lambda idx: (int((compat_pred[idx] & ~covered).sum()), -float(best_any_rank[idx])),
            )
            chosen.append(best_next)
            covered |= compat_pred[best_next]
            rem.remove(best_next)
        return chosen

    if strategy == "diploid_submodular":
        covered_d = np.zeros(donor_hit_mat.shape[1], dtype=bool)
        chosen = []
        rem = list(range(n_c))
        while len(chosen) < budget and rem:
            best_next = max(
                rem,
                key=lambda idx: (int((donor_hit_mat[idx] & ~covered_d).sum()), -float(best_any_rank[idx])),
            )
            chosen.append(best_next)
            covered_d |= donor_hit_mat[best_next]
            rem.remove(best_next)
        return chosen

    raise ValueError(f"Unknown strategy: {strategy}")


def run_exp3c_equal_budget_selection(
    pmap: pd.DataFrame,
    cohorts: pd.DataFrame,
    panel_df: pd.DataFrame,
    geno_df: pd.DataFrame,
) -> dict:
    print("\n=== [Exp 3C] Running Blinded Equal-Budget Experimental Selection Benchmarks ===", flush=True)
    cfg2 = json.loads((CONFIG_DIR / "study_phase2.json").read_text())
    exe = get_netmhcpan_bin(cfg2.get("netmhcpan_executable"))

    # -------------------------------------------------------------
    # Benchmark 1: ESCAPE-seq 50-HLA Combinatorial Benchmark (Shi et al., Nature Genetics 2025)
    # -------------------------------------------------------------
    xl = pd.ExcelFile(RAW3 / "41588_2025_2268_MOESM10_ESM.xls")
    df_mut = xl.parse("oncogene")
    df_wt = xl.parse("onco_wt")
    hla50_raw = [c for c in df_mut.columns if "*" in str(c)]
    hla50_net = [f"HLA-{c.replace('*', '')}" for c in hla50_raw]
    hla50_std = [f"HLA-{c}" for c in hla50_raw]

    all_esc_peps = sorted(
        {
            p.strip()
            for d in (df_mut, df_wt)
            for p in d["AA"].astype(str)
            if len(p.strip()) == 9 and all(ch in STD_AA_SET for ch in p.strip())
        }
    )
    esc_cache = OUT / "escapeseq_50hla_predictions.npz"
    if esc_cache.exists():
        with np.load(esc_cache, allow_pickle=False) as d:
            esc_peps_arr = d["peptides"].astype(str)
            esc_net_ranks = d["netmhcpan_rank"]
            esc_flu_ranks = d["mhcflurry_rank"]
    else:
        esc_peps_arr = np.array(all_esc_peps, dtype="<U9")
        print(f"  Predicting {len(esc_peps_arr):,} ESCAPE-seq 9-mers across 50 HLA alleles (NetMHCpan 4.2 + MHCflurry 2.2)...", flush=True)
        mat_net = run_netmhcpan_multi_file(
            exe, hla50_net, esc_peps_arr, get_scratch_dir() / "esc50"
        )
        esc_net_ranks = mat_net[:, :, 0]

        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        from mhcflurry import Class1PresentationPredictor
        m_env = os.environ.get("MHCFLURRY_MODELS_DIR")
        pred_flu = Class1PresentationPredictor.load(m_env) if m_env else Class1PresentationPredictor.load()
        names_50 = {a_n: [a_s] for a_n, a_s in zip(hla50_net, hla50_std)}
        col_50 = {a_n: j for j, a_n in enumerate(hla50_net)}
        df_f = pred_flu.predict(peptides=esc_peps_arr.tolist(), alleles=names_50, verbose=0)
        esc_flu_ranks = np.empty((len(esc_peps_arr), len(hla50_net)), dtype=np.float32)
        esc_flu_ranks[
            df_f["peptide_num"].to_numpy(dtype=np.int32),
            df_f["sample_name"].map(col_50).to_numpy(dtype=np.int32),
        ] = df_f["presentation_percentile"].to_numpy(dtype=np.float32)
        np.savez_compressed(
            esc_cache,
            peptides=esc_peps_arr,
            alleles=np.array(hla50_net),
            netmhcpan_rank=esc_net_ranks,
            mhcflurry_rank=esc_flu_ranks,
        )

    e_p2i = {p: i for i, p in enumerate(esc_peps_arr.tolist())}

    # Map 1000 Genomes diploid donors onto the 50 ESCAPE-seq HLA alleles!
    raw_1000g = pd.read_csv(RAW2 / "20181129_HLA_types_full_1000_Genomes_Project_panel.txt", sep="\t", dtype=str)
    igsr = pd.read_csv(RAW2 / "integrated_call_samples_v3.20130502.ALL.panel", sep="\t", dtype=str)
    sp_map = dict(zip(igsr["sample"], igsr["super_pop"]))
    hla50_idx = {a: j for j, a in enumerate(hla50_std)}
    donor_50_mat = np.zeros((len(raw_1000g), len(hla50_std)), dtype=bool)
    donor_regions = []
    for d_i, (_, r) in enumerate(raw_1000g.iterrows()):
        donor_regions.append(sp_map.get(str(r["Sample ID"]), str(r.get("Region", "UNK"))).strip())
        for locus, cols in [("A", ["HLA-A 1", "HLA-A 2"]), ("B", ["HLA-B 1", "HLA-B 2"]), ("C", ["HLA-C 1", "HLA-C 2"])]:
            for col in cols:
                v = str(r.get(col, "")).strip()
                if not v or v in ("NA", "nan", "None") or "/" in v:
                    continue
                v_clean = v.replace("HLA-", "").replace(f"{locus}*", "")
                full_std = f"HLA-{locus}*{v_clean}"
                if full_std in hla50_idx:
                    donor_50_mat[d_i, hla50_idx[full_std]] = True
    donor_regions_arr = np.array(donor_regions)
    a02_col_50 = hla50_net.index("HLA-A02:01")

    strategies = ["a02_priority", "top_score", "sequence_diverse", "allele_greedy", "diploid_submodular"]
    esc_bench_rows = []

    for pred_label, rank_source in [("netmhcpan", esc_net_ranks), ("mhcflurry", esc_flu_ranks)]:
        pred_donor_hits_all = ((rank_source <= 2.0).astype(np.float32) @ donor_50_mat.T.astype(np.float32)) > 0.5
        for sheet_tag, df_sheet in [("oncogene_driver_genes", df_mut), ("wildtype_human_genes", df_wt)]:
            df_s = df_sheet.copy()
            df_s["AA"] = df_s["AA"].astype(str).str.strip()
            df_s = df_s.loc[df_s["AA"].isin(e_p2i)].copy()
            df_s["base_gene"] = df_s["gene"].astype(str).str.split("-").str[0]
            score_by_pep = df_s.groupby("AA")[hla50_raw].mean()

            # Evaluate genes with >= 6 candidate 9-mers and at least 1 experimentally presented peptide (E > 3.8)
            gene_groups = {}
            for g, grp in df_s.groupby("base_gene"):
                g_peps = sorted(grp["AA"].unique())
                if len(g_peps) < 6:
                    continue
                meas_mat = score_by_pep.loc[g_peps].to_numpy(dtype=np.float32) > 3.8
                if not meas_mat.any():
                    continue
                gene_groups[g] = (g_peps, meas_mat)

            genes_eval = sorted(gene_groups.keys())
            for m_budget in (1, 2, 3, 4):
                per_strat_alleles: dict[str, np.ndarray] = {}
                per_strat_donors_all: dict[str, np.ndarray] = {}
                per_strat_donors_afr: dict[str, np.ndarray] = {}
                per_strat_donors_eas: dict[str, np.ndarray] = {}
                per_strat_donors_eur: dict[str, np.ndarray] = {}

                afr_m = donor_regions_arr == "AFR"
                eas_m = donor_regions_arr == "EAS"
                eur_m = donor_regions_arr == "EUR"

                for strat in strategies:
                    al_cnts, d_all, d_afr, d_eas, d_eur = [], [], [], [], []
                    for g in genes_eval:
                        g_peps, meas_mat = gene_groups[g]
                        g_idx = [e_p2i[p] for p in g_peps]
                        chosen = select_panel_indices(
                            g_peps,
                            rank_source[g_idx],
                            pred_donor_hits_all[g_idx],
                            a02_col_50,
                            m_budget,
                            strat,
                        )
                        meas_union = meas_mat[chosen].any(axis=0)  # (50,) MEASURED ESCAPE-seq union!
                        al_cnts.append(float(meas_union.sum()))
                        cov_vec = (donor_50_mat[:, meas_union]).any(axis=1)
                        d_all.append(float(cov_vec.mean()))
                        d_afr.append(float(cov_vec[afr_m].mean()))
                        d_eas.append(float(cov_vec[eas_m].mean()))
                        d_eur.append(float(cov_vec[eur_m].mean()))
                    per_strat_alleles[strat] = np.array(al_cnts)
                    per_strat_donors_all[strat] = np.array(d_all)
                    per_strat_donors_afr[strat] = np.array(d_afr)
                    per_strat_donors_eas[strat] = np.array(d_eas)
                    per_strat_donors_eur[strat] = np.array(d_eur)

                # Paired bootstrap p-value of diploid_submodular vs top_score across genes!
                diff_donors = per_strat_donors_all["diploid_submodular"] - per_strat_donors_all["top_score"]
                brng = np.random.default_rng(20261116 + m_budget)
                b_means = np.array([diff_donors[brng.integers(0, len(diff_donors), size=len(diff_donors))].mean() for _ in range(2000)])
                p_vs_top = float(2.0 * min(np.mean(b_means <= 0.0), np.mean(b_means >= 0.0)))

                for strat in strategies:
                    esc_bench_rows.append(
                        {
                            "predictor": pred_label,
                            "cohort": sheet_tag,
                            "n_genes": len(genes_eval),
                            "budget_m": m_budget,
                            "strategy": strat,
                            "mean_measured_alleles_50": float(per_strat_alleles[strat].mean()),
                            "mean_measured_donor_cov_all": float(per_strat_donors_all[strat].mean()),
                            "mean_measured_donor_cov_eur": float(per_strat_donors_eur[strat].mean()),
                            "mean_measured_donor_cov_afr": float(per_strat_donors_afr[strat].mean()),
                            "mean_measured_donor_cov_eas": float(per_strat_donors_eas[strat].mean()),
                            "paired_gain_vs_top_score_donors_pp": float((per_strat_donors_all[strat] - per_strat_donors_all["top_score"]).mean() * 100.0),
                            "submod_vs_top_paired_boot_p": p_vs_top if strat == "diploid_submodular" else np.nan,
                        }
                    )
                if pred_label == "netmhcpan" and sheet_tag == "oncogene_driver_genes":
                    print(
                        f"  [ESCAPE-seq 50-HLA m={m_budget}] Measured donor cov: "
                        f"A02={per_strat_donors_all['a02_priority'].mean()*100:.1f}%, "
                        f"TopScore={per_strat_donors_all['top_score'].mean()*100:.1f}%, "
                        f"SeqDiv={per_strat_donors_all['sequence_diverse'].mean()*100:.1f}%, "
                        f"Submod={per_strat_donors_all['diploid_submodular'].mean()*100:.1f}% "
                        f"(Δ vs TopScore = {(per_strat_donors_all['diploid_submodular']-per_strat_donors_all['top_score']).mean()*100:+.2f} pp, boot p={p_vs_top:.4f})",
                        flush=True,
                    )

    pd.DataFrame(esc_bench_rows).to_csv(OUT / "exp3c_escapeseq_selection_benchmark.tsv", sep="\t", index=False)

    # -------------------------------------------------------------
    from src.audit_driver_benchmark import main as driver_sensitivity
    driver_sensitivity()

    # Benchmark 2: NetMHCpan EL-positive 8-mer-filtered Multi-Donor Human Tissue Ligands (PXD019643)
    # -------------------------------------------------------------
    raw_lig = read_peripheral_ligands(RAW2 / "pxd019643_multitissue_classI_unmodified_9mers.tsv.gz")
    ov_df = pd.read_parquet(EXP2_DIR / "pxd019643_peripheral_training_overlap.parquet")
    disjoint_set = set(ov_df.loc[ov_df["strictly_training_disjoint"], "peptide"])

    with np.load(PROC2 / "netmhcpan_phase2_126.npz", allow_pickle=False) as d:
        p2_peps = d["peptides"].astype(str).tolist()
        p2_alleles = d["alleles"].astype(str).tolist()
        p2_ranks = d["rank"]
    p2i = {p: i for i, p in enumerate(p2_peps)}
    a02_col_126 = p2_alleles.index("HLA-A02:01")
    ev126 = DiploidPopulationEvaluator(geno_df, n_alleles=len(p2_alleles))

    # Build donor-level eluted disjoint peptide sets across typed PXD019643 donors
    typed_donors = sorted(raw_lig.loc[raw_lig["donor_hlaI_genotype"].notna(), "donor"].unique())
    donor_eluted_disjoint = {
        dn: set(raw_lig.loc[raw_lig["donor"] == dn, "peptide"]) & disjoint_set
        for dn in typed_donors
    }

    # Candidate pool per dense human gene: predicted NetMHCpan binders (<= 2.0 on >=1 allele) that are strictly 8-mer training-disjoint
    # (or lack overlap with training positives; wait—blinding requires NOT knowing which peptides are eluted in PXD019643!
    # To avoid leaking PXD019643 elution status into candidate eligibility, exclude NetMHCpan training-archive 8-mer positives
    # from the ENTIRE dense human gene candidate pool symmetrically for both positives and non-eluted candidates!)
    tar_p = get_netmhcpan_train_archive(DATA_DIR)
    train_8mers: set[str] = set()
    import hashlib
    if not tar_p.is_file():
        raise FileNotFoundError(f"Missing NetMHCpan EL training archive: {tar_p}. Set NETMHCPAN_TRAIN_ARCHIVE to the pinned archive.")
    digest = hashlib.sha256()
    with tar_p.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != "243a3075887fef3c975da232a87e8d1e17b1aafbf7dba4e52180361d657b5d14":
        raise ValueError("NetMHCpan tissue benchmark training archive checksum mismatch")
    with tarfile.open(tar_p, "r|gz") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith("_el"):
                fh = tar.extractfile(member)
                if fh:
                    for ln in fh:
                        ps = ln.decode("utf-8", errors="ignore").split()
                        if len(ps) >= 2 and float(ps[1]) > 0 and len(ps[0]) >= 8:
                            s_tr = ps[0]
                            for k8 in range(len(s_tr) - 7):
                                train_8mers.add(s_tr[k8 : k8 + 8])

    if not train_8mers:
        raise ValueError("Training archive contains no EL-positive eight-mers")

    dense_h = pmap.loc[(pmap["species"] == "human") & pmap["in_dense_universe"], ["gene_id", "peptide"]].drop_duplicates()
    pxd_gene_pools = {}
    for gid, grp in dense_h.groupby("gene_id"):
        cands = [
            p for p in sorted(grp["peptide"])
            if (p[:8] not in train_8mers and p[1:] not in train_8mers)
            and (p2_ranks[p2i[p]] <= 2.0).any()
        ]
        if len(cands) < 6:
            continue
        # Evaluate genes that have at least 1 eluted disjoint ligand in PXD019643 so recall denominator > 0
        if not any(any(p in donor_eluted_disjoint[dn] for dn in typed_donors) for p in cands):
            continue
        pxd_gene_pools[gid] = cands

    pxd_bench_rows = []
    pxd_genes = sorted(pxd_gene_pools.keys())
    for m_budget in (1, 2, 3, 4):
        strat_donor_hits: dict[str, np.ndarray] = {}
        for strat in strategies:
            hits_per_gene = []
            for gid in pxd_genes:
                cands = pxd_gene_pools[gid]
                c_idx = [p2i[p] for p in cands]
                c_ranks = p2_ranks[c_idx]
                c_dhits = ((c_ranks <= 2.0).astype(np.float32) @ ev126.certain_mat.T.astype(np.float32)) > 0.5
                chosen = select_panel_indices(cands, c_ranks, c_dhits, a02_col_126, m_budget, strat)
                chosen_set = {cands[i] for i in chosen}
                n_donors_hit = sum(1 for dn in typed_donors if len(chosen_set & donor_eluted_disjoint[dn]) > 0)
                hits_per_gene.append(n_donors_hit / max(len(typed_donors), 1))
            strat_donor_hits[strat] = np.array(hits_per_gene)

        diff_pxd = strat_donor_hits["diploid_submodular"] - strat_donor_hits["top_score"]
        brng = np.random.default_rng(900 + m_budget)
        b_m = np.array([diff_pxd[brng.integers(0, len(diff_pxd), size=len(diff_pxd))].mean() for _ in range(2000)])
        p_pxd = float(2.0 * min(np.mean(b_m <= 0.0), np.mean(b_m >= 0.0)))

        for strat in strategies:
            pxd_bench_rows.append(
                {
                    "n_genes": len(pxd_genes),
                    "n_typed_donors": len(typed_donors),
                    "budget_m": m_budget,
                    "strategy": strat,
                    "mean_donor_eluted_recovery_pct": float(strat_donor_hits[strat].mean() * 100.0),
                    "gain_vs_top_score_pp": float((strat_donor_hits[strat] - strat_donor_hits["top_score"]).mean() * 100.0),
                    "submod_vs_top_paired_boot_p": p_pxd if strat == "diploid_submodular" else np.nan,
                }
            )
        print(
            f"  [PXD019643 Disjoint Ligands ({len(pxd_genes)} genes, {len(typed_donors)} donors) m={m_budget}] "
            f"TopScore={strat_donor_hits['top_score'].mean()*100:.2f}%, "
            f"SeqDiv={strat_donor_hits['sequence_diverse'].mean()*100:.2f}%, "
            f"Submod={strat_donor_hits['diploid_submodular'].mean()*100:.2f}% (p={p_pxd:.4f})",
            flush=True,
        )
    pd.DataFrame(pxd_bench_rows).to_csv(OUT / "exp3c_pxd019643_disjoint_selection.tsv", sep="\t", index=False)

    # -------------------------------------------------------------
    # Benchmark 3: IEDB Assayed Human Viral CD8+ T-Cell Epitope Pools (12 Human Viruses)
    # -------------------------------------------------------------
    tcell_raw = pd.read_csv(RAW2 / "iedb_human_classI_9mer_tcell_assays.tsv.gz", sep="\t", low_memory=False)
    a_std_to_col126 = {s: i for i, s in enumerate(panel_df["allele_std"])}
    pep_pos_alleles: dict[str, set[int]] = collections.defaultdict(set)
    tested_viral_peps: set[str] = set()
    for _, r in tcell_raw.iterrows():
        pep = str(r.get("linear_sequence", "")).strip()
        if len(pep) != 9 or pep not in p2i:
            continue
        tested_viral_peps.add(pep)
        qual = str(r.get("qualitative_measure", ""))
        mhc = str(r.get("mhc_allele_name", "")).strip()
        if qual.startswith("Positive") and mhc in a_std_to_col126:
            pep_pos_alleles[pep].add(a_std_to_col126[mhc])

    v_map = pmap.loc[pmap["species"] != "human", ["source_id", "peptide"]].drop_duplicates()
    viral_pools = {}
    for vsrc, grp in v_map.groupby("source_id"):
        # Restrict strictly to experimentally assayed 9-mers in IEDB so untested 9-mers are NEVER counted as false negatives!
        assayed_cands = [p for p in sorted(grp["peptide"]) if p in tested_viral_peps]
        if len(assayed_cands) < 5:
            continue
        if not any(len(pep_pos_alleles[p]) > 0 for p in assayed_cands):
            continue
        viral_pools[vsrc] = assayed_cands

    iedb_bench_rows = []
    v_sources_eval = sorted(viral_pools.keys())
    for m_budget in (1, 2, 3, 4):
        strat_tcell_donors: dict[str, np.ndarray] = {}
        strat_tcell_alleles: dict[str, np.ndarray] = {}
        for strat in strategies:
            d_covs, a_cnts = [], []
            for vsrc in v_sources_eval:
                cands = viral_pools[vsrc]
                c_idx = [p2i[p] for p in cands]
                c_ranks = p2_ranks[c_idx]
                c_dhits = ((c_ranks <= 2.0).astype(np.float32) @ ev126.certain_mat.T.astype(np.float32)) > 0.5
                chosen = select_panel_indices(cands, c_ranks, c_dhits, a02_col_126, m_budget, strat)
                pos_cols = sorted({col for idx_c in chosen for col in pep_pos_alleles[cands[idx_c]]})
                a_cnts.append(float(len(pos_cols)))
                if pos_cols:
                    d_covs.append(float(ev126.certain_mat[:, pos_cols].any(axis=1).mean()))
                else:
                    d_covs.append(0.0)
            strat_tcell_donors[strat] = np.array(d_covs)
            strat_tcell_alleles[strat] = np.array(a_cnts)

        diff_tc = strat_tcell_donors["diploid_submodular"] - strat_tcell_donors["top_score"]
        brng = np.random.default_rng(700 + m_budget)
        b_tc = np.array([diff_tc[brng.integers(0, len(diff_tc), size=len(diff_tc))].mean() for _ in range(2000)])
        p_tc = float(2.0 * min(np.mean(b_tc <= 0.0), np.mean(b_tc >= 0.0)))

        for strat in strategies:
            iedb_bench_rows.append(
                {
                    "n_viral_proteins": len(v_sources_eval),
                    "budget_m": m_budget,
                    "strategy": strat,
                    "mean_confirmed_tcell_alleles": float(strat_tcell_alleles[strat].mean()),
                    "mean_confirmed_tcell_donor_cov_pct": float(strat_tcell_donors[strat].mean() * 100.0),
                    "gain_vs_top_score_pp": float((strat_tcell_donors[strat] - strat_tcell_donors["top_score"]).mean() * 100.0),
                    "submod_vs_top_paired_boot_p": p_tc if strat == "diploid_submodular" else np.nan,
                }
            )
        print(
            f"  [IEDB Assayed Viral T-Cell Pools ({len(v_sources_eval)} viral proteins) m={m_budget}] "
            f"A02={strat_tcell_donors['a02_priority'].mean()*100:.1f}%, "
            f"TopScore={strat_tcell_donors['top_score'].mean()*100:.1f}%, "
            f"SeqDiv={strat_tcell_donors['sequence_diverse'].mean()*100:.1f}%, "
            f"Submod={strat_tcell_donors['diploid_submodular'].mean()*100:.1f}% (p={p_tc:.4f})",
            flush=True,
        )
    pd.DataFrame(iedb_bench_rows).to_csv(OUT / "exp3c_iedb_viral_tcell_selection.tsv", sep="\t", index=False)

    return {
        "escapeseq_50hla_selection": esc_bench_rows,
        "pxd019643_disjoint_selection": pxd_bench_rows,
        "iedb_viral_tcell_selection": iedb_bench_rows,
    }


# =====================================================================
# EXPERIMENT 3D: Clone- & Restriction-Verified TCR Benchmark + CrossDome
# =====================================================================
def run_exp3d_verified_tcr_and_crossdome() -> dict:
    print("\n=== [Exp 3D] Auditing tcr_full_v3 Clone/Restriction-Verified Cross-Reactivity & CrossDome ===", flush=True)
    hla_pat = re.compile(r"HLA-[ABC]\*\d{2}:\d{2}")

    # Parse tcr_full_v3.zip row by row: verify CDR3b, optional CDR3a, classical HLA-A/B/C allele, per-epitope organism & reference!
    # Group by (exact_cdr3b, exact_hla_allele) AND separately by (exact_cdr3a, exact_cdr3b, exact_hla_allele)!
    cdr3b_hla_records: dict[tuple[str, str], dict[str, dict]] = collections.defaultdict(dict)
    paired_ab_hla_records: dict[tuple[str, str, str], dict[str, dict]] = collections.defaultdict(dict)
    all_epitopes_by_hla: dict[str, set[str]] = collections.defaultdict(set)
    study_records = collections.defaultdict(set)
    total_rows = 0

    with zipfile.ZipFile(RAW3 / "tcr_full_v3.zip") as zf:
        with zf.open("tcr_full_v3.csv") as fh:
            reader = csv.reader(line.decode("utf-8", errors="ignore") for line in fh)
            _ = next(reader, None)
            _ = next(reader, None)
            for row in reader:
                total_rows += 1
                if len(row) < 56:
                    continue
                pep = row[6].strip().upper()
                # Strip any PTM suffix like " + Citrulline" -> skip modified peptides strictly!
                if len(pep) != 9 or any(c not in STD_AA_SET for c in pep):
                    continue
                mhc_raw = row[11].strip()
                hlas = sorted(set(hla_pat.findall(mhc_raw)))
                if not hlas:
                    continue
                org = row[8].strip()
                org_low = org.lower()
                is_synthetic = any(k in org_low for k in ("artificial", "synthetic", "construct", "other", "unidentified")) or org == ""
                is_human = "homo sapiens" in org_low
                ref_iri = row[4].strip()
                assay_type = row[9].strip()

                cdr3a = (row[24].strip() or row[23].strip()).upper()
                cdr3b = (row[55].strip() or row[54].strip()).upper()
                if len(cdr3b) < 5 or any(c not in STD_AA_SET for c in cdr3b):
                    continue

                for h in hlas:
                    all_epitopes_by_hla[h].add(pep)
                    rec = {
                        "org": org,
                        "is_human": is_human,
                        "is_natural_nonhuman": (not is_human) and (not is_synthetic),
                        "is_synthetic": is_synthetic,
                        "ref_iri": ref_iri,
                        "assay_type": assay_type,
                    }
                    prev = cdr3b_hla_records[(cdr3b, h)].get(pep)
                    if prev is None or (rec["is_natural_nonhuman"] and not prev["is_natural_nonhuman"]):
                        cdr3b_hla_records[(cdr3b, h)][pep] = rec

                    if len(cdr3a) >= 5 and all(c in STD_AA_SET for c in cdr3a):
                        if ref_iri and not is_synthetic:
                            study_records[cdr3a, cdr3b, h, ref_iri].add(pep)
                        prev_ab = paired_ab_hla_records[(cdr3a, cdr3b, h)].get(pep)
                        if prev_ab is None or (rec["is_natural_nonhuman"] and not prev_ab["is_natural_nonhuman"]):
                            paired_ab_hla_records[(cdr3a, cdr3b, h)][pep] = rec

    # Also augment same-HLA unlabeled background pool from our 66k human class I T-cell assay export
    tc_df = pd.read_csv(RAW2 / "iedb_human_classI_9mer_tcell_assays.tsv.gz", sep="\t", low_memory=False)
    for _, r in tc_df.iterrows():
        p = str(r.get("linear_sequence", "")).strip()
        h = str(r.get("mhc_allele_name", "")).strip()
        if len(p) == 9 and all(c in STD_AA_SET for c in p) and hla_pat.fullmatch(h):
            all_epitopes_by_hla[h].add(p)

    # Extract unique (p1, p2, hla) pairs with metadata
    def collect_pairs(group_dict: dict) -> list[dict]:
        pair_map: dict[tuple[str, str, str], dict] = {}
        for key, pep_dict in group_dict.items():
            hla = key[-1]
            clone_id = ":".join(key[:-1])
            peps = sorted(pep_dict.keys())
            if len(peps) < 2 or len(peps) > 80:
                continue
            for i in range(len(peps)):
                for j in range(i + 1, len(peps)):
                    p1, p2 = peps[i], peps[j]
                    m1, m2 = pep_dict[p1], pep_dict[p2]
                    dh = hamming9(p1, p2)
                    natural_both = (not m1["is_synthetic"]) and (not m2["is_synthetic"])
                    true_human_nonhuman = (
                        (m1["is_human"] and m2["is_natural_nonhuman"])
                        or (m2["is_human"] and m1["is_natural_nonhuman"])
                    )
                    pkey = (p1, p2, hla)
                    if pkey not in pair_map:
                        pair_map[pkey] = {
                            "p1": p1,
                            "p2": p2,
                            "hla": hla,
                            "d_hamming": dh,
                            "natural_both": natural_both,
                            "true_human_nonhuman": true_human_nonhuman,
                            "clones": {clone_id},
                            "refs": {m1["ref_iri"], m2["ref_iri"]},
                        }
                    else:
                        pair_map[pkey]["clones"].add(clone_id)
                        pair_map[pkey]["refs"].update([m1["ref_iri"], m2["ref_iri"]])
                        pair_map[pkey]["natural_both"] = pair_map[pkey]["natural_both"] or natural_both
                        pair_map[pkey]["true_human_nonhuman"] = pair_map[pkey]["true_human_nonhuman"] or true_human_nonhuman
        out = []
        for v in pair_map.values():
            out.append(
                {
                    "p1": v["p1"],
                    "p2": v["p2"],
                    "hla": v["hla"],
                    "d_hamming": v["d_hamming"],
                    "natural_both": v["natural_both"],
                    "true_human_nonhuman": v["true_human_nonhuman"],
                    "primary_clone": sorted(v["clones"])[0],
                    "primary_ref": sorted(v["refs"])[0],
                    "n_clones": len(v["clones"]),
                }
            )
        return out

    pairs_cdr3b = pd.DataFrame(collect_pairs(cdr3b_hla_records))
    pairs_paired_ab = pd.DataFrame(collect_pairs(paired_ab_hla_records))

    # Build HLA-distribution-matched unlabeled same-HLA divergent background (d_H >= 3)
    rng = np.random.default_rng(20261116)
    rich_hlas = {h: sorted(ps) for h, ps in all_epitopes_by_hla.items() if len(ps) >= 20}
    pos_set_b = set(zip(pairs_cdr3b["p1"], pairs_cdr3b["p2"]))
    bg_rows = []
    hlas_pool = sorted(rich_hlas.keys())
    hla_weights = np.array([len(rich_hlas[h]) for h in hlas_pool], dtype=np.float64)
    hla_weights /= hla_weights.sum()
    while len(bg_rows) < 100000:
        h = str(rng.choice(hlas_pool, p=hla_weights))
        arr = rich_hlas[h]
        i1, i2 = rng.integers(0, len(arr), size=2)
        if i1 == i2:
            continue
        a, b = (arr[i1], arr[i2]) if arr[i1] < arr[i2] else (arr[i2], arr[i1])
        if (a, b) in pos_set_b:
            continue
        dh = hamming9(a, b)
        if dh >= 3:
            bg_rows.append((a, b, h, dh))
    bg_df = pd.DataFrame(bg_rows, columns=["p1", "p2", "hla", "d_hamming"])

    # Score all pairs with:
    # 1. central_blosum, 2. full_blosum, 3. CrossDome (unweighted biochemical Euclidean),
    # 4. CrossDome (TCR-contact-weighted biochemical Euclidean), 5. Hamming, 6. central47
    d_blos = build_blosum62_dissimilarity()
    w_tcr = TCR_CONTACT_WEIGHTS_9MER

    def score_df_metrics(df_in: pd.DataFrame) -> dict[str, np.ndarray]:
        c1 = np.array([[AA_TO_INT[c] for c in s] for s in df_in["p1"]], dtype=np.int8)
        c2 = np.array([[AA_TO_INT[c] for c in s] for s in df_in["p2"]], dtype=np.int8)
        pos_blos = np.stack([0.5 * (d_blos[c1[:, p], c2[:, p]] + d_blos[c2[:, p], c1[:, p]]) for p in range(9)], axis=1)
        pos_phys_sq = np.stack([PHYSCHEM_SQ_DIST[c1[:, p], c2[:, p]] for p in range(9)], axis=1)
        return {
            "central_blosum": (pos_blos * w_tcr[None, :]).sum(axis=1),
            "full_blosum": pos_blos.sum(axis=1),
            "crossdome_unweighted": np.sqrt(pos_phys_sq.mean(axis=1)),
            "crossdome_contact": np.sqrt((pos_phys_sq * (w_tcr[None, :] / w_tcr.sum())).sum(axis=1)),
            "hamming": (c1 != c2).sum(axis=1).astype(np.float32),
            "central47": (c1[:, 3:7] == c2[:, 3:7]).all(axis=1),
        }

    bg_sc = score_df_metrics(bg_df)

    subsets = [
        ("cdr3b_hla_verified_dH_ge_3_all", pairs_cdr3b.loc[pairs_cdr3b["d_hamming"] >= 3]),
        ("cdr3b_hla_verified_dH_ge_3_natural_only", pairs_cdr3b.loc[(pairs_cdr3b["d_hamming"] >= 3) & pairs_cdr3b["natural_both"]]),
        ("paired_alphabeta_hla_verified_dH_ge_3", pairs_paired_ab.loc[pairs_paired_ab["d_hamming"] >= 3]),
        ("verified_natural_human_pathogen_dH_ge_3", pairs_cdr3b.loc[(pairs_cdr3b["d_hamming"] >= 3) & pairs_cdr3b["true_human_nonhuman"]]),
    ]

    # Reweight the existing same-HLA background to the empirical HLA mix of
    # the 127 recorded positives. Only aggregate operating points are exported.
    from scipy.stats import binomtest
    positives = subsets[-1][1]
    pos_scores = score_df_metrics(positives)
    frac = positives.hla.value_counts(normalize=True)
    bg_counts = bg_df.hla.value_counts()
    supported = positives.hla.isin(bg_counts.index).to_numpy()
    weights = bg_df.hla.map(frac / bg_counts).fillna(0).to_numpy()
    same_study = {(h, a, b) for (_, _, h, _), peps in study_records.items()
                  for a in peps for b in peps if a < b}
    paired = np.array([(h, a, b) in same_study for h,a,b in
                       positives[["hla","p1","p2"]].itertuples(index=False, name=None)])
    diagnostics = []
    for label in ("pooled", "hla_proportions", "hla_proportions_common_support", "paired_same_study"):
        mask = paired if label == "paired_same_study" else np.ones(len(paired), dtype=bool)
        if label == "hla_proportions_common_support":
            mask = supported
        hits = []
        for name in ("crossdome_contact", "crossdome_unweighted"):
            values = bg_sc[name]
            if label.startswith("hla_proportions"):
                order = np.argsort(values)
                cut = values[order[np.searchsorted(np.cumsum(weights[order]), .001 * weights.sum())]]
            else:
                cut = np.quantile(values, .001)
            hits.append((pos_scores[name] <= cut) & mask)
        left, right = hits
        n = int((left ^ right).sum())
        diagnostics.append(dict(background=label, n=int(mask.sum()), background_supported_positives=int(supported.sum()), contact=int(left.sum()),
                                unweighted=int(right.sum()), both=int((left & right).sum()),
                                paired_p=binomtest(int((left & ~right).sum()),n).pvalue if n else 1.))
    pd.DataFrame(diagnostics).to_csv(OUT / "crossdome_tail_sensitivity.tsv", sep="\t", index=False)
    def anchor_rate(frame):
        return ((frame.p1.str[1] == frame.p2.str[1]) & (frame.p1.str[8] == frame.p2.str[8])).mean()
    beta = subsets[0][1]
    pd.DataFrame([dict(n=len(beta), same_hla_background_n=len(bg_df), positive_rate=anchor_rate(beta),
                       background_rate=anchor_rate(bg_df), enrichment=anchor_rate(beta)/anchor_rate(bg_df))]).to_csv(
        OUT / "beta_verified_anchor.tsv", sep="\t", index=False)
    tier_out = []
    for tname, sub_p in subsets:
        if len(sub_p) < 10:
            continue
        pos_sc = score_df_metrics(sub_p)
        y = np.concatenate([np.ones(len(sub_p)), np.zeros(len(bg_df))])

        row_t: dict = {
            "tier": tname,
            "n_positive_pairs": int(len(sub_p)),
            "n_unique_clones": int(sub_p["primary_clone"].nunique()),
            "n_unique_studies": int(sub_p["primary_ref"].nunique()),
        }
        for mname in ["central_blosum", "crossdome_contact", "crossdome_unweighted", "full_blosum", "hamming"]:
            s_all = -np.concatenate([pos_sc[mname], bg_sc[mname]])
            auc = float(roc_auc_score(y, s_all))
            # Recall at fixed 0.1% background false-positive nomination budget!
            thr_0p1 = float(np.quantile(bg_sc[mname], 0.001))
            rec_0p1 = float((pos_sc[mname] <= thr_0p1).mean())
            fpr_0p1 = max(float((bg_sc[mname] <= thr_0p1).mean()), 1e-6)
            row_t[f"auroc_{mname}"] = auc
            row_t[f"recall_at_0p1pct_fpr_{mname}"] = rec_0p1
            row_t[f"enrichment_at_0p1pct_fpr_{mname}"] = rec_0p1 / fpr_0p1

        # Study-clustered (Reference IRI) bootstrap 95% CI on (AUROC_central_blosum - AUROC_full_blosum) and CrossDome!
        refs = sub_p["primary_ref"].to_numpy()
        uniq_refs = np.unique(refs)
        if len(uniq_refs) >= 5:
            brng = np.random.default_rng(20261116)
            ref_to_idx = [np.flatnonzero(refs == r) for r in uniq_refs]
            boot_cb, boot_cd = [], []
            for _ in range(500):
                picks = brng.integers(0, len(uniq_refs), size=len(uniq_refs))
                p_idx = np.concatenate([ref_to_idx[k] for k in picks])
                yb = np.concatenate([np.ones(len(p_idx)), np.zeros(20000)])
                boot_cb.append(roc_auc_score(yb, -np.concatenate([pos_sc["central_blosum"][p_idx], bg_sc["central_blosum"][:20000]])))
                boot_cd.append(roc_auc_score(yb, -np.concatenate([pos_sc["crossdome_unweighted"][p_idx], bg_sc["crossdome_unweighted"][:20000]])))
            row_t["study_boot_ci_central_blosum"] = [round(float(np.quantile(boot_cb, 0.025)), 3), round(float(np.quantile(boot_cb, 0.975)), 3)]
            row_t["study_boot_ci_crossdome_unweighted"] = [round(float(np.quantile(boot_cd, 0.025)), 3), round(float(np.quantile(boot_cd, 0.975)), 3)]

        tier_out.append(row_t)
        print(
            f"  [TCR {tname}] n={row_t['n_positive_pairs']} ({row_t['n_unique_clones']} clones, {row_t['n_unique_studies']} studies): "
            f"AUROC cBLOSUM={row_t['auroc_central_blosum']:.3f}, CrossDome(contact)={row_t['auroc_crossdome_contact']:.3f}, "
            f"CrossDome(unw)={row_t['auroc_crossdome_unweighted']:.3f}, fullBLOSUM={row_t['auroc_full_blosum']:.3f}",
            flush=True,
        )

    pd.DataFrame(tier_out).to_csv(OUT / "exp3d_verified_tcr_crossdome_benchmark.tsv", sep="\t", index=False)
    return {
        "tcr_full_v3_rows_scanned": total_rows,
        "cdr3b_hla_verified_pairs_total": int(len(pairs_cdr3b)),
        "paired_alphabeta_hla_verified_pairs_total": int(len(pairs_paired_ab)),
        "fraction_apl_dH_le_2_in_cdr3b_verified": float((pairs_cdr3b["d_hamming"] <= 2).mean()),
        "tiers": tier_out,
    }


def main() -> None:
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    pmap = pd.read_parquet(PROC2 / "peptide_map_phase2.parquet")
    pmap["source_id"] = pmap["species"].astype(str) + ":" + pmap["protein_id"].astype(str)
    cohorts = pd.read_parquet(PROC2 / "gene_cohorts.parquet")
    prots = pd.read_parquet(PROC2 / "proteins_phase2.parquet")
    panel_df = pd.read_parquet(PROC2 / "hla_panel_126.parquet")
    geno_df = pd.read_parquet(PROC2 / "genotypes_1000g.parquet")

    res = {}
    res["exp3a_origin_and_calibration"] = run_exp3a_origin_and_calibration(pmap, cohorts, prots, panel_df)
    res["exp3b_measured_presentation"] = run_exp3b_measured_presentation(panel_df)
    res["exp3c_equal_budget_selection"] = run_exp3c_equal_budget_selection(pmap, cohorts, panel_df, geno_df)
    res["exp3d_verified_tcr_and_crossdome"] = run_exp3d_verified_tcr_and_crossdome()
    res["elapsed_seconds"] = round(time.monotonic() - t0, 2)

    (OUT / "phase3_audit_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nAll Phase 3 audit experiments completed in {res['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
