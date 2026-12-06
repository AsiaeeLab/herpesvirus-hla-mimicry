#!/usr/bin/env python3
"""Prepare Phase 2 global HLA genotypes, 12-virus + multi-tissue/whole-proteome peptide universe.

Preserves all Phase 1 files untouched; writes Phase 2 artifacts under
`data/processed/phase2/` and `config/study_phase2.json`.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import pickle
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.decomposition import PCA

from src.paths import get_config_dir, get_data_dir, get_netmhcpan_bin, get_netmhcpan_train_archive, get_results_dir
DATA_DIR = get_data_dir()
CONFIG_DIR = get_config_dir()
RESULTS_DIR = get_results_dir()
RAW1 = DATA_DIR / "public"
RAW2 = DATA_DIR / "public/phase2"
PROC1 = DATA_DIR / "processed"
OUT = DATA_DIR / "processed/phase2"
AA_SET = frozenset("ACDEFGHIKLMNPQRSTVWY")
AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")

# Kyte & Doolittle (1982) hydropathy index
KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
CHARGE = {a: (1.0 if a in "KR" else (-1.0 if a in "DE" else 0.0)) for a in AA_LIST}

VIRUS_SPECS = [
    ("HSV1", RAW1 / "HSV1_NC_001806.2_protein.fasta", "Alphaherpesvirinae", "dsDNA"),
    ("HSV2", RAW1 / "HSV2_NC_001798.2_protein.fasta", "Alphaherpesvirinae", "dsDNA"),
    ("VZV", RAW1 / "VZV_NC_001348.1_protein.fasta", "Alphaherpesvirinae", "dsDNA"),
    ("EBV", RAW2 / "EBV_NC_007605.1_protein.fasta", "Gammaherpesvirinae", "dsDNA"),
    ("HCMV", RAW2 / "HCMV_NC_006273.2_protein.fasta", "Betaherpesvirinae", "dsDNA"),
    ("HHV6B", RAW2 / "HHV6B_NC_000898.1_protein.fasta", "Betaherpesvirinae", "dsDNA"),
    ("KSHV", RAW2 / "KSHV_NC_009333.1_protein.fasta", "Gammaherpesvirinae", "dsDNA"),
    ("CVB4", RAW2 / "CVB4_NC_001472.1_protein.fasta", "Picornaviridae", "+ssRNA"),
    ("EVA71", RAW2 / "EVA71_NC_001612.1_protein.fasta", "Picornaviridae", "+ssRNA"),
    ("IAV_PR8", RAW2 / "IAV_PR8_NC_002016.1_protein.fasta", "Orthomyxoviridae", "-ssRNA"),
    ("SARS_CoV_2", RAW2 / "SARS_CoV_2_NC_045512.2_protein.fasta", "Coronaviridae", "+ssRNA"),
    ("HPV16", RAW2 / "HPV16_NC_001526.4_protein.fasta", "Papillomaviridae", "dsDNA"),
]

TARGET_TISSUES = {
    "skin": "skin",
    "cerebral_cortex": "cerebral cortex",
    "pancreas": "pancreas",
    "skeletal_muscle": "skeletal muscle",
    "colon": "colon",
    "lung": "lung",
}


def assign_supertype(allele_std: str, pseudoseq: str) -> str:
    """Assign canonical HLA-A/B supertype (Sidney et al. 2008) or HLA-C C1/C2 dimorphism."""
    # Standard two-field prefix mapping + C1/C2 position-80 dimorphism
    m = re.match(r"HLA-([ABC])\*(\d+):(\d+)", allele_std)
    if not m:
        return "Unclassified"
    locus, fam, sub = m.group(1), int(m.group(2)), m.group(3)
    if locus == "A":
        if fam in {1, 26, 29, 30, 32, 36, 43, 80}:
            if fam == 30 and sub in {"01"}:
                return "A01A03"
            if fam == 29 or fam == 32:
                return "A01"
            return "A01"
        if fam in {2, 68, 69}:
            if fam == 68 and sub in {"01"}:
                return "A03"
            return "A02"
        if fam in {3, 11, 31, 33, 66, 74}:
            return "A03"
        if fam in {23, 24}:
            return "A24"
        return f"A_other"
    if locus == "B":
        if fam in {7, 35, 51, 53, 54, 55, 56, 67, 78, 81, 42}:
            return "B07"
        if fam in {8}:
            return "B08"
        if fam in {14, 15, 27, 38, 39, 48, 73}:
            if fam == 15 and sub not in {"09", "10", "18"}:
                return "B62" if sub in {"01", "02", "03", "06", "07", "12", "13", "15", "20", "24", "25", "27", "32", "35"} else "B27"
            return "B27"
        if fam in {18, 37, 40, 41, 44, 45, 47, 49, 50}:
            return "B44"
        if fam in {57, 58}:
            return "B58"
        if fam in {13, 46, 52}:
            return "B62"
        return "B_other"
    if locus == "C":
        # Classic KIR-relevant & peptide C-terminal pocket C1 (Asn80) vs C2 (Lys80) group
        if fam in {1, 3, 7, 8, 12, 14, 16}:
            if fam == 16 and sub == "02":
                return "C2"
            return "C1"
        if fam in {2, 4, 5, 6, 15, 17, 18}:
            return "C2"
        return "C_other"
    return "Unclassified"


def count_netmhcpan_training_per_allele(alleles_net: list[str]) -> dict[str, dict[str, int]]:
    """Extract monoallelic and sample-referenced EL/BA positive counts from NetMHCpan 4.2 training archive."""
    scratch_archive = get_netmhcpan_train_archive(DATA_DIR)
    el_mono = collections.Counter()
    ba_pos = collections.Counter()
    if scratch_archive.exists():
        with tarfile.open(scratch_archive, "r|gz") as tar:
            for member in tar:
                name = Path(member.name).name
                if not member.isfile():
                    continue
                if name.endswith("_ba"):
                    f = tar.extractfile(member)
                    for line in f:
                        parts = line.decode("utf-8", errors="ignore").split()
                        if len(parts) >= 3 and float(parts[1]) >= 0.4256:  # <=500 nM log50k transform
                            ba_pos[parts[2].replace("*", "")] += 1
                elif name.endswith("_el"):
                    f = tar.extractfile(member)
                    for line in f:
                        parts = line.decode("utf-8", errors="ignore").split()
                        if len(parts) >= 3 and float(parts[1]) > 0:
                            el_mono[parts[2].replace("*", "")] += 1
    else:
        # Fallback to saved el_training_samples.tsv if the training tarball is absent
        tsv = RESULTS_DIR / "training_overlap/el_training_samples.tsv"
        if tsv.exists():
            df = pd.read_csv(tsv, sep="\t")
            for _, r in df.iterrows():
                el_mono[str(r["sample"]).replace("*", "")] += int(r["positive_rows"])
    out = {}
    for a in alleles_net:
        out[a] = {
            "el_monoallelic_positives": int(el_mono.get(a, 0)),
            "ba_positives_le500nm": int(ba_pos.get(a, 0)),
        }
    return out


def parse_iedb_afnd_tarball(tar_path: Path, panel_std: list[str]) -> pd.DataFrame:
    """Extract AFND population allele frequencies bundled in IEDB Population Coverage v3.0.2."""
    rows = []
    panel_set = set(panel_std)
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            # Inspect pickle / tsv / txt frequency tables inside the tarball
            low = member.name.lower()
            if low.endswith(".pkl") or low.endswith(".pickle"):
                try:
                    data = pickle.load(tar.extractfile(member), encoding="latin1")
                    if isinstance(data, dict):
                        for pop_name, pop_val in data.items():
                            if isinstance(pop_val, dict):
                                for allele_k, freq_v in pop_val.items():
                                    a_str = str(allele_k).strip()
                                    if a_str.startswith("HLA-") and isinstance(freq_v, (int, float)):
                                        rows.append(
                                            {
                                                "population": str(pop_name),
                                                "allele": a_str,
                                                "in_panel_126": a_str in panel_set,
                                                "frequency": float(freq_v),
                                                "source_member": member.name,
                                            }
                                        )
                except Exception:
                    pass
            elif low.endswith((".tsv", ".txt", ".csv", ".dat")) and ("freq" in low or "allele" in low or "pop" in low):
                txt = tar.extractfile(member).read().decode("utf-8", errors="ignore")
                for line in txt.splitlines():
                    parts = line.split("\t")
                    if len(parts) >= 3 and "HLA-" in line:
                        for i, p in enumerate(parts):
                            if p.strip().startswith(("HLA-A*", "HLA-B*", "HLA-C*")):
                                try:
                                    freq = float(parts[i + 1])
                                    pop = parts[0].strip() if i > 0 else "global"
                                    rows.append(
                                        {
                                            "population": pop,
                                            "allele": p.strip(),
                                            "in_panel_126": p.strip() in panel_set,
                                            "frequency": freq,
                                            "source_member": member.name,
                                        }
                                    )
                                except Exception:
                                    pass
                                break
    return pd.DataFrame(rows)


def hla_alternatives(locus: str, raw: str) -> list[str]:
    """Expand slash shorthand within each whitespace-separated allele family."""
    if not raw or raw.lower() in {"none", "na", "nan"}:
        return []
    calls = []
    family = None
    for token in re.split(r"[/\s]+", raw.strip()):
        token = token.removeprefix("HLA-").removeprefix(locus + "*").strip("*")
        fields = token.split(":")
        if len(fields) > 1:
            family, subtype = fields[:2]
        elif family:
            subtype = fields[0]
        else:
            raise ValueError(f"Unresolved HLA-{locus} allele call {raw!r}")
        if not family.isdigit() or not re.fullmatch(r"\d+[NLSCAQ]?", subtype):
            raise ValueError(f"Invalid HLA-{locus} allele call {raw!r}")
        calls.append(f"HLA-{locus}*{family}:{subtype}")
    return list(dict.fromkeys(calls))


def genotype_table(g_df, std_to_idx):
    # Build individual diploid genotype table with exact partial-identification metadata
    geno_records = []
    for _, row in g_df.iterrows():
        certain_idx = set()
        possible_idx = set()
        n_typed_slots = 0
        n_in_panel_certain_slots = 0
        has_untyped_or_out_of_panel = False
        has_ambiguous_slot = False
        raw_slots = {}
        for locus in ["A", "B", "C"]:
            for s_num in [1, 2]:
                col = f"HLA-{locus} {s_num}"
                raw_val = "" if pd.isna(row[col]) else str(row[col]).strip()
                raw_slots[f"hla_{locus.lower()}{s_num}"] = raw_val
                alts = hla_alternatives(locus, raw_val)
                if not alts:
                    has_untyped_or_out_of_panel = True
                    continue
                n_typed_slots += 1
                if len(alts) == 1:
                    if alts[0] in std_to_idx:
                        idx = std_to_idx[alts[0]]
                        certain_idx.add(idx)
                        possible_idx.add(idx)
                        n_in_panel_certain_slots += 1
                    else:
                        has_untyped_or_out_of_panel = True
                else:
                    has_ambiguous_slot = True
                    in_panel_alts = [std_to_idx[a] for a in alts if a in std_to_idx]
                    possible_idx.update(in_panel_alts)
                    if len(in_panel_alts) < len(alts):
                        has_untyped_or_out_of_panel = True
                    elif len(set(in_panel_alts)) == 1:
                        certain_idx.add(in_panel_alts[0])
                        n_in_panel_certain_slots += 1

        geno_records.append(
            {
                "sample_id": str(row["Sample ID"]).strip(),
                "region": str(row["Region"]).strip(),
                "population": str(row["Population"]).strip(),
                **raw_slots,
                "n_typed_slots": n_typed_slots,
                "n_in_panel_certain_slots": n_in_panel_certain_slots,
                "has_ambiguous_slot": has_ambiguous_slot,
                "has_untyped_or_out_of_panel": has_untyped_or_out_of_panel,
                "certain_indices": sorted(certain_idx),
                "possible_indices": sorted(possible_idx),
            }
        )
    return pd.DataFrame(geno_records)


def build_hla_panel_and_genotypes(cfg1: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    pseudo_path = Path(get_netmhcpan_bin(cfg1.get("netmhcpan_executable"))).resolve().parent / "data/MHC_pseudo.dat"
    pseudo_map = {}
    for line in pseudo_path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("HLA-"):
            pseudo_map[parts[0]] = parts[1]

    import mhcflurry
    predictor = mhcflurry.Class1PresentationPredictor.load()
    flurry_supported = set(predictor.supported_alleles)

    g_df = pd.read_csv(RAW2 / "20181129_HLA_types_full_1000_Genomes_Project_panel.txt", sep="\t")

    counts_by_reg: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    total_copies_by_reg: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    for _, row in g_df.iterrows():
        reg = str(row["Region"]).strip()
        for locus in ["A", "B", "C"]:
            for col in [f"HLA-{locus} 1", f"HLA-{locus} 2"]:
                raw_val = "" if pd.isna(row[col]) else str(row[col]).strip()
                alts = hla_alternatives(locus, raw_val)
                if not alts:
                    continue
                total_copies_by_reg[reg][locus] += 1
                # Primary (first listed) call for deterministic allele frequency threshold
                counts_by_reg[reg][alts[0]] += 1

    phase1_std = {
        a[:5] + "*" + a[5:] if "*" not in a else a for a in cfg1["alleles"]
    }
    selected_std = set(phase1_std)
    for reg, cdict in counts_by_reg.items():
        for allele_std, cnt in cdict.items():
            locus = allele_std[4]
            denom = total_copies_by_reg[reg][locus]
            freq = cnt / denom if denom else 0.0
            allele_net = allele_std.replace("*", "")
            if freq >= 0.01 and (allele_net in pseudo_map) and (allele_std in flurry_supported):
                selected_std.add(allele_std)

    alleles_std = sorted(selected_std)
    alleles_net = [a.replace("*", "") for a in alleles_std]
    std_to_idx = {a: i for i, a in enumerate(alleles_std)}

    # Group pseudosequences
    pseq_groups: dict[str, int] = {}
    train_counts = count_netmhcpan_training_per_allele(alleles_net)
    allele_rows = []
    for i, (a_std, a_net) in enumerate(zip(alleles_std, alleles_net)):
        pseq = pseudo_map[a_net]
        if pseq not in pseq_groups:
            pseq_groups[pseq] = len(pseq_groups)
        locus = a_std[4]
        freqs = {}
        for reg in ["AFR", "AMR", "EAS", "EUR", "SAS"]:
            denom = total_copies_by_reg[reg][locus]
            freqs[f"freq_{reg}"] = counts_by_reg[reg][a_std] / denom if denom else 0.0
        allele_rows.append(
            {
                "allele_index": i,
                "allele_std": a_std,
                "allele_netmhcpan": a_net,
                "locus": locus,
                "is_phase1_24": a_std in phase1_std,
                "supertype": assign_supertype(a_std, pseq),
                "pseudosequence": pseq,
                "pseudosequence_group": pseq_groups[pseq],
                **freqs,
                "max_superpop_freq": max(freqs.values()),
                **train_counts[a_net],
            }
        )
    allele_df = pd.DataFrame(allele_rows)

    geno_df = genotype_table(g_df, std_to_idx)
    return (
        {
            "n_alleles": len(alleles_std),
            "distinct_pseudosequences": len(pseq_groups),
            "alleles_std": alleles_std,
            "alleles_netmhcpan": alleles_net,
        },
        allele_df,
        geno_df,
    )


def compute_biophysical_features(seq: str) -> dict:
    n = len(seq)
    if n < 9:
        return {
            "hydropathy_mean": float(np.mean([KD.get(a, 0.0) for a in seq])) if n else np.nan,
            "hydropathy_window_sd": 0.0,
            "charge_window_sd": 0.0,
            "has_dual_hydropathy_regime": False,
        }
    kd_arr = np.array([KD.get(a, 0.0) for a in seq], dtype=np.float64)
    ch_arr = np.array([CHARGE.get(a, 0.0) for a in seq], dtype=np.float64)
    # 9-mer sliding window means via cumulative sum
    kd_cs = np.concatenate([[0.0], np.cumsum(kd_arr)])
    kd_w9 = (kd_cs[9:] - kd_cs[:-9]) / 9.0
    ch_cs = np.concatenate([[0.0], np.cumsum(ch_arr)])
    ch_w9 = (ch_cs[9:] - ch_cs[:-9]) / 9.0
    # 19-mer transmembrane-scale hydropathy if length >= 19, else 9-mer
    if n >= 19:
        kd_w19 = (kd_cs[19:] - kd_cs[:-19]) / 19.0
        has_tm = bool(kd_w19.max() >= 1.6 and kd_w9.min() <= -1.0)
    else:
        has_tm = bool(kd_w9.max() >= 1.6 and kd_w9.min() <= -1.0)
    return {
        "hydropathy_mean": float(kd_arr.mean()),
        "hydropathy_window_sd": float(kd_w9.std()),
        "charge_window_sd": float(ch_w9.std()),
        "has_dual_hydropathy_regime": has_tm,
    }


def main() -> None:
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg1 = json.loads((CONFIG_DIR / "study.json").read_text())

    print("1. Building 126-allotype global panel and parsing 2,693 diploid 1000G genotypes...", flush=True)
    panel_meta, allele_df, geno_df = build_hla_panel_and_genotypes(cfg1)
    allele_df.to_parquet(OUT / "hla_panel_126.parquet", index=False)
    allele_df.to_csv(OUT / "hla_panel_126.tsv", sep="\t", index=False)
    geno_df.to_parquet(OUT / "genotypes_1000g.parquet", index=False)

    afnd_df = parse_iedb_afnd_tarball(RAW2 / "IEDB_Population_Coverage-3.0.2.tar.gz", panel_meta["alleles_std"])
    if len(afnd_df):
        afnd_df.to_parquet(OUT / "afnd_frequencies.parquet", index=False)
    print(
        f"   Selected {panel_meta['n_alleles']} alleles ({panel_meta['distinct_pseudosequences']} distinct pseudosequences); AFND rows={len(afnd_df):,}",
        flush=True,
    )

    print("2. Building multi-tissue + low-expression human gene cohorts and 12-virus protein catalog...", flush=True)
    base_prots = pd.read_parquet(PROC1 / "proteins.parquet")
    human_prots = base_prots.loc[base_prots["species"] == "human"].copy()
    human_prots["viral_family"] = "Homo_sapiens"
    human_prots["genome_type"] = "human"

    gte = pd.read_parquet(PROC1 / "gene_tissue_expression.parquet")
    if not gte.columns.isin(cfg1["expression_tissues"]).all():
        raise ValueError("Rebuild Phase 1 expression inputs with the configured HPA tissue panel.")
    mapped_human_genes = set(human_prots["gene_id"].dropna().unique())
    gte_mapped = gte.loc[gte.index.isin(mapped_human_genes)].copy()

    cohort_df = pd.DataFrame({"gene_id": sorted(mapped_human_genes)}).set_index("gene_id")
    eps = 0.1
    for short_name, col_name in TARGET_TISSUES.items():
        vals = gte_mapped[col_name]
        other_mean = gte_mapped.drop(columns=[col_name]).mean(axis=1)
        cohort_df[f"{short_name}_ntpm"] = vals
        cohort_df[f"{short_name}_contrast"] = np.log((vals + eps) / (other_mean + eps))
        ranked = vals.dropna().reset_index().sort_values([col_name, "Gene"], ascending=[False, True])
        top1000 = set(ranked.head(1000)["Gene"])
        cohort_df[f"top1000_{short_name}"] = cohort_df.index.isin(top1000)

    # Preserve exact Phase 1 skin selection_rank
    gsel1 = pd.read_csv(PROC1 / "gene_selection.tsv", sep="\t").set_index("gene_id")
    cohort_df["phase1_skin_rank"] = gsel1["selection_rank"]
    cohort_df["top2000_skin"] = cohort_df["phase1_skin_rank"] <= 2000
    cohort_df["top500_skin"] = cohort_df["phase1_skin_rank"] <= 500
    cohort_df["median_tissue_ntpm"] = gte_mapped.median(axis=1)
    cohort_df["max_tissue_ntpm"] = gte_mapped.max(axis=1)

    # Deterministic 500-gene low-expression cohort (<1.0 median nTPM & <1.0 skin nTPM, canonical protein >= 100 aa)
    long_genes = set(human_prots.loc[human_prots["length"] >= 100, "gene_id"].dropna())
    low_candidates = sorted(
        cohort_df.index[
            (cohort_df["median_tissue_ntpm"] < 1.0)
            & (cohort_df["skin_ntpm"] < 1.0)
            & cohort_df.index.isin(long_genes)
        ]
    )
    rng = np.random.default_rng(20261116)
    low_500 = set(rng.choice(low_candidates, size=min(500, len(low_candidates)), replace=False).tolist())
    cohort_df["low_expression_500"] = cohort_df.index.isin(low_500)
    cohort_df["in_dense_multitissue_universe"] = (
        cohort_df[[f"top1000_{k}" for k in TARGET_TISSUES]].any(axis=1)
        | cohort_df["top2000_skin"]
        | cohort_df["low_expression_500"]
    )
    cohort_df.reset_index().to_parquet(OUT / "gene_cohorts.parquet", index=False)

    # Parse all 12 viral proteomes
    viral_rows = []
    for sp, fasta_path, vfam, gtype in VIRUS_SPECS:
        seen_pid = set()
        for rec in SeqIO.parse(fasta_path, "fasta"):
            attrs = dict(re.findall(r"\[([^=]+)=([^\]]+)\]", rec.description))
            pid = attrs.get("protein_id") or rec.id
            if pid in seen_pid:
                continue
            seen_pid.add(pid)
            seq = str(rec.seq)
            viral_rows.append(
                {
                    "protein_id": pid,
                    "species": sp,
                    "gene_id": attrs.get("gene"),
                    "protein_gene_name": attrs.get("gene"),
                    "sequence": seq,
                    "length": len(seq),
                    "description": attrs.get("protein", rec.description),
                    "mapping_method": "NCBI translated CDS",
                    "viral_family": vfam,
                    "genome_type": gtype,
                }
            )
    viral_prots = pd.DataFrame(viral_rows)
    alphabet = np.array(AA_LIST)
    comp = np.zeros((len(viral_prots), 20), dtype=float)
    lowc = []
    for i, seq in enumerate(viral_prots["sequence"]):
        arr = np.array(list(seq))
        oh = (arr[:, None] == alphabet[None, :]).astype(np.int32)
        comp[i] = oh.sum(axis=0) / max(len(seq), 1)
        if len(seq) >= 9:
            cum = np.vstack([np.zeros((1, 20), dtype=np.int32), oh.cumsum(axis=0)])
            freq = (cum[9:] - cum[:-9]) / 9.0
            ent = -(freq * np.log2(np.maximum(freq, 1e-12))).sum(axis=1)
            lowc.append(float((ent < 2.0).mean()))
        else:
            lowc.append(np.nan)
    # Project onto PCA fitted on human+viral combined so PC1 is harmonized
    all_prots = pd.concat([human_prots, viral_prots], ignore_index=True)
    comp_all = np.zeros((len(all_prots), 20), dtype=float)
    lowc_all = []
    biophys_rows = []
    for i, seq in enumerate(all_prots["sequence"]):
        arr = np.array(list(seq))
        oh = (arr[:, None] == alphabet[None, :]).astype(np.int32)
        comp_all[i] = oh.sum(axis=0) / max(len(seq), 1)
        if len(seq) >= 9:
            cum = np.vstack([np.zeros((1, 20), dtype=np.int32), oh.cumsum(axis=0)])
            freq = (cum[9:] - cum[:-9]) / 9.0
            ent = -(freq * np.log2(np.maximum(freq, 1e-12))).sum(axis=1)
            lowc_all.append(float((ent < 2.0).mean()))
        else:
            lowc_all.append(np.nan)
        biophys_rows.append(compute_biophysical_features(seq))
    all_prots["composition_pc1"] = PCA(n_components=1, svd_solver="full").fit_transform(comp_all)[:, 0]
    all_prots["low_complexity_fraction"] = lowc_all
    biophys_df = pd.DataFrame(biophys_rows)
    for col in biophys_df.columns:
        all_prots[col] = biophys_df[col].values
    all_prots["source_id"] = all_prots["species"] + ":" + all_prots["protein_id"]
    all_prots.to_parquet(OUT / "proteins_phase2.parquet", index=False, compression="zstd")

    print("3. Enumerating 12-virus 9-mers, dense multi-tissue 9-mers, and whole-proteome p3-p8 9-mers...", flush=True)
    viral_sub = all_prots.loc[all_prots["species"] != "human"]
    viral_c38_cores = set()
    map_rows = []
    for r in viral_sub.itertuples(index=False):
        seq = r.sequence
        for pos in range(len(seq) - 8):
            pep = seq[pos : pos + 9]
            if set(pep) <= AA_SET:
                viral_c38_cores.add(pep[2:8])
                map_rows.append(
                    (
                        pep,
                        r.protein_id,
                        r.species,
                        pos + 1,
                        r.gene_id,
                        np.nan,
                        r.length,
                        r.composition_pc1,
                        r.low_complexity_fraction,
                        r.hydropathy_window_sd,
                        r.charge_window_sd,
                        r.has_dual_hydropathy_regime,
                        True,
                        True,
                    )
                )

    dense_genes = set(cohort_df.index[cohort_df["in_dense_multitissue_universe"]])
    skin_ntpm_map = cohort_df["skin_ntpm"].to_dict()
    human_sub = all_prots.loc[all_prots["species"] == "human"]
    for r in human_sub.itertuples(index=False):
        in_dense = r.gene_id in dense_genes
        seq = r.sequence
        ab = skin_ntpm_map.get(r.gene_id, np.nan)
        for pos in range(len(seq) - 8):
            pep = seq[pos : pos + 9]
            if not (set(pep) <= AA_SET):
                continue
            in_wp_c38 = pep[2:8] in viral_c38_cores
            if in_dense or in_wp_c38:
                map_rows.append(
                    (
                        pep,
                        r.protein_id,
                        "human",
                        pos + 1,
                        r.gene_id,
                        ab,
                        r.length,
                        r.composition_pc1,
                        r.low_complexity_fraction,
                        r.hydropathy_window_sd,
                        r.charge_window_sd,
                        r.has_dual_hydropathy_regime,
                        in_dense,
                        in_wp_c38,
                    )
                )

    cols = [
        "peptide",
        "protein_id",
        "species",
        "position",
        "gene_id",
        "abundance",
        "protein_length",
        "composition_pc1",
        "low_complexity_fraction",
        "hydropathy_window_sd",
        "charge_window_sd",
        "has_dual_hydropathy_regime",
        "in_dense_universe",
        "in_whole_proteome_c38",
    ]
    pmap = pd.DataFrame(map_rows, columns=cols)
    pmap.to_parquet(OUT / "peptide_map_phase2.parquet", index=False, compression="zstd")

    unique_peptides = sorted(pmap["peptide"].unique())
    (OUT / "peptides_phase2.txt").write_text("\n".join(unique_peptides) + "\n")

    # Identify delta peptides relative to Phase 1 cache (903,352 peptides)
    phase1_peps = set((PROC1 / "peptides.txt").read_text().splitlines())
    delta_peps = sorted(set(unique_peptides) - phase1_peps)
    (OUT / "peptides_phase2_delta.txt").write_text("\n".join(delta_peps) + "\n")

    cfg2 = {
        "date": "2026-11-16",
        "phase1_peptides": len(phase1_peps),
        "phase2_total_unique_peptides": len(unique_peptides),
        "phase2_delta_peptides": len(delta_peps),
        "dense_human_genes": len(dense_genes),
        "low_expression_genes": len(low_500),
        "viral_species": [x[0] for x in VIRUS_SPECS],
        "target_tissues": list(TARGET_TISSUES.keys()),
        "n_alleles": panel_meta["n_alleles"],
        "distinct_pseudosequences": panel_meta["distinct_pseudosequences"],
        "alleles_std": panel_meta["alleles_std"],
        "alleles_netmhcpan": panel_meta["alleles_netmhcpan"],
        "netmhcpan_executable": cfg1["netmhcpan_executable"],
        "cpu_workers": 20,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    (CONFIG_DIR / "study_phase2.json").write_text(json.dumps(cfg2, indent=2) + "\n")
    print(json.dumps({k: v for k, v in cfg2.items() if not k.startswith("alleles_")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
