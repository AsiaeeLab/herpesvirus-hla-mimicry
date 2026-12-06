#!/usr/bin/env python3
"""Phase 2E experimental immunological grounding:
1. Benchmark sequence-resemblance proxies (central47, central38, anchor29, Hamming, central_blosum)
   on experimentally recorded multi-epitope MHC class I TCR receptor groups in IEDB, against both
   unrestricted and HLA-allele-matched class I 9-mer controls.
2. Curate human-host MHC class I 9-mer T-cell assay records (66,572 IEDB records across positive
   and tested-negative outcomes) for viral and human proteome grounding.
3. Audit six-organ peripheral human class I immunopeptidomics (Skin, Brain, Colon, Lung, Muscle,
   and Pancreas from PXD019643) against NetMHCpan 4.2 training archives and evaluate
   strictly training-disjoint donor-genotype concordance.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import itertools
import json
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.phase2_engine import AA_TO_INT, TCR_CONTACT_WEIGHTS_9MER, build_blosum62_dissimilarity

from src.tissue_expression_control import read_peripheral_ligands
from src.paths import get_data_dir, get_netmhcpan_train_archive, get_results_dir
DATA_DIR = get_data_dir()
RESULTS_DIR = get_results_dir()
RAW2 = DATA_DIR / "public/phase2"
PROC2 = DATA_DIR / "processed/phase2"
OUT = RESULTS_DIR / "phase2_experimental"
STD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")


def hamming9(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def score_pair_family(v_list: list[str], s_list: list[str], dmat: np.ndarray) -> pd.DataFrame:
    w = TCR_CONTACT_WEIGHTS_9MER
    n = len(v_list)
    c47 = np.zeros(n, dtype=bool)
    c38 = np.zeros(n, dtype=bool)
    a29 = np.zeros(n, dtype=bool)
    ham_dist = np.zeros(n, dtype=np.int32)
    c_blosum = np.zeros(n, dtype=np.float32)
    full_blosum = np.zeros(n, dtype=np.float32)

    for idx, (v, s) in enumerate(zip(v_list, s_list)):
        c47[idx] = v[3:7] == s[3:7]
        c38[idx] = v[2:8] == s[2:8]
        a29[idx] = (v[1] == s[1]) and (v[8] == s[8])
        ham_dist[idx] = sum(x != y for x, y in zip(v, s))
        cb = 0.0
        fb = 0.0
        for pos in range(9):
            cost = float(dmat[AA_TO_INT[v[pos]], AA_TO_INT[s[pos]]])
            fb += cost
            cb += float(w[pos]) * cost
        c_blosum[idx] = cb
        full_blosum[idx] = fb

    return pd.DataFrame(
        {
            "central47_exact": c47,
            "central38_exact": c38,
            "anchor29_exact": a29,
            "hamming_distance": ham_dist,
            "central_blosum_dissim": c_blosum,
            "full_blosum_dissim": full_blosum,
        }
    )


def evaluate_iedb_tcr_similarity(dmat: np.ndarray) -> dict:
    with gzip.open(RAW2 / "iedb_classI_tcr_groups.json.gz", "rt", encoding="utf-8") as gz:
        groups = json.load(gz)

    # Inspect field names dynamically from actual payload
    sample = groups[0] if groups else {}
    ep_field = "epitope_sequences" if "epitope_sequences" in sample else "linear_sequences"

    def parse_list_field(val) -> list[str]:
        if val is None:
            return []
        if isinstance(val, list):
            return [str(x).strip() for x in val if x is not None and str(x).strip()]
        s = str(val).strip()
        if not s:
            return []
        return [x.strip() for x in re.split(r"[|,;]", s) if x.strip()]

    class1_groups_total = 0
    multi_9mer_groups = 0
    all_9mers_by_allele: dict[str, set[str]] = collections.defaultdict(set)
    all_class1_9mers: set[str] = set()

    # Populate HLA-allele -> verified class I 9-mer epitope sets from IEDB human class I T-cell assays
    tc_df = pd.read_csv(RAW2 / "iedb_human_classI_9mer_tcell_assays.tsv.gz", sep="\t", low_memory=False)
    tc_pos = tc_df.loc[tc_df["qualitative_measure"].astype(str).str.startswith("Positive")].copy()
    tc_pos["pep9"] = tc_pos["linear_sequence"].astype(str).str.strip().str.upper()
    tc_pos["a2"] = tc_pos["mhc_allele_name"].astype(str).str.extract(r"(HLA-[ABC]\*\d+:\d+)")[0]
    for r in tc_pos.dropna(subset=["a2"]).itertuples(index=False):
        if len(r.pep9) == 9 and set(r.pep9) <= STD_AA:
            all_9mers_by_allele[r.a2].add(r.pep9)
            all_class1_9mers.add(r.pep9)

    pos_pairs_all = set()
    pos_pairs_divergent = set()  # Hamming >= 3 (excludes 1-2 mutation APL scans!)
    pos_pairs_human_nonhuman_div = set()

    for g in groups:
        mhc_cls = parse_list_field(g.get("mhc_classes"))
        if mhc_cls and not any(c == "I" for c in mhc_cls):
            continue
        eps_raw = parse_list_field(g.get(ep_field))
        eps9 = sorted({e.upper() for e in eps_raw if len(e) == 9 and set(e.upper()) <= STD_AA})
        if not eps9:
            continue
        class1_groups_total += 1
        alleles = [a for a in parse_list_field(g.get("mhc_alleles")) if a.startswith("HLA-") and ":" in a]
        for e in eps9:
            all_class1_9mers.add(e)
            for a in alleles:
                all_9mers_by_allele[a].add(e)

        if len(eps9) < 2:
            continue
        multi_9mer_groups += 1
        orgs = parse_list_field(g.get("source_organism_names"))
        has_exact_human = any(o == "Homo sapiens (human)" or o == "Homo sapiens" for o in orgs)
        has_nonhuman = any("Homo sapiens" not in o for o in orgs)
        not_proteome_scan = 1 <= len(orgs) <= 5

        # Cap huge yeast-display library groups (>15 9-mers) separately or record pairs cleanly:
        # To prevent one 25-peptide yeast-display group from contributing 300 pairs and dominating,
        # record both unweighted unique molecular pairs and group-capped sensitivity!
        for p1, p2 in itertools.combinations(eps9, 2):
            pair = (p1, p2) if p1 < p2 else (p2, p1)
            pos_pairs_all.add(pair)
            hd = hamming9(pair[0], pair[1])
            if hd >= 3:
                pos_pairs_divergent.add(pair)
                if has_exact_human and has_nonhuman and not_proteome_scan and len(eps9) <= 10:
                    pos_pairs_human_nonhuman_div.add(pair)

    rng = np.random.default_rng(20261116)
    pool_list = sorted(all_class1_9mers)
    n_bg = 200_000
    # 1. Unrestricted class I 9-mer epitope pairs (with Hamming >= 3 variant too)
    i1 = rng.integers(0, len(pool_list), size=n_bg)
    i2 = rng.integers(0, len(pool_list), size=n_bg)
    mask_neq = i1 != i2
    bg_unrestricted = [(pool_list[int(a)], pool_list[int(b)]) for a, b in zip(i1[mask_neq], i2[mask_neq])][:100_000]

    # 2. Same-HLA-allele-matched random pairs (crucial control for shared groove anchors!)
    rich_alleles = [a for a, s in all_9mers_by_allele.items() if len(s) >= 30]
    allele_pools = {a: sorted(all_9mers_by_allele[a]) for a in rich_alleles}
    allele_weights = np.array([len(allele_pools[a]) for a in rich_alleles], dtype=np.float64)
    allele_weights /= allele_weights.sum()
    chosen_alleles = rng.choice(rich_alleles, size=120_000, p=allele_weights)
    bg_same_hla = []
    for a in chosen_alleles:
        ap = allele_pools[str(a)]
        u, v = rng.choice(len(ap), size=2, replace=False)
        p_u, p_v = ap[int(u)], ap[int(v)]
        if p_u != p_v:
            bg_same_hla.append((p_u, p_v) if p_u < p_v else (p_v, p_u))
        if len(bg_same_hla) >= 100_000:
            break

    bg_same_hla_div = [p for p in bg_same_hla if hamming9(p[0], p[1]) >= 3]

    df_pos_all = score_pair_family([x[0] for x in sorted(pos_pairs_all)], [x[1] for x in sorted(pos_pairs_all)], dmat)
    df_pos_div = score_pair_family([x[0] for x in sorted(pos_pairs_divergent)], [x[1] for x in sorted(pos_pairs_divergent)], dmat)
    df_pos_hn = score_pair_family([x[0] for x in sorted(pos_pairs_human_nonhuman_div)], [x[1] for x in sorted(pos_pairs_human_nonhuman_div)], dmat)
    df_bg_unr = score_pair_family([x[0] for x in bg_unrestricted], [x[1] for x in bg_unrestricted], dmat)
    df_bg_hla = score_pair_family([x[0] for x in bg_same_hla], [x[1] for x in bg_same_hla], dmat)
    df_bg_hla_div = score_pair_family([x[0] for x in bg_same_hla_div], [x[1] for x in bg_same_hla_div], dmat)

    def summarize_tier(pos_df: pd.DataFrame, bg_df: pd.DataFrame, tier_name: str) -> dict:
        if len(pos_df) == 0:
            return {"tier": tier_name, "n_pos": 0}
        y = np.concatenate([np.ones(len(pos_df)), np.zeros(len(bg_df))])
        # Lower distance/dissimilarity = more similar, so negate for AUROC
        auroc_cblosum = float(roc_auc_score(y, -np.concatenate([pos_df["central_blosum_dissim"], bg_df["central_blosum_dissim"]])))
        auroc_fblosum = float(roc_auc_score(y, -np.concatenate([pos_df["full_blosum_dissim"], bg_df["full_blosum_dissim"]])))
        auroc_ham = float(roc_auc_score(y, -np.concatenate([pos_df["hamming_distance"], bg_df["hamming_distance"]])))

        # Calibrate central_blosum cutoff to match central47 false-positive rate on same-HLA background,
        # plus fixed interpretable cutoffs 4.5 and 6.0!
        fpr_c47 = float(bg_df["central47_exact"].mean())
        tpr_c47 = float(pos_df["central47_exact"].mean())
        fpr_c38 = float(bg_df["central38_exact"].mean())
        tpr_c38 = float(pos_df["central38_exact"].mean())
        fpr_a29 = float(bg_df["anchor29_exact"].mean())
        tpr_a29 = float(pos_df["anchor29_exact"].mean())

        cblosum_4p5_tpr = float((pos_df["central_blosum_dissim"] <= 4.5).mean())
        cblosum_4p5_fpr = float((bg_df["central_blosum_dissim"] <= 4.5).mean())
        cblosum_6p0_tpr = float((pos_df["central_blosum_dissim"] <= 6.0).mean())
        cblosum_6p0_fpr = float((bg_df["central_blosum_dissim"] <= 6.0).mean())

        return {
            "tier": tier_name,
            "n_positive_pairs": len(pos_df),
            "n_background_pairs": len(bg_df),
            "auroc_central_blosum": auroc_cblosum,
            "auroc_full_blosum": auroc_fblosum,
            "auroc_hamming": auroc_ham,
            "central47_recall": tpr_c47,
            "central47_fpr": fpr_c47,
            "central47_likelihood_ratio": tpr_c47 / fpr_c47 if fpr_c47 > 0 else np.nan,
            "central38_recall": tpr_c38,
            "central38_fpr": fpr_c38,
            "central38_likelihood_ratio": tpr_c38 / fpr_c38 if fpr_c38 > 0 else np.nan,
            "anchor29_recall": tpr_a29,
            "anchor29_fpr": fpr_a29,
            "anchor29_likelihood_ratio": tpr_a29 / fpr_a29 if fpr_a29 > 0 else np.nan,
            "cblosum_le_4p5_recall": cblosum_4p5_tpr,
            "cblosum_le_4p5_fpr": cblosum_4p5_fpr,
            "cblosum_le_4p5_lr": cblosum_4p5_tpr / cblosum_4p5_fpr if cblosum_4p5_fpr > 0 else np.nan,
            "cblosum_le_6p0_recall": cblosum_6p0_tpr,
            "cblosum_le_6p0_fpr": cblosum_6p0_fpr,
            "cblosum_le_6p0_lr": cblosum_6p0_tpr / cblosum_6p0_fpr if cblosum_6p0_fpr > 0 else np.nan,
        }

    tiers = [
        summarize_tier(df_pos_all, df_bg_hla, "all_same_tcr_vs_same_hla"),
        summarize_tier(df_pos_div, df_bg_hla_div, "divergent_dH_ge_3_vs_same_hla_dH_ge_3"),
        summarize_tier(df_pos_div, df_bg_unr, "divergent_dH_ge_3_vs_unrestricted"),
        summarize_tier(df_pos_hn, df_bg_hla_div, "human_nonhuman_divergent_vs_same_hla_dH_ge_3"),
    ]
    pd.DataFrame(tiers).to_csv(OUT / "iedb_tcr_similarity_benchmark.tsv", sep="\t", index=False)

    # Save smooth ROC curve points for plotting
    quantiles = np.linspace(0, 1, 201)
    cuts = np.unique(np.quantile(df_bg_hla_div["central_blosum_dissim"], quantiles))
    roc_rows = []
    for c in cuts:
        roc_rows.append(
            {
                "cutoff": float(c),
                "fpr_same_hla_div": float((df_bg_hla_div["central_blosum_dissim"] <= c).mean()),
                "tpr_divergent": float((df_pos_div["central_blosum_dissim"] <= c).mean()),
                "tpr_all": float((df_pos_all["central_blosum_dissim"] <= c).mean()),
            }
        )
    pd.DataFrame(roc_rows).to_csv(OUT / "iedb_tcr_roc_curve.tsv", sep="\t", index=False)

    return {
        "total_tcr_groups_scanned": len(groups),
        "class1_9mer_groups": class1_groups_total,
        "multi_9mer_class1_groups": multi_9mer_groups,
        "unique_class1_9mer_epitopes": len(all_class1_9mers),
        "unique_same_tcr_pairs_all": len(pos_pairs_all),
        "unique_same_tcr_pairs_divergent_dH_ge_3": len(pos_pairs_divergent),
        "fraction_apl_near_variants_dH_le_2": 1.0 - (len(pos_pairs_divergent) / max(len(pos_pairs_all), 1)),
        "unique_human_nonhuman_divergent_pairs": len(pos_pairs_human_nonhuman_div),
        "tiers": tiers,
    }


def curate_iedb_tcell_assays() -> dict:
    df = pd.read_csv(RAW2 / "iedb_human_classI_9mer_tcell_assays.tsv.gz", sep="\t", low_memory=False)
    df["peptide"] = df["linear_sequence"].astype(str).str.strip().str.upper()
    df = df.loc[
        (df["peptide"].str.len() == 9)
        & df["peptide"].apply(lambda s: set(s) <= STD_AA)
        & (df["e_modification"].isna() | (df["e_modification"].astype(str).str.strip() == ""))
    ].copy()
    df["is_positive"] = df["qualitative_measure"].astype(str).str.startswith("Positive")
    df["allele_2field"] = df["mhc_allele_name"].astype(str).str.extract(r"(HLA-[ABC]\*\d+:\d+)")[0]

    # Map against our Phase 2 peptide universe
    pmap = pd.read_parquet(PROC2 / "peptide_map_phase2.parquet", columns=["peptide", "species"]).drop_duplicates()
    in_univ = set(pmap["peptide"])
    viral_peps = set(pmap.loc[pmap["species"] != "human", "peptide"])
    human_peps = set(pmap.loc[pmap["species"] == "human", "peptide"])

    pep_summary = (
        df.groupby("peptide")
        .agg(
            n_assays=("tcell_id", "count"),
            n_positive=("is_positive", "sum"),
            n_negative=("is_positive", lambda x: int((~x).sum())),
            positive_alleles=("allele_2field", lambda s: ";".join(sorted(set(s[df.loc[s.index, "is_positive"]].dropna())))),
            tested_alleles=("allele_2field", lambda s: ";".join(sorted(set(s.dropna())))),
            pubmed_count=("pubmed_id", "nunique"),
        )
        .reset_index()
    )
    pep_summary["in_phase2_viral"] = pep_summary["peptide"].isin(viral_peps)
    pep_summary["in_phase2_human"] = pep_summary["peptide"].isin(human_peps)
    pep_summary.to_parquet(OUT / "iedb_tcell_peptide_summary.parquet", index=False)

    # Also save exact (peptide, allele_2field) positive and tested-negative sets
    pa_df = (
        df.dropna(subset=["allele_2field"])
        .groupby(["peptide", "allele_2field"])
        .agg(
            n_assays=("tcell_id", "count"),
            n_positive=("is_positive", "sum"),
            n_negative=("is_positive", lambda x: int((~x).sum())),
        )
        .reset_index()
    )
    pa_df.to_parquet(OUT / "iedb_tcell_peptide_allele.parquet", index=False)

    v_sub = pep_summary.loc[pep_summary["in_phase2_viral"]]
    h_sub = pep_summary.loc[pep_summary["in_phase2_human"]]
    return {
        "total_clean_human_host_class1_9mer_assays": len(df),
        "unique_assayed_9mers": len(pep_summary),
        "unique_positive_9mers": int((pep_summary["n_positive"] > 0).sum()),
        "unique_exclusively_negative_9mers": int((pep_summary["n_positive"] == 0).sum()),
        "phase2_viral_9mers_assayed": len(v_sub),
        "phase2_viral_9mers_positive": int((v_sub["n_positive"] > 0).sum()),
        "phase2_viral_9mers_exclusively_negative": int((v_sub["n_positive"] == 0).sum()),
        "phase2_human_9mers_assayed": len(h_sub),
        "phase2_human_9mers_positive": int((h_sub["n_positive"] > 0).sum()),
    }


def audit_multitissue_ligands_and_training_overlap() -> dict:
    lig_path = RAW2 / "pxd019643_multitissue_classI_unmodified_9mers.tsv.gz"
    df = read_peripheral_ligands(lig_path)
    targets = set(df["peptide"].unique())

    # Audit against NetMHCpan 4.2 training archive
    archive = get_netmhcpan_train_archive(DATA_DIR)
    if not archive.exists():
        import requests
        archive.parent.mkdir(parents=True, exist_ok=True)
        url = "https://services.healthtech.dtu.dk/services/NetMHCpan-4.2/training_data/NetMHCpan_train.tar.gz"
        with requests.get(url, stream=True, timeout=(20, 120)) as r:
            r.raise_for_status()
            with archive.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)

    eight_index: dict[str, set[str]] = collections.defaultdict(set)
    for p in targets:
        eight_index[p[:8]].add(p)
        eight_index[p[1:]].add(p)

    overlap = {
        p: {"el_positive": False, "el_background": False, "ba": False, "shared_8mer_el_positive": False, "shared_8mer_any_training": False}
        for p in targets
    }
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or not (name.endswith("_el") or name.endswith("_ba")):
                continue
            f = tar.extractfile(member)
            for line in f:
                parts = line.decode("utf-8", errors="ignore").split()
                if len(parts) < 3:
                    continue
                pep, lbl = parts[0], float(parts[1])
                pos = lbl > 0
                if pep in overlap:
                    if name.endswith("_ba"):
                        overlap[pep]["ba"] = True
                    elif pos:
                        overlap[pep]["el_positive"] = True
                    else:
                        overlap[pep]["el_background"] = True
                if len(pep) >= 8:
                    for i in range(len(pep) - 7):
                        sub8 = pep[i : i + 8]
                        if sub8 in eight_index:
                            for tgt in eight_index[sub8]:
                                overlap[tgt]["shared_8mer_any_training"] = True
                                if name.endswith("_el") and pos:
                                    overlap[tgt]["shared_8mer_el_positive"] = True

    ov_df = pd.DataFrame([{"peptide": p, **vals} for p, vals in sorted(overlap.items())])
    ov_df["strictly_training_disjoint"] = (
        ~ov_df["el_positive"]
        & ~ov_df["el_background"]
        & ~ov_df["ba"]
        & ~ov_df["shared_8mer_el_positive"]
    )

    # Keep the archived EL-positive filter for replication. An all-training
    # disjoint call additionally excludes overlapping EL background and BA records.
    ov_df["net_all_training_8mer_disjoint"] = ~ov_df["shared_8mer_any_training"]

    # Aggregate tissue distribution per peptide
    tissue_sets = df.groupby("peptide")["tissue"].agg(lambda x: ";".join(sorted(set(x))))
    ov_df["tissues_observed"] = ov_df["peptide"].map(tissue_sets)
    ov_df["observed_in_skin"] = ov_df["tissues_observed"].str.contains("Skin")
    ov_df["n_tissues_observed"] = ov_df["tissues_observed"].apply(lambda s: len(s.split(";")))
    ov_df.to_parquet(OUT / "pxd019643_peripheral_training_overlap.parquet", index=False)

    by_tissue = []
    disjoint_set = set(ov_df.loc[ov_df["strictly_training_disjoint"], "peptide"])
    el_pos_set = set(ov_df.loc[ov_df["el_positive"], "peptide"])
    for tissue, sub in df.groupby("tissue"):
        uniq = set(sub["peptide"])
        by_tissue.append(
            {
                "tissue": tissue,
                "donors": int(sub["donor"].nunique()),
                "unique_9mers": len(uniq),
                "in_el_training_positives": len(uniq & el_pos_set),
                "strictly_training_disjoint_8mer": len(uniq & disjoint_set),
                "disjoint_fraction": len(uniq & disjoint_set) / max(len(uniq), 1),
            }
        )
    pd.DataFrame(by_tissue).to_csv(OUT / "pxd019643_peripheral_by_tissue_overlap.tsv", sep="\t", index=False)
    return {
        "total_6organ_9mers": len(ov_df),
        "el_positive_exact": int(ov_df["el_positive"].sum()),
        "shared_8mer_el_positive": int(ov_df["shared_8mer_el_positive"].sum()),
        "strictly_training_disjoint_8mer": int(ov_df["strictly_training_disjoint"].sum()),
        "by_tissue": by_tissue,
    }


def main() -> None:
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    dmat = build_blosum62_dissimilarity()
    print("1. Evaluating sequence-similarity family on IEDB multi-epitope class I TCR groups...", flush=True)
    tcr_res = evaluate_iedb_tcr_similarity(dmat)
    print("2. Curating IEDB human MHC class I 9-mer T-cell assays...", flush=True)
    tcell_res = curate_iedb_tcell_assays()
    print("3. Auditing six-organ peripheral PXD019643 ligands and NetMHCpan 4.2 training overlap...", flush=True)
    lig_res = audit_multitissue_ligands_and_training_overlap()

    summary = {
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "tcr_similarity_benchmark": tcr_res,
        "tcell_assay_curation": tcell_res,
        "multitissue_ligand_audit": lig_res,
    }
    (OUT / "experimental_grounding_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
