"""Specimen-level decoy control using cognate-organ HPA expression (PXD019643)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.paths import get_data_dir, get_results_dir
TISSUES = dict(Brain="cerebral_cortex", Colon="colon", Lung="lung", Muscle="skeletal_muscle",
               Pancreas="pancreas", Skin="skin")


def read_peripheral_ligands(path: Path):
    records = pd.read_csv(path, sep="\t", low_memory=False)
    return records.loc[records["tissue"].isin(TISSUES)]


def evaluate(cohorts, human_map, ranked_peptides, alleles, ranks):
    records = read_peripheral_ligands(get_data_dir() / "public/phase2/pxd019643_multitissue_classI_unmodified_9mers.tsv.gz")
    overlap = pd.read_parquet(get_results_dir() / "phase2_experimental/pxd019643_peripheral_training_overlap.parquet")
    eligible = set(overlap.loc[overlap.strictly_training_disjoint, "peptide"])
    genes = human_map[["gene_id", "peptide"]].drop_duplicates()
    allele_index = {a: i for i, a in enumerate(alleles)}
    scores = {"random": [], "expression_matched": []}
    flow = []
    rng = np.random.default_rng(20261116)
    expr = cohorts.set_index("gene_id")
    for tissue, dense_col in sorted(TISSUES.items()):
        mapped = genes.assign(ntpm=genes.gene_id.map(expr[dense_col + "_ntpm"]))
        # A sum across possible source genes is unknown if a summand is missing.
        groups = mapped.groupby("peptide").ntpm
        abundance = groups.sum().where(groups.count() == groups.size()).dropna().sort_index()
        pool = abundance.index.to_numpy(dtype=str)
        log_expr = np.log1p(abundance.to_numpy())
        deciles = np.asarray(pd.qcut(log_expr, 10, labels=False, duplicates="drop"))
        pool_index = pd.Index(pool)
        for donor, grp in records[records.tissue.eq(tissue)].groupby("donor"):
            typed = grp.donor_hlaI_genotype.dropna().unique()
            if not len(typed):
                continue
            if len(typed) != 1:
                raise ValueError(f"Conflicting HLA types in {tissue}/{donor}")
            cols = [allele_index[a] for a in typed[0].replace("*", "").split(";") if a in allele_index]
            if len(cols) < 3:
                continue
            known = set(grp.peptide)
            pos = pool_index.get_indexer(sorted(known & eligible))
            pos = pos[pos >= 0]
            if len(pos) < 5:
                continue
            decoy_pool = np.flatnonzero(~pool_index.isin(known))
            random = rng.choice(decoy_pool, size=5 * len(pos), replace=False)
            bins = {b: decoy_pool[deciles[decoy_pool] == b] for b in np.unique(deciles[pos])}
            matched = np.concatenate([rng.choice(bins[deciles[i]], 5, replace=True) for i in pos])
            flow.append(dict(tissue=tissue, donor=donor, positive_observations=len(pos)))
            for label, negatives in [("random", random), ("expression_matched", matched)]:
                ids = np.r_[pos, negatives]
                ri = [ranked_peptides[p] for p in pool[ids]]
                best = ranks[np.ix_(ri, cols)].min(axis=1)
                if not np.isfinite(best).all():
                    raise ValueError("Missing rank in expression benchmark")
                seq = -np.log(best + 0.01)
                scores[label].append(np.column_stack((np.arange(len(ids)) < len(pos), seq, seq + .5 * log_expr[ids])))
    summary = dict(donors_tissue_specimens=len(flow),
                   strictly_8mer_disjoint_positive_observations=sum(r["positive_observations"] for r in flow),
                   training_filter="NetMHCpan EL-positive 8-mer and exact EL/background/BA exclusions")
    for label, rows in scores.items():
        y, seq, aug = np.vstack(rows).T
        base, added = roc_auc_score(y, seq), roc_auc_score(y, aug)
        summary.update({f"{label}_decoys_auroc_sequence_only": base,
                        f"{label}_decoys_auroc_plus_expression": added,
                        f"{label}_decoys_expression_gain": added - base})
    return summary, flow

