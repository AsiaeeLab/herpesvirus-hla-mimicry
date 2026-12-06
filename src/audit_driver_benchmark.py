"""Four-peptide ESCAPE-seq driver benchmark with paired, equal-gene weighting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from src.run_phase3_audits import select_panel_indices

from src.paths import get_data_dir, get_config_dir, get_results_dir
OUT = get_results_dir() / "phase3_audit"
TRAIN = Path.home() / ".local/share/mhcflurry/4/2.2.0/models_class1_presentation"


def training_sequences(*, include_presentation_fit=False):
    filenames = [
        TRAIN / "models" / (name + "_train_data.csv.bz2")
        for name in ("affinity_predictor", "processing_predictor", "processing_predictor_no_flank")]
    if include_presentation_fit:
        filenames.append(TRAIN / "train_data.csv.bz2")
    peptides = set()
    for path in filenames:
        peptides.update(pd.read_csv(path, usecols=["peptide"]).peptide.dropna())
    return peptides, {p[i:i+8] for p in peptides for i in range(len(p)-7)}


def main():
    excel = get_data_dir() / "public/phase3/41588_2025_2268_MOESM10_ESM.xls"
    drivers = pd.read_excel(excel, sheet_name="oncogene")
    drivers["base_gene"] = drivers.gene.str.split("-").str[0]
    with np.load(OUT / "escapeseq_50hla_predictions.npz") as cache:
        alleles = list(cache["alleles"])
        index = {p: i for i, p in enumerate(cache["peptides"])}
        ranks = {name:cache[name + "_rank"] for name in ("netmhcpan","mhcflurry")}
    drivers = drivers[drivers.AA.isin(index)].copy()
    hla_cols = [a[4] + "*" + a[5:] for a in alleles]
    assays = drivers.groupby("AA")[hla_cols].mean()
    if assays.isna().any().any():
        raise ValueError("Missing driver assay measurement")
    donor_calls = pd.read_csv(get_data_dir() / "public/phase2/20181129_HLA_types_full_1000_Genomes_Project_panel.txt",
                              sep="\t", dtype=str)
    certain = np.zeros((len(donor_calls), len(alleles)), bool)
    for locus in "ABC":
        for slot in (1,2):
            col = donor_calls[f"HLA-{locus} {slot}"].fillna("")
            for i, raw in enumerate(col):
                # Reproduce the frozen 50-HLA cohort used by the published benchmark.
                allele = "HLA-" + locus + raw.replace("HLA-", "").replace(locus+"*", "")
                if allele in alleles:
                    certain[i, alleles.index(allele)] = True
    train, kmers = training_sequences()
    full_train, full_kmers = training_sequences(include_presentation_fit=True)
    overlap = pd.read_parquet(get_results_dir() / "phase2_experimental/pxd019643_peripheral_training_overlap.parquet")
    peripheral = set(overlap.loc[overlap.strictly_training_disjoint,"peptide"])
    driver_set = set(drivers.AA)
    def check(pool):
        return {p for p in pool if p[:8] in kmers or p[1:] in kmers}
    documented = set(overlap.loc[overlap.el_background | overlap.ba, "peptide"])
    doc8 = {p[i:i+8] for p in documented for i in (0,1)}
    overlap_rows = []
    for unit, pool in [("peripheral_atlas_subset", peripheral), ("driver_assay_ninemers", driver_set)]:
        overlap_rows.append(dict(unit=unit, n=len(pool), flurry_exact=len(pool & train),
                                 flurry_8mer=len(check(pool)), full_flurry_exact=len(pool & full_train),
                                 full_flurry_8mer=sum(p[:8] in full_kmers or p[1:] in full_kmers for p in pool), documented_net_background_ba_8mer_lower_bound=
                                 sum(p[:8] in doc8 or p[1:] in doc8 for p in pool)))
    pd.DataFrame(overlap_rows).to_csv(OUT / "training_overlap_sensitivity.tsv", sep="\t", index=False)
    rows = []
    strategies = ("top_score", "diploid_submodular", "allele_greedy")
    excluded = check(driver_set)
    for pred, rank in ranks.items():
        donor_hits = (rank <= 2).astype("f") @ certain.T.astype("f") > 0
        for unit, keys, clean in [("gene", ["base_gene"], False),
                                  ("mutation", ["base_gene","mutation"], False),
                                  ("gene_disjoint", ["base_gene"], True),
                                  ("gene_disjoint_including_presentation_fit", ["base_gene"], True)]:
            if clean and pred != "mhcflurry":
                continue
            drop = excluded
            if unit == "gene_disjoint_including_presentation_fit":
                drop = {p for p in driver_set if p[:8] in full_kmers or p[1:] in full_kmers}
            d = drivers[~drivers.AA.isin(drop)] if clean else drivers
            groups = []
            for key, block in d.groupby(keys[0] if len(keys)==1 else keys):
                peps = sorted(block.AA.unique())
                measured = assays.loc[peps].to_numpy() > 3.8
                if len(peps) < 6 or not measured.any():
                    continue
                ix = [index[p] for p in peps]
                g = dict(gene=key if isinstance(key,str) else key[0])
                for method in strategies:
                    sel = select_panel_indices(peps, rank[ix], donor_hits[ix], None, 4, method)
                    union = measured[sel].any(axis=0)
                    g[method] = certain[:,union].any(axis=1).mean() * 100
                    if method == "diploid_submodular":
                        chosen = {peps[i] for i in sel}
                        g["mixed"] = int(all(not chosen.issubset(set(v)) for _,v in block.groupby("mutation").AA))
                groups.append(g)
            by_gene = pd.DataFrame(groups).groupby("gene")[list(strategies)].mean()
            gain = (by_gene.diploid_submodular - by_gene.top_score).to_numpy()
            rng = np.random.default_rng(20261120)
            ci = np.quantile(rng.choice(gain,(2000 if unit == "gene" else 20000,len(gain))).mean(axis=1), [.025,.975])
            rows.append(dict(predictor=pred, unit=unit, genes=len(by_gene), groups=len(groups),
                             mixed_mutation_panels=sum(g["mixed"] for g in groups), **by_gene.mean().to_dict(),
                             gain_pp=gain.mean(), ci_low_pp=ci[0], ci_high_pp=ci[1]))
    audit_ci = json.loads((get_config_dir()/"falsification_reported.json").read_text())["audit_ci_pp"]
    for row in rows:
        if row["predictor"] == "netmhcpan":
            row["audit_ci_low_pp"], row["audit_ci_high_pp"] = audit_ci["driver_"+row["unit"]]
    pd.DataFrame(rows).to_csv(OUT / "driver_four_peptide_sensitivity.tsv", sep="\t", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(overlap_rows).to_string(index=False))

if __name__ == "__main__":
    main()
