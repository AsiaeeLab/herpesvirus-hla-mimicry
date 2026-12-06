"""Manuscript-ready values from audit tables; percentages omit the percent sign."""
from pathlib import Path

import pandas as pd

from src.paths import get_results_dir


def values(root: Path | None = None):
    results = root / "results" if root is not None else get_results_dir()

    def read(directory, name):
        return pd.read_csv(results / directory / (name + ".tsv"), sep="\t")

    expr = read("phase2_suite","organ_expression_control").set_index("predictor")
    driver = read("phase3_audit","driver_four_peptide_sensitivity").set_index(["predictor","unit"])
    overlap = read("phase3_audit","training_overlap_sensitivity").set_index("unit")
    joint = read("erap_probe","test_a_phase3_2504_joint_hla_erap_profiles").set_index("superpop")
    binary = read("erap_probe","test_b_strict_9mers").set_index("system")
    projection = read("erap_probe","fixed_panel_dependence").iloc[0]
    hap = read("erap_probe","hap1_rank_marginal_survival").iloc[0]
    tail = read("phase3_audit","crossdome_tail_sensitivity").set_index("background")
    anchor = read("phase3_audit","beta_verified_anchor").iloc[0]
    reg = read("phase2_suite","two_way_clustered_models")
    reg = reg[reg.scope.str.startswith("grand")].set_index(["predictor","outcome","term"])
    ry = read("chm_suite", "figure5c_gene_expression").set_index("Cell type").loc["myonuclei"]
    peripheral = read("chm_suite", "peripheral_training_overlap").set_index("training_records").loc["components"]
    macros = {}
    for pred,word in [("netmhcpan","Net"),("mhcflurry","Flu")]:
        for label,decoy in [("Rand","random"),("Match","expression_matched")]:
            macros["ext"+word+label+"GainPts"] = r"\ensuremath{" + f"{100 * expr.loc[pred,decoy+'_decoys_expression_gain']:+.2f}" + "}"
            macros["ext"+word+label+"SeqAUROC"] = f"{expr.loc[pred,decoy+'_decoys_auroc_sequence_only']:.3f}"
    for sp in ("EUR","SAS"):
        macros["joint"+sp+"LowerPct"] = f"{joint.loc[sp,'pct_A0201_and_ERAP2_pos']:.2f}"
        macros["joint"+sp+"UpperPct"] = f"{joint.loc[sp,'pct_A0201_and_ERAP2_pos_upper']:.2f}"
    for word,system in [("Silac","SILAC_W632_ERAP2_KO"),("BFiftyOne","B51_ERAP2_KO_vs_WT")]:
        macros["sibling"+word+"OR"] = f"{binary.loc[system,'fail_concordance_OR']:.2f}"
        macros["sibling"+word+"P"] = f"{binary.loc[system,'p_fail_concordance_perm']:.3f}"
    for key,col in [("erapPairIndependentPct","independent_pct"),("erapDeduplicatedPct","deduplicated_pct"),
                    ("erapBoundLowPct","dependence_lower_pct"),("erapBoundHighPct","dependence_upper_pct")]:
        macros[key] = f"{projection[col]:.2f}"
    gene = driver.loc["netmhcpan","gene"]
    mut = driver.loc["netmhcpan","mutation"]
    c = read("chm_suite","conservation_units").iloc[0]
    macros.update({
        "olsFluHydroRatioP":f"= {reg.loc[('mhcflurry','ols_cond_union_ratio','hydropathy_sd_z'),'p']:.3f}",
        "hydroPvalSupertype":f"= {reg.loc[('netmhcpan','ols_supertype_switching_gain','hydropathy_sd_z'),'p']:.4f}",
        "hapObservedPct":f"{hap.observed_pct:.2f}", "hapIndependentPct":f"{hap.independent_pct:.2f}",
        "hapAuditLowPP":f"{hap.audit_ci_low_pp:.2f}", "hapAuditHighPP":f"{hap.audit_ci_high_pp:.2f}",
        "ryrOneMuscle":f"{ry.nCPM:,.1f}",
        "escSelNetMFourTop":f"{gene.top_score:.2f}", "escSelNetMFourSubmod":f"{gene.diploid_submodular:.2f}",
        "driverGeneLowPP":f"{gene.ci_low_pp:.2f}", "driverGeneHighPP":f"{gene.ci_high_pp:.2f}",
        "driverMutationGroups":str(int(mut.groups)), "driverMutationTopPct":f"{mut.top_score:.2f}",
        "driverMutationDiploidPct":f"{mut.diploid_submodular:.2f}", "driverMutationGainPP":f"{mut.gain_pp:+.3f}",
        "driverMutationAuditLowPP":f"{mut.audit_ci_low_pp:.3f}",
        "driverMutationAuditHighPP":f"{mut.audit_ci_high_pp:+.3f}",
        "driverMutationFluGainPP":f"{driver.loc[('mhcflurry','mutation'),'gain_pp']:+.3f}",
        "driverFluDisjointGenes":str(int(driver.loc[('mhcflurry','gene_disjoint'),'genes'])),
        "driverFluDisjointGainPP":f"{driver.loc[('mhcflurry','gene_disjoint'),'gain_pp']:+.2f}",
        "peripheralAtlasFluExact":f"{peripheral.flurry_exact:,}",
        "peripheralAtlasFluEightOverlap":f"{peripheral.flurry_8mer:,}",
        "driverFluEightOverlap":f"{overlap.loc['driver_assay_ninemers','flurry_8mer']:,}",
        "crossHlaMatchedContact":str(int(tail.loc["hla_proportions","contact"])),
        "crossHlaMatchedUnweighted":str(int(tail.loc["hla_proportions","unweighted"])),
        "crossPooledPairedP":f"{tail.loc['pooled','paired_p']:.4f}",
        "tcrBetaAnchorEnrichment":f"{anchor.enrichment:.2f}",
        "herpPerfectCentralRecords":f"{int(c.audit_perfect_records):,}", "herpCentralEvaluable":f"{int(c.audit_evaluable_records):,}",
        "herpSpeciesMeanPerfectPct":f"{c.audit_species_mean_perfect_pct:.2f}",
        "herpDistinctEpitopes":str(int(c.distinct_epitopes)), "herpDistinctAssociatedEpitopes":str(int(c.audit_distinct_associated)),
    })
    return macros
