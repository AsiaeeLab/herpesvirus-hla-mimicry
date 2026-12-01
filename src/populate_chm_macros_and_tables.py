#!/usr/bin/env python3
"""Generate paper/generated_macros.tex and paper/tables_generated.tex for Cell Host & Microbe rebuild."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

import os
ROOT = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parents[1]))
CHM = ROOT / "results/chm_suite"
PAPER = ROOT / "paper"
BACKUP_MACROS = Path(os.environ.get("BASE_MACROS_PATH", ROOT / "paper/generated_macros.tex"))


def main() -> None:
    master = json.loads((CHM / "chm_master_summary.json").read_text())
    m1a = master["module_1a_pdb_3d_contacts"]
    m1b_n = master["module_1b_rank_equalization_netmhcpan"]
    m1b_f = master["module_1b_rank_equalization_mhcflurry"]
    m2 = master["module_2_keystone_conservation_and_memory"]
    m3 = master["module_3_thymus_vs_peripheral_and_convergence"]
    m4 = master["module_4_rank_equalized_equity_and_clinical_families"]
    m5 = master["module_5_rank_equalized_independence_and_milp"]

    eq_reg = m4["rank_equalized_population_equity"]["by_region"]
    fam_df = pd.read_csv(CHM / "trans_ethnic_clinical_hla_families.tsv", sep="\t")
    conv_df = pd.read_csv(CHM / "multi_herpesvirus_convergence.tsv", sep="\t").set_index("min_convergent_herpesviruses")
    th_org_df = pd.read_csv(CHM / "thymus_vs_peripheral_organ_ligands.tsv", sep="\t").set_index("organ")

    # Preserve all legacy Phase 1-3 / Supplement macros from backup so supplement.tex never misses a macro
    base_lines = [
        ln for ln in BACKUP_MACROS.read_text().splitlines()
        if ln.strip() and not ln.strip().startswith("%")
    ]

    new_macros = [
        ("nPdbStructures", f"{m1a['n_9mer_tcr_pmhc_structures']}"),
        ("pdbTcrBulgeThreeEightPct", f"{m1a['p3_p8_share_of_all_tcr_contacts'] * 100:.1f}"),
        ("pdbTcrBulgeFourEightPct", f"{m1a['p4_p8_share_of_all_tcr_contacts'] * 100:.1f}"),
        ("pdbTcrAnchorTwoNinePct", f"{m1a['p2_p9_share_of_all_tcr_contacts'] * 100:.1f}"),
        ("pdbAnchorGrooveFracPct", f"{m1a['p2_p9_hla_vs_total_contact_fraction'] * 100:.1f}"),
        ("pdbMedBulgeThreeEightPct", f"{m1a['per_structure_median_p3_p8_tcr_share'] * 100:.1f}"),
        ("rawNetCtoBRatio", f"{m1b_n['raw_C_to_B_binder_inflation_ratio']:.2f}"),
        ("rawNetCtoARatio", f"{m1b_n['raw_C_to_A_binder_inflation_ratio']:.2f}"),
        ("rawFluCtoBRatio", f"{m1b_f['raw_C_to_B_binder_inflation_ratio']:.2f}"),
        ("rawFluCtoARatio", f"{m1b_f['raw_C_to_A_binder_inflation_ratio']:.2f}"),
        ("eqBindersPerAllele", f"{m1b_n['equalized_binders_per_allele']:,}"),
        ("eqNetJointPairs", f"{m1b_n['n_joint_pairs_equalized']:,}"),
        ("eqFluJointPairs", f"{m1b_f['n_joint_pairs_equalized']:,}"),
        ("eqNetSources", f"{m4['rank_equalized_population_equity']['n_source_pairs_equalized']:,}"),
        ("herpMeanCtcrPct", f"{m2['herpesvirus_mean_C_tcr'] * 100:.1f}"),
        ("herpUniversalPct", f"{m2['herpesvirus_mean_frac_universal_95pct'] * 100:.1f}"),
        ("rnaUniversalPct", f"{m2['rna_virus_mean_frac_universal_95pct'] * 100:.1f}"),
        ("herpIedbTotal", f"{m2['herpesvirus_iedb_cd8_total']:,}"),
        ("herpMimicIedbTotal", f"{m2['herpesvirus_mimicry_iedb_cd8_total']:,}"),
        ("pxdPeriphSixOrganTotal", f"{m3['peripheral_6organ_9mers']:,}"),
        ("pxdPeriphOnlyTotal", f"{m3['peripheral_restricted_thymus_absent_9mers']:,}"),
        ("pxdSharedThymusPeriph", f"{m3['shared_thymus_and_peripheral_9mers']:,}"),
        ("pxdMimicSkin", f"{int(th_org_df.loc['Skin', 'peripheral_restricted_keystone_mimic_ligands']):,}"),
        ("pxdMimicMuscle", f"{int(th_org_df.loc['Muscle', 'peripheral_restricted_keystone_mimic_ligands']):,}"),
        ("pxdMimicPancreas", f"{int(th_org_df.loc['Pancreas', 'peripheral_restricted_keystone_mimic_ligands']):,}"),
        ("pxdMimicBrain", f"{int(th_org_df.loc['Brain', 'peripheral_restricted_keystone_mimic_ligands']):,}"),
        ("pxdMimicColon", f"{int(th_org_df.loc['Colon', 'peripheral_restricted_keystone_mimic_ligands']):,}"),
        ("pxdMimicLung", f"{int(th_org_df.loc['Lung', 'peripheral_restricted_keystone_mimic_ligands']):,}"),
        ("convFiveDenseObs", f"{int(conv_df.loc[5, 'obs_human_dense_bulges']):,}"),
        ("convFiveDenseEnr", f"{conv_df.loc[5, 'ind_lineage_enrichment_dense']:.2f}"),
        ("convFiveDenseZ", f"{conv_df.loc[5, 'ind_lineage_z_dense']:+.1f}"),
        ("convFivePeriphObs", f"{int(conv_df.loc[5, 'obs_periph_restricted_ligand_bulges']):,}"),
        ("convFivePeriphEnr", f"{conv_df.loc[5, 'ind_lineage_enrichment_periph']:.2f}"),
        ("convFivePeriphP", f"{conv_df.loc[5, 'ind_lineage_mc_p_periph']:.3f}"),
        ("convSixPeriphObs", f"{int(conv_df.loc[6, 'obs_periph_restricted_ligand_bulges']):,}"),
        ("convSixPeriphP", f"{conv_df.loc[6, 'ind_lineage_mc_p_periph']:.3f}"),
        ("eqAZeroTwoEUR", f"{eq_reg['EUR']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoAMR", f"{eq_reg['AMR']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoEAS", f"{eq_reg['EAS']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoAFR", f"{eq_reg['AFR']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoSAS", f"{eq_reg['SAS']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoCliffSASPP", f"{eq_reg['EUR']['a02_fixed_cov_lower_pct'] - eq_reg['SAS']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoCliffAFRPP", f"{eq_reg['EUR']['a02_fixed_cov_lower_pct'] - eq_reg['AFR']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoCliffEASPP", f"{eq_reg['EUR']['a02_fixed_cov_lower_pct'] - eq_reg['EAS']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqRungOneRatio", f"{m5['rank_equalized_ladder_skin1000_alpha3']['rung1_all_pairs_ratio']:.3f}"),
        ("eqRungThreeRatio", f"{m5['rank_equalized_ladder_skin1000_alpha3']['rung3_nonoverlapping_ge9_ratio']:.3f}"),
        ("eqRungFourRatio", f"{m5['rank_equalized_ladder_skin1000_alpha3']['rung4_distant_ge30_dH6_ratio']:.3f}"),
        ("eqGreedyExactPct", f"{m5['rank_equalized_submodular_milp']['greedy_exact_match_pct']:.1f}"),
        ("eqBroadMeanK", f"{m5['rank_equalized_submodular_milp']['broad_mean_exact_k_100']:.2f}"),
        ("eqMaxExactK", f"{m5['rank_equalized_submodular_milp']['max_exact_k_100']}"),
    ]

    header = ["% Auto-generated by src/populate_chm_macros_and_tables.py — DO NOT EDIT MANUALLY"]
    for name, val in new_macros:
        base_lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    (PAPER / "generated_macros.tex").write_text("\n".join(header + base_lines) + "\n")

    # Build Table 1: Eight Published Clinical HLA Class I Risk-Allele Families & Haplotype Benchmarks
    cite_map = {
        "NVP_SCAR_C_Fpocket": "\\citep{pavlos2017nevirapine}",
        "CTX_SCAR_B_Pocket": "\\citep{li2025cotrimoxazole}",
        "Allopurinol_Abacavir_B58": "\\citep{mallal2008abacavir,campbell2025allopurinol}",
        "Ankylosing_Spondylitis_B27": "\\citep{evans2011erap1,yang2022}",
        "Psoriasis_Epidermal_ClassI": "\\citep{feng2009psoriasis,okada2014psoriasis}",
        "CBZ_CrossLocus_SCAR": "\\citep{chung2004cbz,mccormack2011cbz}",
        "T1D_Islet_ClassI": "\\citep{nejentsev2007t1d}",
        "Myositis_Behcet_Birdshot_ERAP": "\\citep{kirino2013behcet,rothwell2016myositis,venema2021}",
    }
    label_map = {
        "Ankylosing_Spondylitis_B27": "Ankylosing spondylitis (B27 subtypes)",
        "Allopurinol_Abacavir_B58": "B58-supertype SCAR (allopurinol / abacavir)",
        "CTX_SCAR_B_Pocket": "Co-trimoxazole SCAR \\& B44/B38 SPBS cluster",
        "NVP_SCAR_C_Fpocket": "Nevirapine cutaneous HSR (C F-pocket)",
        "Psoriasis_Epidermal_ClassI": "Psoriasis epidermal class~I (Cw6/Cw12/B57)",
        "CBZ_CrossLocus_SCAR": "Carbamazepine cross-continental SCAR",
        "Myositis_Behcet_Birdshot_ERAP": "Myositis 8.1 \\& ERAP-epistatic class~I set",
        "T1D_Islet_ClassI": "Type 1 diabetes islet class~I modifiers",
    }
    order_ids = [
        "Ankylosing_Spondylitis_B27",
        "Allopurinol_Abacavir_B58",
        "CTX_SCAR_B_Pocket",
        "NVP_SCAR_C_Fpocket",
        "Psoriasis_Epidermal_ClassI",
        "CBZ_CrossLocus_SCAR",
        "Myositis_Behcet_Birdshot_ERAP",
        "T1D_Islet_ClassI",
    ]
    f_idx = fam_df.set_index("family_id")

    tab_lines = [
        "% Auto-generated by src/populate_chm_macros_and_tables.py — DO NOT EDIT MANUALLY",
        "\\begin{table}[!htbp]",
        "\\caption{\\textbf{Two mechanistic bridging regimes across eight published clinical HLA class~I risk-allele families and haplotype sets.} "
        "Evaluated under per-allotype empirical rank equalization (top 2.0\\% per allotype, NetMHCpan 4.2) across conserved human herpesviruses paired with target human organ cohorts (skin, colon, pancreas, or skeletal muscle) and 2,693 diploid 1000 Genomes donors. "
        "Pocket-sharing enrichment compares mean pairwise Jaccard co-presentation among evaluated family alleles against locus-pair-matched non-risk alleles. "
        "Axes ($N$) counts multi-allele herpesvirus--tissue protein pairs ($\\ge 2$ presenting alleles in the evaluated clinical set); Lvl~1, Lvl~2, and Lvl~3 report full family-allele bridging (\\%) by one exact nine-mer pair, one shared P4--P7 bulge across anchor-switched nine-mers, and up to three strictly non-overlapping nine-mer pairs ($\\ge 9$~residues apart in both proteins), respectively; Donor ret.\\ reports the percentage of 1000 Genomes risk-allele carriers reachable by the full source-protein pair who are retained at Lvl~3 (C*18:02 serves as the identical-groove 1000 Genomes proxy for C*18:01; B*44:02 belongs to the published B*44:03 shared-specificity cluster; C*07:01 tags the 8.1 haplotype with B*08:01 alongside systemic ERAP-epistatic comparators B*51:01 and A*29:02; A*24:02, B*39:06, and B*18:01 represent the predominant subtypes of A*24, B*39, and B*18). Abbreviations: HSR, hypersensitivity reaction; SCAR, severe cutaneous adverse reaction; SPBS, shared peptide-binding specificity.}\\label{tab:clinical_families}",
        "\\centering\\scriptsize\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{tabular}{p{40mm}p{34mm}rrrrrrr}",
        "\\toprule",
        "\\textbf{Clinical syndrome \\& ref.} & \\textbf{Evaluated risk / cluster alleles} & \\textbf{Carriers} & \\textbf{Axes ($N$)} & \\textbf{Pocket enr.} & \\textbf{Lvl 1} & \\textbf{Lvl 2} & \\textbf{Lvl 3} & \\textbf{Donor ret.} \\\\",
        "\\midrule",
        "\\multicolumn{9}{l}{\\textit{Regime I: Shared-pocket risk families bridged by a single exact herpesvirus--tissue peptide pair (plus mixed intra-/cross-locus psoriasis)}} \\\\",
    ]
    for i, fid in enumerate(order_ids):
        if i == 5:
            tab_lines.append("\\midrule")
            tab_lines.append("\\multicolumn{9}{l}{\\textit{Regime II: Divergent cross-locus risk families and haplotypes rescued by non-overlapping intra-protein relays}} \\\\")
        r = f_idx.loc[fid]
        alleles_short = str(r["risk_alleles"]).replace("HLA-", "")
        tab_lines.append(
            f"{label_map[fid]} {cite_map[fid]} & {alleles_short} & "
            f"{int(r['n_1000g_risk_carriers']):,} & "
            f"{int(r['n_transethnic_keystone_axes']):,} & "
            f"{r['lvl1_pocket_sharing_enrichment']:.2f}$\\times$ & "
            f"{r['pct_full_bridged_lvl1']:.1f}\\% & "
            f"{r['pct_full_bridged_lvl2']:.1f}\\% & "
            f"{r['pct_full_bridged_lvl3']:.1f}\\% & "
            f"{r['lvl3_risk_donor_retention_pct']:.1f}\\% \\\\"
        )
    tab_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    (PAPER / "tables_generated.tex").write_text("\n".join(tab_lines) + "\n")
    print("Generated paper/generated_macros.tex and paper/tables_generated.tex successfully!")


if __name__ == "__main__":
    main()
