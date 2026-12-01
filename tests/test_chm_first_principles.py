"""Unit and reproducibility tests for the first-principles Cell Host & Microbe suite."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CHM = ROOT / "results" / "chm_suite"


def test_per_allele_rank_equalization_eliminates_hlac_skew() -> None:
    df = pd.read_csv(CHM / "allele_rank_equalization_126.tsv", sep="\t")
    assert len(df) == 252  # 126 alleles x 2 predictors
    for pred in ("netmhcpan", "mhcflurry"):
        sub = df.loc[df["predictor"] == pred]
        assert len(sub) == 126
        # Raw HLA-C binder rate strictly exceeds HLA-A and HLA-B due to lower motif specificity
        mean_by_loc = sub.groupby("locus")["raw_binder_rate_pct"].mean()
        assert mean_by_loc["C"] > mean_by_loc["B"] > mean_by_loc["A"]
        # Exact rank equalization locks every single allele to 41,957 binders (2.000% of 2,097,831)
        assert (sub["equalized_binders_top_2pct"] == 41957).all()


def test_pdb_3d_contact_division_of_labor() -> None:
    master = json.loads((CHM / "chm_master_summary.json").read_text())
    m1a = master["module_1a_pdb_3d_contacts"]
    assert m1a["n_9mer_tcr_pmhc_structures"] == 13
    assert m1a["n_unique_peptides"] == 13
    assert abs(m1a["p3_p8_share_of_all_tcr_contacts"] * 100.0 - 95.9) < 0.1
    assert abs(m1a["p2_p9_hla_vs_total_contact_fraction"] * 100.0 - 99.0) < 0.1


def test_thymus_vs_peripheral_and_multi_herpesvirus_convergence() -> None:
    th = pd.read_csv(CHM / "thymus_vs_peripheral_organ_ligands.tsv", sep="\t")
    assert set(th["organ"]) == {"Skin", "Brain", "Muscle", "Pancreas", "Colon", "Lung"}
    assert (th["peripheral_restricted_pct"] > 50.0).all()
    assert (th["peripheral_restricted_pct_mtec_lt5"] > th["thymus_constitutive_pct_mtec_lt5"]).all()

    conv = pd.read_csv(CHM / "multi_herpesvirus_convergence.tsv", sep="\t").set_index("min_convergent_herpesviruses")
    assert conv.loc[5, "ind_lineage_enrichment_dense"] > 1.15
    assert conv.loc[5, "ind_lineage_mc_p_periph"] < 0.01


def test_two_regime_clinical_hla_families_and_milp_optimality() -> None:
    fam = pd.read_csv(CHM / "trans_ethnic_clinical_hla_families.tsv", sep="\t").set_index("family_id")
    assert len(fam) == 8
    # Shared-pocket Regime I families achieve >=2x pocket sharing and >=98% Level-1 full bridging
    for fid in ("Ankylosing_Spondylitis_B27", "Allopurinol_Abacavir_B58", "CTX_SCAR_B_Pocket", "NVP_SCAR_C_Fpocket"):
        assert fam.loc[fid, "lvl1_pocket_sharing_enrichment"] >= 2.0
        assert fam.loc[fid, "pct_full_bridged_lvl1"] >= 98.0
    # Cross-locus Regime II families have <1.0x Level-1 sharing and gain strongly at Level 3
    for fid in ("T1D_Islet_ClassI", "Myositis_Behcet_Birdshot_ERAP", "CBZ_CrossLocus_SCAR"):
        assert fam.loc[fid, "lvl1_pocket_sharing_enrichment"] < 1.0
        assert fam.loc[fid, "pct_full_bridged_lvl3"] > fam.loc[fid, "pct_full_bridged_lvl1"] + 25.0

    milp = pd.read_csv(CHM / "submodular_milp_rank_equalized.tsv", sep="\t")
    assert np.array_equal(milp["greedy_k_100"].to_numpy(), milp["exact_k_100"].to_numpy())
