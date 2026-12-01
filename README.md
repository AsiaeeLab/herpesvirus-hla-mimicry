# Conserved herpesvirus motifs converge on peripheral self-peptides across HLA diversity

Reproducible Python pipeline, compact derived summary tables, automated unit tests, publication figures, and sequential exploratory R Markdown walkthrough suite accompanying:

**Amir Asiaee\textsuperscript{1,2,\*}, Elizabeth J. Phillips\textsuperscript{3,4}, and Simon A. Mallal\textsuperscript{3,4,\*}**  
\textsuperscript{1}Department of Biostatistics, Vanderbilt University Medical Center, Nashville, TN, USA  
\textsuperscript{2}Department of Biomedical Informatics, Vanderbilt University Medical Center, Nashville, TN, USA  
\textsuperscript{3}Division of Infectious Diseases, Department of Medicine, Vanderbilt University Medical Center, Nashville, TN, USA  
\textsuperscript{4}Institute for Immunology and Infectious Diseases, Murdoch University, Murdoch, WA, Australia  
\textsuperscript{\*}Co-corresponding authors; Lead contact: `amir.asiaeetaheri@vumc.org`

Repository: `https://github.com/AsiaeeLab/herpesvirus-hla-mimicry`

---

## Study Overview

1. **Three-dimensional TCR–pMHC geometry, per-allotype rank equalization, and herpesvirus conservation (`Figure 1`):** Across 13 non-redundant human class I nine-mer TCR–pMHC crystal structures, 95.9% of pooled peptide–TCR heavy-atom contacts (< 4.5 Å) map to the central P3–P8 bulge, whereas 99.0% of P2 and P9 intermolecular contacts engage polymorphic HLA groove pockets. Contact-weighted physicochemical scoring reaches 0.897 AUROC across 833 paired-chain CDR3\(\alpha\beta\) pairs and quadruples top-0.1% same-HLA enrichment on 127 natural human–pathogen pairs (63.0x vs. 15.6x). Across 2,097,831 nine-mers and 126 global HLA class I allotypes, per-allotype empirical rank equalization (top 2.0%, 41,957 binders per allotype) removes 1.24x–2.00x HLA-C binder inflation, and seven human herpesviruses retain 99.3% mean P4–P8 TCR-facing sequence identity across clinical isolates (739 IEDB-confirmed CD8⁺ epitopes).
2. **Thymic non-detection and multi-herpesvirus convergence (`Figure 2`):** Across 33,120 unmodified class I nine-mers in the HLA Ligand Atlas (PRIDE PXD019643), 15,687 peripheral ligands (51.7%–72.1% across skin, muscle, brain, colon, lung, and pancreas) are undetected among 17,433 living-donor human thymus ligands and 1.4x–1.7x enriched for mTEC-scarce transcripts (< 5 nCPM). Shared *Herpesviridae* homology focuses \(\ge 5\) co-infecting herpesviruses onto 8,229 rank-equalized human binder bulges (1.16x, \(z = +20.0\)) and 1,897 thymus-undetected peripheral ligand bulges (1.13x, \(p = 0.002\)).
3. **Continental HLA-A\*02:01 cliffs and two clinical bridging regimes (`Figure 3` & `Table 1`):** Across 2,693 diploid 1000 Genomes donors (26 populations), anchoring follow-up on a single *HLA-A\*02:01* pair drops lower-bound diploid coverage from 56.7% in Europeans to 29.6% in South Asians (-27.1 percentage points). Across eight clinical HLA class I risk sets, shared-pocket families co-present identical viral–self pairs (2.0x–12.0x enrichment, 95.6%–100.0% Level 1 bridging), whereas divergent cross-locus sets are bridged (85.7%–99.0%) by up to three nonoverlapping pairs from the same proteins.
4. **Weakly correlated ERAP1/ERAP2 perturbation, submodular relays, and 50-HLA validation (`Figures 4–6`):** Nonoverlapping sibling windows (\(\ge 9\)–30 residues apart) restore near-independent HLA unions (0.982–0.999) and exhibit weakly correlated abundance fold-changes across four isogenic *ERAP1*/*ERAP2* perturbation MS cohorts (\(\mathrm{ICC} = -0.057\) to \(+0.093\)), mitigating continental cliffs where joint *HLA-A\*02:01* and functional *ERAP2* carriage drops from 40.0% in Europeans to 4.5% in South Asians. Exact binary MILP confirms 100.0% greedy optimality under rank equalization (mean 2.73 pairs for full diploid union reach), and blinded four-peptide selection in 50-HLA human-cell ESCAPE-seq lifts genotype-projected diploid coverage from 75.1% to 80.6% (+5.50 percentage points, \(p < 10^{-3}\)) over peak-score ranking.

---

## Quick Verification & Sequential R Markdown Suite

1. **Run automated unit and reproducibility tests (`pytest`, zero external downloads required):**
   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m pytest -q tests
   ```

2. **Render the 6-part sequential exploratory and reproducibility R Markdown suite (`01` -> `05` -> `00_index`):**
   ```bash
   make eda
   ```
   - [notebooks/00_index.Rmd](notebooks/00_index.Rmd) (`00_index.html`): Master index and end-to-end summary
   - [notebooks/01_data_exploration_and_qc.Rmd](notebooks/01_data_exploration_and_qc.Rmd) (`01_data_exploration_and_qc.html`): Input datasets, QC, and allele-panel checks
   - [notebooks/02_structural_geometry_rank_calibration_and_conservation.Rmd](notebooks/02_structural_geometry_rank_calibration_and_conservation.Rmd): TCR–pMHC contacts, rank equalization, and clinical isolate conservation
   - [notebooks/03_thymic_tolerance_and_multi_herpesvirus_convergence.Rmd](notebooks/03_thymic_tolerance_and_multi_herpesvirus_convergence.Rmd): Thymic vs. peripheral ligandome and multi-herpesvirus convergence
   - [notebooks/04_transethnic_hla_families_and_diploid_cliffs.Rmd](notebooks/04_transethnic_hla_families_and_diploid_cliffs.Rmd): Continental coverage cliffs and eight clinical HLA risk sets
   - [notebooks/05_erap_independence_submodular_relays_and_validation.Rmd](notebooks/05_erap_independence_submodular_relays_and_validation.Rmd): ERAP1/ERAP2 perturbation correlations, MILP relays, and ESCAPE-seq validation

3. **Full end-to-end raw rebuild (optional; requires public archives and academic NetMHCpan 4.2 binary):**
   ```bash
   ./run_all.sh
   ```

---

## License

Source code is released under the [MIT License](LICENSE). Public datasets remain governed by their originating repository licenses (RCSB PDB, UniProt CC-BY 4.0, HPA CC-BY 4.0, 1000 Genomes, IEDB, PRIDE CC-BY 4.0, and DTU Health Tech academic license for NetMHCpan).
