"""Update the existing supplementary table floats from the audit aggregates."""
import re
from pathlib import Path

import pandas as pd

from src.paths import get_results_dir


def amend_supplement(content, root: Path | None = None):
    results = root / "results" if root is not None else get_results_dir()
    # Replace previously generated audit rows, leaving all unrelated table cells intact.
    content = re.sub(r"% BEGIN AUDIT ROWS\n.*?% END AUDIT ROWS\n", "", content, flags=re.S)
    def insert(caption_label, lines):
        nonlocal content
        start = content.index(r"\label{" + caption_label + "}")
        i = content.index(r"\bottomrule",start)
        content = content[:i] + "% BEGIN AUDIT ROWS\n" + "\n".join(lines) + "\n% END AUDIT ROWS\n" + content[i:]
    content = content.replace("8-mer training-disjoint & Disjoint", "EL-filtered 9-mers & Retained")
    content = content.replace("PXD019643 disjoint MS", "Archived PXD019643 EL filter")
    content = content.replace("50-HLA drivers (", "50-HLA gene pools (")
    content = content.replace("public NetMHCpan 4.2 EL-positive 8-mer training-disjoint autopsy tissue", "archived NetMHCpan 4.2 EL-positive eight-mer-filtered autopsy tissue")
    beta = pd.read_csv(results/"phase3_audit/beta_verified_anchor.tsv",sep="\t").iloc[0]
    insert("tab:supp_tcr", [r"\midrule", r"Verified CDR3$\beta$ vs. same-HLA & "
        + f"{int(beta.n):,} & -- & -- & -- & -- & {beta.enrichment:.2f} " + r"\\"])
    rows = [r"\midrule", r"\multicolumn{7}{l}{Four-peptide sensitivity (equal weight per gene). Dashes indicate unreported fields.} \\"]
    data = pd.read_csv(results/"phase3_audit/driver_four_peptide_sensitivity.tsv",sep="\t")
    for pred,unit,lab in [("netmhcpan","mutation","Single mutation, NetMHCpan"),
                          ("mhcflurry","mutation","Single mutation, MHCflurry"),
                          ("mhcflurry","gene_disjoint","Training-filtered genes, MHCflurry")]:
        d = data[(data.predictor==pred)&(data.unit==unit)].iloc[0]
        rows.append(f"{lab} ($n={d.groups}$) & 4 & {d.top_score:.2f} & -- & {d.allele_greedy:.2f} & "
                    f"{d.diploid_submodular:.2f} (${d.gain_pp:+.3f}$) & -- " + r"\\")
    insert("tab:supp_blinded_selection",rows)
    t = pd.read_csv(results/"phase3_audit/crossdome_tail_sensitivity.tsv",sep="\t").set_index("background")
    rows = [r"\midrule", r"\multicolumn{6}{l}{Hits at the nominal 0.1\% background quantile (unweighted and contact scores in the last two columns)} \\"]
    for k,l in [("pooled","Original background"),("hla_proportions","Reweighted HLA proportions"),
                ("hla_proportions_common_support","Reweighted, supported allotypes"),("paired_same_study","Original threshold, paired chains in one study")]:
        d=t.loc[k]; rows.append(f"{l} & {int(d.n)} & -- & -- & {int(d.unweighted)}/{int(d.n)} & {int(d.contact)}/{int(d.n)} " + r"\\")
    insert("tab:supp_tcr_crossdome",rows)
    return content
