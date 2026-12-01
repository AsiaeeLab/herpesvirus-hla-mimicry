#!/usr/bin/env python3
"""Prepare versioned public protein/expression inputs and enumerate exact nine-mers.

No presentation outcome enters gene selection. Expression is a gene-level RNA
proxy; mapping multiplicity never multiplies gene abundance.
"""
import argparse
import collections
import gzip
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.decomposition import PCA

from src.paths import get_config_dir, get_data_dir, get_results_dir
DATA_DIR = get_data_dir()
CONFIG_DIR = get_config_dir()
RESULTS_DIR = get_results_dir()
AA = set('ACDEFGHIKLMNPQRSTVWY')


def load_expression():
    dfs = {}
    for name in ('consensus', 'hpa', 'gtex'):
        dfs[name] = pd.read_csv(DATA_DIR / f'public/rna_tissue_{name}.tsv.zip', sep='\t')
    c = dfs['consensus']
    wide = c.pivot(index='Gene', columns='Tissue', values='nTPM')
    other = wide.drop(columns='skin')
    features = pd.DataFrame({'gene_id': wide.index, 'skin_ntpm': wide.skin.values,
                             'background_mean_ntpm': other.mean(axis=1).values,
                             'background_max_ntpm': other.max(axis=1).values,
                             'background_tissues_observed': other.notna().sum(axis=1).values})
    eps = json.loads((CONFIG_DIR / 'study.json').read_text())['expression_epsilon_ntpm']
    features['skin_contrast'] = np.log((features.skin_ntpm + eps) / (features.background_mean_ntpm + eps))
    features['skin_strongest_contrast'] = np.log((features.skin_ntpm + eps) / (features.background_max_ntpm + eps))
    # Whole-thymus signal is deliberately not a medullary-cell or escape feature.
    features['bulk_thymus_ntpm_not_mtec'] = wide['thymus'].values if 'thymus' in wide else np.nan
    features['gene_name'] = features.gene_id.map(c[['Gene', 'Gene name']].drop_duplicates('Gene').set_index('Gene')['Gene name'])
    for name in ('hpa', 'gtex'):
        sub = dfs[name].query("Tissue == 'skin'").set_index('Gene')
        features[f'skin_{name}_ntpm'] = features.gene_id.map(sub.nTPM)
    return features, wide


def protein_catalog(features):
    raw = DATA_DIR / 'public'
    symbols = features.dropna(subset=['gene_name']).groupby('gene_name').gene_id.agg(list).to_dict()
    known = {}
    hpa_path = raw / 'proteinatlas.tsv.zip'
    if hpa_path.exists():
        hpa = pd.read_csv(hpa_path, sep='\t', low_memory=False)
        gene_col = 'Ensembl' if 'Ensembl' in hpa else 'Gene'
        if 'Uniprot' in hpa:
            for _, r in hpa.iterrows():
                for acc in re.split('[;, ]+', str(r.Uniprot)):
                    if acc and acc != 'nan': known.setdefault(acc, set()).add(str(r[gene_col]))
    rows, unmapped = [], []
    with gzip.open(raw / 'human_uniprot_reviewed_canonical.fasta.gz', 'rt') as handle:
        for rec in SeqIO.parse(handle, 'fasta'):
            acc = rec.id.split('|')[1]
            m = re.search(r' GN=(\S+)', rec.description)
            name = m.group(1) if m else None
            genes = known.get(acc, set()) or set(symbols.get(name, []))
            # Ambiguous identifier mapping remains absent, never arbitrarily resolved.
            gene = next(iter(genes)) if len(genes) == 1 else None
            seq = str(rec.seq)
            rows.append(dict(protein_id=acc, species='human', gene_id=gene,
                             gene_name=name, sequence=seq, length=len(seq),
                             description=rec.description,
                             mapping_method='HPA UniProt' if acc in known and gene else ('unique primary symbol' if gene else 'unmapped_or_ambiguous')))
            if not gene: unmapped.append(acc)
    for species, file in [('HSV1', 'HSV1_NC_001806.2_protein.fasta'), ('HSV2', 'HSV2_NC_001798.2_protein.fasta'), ('VZV', 'VZV_NC_001348.1_protein.fasta')]:
        for rec in SeqIO.parse(raw / file, 'fasta'):
            attrs = dict(re.findall(r'\[([^=]+)=([^\]]+)\]', rec.description))
            acc = attrs['protein_id']
            seq = str(rec.seq)
            rows.append(dict(protein_id=acc, species=species, gene_id=attrs.get('gene'),
                             gene_name=attrs.get('gene'), sequence=seq, length=len(seq),
                             description=attrs.get('protein'), mapping_method='NCBI translated CDS'))
    proteins = pd.DataFrame(rows)
    if proteins.groupby('protein_id').sequence.nunique().max() != 1:
        raise ValueError('Conflicting exact sequences for one protein accession')
    proteins = proteins.drop_duplicates('protein_id')
    # Protein symbols may lag HPA nomenclature. Stable gene identifiers drive
    # the merge; retain the original protein symbol as separate provenance.
    proteins = proteins.rename(columns={'gene_name': 'protein_gene_name'})
    proteins = proteins.merge(features, on='gene_id', how='left', validate='many_to_one')
    eligible = features[features.gene_id.isin(proteins.query("species == 'human'").gene_id) & features.skin_ntpm.notna()].copy()
    eligible = eligible.sort_values(['skin_ntpm', 'gene_id'], ascending=[False, True])
    eligible['selection_rank'] = np.arange(1, len(eligible) + 1)
    ranks = eligible.set_index('gene_id').selection_rank
    proteins['selection_rank'] = proteins.gene_id.map(ranks)
    alphabet = np.array(list('ACDEFGHIKLMNPQRSTVWY'))
    composition = np.zeros((len(proteins), 20), dtype=float)
    lowcomplex = []
    for i, seq in enumerate(proteins.sequence):
        arr = np.array(list(seq))
        onehot = (arr[:, None] == alphabet[None, :]).astype(np.int32)
        composition[i] = onehot.sum(axis=0) / max(len(seq), 1)
        cum = np.vstack([np.zeros((1, 20), dtype=np.int32), onehot.cumsum(axis=0)])
        freq = (cum[9:] - cum[:-9]) / 9
        ent = -(freq * np.log2(np.maximum(freq, 1e-12))).sum(axis=1)
        lowcomplex.append(float((ent < 2.0).mean()) if len(ent) else np.nan)
    proteins['composition_pc1'] = PCA(n_components=1, svd_solver='full').fit_transform(composition)[:, 0]
    proteins['low_complexity_fraction'] = lowcomplex
    return proteins, eligible, unmapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-genes', type=int, default=2000)
    args = ap.parse_args()
    start = time.monotonic()
    out = DATA_DIR / 'processed'
    out.mkdir(exist_ok=True)
    features, wide = load_expression()
    proteins, eligible, unmapped = protein_catalog(features)
    proteins.to_parquet(out / 'proteins.parquet', index=False)
    features.to_parquet(out / 'gene_expression.parquet', index=False)
    wide.to_parquet(out / 'gene_tissue_expression.parquet')
    eligible.to_csv(out / 'gene_selection.tsv', sep='\t', index=False)
    selected = proteins[(proteins.species != 'human') | (proteins.selection_rank <= args.max_genes)]
    rows, excluded = [], collections.Counter()
    for r in selected.itertuples():
        for pos in range(len(r.sequence) - 8):
            pep = r.sequence[pos:pos + 9]
            if not set(pep) <= AA:
                excluded[r.species] += 1
                continue
            rows.append((pep, r.protein_id, r.species, pos + 1, r.gene_id, r.selection_rank, r.skin_ntpm, r.length, r.composition_pc1, r.low_complexity_fraction))
    maps = pd.DataFrame(rows, columns=['peptide', 'protein_id', 'species', 'position', 'gene_id', 'selection_rank', 'abundance', 'protein_length', 'composition_pc1', 'low_complexity_fraction'])
    maps.to_parquet(out / 'peptide_map.parquet', index=False, compression='zstd')
    seqs = np.array(sorted(maps.peptide.unique()), dtype='<U9')
    (out / 'peptides.txt').write_text('\n'.join(seqs) + '\n')
    # Map every selected human sequence back to all reviewed canonical human
    # proteins, so repeated genes or missing alternative sources are explicit.
    wanted = set(maps.loc[maps.species == 'human', 'peptide'])
    all_rows = []
    for r in proteins.query("species == 'human'").itertuples():
        for pos in range(len(r.sequence) - 8):
            pep = r.sequence[pos:pos + 9]
            if pep in wanted:
                all_rows.append((pep, r.protein_id, r.gene_id, pos + 1, r.selection_rank))
    allmaps = pd.DataFrame(all_rows, columns=['peptide', 'protein_id', 'gene_id', 'position', 'selection_rank'])
    allmaps.to_parquet(out / 'all_human_sources_of_selected_peptides.parquet', index=False, compression='zstd')
    unique_genes = allmaps[['peptide', 'gene_id']].drop_duplicates()
    measured = unique_genes.merge(features, how='left', on='gene_id')
    groups = measured.groupby('peptide')
    aggregated = groups[['skin_ntpm', 'background_mean_ntpm']].sum(min_count=1).rename(columns={'skin_ntpm': 'gene_abundance_sum', 'background_mean_ntpm': 'mean_background_sum'})
    aggregated['measured_gene_sources'] = groups.skin_ntpm.count()
    aggregated['mapped_gene_sources'] = groups.gene_id.count()
    aggregated['availability_log1p'] = np.log1p(aggregated.gene_abundance_sum)
    aggregated['gene_aggregate_skin_contrast'] = np.log((aggregated.gene_abundance_sum + 0.1) / (aggregated.mean_background_sum + 0.1))
    aggregated['has_unmapped_source'] = unique_genes.gene_id.isna().groupby(unique_genes.peptide).any()
    aggregated.to_parquet(out / 'peptide_expression.parquet')
    counts = []
    for n in (500, 1000, 2000):
        m = maps[(maps.species != 'human') | (maps.selection_rank <= n)]
        for sp, g in m.groupby('species'):
            counts.append(dict(genes=n, species=sp, source_proteins=g.protein_id.nunique(),
                               windows=len(g), distinct_peptides=g.peptide.nunique()))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(counts).to_csv(RESULTS_DIR / 'input_counts.tsv', sep='\t', index=False)
    report = dict(elapsed_seconds=time.monotonic() - start, full_human_proteins=int((proteins.species == 'human').sum()),
                  unambiguously_mapped_human_proteins=int(proteins.query("species == 'human'").gene_id.notna().sum()),
                  eligible_skin_genes=len(eligible), excluded_nonstandard_windows=dict(excluded),
                  maximum_gene_count=args.max_genes, unique_peptides_all_species=len(seqs),
                  all_source_mapping_rows=len(allmaps), unmapped_human_accessions=unmapped,
                  expression_unit='HPA v25 consensus gene-level nTPM; not donor-level or peptide abundance',
                  expression_comparators=list(wide.columns.drop('skin')),
                  missing_expression=int(features.skin_ntpm.isna().sum()))
    (RESULTS_DIR / 'input_preparation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ['unmapped_human_accessions', 'expression_comparators']}, indent=2))


if __name__ == '__main__':
    main()
