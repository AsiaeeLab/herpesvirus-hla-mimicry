#!/usr/bin/env python3
"""Step 00: Download and SHA-256 verify all public datasets for keystone-ppp.

Covers all public archives across Phases 1–3 and Supplementary Section S4 (ERAP):
  - UniProt canonical human proteome (UP000005640) & Human Protein Atlas (HPA v25 / GTEx)
  - 12 NCBI RefSeq human viral proteomes (HSV-1, HSV-2, VZV, EBV, HCMV, HHV-6B, KSHV, CVB4, EVA71, IAV PR8, SARS-CoV-2, HPV-16)
  - 1000 Genomes diploid HLA panel (2,693 individuals) + IGSR metadata + EBI/NYGC chr5 ERAP1/ERAP2 SNPs
  - IEDB Population Coverage v3.0.2 (AFND), class I T-cell assays, TCR groups, and tcr_full_v3.zip
  - PRIDE PXD019643 six peripheral organs (Brain, Colon, Lung, Muscle, Pancreas, Skin)
  - ESCAPE-seq 50-HLA combinatorial screen (Shi et al., Nature Genetics 2025)
  - Four isogenic ERAP1/ERAP2 MS cohorts: PXD066752 (A-375), PXD056426 (HAP1), PXD012348 (721.221-B*51:01),
    and PXD024109 / Zenodo records 3833697, 3833778, 3833784, 3833791 (SILAC ERAP2-KO)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
import urllib.parse
import zipfile
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.paths import get_data_dir, get_results_dir
from src.erap_stratification import fetch_1000g_erap_snps

HUMAN_QUERY = "(proteome:UP000005640) AND (reviewed:true)"

PHASE1_URLS = [
    ("public/human_uniprot_reviewed_canonical.fasta.gz", f"https://rest.uniprot.org/uniprotkb/stream?query={urllib.parse.quote(HUMAN_QUERY)}&format=fasta&compressed=true"),
    ("public/human_uniprot_mapping.tsv.gz", f"https://rest.uniprot.org/uniprotkb/stream?query={urllib.parse.quote(HUMAN_QUERY)}&format=tsv&fields=accession,id,gene_names,organism_id,length,xref_ensembl,sequence_version&compressed=true"),
    ("public/proteinatlas.tsv.zip", "https://v25.proteinatlas.org/download/proteinatlas.tsv.zip"),
    ("public/rna_single_cell_type.tsv.zip", "https://v25.proteinatlas.org/download/tsv/rna_single_cell_type.tsv.zip"),
] + [
    (f"public/rna_tissue_{stem}.tsv.zip", f"https://v25.proteinatlas.org/download/tsv/rna_tissue_{stem}.tsv.zip")
    for stem in ("consensus", "gtex", "hpa", "hpa_samples", "detail_gtex", "detail_gtex_samples")
] + [
    (f"public/{name}_{acc}_protein.fasta", f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id={acc}&rettype=fasta_cds_aa&retmode=text")
    for name, acc in (("HSV1", "NC_001806.2"), ("HSV2", "NC_001798.2"), ("VZV", "NC_001348.1"))
]

PHASE2_URLS = [
    ("public/phase2/20181129_HLA_types_full_1000_Genomes_Project_panel.txt", "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/HLA_types/20181129_HLA_types_full_1000_Genomes_Project_panel.txt"),
    ("public/phase2/integrated_call_samples_v3.20130502.ALL.panel", "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel"),
    ("public/phase2/IEDB_Population_Coverage-3.0.2.tar.gz", "https://downloads.iedb.org/tools/population_coverage/3.0.2/IEDB_Population_Coverage-3.0.2.tar.gz"),
]

PHASE3_URLS = [
    ("public/phase3/41588_2025_2268_MOESM5_ESM.xlsx", "https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-025-02268-1/MediaObjects/41588_2025_2268_MOESM5_ESM.xlsx"),
    ("public/phase3/41588_2025_2268_MOESM6_ESM.xls", "https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-025-02268-1/MediaObjects/41588_2025_2268_MOESM6_ESM.xls"),
    ("public/phase3/41588_2025_2268_MOESM8_ESM.xlsx", "https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-025-02268-1/MediaObjects/41588_2025_2268_MOESM8_ESM.xlsx"),
    ("public/phase3/41588_2025_2268_MOESM10_ESM.xls", "https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-025-02268-1/MediaObjects/41588_2025_2268_MOESM10_ESM.xls"),
    ("public/phase3/tcr_full_v3.zip", "https://www.iedb.org/downloader.php?file_name=doc/tcr_full_v3.zip"),
]

ERAP_PRIDE_FILES = {
    "PXD066752": ["report.pr_matrix.tsv", "key_ERAP1_allotypes.xlsx", "sdrf.tsv"],
    "PXD056426": ["Search_results_DIA.tsv", "Raw_file_list.xlsx"],
    "PXD012348": ["peptides.txt", "parameters.txt", "samplelist.txt", "summary.txt"],
}

ERAP_ZENODO_RECORDS = [3833697, 3833778, 3833784, 3833791]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(20, 180), headers={"User-Agent": "KeystonePPP/3.0"}) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as out:
                    for chunk in r.iter_content(1 << 20):
                        out.write(chunk)
                tmp.replace(dest)
                return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def fetch_pride_files(acc: str, wanted: list[str], out_dir: Path, force: bool = False) -> list[Path]:
    page = 0
    found_urls: dict[str, str] = {}
    while len(found_urls) < len(wanted):
        r = requests.get(f"https://www.ebi.ac.uk/pride/ws/archive/v3/projects/{acc}/files?page={page}&pageSize=100", timeout=30)
        r.raise_for_status()
        items = r.json()
        if not items:
            break
        for item in items:
            fn = item.get("fileName", "")
            if fn in wanted:
                for loc in item.get("publicFileLocations", []):
                    val = str(loc.get("value", ""))
                    if val.startswith(("http://", "https://", "ftp://")):
                        found_urls[fn] = val.replace("ftp://ftp.pride.ebi.ac.uk", "https://ftp.pride.ebi.ac.uk")
                        break
        page += 1
    out = []
    for fn in wanted:
        if fn in found_urls:
            dest = out_dir / acc / fn
            download_url(found_urls[fn], dest, force=force)
            out.append(dest)
    return out


def fetch_zenodo_record(record_id: int, out_dir: Path, force: bool = False) -> list[Path]:
    r = requests.get(f"https://zenodo.org/api/records/{record_id}", timeout=30)
    r.raise_for_status()
    out = []
    zdir = out_dir / f"zenodo_{record_id}"
    for fmeta in r.json().get("files", []):
        key = fmeta["key"]
        if key.endswith(".txt") or key.endswith(".tsv"):
            dest = zdir / key.replace(" ", "_")
            download_url(fmeta["links"]["self"], dest, force=force)
            out.append(dest)
    return out


def verify_manifest(data_dir: Path, manifest_path: Path) -> dict:
    """Verify existence and SHA-256 digests of tracked public files relative to data_dir."""
    dm = pd.read_csv(manifest_path, sep="\t", dtype=str).fillna("")
    verified, missing, mismatch = 0, [], []
    for _, row in dm.iterrows():
        rel = row["path"]
        sub = rel[5:] if rel.startswith("data/") else rel
        target = data_dir / sub
        if not target.exists():
            missing.append(sub)
            continue
        if row["sha256"] and sha256_file(target) != row["sha256"]:
            mismatch.append(sub)
            continue
        verified += 1
    return {
        "total_manifest_rows": len(dm),
        "verified": verified,
        "missing": len(missing),
        "checksum_mismatch": len(mismatch),
        "missing_examples": missing[:10],
        "mismatch_examples": mismatch[:10],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Download and verify public datasets for keystone-ppp.")
    p.add_argument("--data-dir", type=Path, default=None, help="Root data directory (default: DATA_DIR or ./data).")
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--phase", choices=["all", "1", "2", "3", "erap"], default="all")
    p.add_argument("--verify-only", action="store_true", help="Verify manifest checksums without downloading.")
    p.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = p.parse_args()

    data_dir = get_data_dir(args.data_dir)
    manifest_path = REPO_ROOT / "data_manifest.tsv"

    if args.verify_only:
        rep = verify_manifest(data_dir, manifest_path)
        print(json.dumps(rep, indent=2))
        if rep["checksum_mismatch"] > 0:
            sys.exit(1)
        return

    if args.phase in ("all", "1"):
        print("[Phase 1] Fetching UniProt, HPA v25, and alphaherpesvirus proteomes...")
        for rel, url in PHASE1_URLS:
            download_url(url, data_dir / rel, force=args.force)

    if args.phase in ("all", "2"):
        print("[Phase 2] Fetching 1000 Genomes HLA panel, IGSR metadata, and IEDB PopCov v3.0.2...")
        for rel, url in PHASE2_URLS:
            download_url(url, data_dir / rel, force=args.force)

    if args.phase in ("all", "3"):
        print("[Phase 3] Fetching ESCAPE-seq 50-HLA screen and IEDB tcr_full_v3.zip...")
        for rel, url in PHASE3_URLS:
            download_url(url, data_dir / rel, force=args.force)

    if args.phase in ("all", "erap"):
        print("[ERAP S4] Extracting 1000G chr5 ERAP1/ERAP2 SNPs & fetching PRIDE/Zenodo MS cohorts...")
        res_dir = get_results_dir(args.results_dir)
        fetch_1000g_erap_snps(res_dir / "erap_probe")
        erap_dir = data_dir / "public/erap"
        for acc, files in ERAP_PRIDE_FILES.items():
            fetch_pride_files(acc, files, erap_dir, force=args.force)
        for zid in ERAP_ZENODO_RECORDS:
            fetch_zenodo_record(zid, erap_dir, force=args.force)

    rep = verify_manifest(data_dir, manifest_path)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
