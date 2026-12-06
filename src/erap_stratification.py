#!/usr/bin/env python3
"""Supplementary Section S4 & Table S10: ERAP1/ERAP2 polymorphism and intra-protein trimming independence.

Combines four empirical arms using relative DATA_DIR / CONFIG_DIR / RESULTS_DIR paths:
1. fetch_1000g_erap: Extract 13 ERAP1/ERAP2 functional coding & splice SNPs from 1000G Phase 3
   (GRCh37) and NYGC 3202 (GRCh38) via HTTP Range + Tabix VCF decoding.
2. run_test_a_1000g_erap_hla: Test global vs. ancestry-controlled (Frisch-Waugh-Lovell)
   independence between chr5q15 ERAP1/ERAP2 and chr6p21 HLA across 2,504 Phase 3 (744 tests)
   and 2,568 NYGC donors (736 tests), plus joint HLA-A*02:01 x ERAP2 eligibility.
3. run_test_b_intraprotein_erap: Evaluate intra-protein residualized ICC(1) and survival curves
   across strictly non-overlapping sibling peptides in 4 isogenic MS cohorts: A-375 (PXD066752),
   HAP1 (PXD056426), 721.221-B*51:01 (PXD012348), and SILAC LCL (PXD024109 / Zenodo).
4. measure_erap_ors & run_test_c_joint_hla_erap: Fit empirical logistic trimming survival models on
   measured 9-mers and quantify joint HLA x ERAP reach & multi-window submodular hedging.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import math
import os
import struct
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import requests
import statsmodels.api as sm
from scipy import stats

from src.paths import get_config_dir, get_data_dir, get_results_dir
from src.phase2_engine import enumerate_pairs_general, source_pair_decomposition_general

STD_AA = set("ACDEFGHIKLMNPQRSTVWY")

NYGC_BASE = (
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/"
    "1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/"
    "1kGP_high_coverage_Illumina.chr5.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
)
P3_BASE = (
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/"
    "ALL.chr5.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
)

TARGET_SNPS = {
    "rs27044":    {"grch37": 96118852, "grch38": 96783148, "gene": "ERAP1", "aa": "Q730E"},
    "rs17482078": {"grch37": 96118866, "grch38": 96783162, "gene": "ERAP1", "aa": "R725Q"},
    "rs10050860": {"grch37": 96122210, "grch38": 96786506, "gene": "ERAP1", "aa": "D575N"},
    "rs30187":    {"grch37": 96124330, "grch38": 96788627, "gene": "ERAP1", "aa": "K528R"},
    "rs2287987":  {"grch37": 96129535, "grch38": 96793832, "gene": "ERAP1", "aa": "M349V"},
    "rs27895":    {"grch37": 96129543, "grch38": 96793840, "gene": "ERAP1", "aa": "G346D"},
    "rs26618":    {"grch37": 96130836, "grch38": 96795133, "gene": "ERAP1", "aa": "I276M"},
    "rs26653":    {"grch37": 96139250, "grch38": 96803547, "gene": "ERAP1", "aa": "R127P"},
    "rs3734016":  {"grch37": 96139464, "grch38": 96803761, "gene": "ERAP1", "aa": "E56K"},
    "rs72773968": {"grch37": 96139595, "grch38": 96803892, "gene": "ERAP1", "aa": "T12I"},
    "rs2549782":  {"grch37": 96231000, "grch38": 96895296, "gene": "ERAP2", "aa": "K392N"},
    "rs2548538":  {"grch37": 96232142, "grch38": 96896438, "gene": "ERAP2", "aa": "intronic_tag"},
    "rs2248374":  {"grch37": 96235896, "grch38": 96900192, "gene": "ERAP2", "aa": "splice_null"},
}

ERAP1_SNPS_10 = [
    "rs72773968", "rs3734016", "rs26653", "rs26618", "rs27895",
    "rs2287987", "rs30187", "rs10050860", "rs17482078", "rs27044",
]

SNP_TO_AA = {
    "rs72773968": {"G": "T", "A": "I", "T": "N"},
    "rs3734016":  {"C": "E", "T": "K"},
    "rs26653":    {"C": "R", "G": "P", "A": "L"},
    "rs26618":    {"T": "I", "C": "M", "A": "I", "G": "I"},
    "rs27895":    {"C": "G", "T": "D", "A": "V", "G": "A"},
    "rs2287987":  {"T": "M", "C": "V", "A": "L"},
    "rs30187":    {"T": "K", "C": "R", "A": "M"},
    "rs10050860": {"C": "D", "T": "N", "G": "H"},
    "rs17482078": {"C": "R", "T": "Q", "G": "P"},
    "rs27044":    {"G": "Q", "C": "E", "A": "*"},
}

AA9_TO_HAP = {
    "ERIGMKDRQ": "Hap2",
    "ERIGMKDRE": "Hap3",
    "ERIGMRDRE": "Hap4",
    "ERIDMRDRE": "Hap5",
    "EPIGMRDRE": "Hap6",
    "KPIGMRDRE": "Hap7",
    "EPMGMRDRE": "Hap8",
    "EPMGMRNRE": "Hap9",
    "EPIGVRNQE": "Hap10",
    "EPIGMKDRQ": "Hap1_backbone",
    "EPIDMRDRE": "Hap_EPIDMRDRE",
    "KPIDMRDRE": "Hap_KPIDMRDRE",
}


def decode_hap_aa(row: pd.Series, hap_idx: int) -> tuple[str, str, str]:
    aa10 = []
    for rs in ERAP1_SNPS_10:
        al = str(row[rs]).replace("/", "|").split("|")[hap_idx]
        aa10.append(SNP_TO_AA[rs].get(al, "?"))
    s10 = "".join(aa10)
    s9 = s10[1:]
    if s9 == "EPIGMKDRQ":
        label = "Hap1" if s10[0] == "I" else "Hap1_T12"
    else:
        label = AA9_TO_HAP.get(s9, f"Other_{s9}")
    return label, s10, s9


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(n, dtype=np.float64)
    out[order] = q
    return out


def partial_corr_ols(x: np.ndarray, y: np.ndarray, cov_dummies: pd.DataFrame | None) -> tuple[float, float, float]:
    """Frisch-Waugh-Lovell partial Pearson r, exact OLS t-test p, and incremental R^2."""
    if cov_dummies is None or cov_dummies.shape[1] == 0:
        if np.std(x) == 0 or np.std(y) == 0:
            return 0.0, 1.0, 0.0
        r, p = stats.pearsonr(x, y)
        return float(r), float(p), float(r * r)
    C = sm.add_constant(cov_dummies.to_numpy(dtype=np.float64), has_constant="add")
    rx = sm.OLS(x, C).fit().resid
    ry = sm.OLS(y, C).fit().resid
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0, 1.0, 0.0
    r = float(np.corrcoef(rx, ry)[0, 1])
    df_resid = len(x) - C.shape[1] - 1
    t_stat = r * math.sqrt(df_resid / max(1.0 - r * r, 1e-15))
    p = float(2.0 * stats.t.sf(abs(t_stat), df=df_resid))
    return r, p, float(r * r)


def load_weights(config_dir: Path | None = None) -> dict[str, dict[str, float]]:
    cfg = config_dir or get_config_dir()
    rows = []
    with (cfg / "erap_weights.tsv").open() as fh:
        for ln in fh:
            if not ln.startswith("#"):
                rows.append(ln.rstrip("\n").split("\t"))
    hdr, body = rows[0], rows[1:]
    recs = [dict(zip(hdr, r)) for r in body]
    return {
        "erap1": {r["residue"]: float(r["w_erap1"]) for r in recs},
        "erap2": {r["residue"]: float(r["w_erap2"]) for r in recs},
    }


def _parse_tbi(tbi_bytes: bytes) -> dict:
    raw = gzip.decompress(tbi_bytes)
    if raw[:4] != b"TBI\x01":
        raise ValueError(f"Bad TBI magic: {raw[:4]!r}")
    pos = 4
    n_ref, _, _, _, _, _, _, l_nm = struct.unpack_from("<8i", raw, pos)
    pos += 32
    names = [x.decode("utf-8") for x in raw[pos : pos + l_nm].split(b"\x00") if x]
    pos += l_nm
    refs = {}
    for r_i in range(n_ref):
        (n_bin,) = struct.unpack_from("<i", raw, pos)
        pos += 4
        for _ in range(n_bin):
            _, n_chunk = struct.unpack_from("<Ii", raw, pos)
            pos += 8 + 16 * n_chunk
        (n_intv,) = struct.unpack_from("<i", raw, pos)
        pos += 4
        ioff = struct.unpack_from(f"<{n_intv}Q", raw, pos)
        pos += 8 * n_intv
        refs[names[r_i]] = ioff
    return {"names": names, "refs": refs}


def _decode_bgzf_stream(data: bytes, skip_uoffset: int = 0) -> list[str]:
    out = bytearray()
    pos, n, first = 0, len(data), True
    while pos + 18 <= n:
        if data[pos : pos + 2] != b"\x1f\x8b" or not (data[pos + 3] & 4):
            break
        xlen = struct.unpack_from("<H", data, pos + 10)[0]
        extra = data[pos + 12 : pos + 12 + xlen]
        bsize, ep = None, 0
        while ep + 4 <= len(extra):
            si1, si2, slen = extra[ep], extra[ep + 1], struct.unpack_from("<H", extra, ep + 2)[0]
            if si1 == 66 and si2 == 67 and slen == 2:
                bsize = struct.unpack_from("<H", extra, ep + 4)[0] + 1
                break
            ep += 4 + slen
        if bsize is None or pos + bsize > n:
            break
        decomp = gzip.decompress(data[pos : pos + bsize])
        if first and skip_uoffset > 0:
            decomp = decomp[skip_uoffset:]
        first = False
        out.extend(decomp)
        pos += bsize
    return out.decode("utf-8", errors="replace").splitlines()


def fetch_1000g_erap_snps(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch 13 ERAP1/ERAP2 SNPs from 1000G Phase 3 & NYGC VCFs via HTTP Range + Tabix."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p3_p = out_dir / "phase3_2504_erap_snps.parquet"
    ny_p = out_dir / "nygc3202_erap_snps.parquet"
    if p3_p.exists() and ny_p.exists():
        return pd.read_parquet(p3_p), pd.read_parquet(ny_p)

    def fetch_region(vcf_url: str, tbi_path: Path, chrom: str, beg: int, end: int):
        if not tbi_path.exists():
            r = requests.get(vcf_url + ".tbi", timeout=60)
            r.raise_for_status()
            tbi_path.write_bytes(r.content)
        ioff = _parse_tbi(tbi_path.read_bytes())["refs"][chrom]
        i0 = max(0, (beg - 1) // 16384)
        i1 = min(len(ioff) - 1, (end - 1) // 16384 + 1)
        while i0 > 0 and ioff[i0] == 0:
            i0 -= 1
        while i1 < len(ioff) - 1 and ioff[i1] == 0:
            i1 += 1
        hdr_bytes = requests.get(vcf_url, headers={"Range": "bytes=0-524287"}, timeout=60).content
        header_cols = next((ln[1:].split("\t") for ln in _decode_bgzf_stream(hdr_bytes) if ln.startswith("#CHROM")), None)
        if header_cols is None:
            raise RuntimeError(f"Missing #CHROM header for {vcf_url}")
        start_coff, start_uoff = ioff[i0] >> 16, ioff[i0] & 0xFFFF
        end_coff = (ioff[i1] >> 16) + 524288
        reg_bytes = requests.get(vcf_url, headers={"Range": f"bytes={start_coff}-{end_coff}"}, timeout=120).content
        expected_tabs = len(header_cols) - 1
        kept = []
        for ln in _decode_bgzf_stream(reg_bytes, skip_uoffset=start_uoff):
            if ln and not ln.startswith("#") and ln.startswith(chrom + "\t") and ln.count("\t") == expected_tabs:
                t1 = ln.find("\t")
                pos = int(ln[t1 + 1 : ln.find("\t", t1 + 1)])
                if beg <= pos <= end:
                    kept.append(ln)
        return header_cols, kept

    def extract_snps(hdr, lines, assembly_key: str) -> pd.DataFrame:
        pos_to_rs = {v[assembly_key]: k for k, v in TARGET_SNPS.items()}
        df = pd.DataFrame({"sample_id": hdr[9:]})
        for ln in lines:
            parts = ln.split("\t", 9)
            pos = int(parts[1])
            if pos not in pos_to_rs:
                continue
            ref, alt = parts[3], parts[4]
            if len(ref) != 1 or any(len(a) != 1 for a in alt.split(",")):
                continue
            alleles = [ref] + alt.split(",")
            df[pos_to_rs[pos]] = [
                f"{alleles[int(a)] if a != '.' else '.'}{'|' if '|' in gt.split(':')[0] else '/'}{alleles[int(b)] if b != '.' else '.'}"
                for gt in parts[9].split("\t")
                for sep in ["|" if "|" in gt.split(":")[0] else "/"]
                for a, b in [gt.split(":")[0].split(sep)]
            ]
        return df

    p3_hdr, p3_lines = fetch_region(P3_BASE, out_dir / "phase3_chr5.vcf.gz.tbi", "5", 96110000, 96250000)
    p3_df = extract_snps(p3_hdr, p3_lines, "grch37")
    p3_df.to_parquet(p3_p, index=False)

    ny_hdr, ny_lines = fetch_region(NYGC_BASE, out_dir / "nygc3202_chr5.vcf.gz.tbi", "chr5", 96775000, 96915000)
    ny_df = extract_snps(ny_hdr, ny_lines, "grch38")
    ny_df.to_parquet(ny_p, index=False)
    return p3_df, ny_df


def load_canonical_proteome(data_dir: Path | None = None) -> list[tuple[str, str]]:
    ddir = data_dir or get_data_dir()
    prots = []
    with gzip.open(ddir / "public/human_uniprot_reviewed_canonical.fasta.gz", "rt") as fh:
        acc, buf = None, []
        for ln in fh:
            if ln.startswith(">"):
                if acc is not None:
                    prots.append((acc, "".join(buf)))
                parts = ln[1:].split("|")
                acc = parts[1] if len(parts) > 2 else ln[1:].split()[0]
                buf = []
            else:
                buf.append(ln.strip())
        if acc is not None:
            prots.append((acc, "".join(buf)))
    return prots


def map_peptides_uniquely(peptides: set[str], prots: list[tuple[str, str]]) -> dict[str, tuple[str, int, str]]:
    """Map peptide -> (acc, 0_based_pos, P-3..P-1 flank) only if uniquely placed in canonical proteome."""
    by_k8 = collections.defaultdict(list)
    for p in peptides:
        if 8 <= len(p) <= 14 and set(p) <= STD_AA:
            by_k8[p[:8]].append(p)
    hits: dict[str, list[tuple[str, int, str]]] = collections.defaultdict(list)
    for acc, seq in prots:
        n = len(seq)
        for i in range(n - 7):
            cands = by_k8.get(seq[i : i + 8])
            if not cands:
                continue
            for pep in cands:
                end = i + len(pep)
                if end <= n and seq[i:end] == pep:
                    flank = seq[max(0, i - 3) : i]
                    flank = ("_" * (3 - len(flank))) + flank
                    hits[pep].append((acc, i, flank))
    return {
        p: lst[0]
        for p, lst in hits.items()
        if len(lst) == 1 and lst[0][1] >= 1
    }


def compute_icc_oneway(groups: list[np.ndarray]) -> float:
    """One-way random effects ICC(1) across multi-peptide proteins."""
    groups = [g for g in groups if len(g) >= 2]
    if len(groups) < 5:
        return float("nan")
    k_vec = np.array([len(g) for g in groups], dtype=np.float64)
    n_tot, g_cnt = k_vec.sum(), len(groups)
    grand = np.concatenate(groups).mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    msb, msw = ssb / (g_cnt - 1), ssw / max(n_tot - g_cnt, 1)
    k0 = (n_tot - (k_vec ** 2).sum() / n_tot) / (g_cnt - 1)
    denom = msb + (k0 - 1.0) * msw
    return float((msb - msw) / denom) if denom > 0 else float("nan")


def greedy_nonoverlapping_subset(items: list[dict]) -> list[dict]:
    """Deterministically select non-overlapping windows inside a protein (9-mers prioritized)."""
    ordered = sorted(items, key=lambda r: (r["pos"], 0 if r["length"] == 9 else 1, r["peptide"]))
    kept: list[dict] = []
    for r in ordered:
        if not any(not (r["pos"] + r["length"] <= k["pos"] or k["pos"] + k["length"] <= r["pos"]) for k in kept):
            kept.append(r)
    return kept


def parse_isogenic_ms_cohorts(erap_dir: Path) -> dict[str, list[dict]]:
    """Parse A-375, HAP1, 721.221-B*51:01, and SILAC LCL ERAP1/ERAP2 perturbation cohorts."""
    datasets: dict[str, list[dict]] = {}

    # 1. A-375 (PXD066752): Hap10 vs Hap2
    a375_mat = erap_dir / "PXD066752/report.pr_matrix.tsv"
    if a375_mat.exists():
        a2_bio, a10_bio = {"20991", "20993", "20995"}, {"20992", "20994", "20996"}
        per = collections.defaultdict(lambda: collections.defaultdict(float))
        with a375_mat.open() as fh:
            rdr = csv.DictReader(fh, delimiter="\t")
            runcols = [c for c in rdr.fieldnames if c.endswith(".raw")]
            for r in rdr:
                seq = (r["Stripped.Sequence"] or "").strip().upper()
                if not (8 <= len(seq) <= 14) or set(seq) - STD_AA:
                    continue
                for c in runcols:
                    try:
                        v = float(r[c])
                    except (TypeError, ValueError):
                        continue
                    if v > 0:
                        per[seq][c] += v
        complete = [p for p, d in per.items() if all(c in d for c in runcols)]
        totals = {c: sum(per[p][c] for p in complete) for c in runcols}
        med = float(np.median(list(totals.values())))
        scale = {c: med / totals[c] for c in runcols}
        bio_of = lambda c: c.split("\\")[-1].replace(".raw", "").split("_")[0]
        a2_cols = [c for c in runcols if bio_of(c) in a2_bio]
        a10_cols = [c for c in runcols if bio_of(c) in a10_bio]
        rows = []
        for p, d in per.items():
            v2 = [d[c] * scale[c] for c in a2_cols if c in d]
            v10 = [d[c] * scale[c] for c in a10_cols if c in d]
            nb2, nb10 = len({bio_of(c) for c in a2_cols if c in d}), len({bio_of(c) for c in a10_cols if c in d})
            if nb2 >= 2 and nb10 >= 2:
                rows.append({"peptide": p, "status": "quant_both", "y": float(np.log2(np.mean(v10) / np.mean(v2))), "wt_abundance": float(np.mean(v2))})
            elif nb2 >= 2 and nb10 == 0:
                rows.append({"peptide": p, "status": "wt_only", "y": np.nan, "wt_abundance": float(np.mean(v2))})
            elif nb10 >= 2 and nb2 == 0:
                rows.append({"peptide": p, "status": "pert_only", "y": np.nan, "wt_abundance": np.nan})
        datasets["A375_Hap10_vs_Hap2"] = rows

    # 2. HAP1 ERAP1 KO (PXD056426)
    hap1_raw = erap_dir / "PXD056426/Raw_file_list.xlsx"
    hap1_dia = erap_dir / "PXD056426/Search_results_DIA.tsv"
    if hap1_raw.exists() and hap1_dia.exists():
        ws = openpyxl.load_workbook(hap1_raw, read_only=True)["immunopep_library_search"]
        samples = {"ERAP1_KO": [], "WT": []}
        for r in list(ws.iter_rows(values_only=True))[1:]:
            if r[0] == "ERAP1":
                samples["ERAP1_KO"].append(r[2])
            elif r[0] == "wt":
                samples["WT"].append(r[2])
        wanted = {r: g for g, rs in samples.items() for r in rs}
        per = collections.defaultdict(lambda: collections.defaultdict(float))
        with hap1_dia.open(newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                run = row["Run"]
                grp = wanted.get(run)
                if grp is None:
                    hit = [r for r in wanted if run.startswith(r) or r.startswith(run)]
                    if len(hit) != 1:
                        continue
                    grp = wanted[hit[0]]
                try:
                    if float(row["Q.Value"]) > 0.01:
                        continue
                    q = float(row["Precursor.Normalised"])
                except (TypeError, ValueError):
                    continue
                seq = row["Stripped.Sequence"].strip().upper()
                if (8 <= len(seq) <= 14) and not (set(seq) - STD_AA) and q > 0:
                    per[seq][run] += q
        used_runs = sorted({r for d in per.values() for r in d})
        complete = [p for p, d in per.items() if all(r in d for r in used_runs)]
        totals = {r: sum(per[p][r] for p in complete) for r in used_runs}
        med = float(np.median(list(totals.values())))
        scale = {r: med / totals[r] for r in used_runs}
        bio = lambda r: r.rsplit("_R", 1)[0] if "_R" in r else r
        grp_of = lambda r: wanted[r] if r in wanted else next((g for g, rs in samples.items() if any(r.startswith(x) or x.startswith(r) for x in rs)), None)
        rows = []
        for p, d in per.items():
            ko = [v * scale[r] for r, v in d.items() if grp_of(r) == "ERAP1_KO"]
            wt = [v * scale[r] for r, v in d.items() if grp_of(r) == "WT"]
            bko, bwt = len({bio(r) for r in d if grp_of(r) == "ERAP1_KO"}), len({bio(r) for r in d if grp_of(r) == "WT"})
            if bwt >= 2 and bko >= 2:
                rows.append({"peptide": p, "status": "quant_both", "y": float(np.log2(np.mean(ko) / np.mean(wt))), "wt_abundance": float(np.mean(wt))})
            elif bwt >= 2 and bko == 0:
                rows.append({"peptide": p, "status": "wt_only", "y": np.nan, "wt_abundance": float(np.mean(wt))})
            elif bko >= 2 and bwt == 0:
                rows.append({"peptide": p, "status": "pert_only", "y": np.nan, "wt_abundance": np.nan})
        datasets["HAP1_ERAP1_KO_vs_WT"] = rows

    # 3. 721.221-B*51:01 (PXD012348)
    b51_pep = erap_dir / "PXD012348/peptides.txt"
    if b51_pep.exists():
        groups = {
            "WT": ["Intensity WT1", "Intensity WT2", "Intensity WT3"],
            "ERAP1_KO": ["Intensity ERAP1 KO 3.36-1C", "Intensity ERAP1 KO 3.36-2C", "Intensity ERAP1 KO 3.36-3C"],
            "ERAP2_KO": ["Intensity ERAP2 KO-1", "Intensity ERAP2 KO-2", "Intensity ERAP2 KO-3"],
            "DOUBLE_KO_c1": ["Intensity ERAP1&2 KO#1-1", "Intensity ERAP1&2 KO#1-2", "Intensity ERAP1&2 KO#1-3"],
            "DOUBLE_KO_c19": ["Intensity ERAP1&2 KO#19-1", "Intensity ERAP1&2 KO#19-2", "Intensity ERAP1&2 KO#19-3"],
        }
        runs = [c for cols in groups.values() for c in cols]
        raw_rows = []
        with b51_pep.open() as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if (r.get("Reverse") or "").strip() == "+" or (r.get("Potential contaminant") or "").strip() == "+":
                    continue
                seq = r["Sequence"].strip().upper()
                if not (8 <= len(seq) <= 14) or set(seq) - STD_AA:
                    continue
                vals = {}
                for c in runs:
                    try:
                        v = float(r[c])
                    except (TypeError, ValueError):
                        v = 0.0
                    vals[c] = v if v > 0 else np.nan
                raw_rows.append({"peptide": seq, **vals})
        shared = [r for r in raw_rows if all(np.isfinite(r[c]) for c in runs)]
        totals = {c: sum(r[c] for r in shared) for c in runs}
        med = float(np.median(list(totals.values())))
        scale = {c: med / totals[c] for c in runs}
        for r in raw_rows:
            for c in runs:
                r[c] = r[c] * scale[c]
        for cname, (pert_g, ref_g) in [
            ("B51_ERAP1_KO_vs_WT", ("ERAP1_KO", "WT")),
            ("B51_ERAP2_KO_vs_WT", ("ERAP2_KO", "WT")),
            ("B51_DOUBLE_KO_c1_vs_WT", ("DOUBLE_KO_c1", "WT")),
            ("B51_CloneControl_c1_vs_c19", ("DOUBLE_KO_c1", "DOUBLE_KO_c19")),
        ]:
            rows = []
            for r in raw_rows:
                kv = [r[c] for c in groups[pert_g] if np.isfinite(r[c])]
                wv = [r[c] for c in groups[ref_g] if np.isfinite(r[c])]
                if len(kv) >= 2 and len(wv) >= 2:
                    rows.append({"peptide": r["peptide"], "status": "quant_both", "y": float(np.log2(np.mean(kv) / np.mean(wv))), "wt_abundance": float(np.mean(wv))})
                elif len(wv) >= 2 and len(kv) == 0:
                    rows.append({"peptide": r["peptide"], "status": "wt_only", "y": np.nan, "wt_abundance": float(np.mean(wv))})
                elif len(kv) >= 2 and len(wv) == 0:
                    rows.append({"peptide": r["peptide"], "status": "pert_only", "y": np.nan, "wt_abundance": np.nan})
            datasets[cname] = rows

    # 4. SILAC ERAP2 KO (PXD024109 / Zenodo 3833697, 3833778, 3833784, 3833791)
    arms = {
        "SILAC_W632_ERAP2_KO": [erap_dir / "zenodo_3833778", erap_dir / "zenodo_3833791"],
        "SILAC_A29_ERAP2_KO": [erap_dir / "zenodo_3833697", erap_dir / "zenodo_3833784"],
    }
    for arm_name, folders in arms.items():
        if not all(f.exists() and any(f.glob("*.txt")) for f in folders):
            continue
        pep_recs = collections.defaultdict(list)
        for folder in folders:
            path = next(folder.glob("*.txt"))
            with path.open(encoding="utf-8", errors="replace", newline="") as fh:
                rdr = csv.DictReader(fh, delimiter="\t", quotechar='"')
                rcol = next(c for c in rdr.fieldnames if c.strip().startswith("Abundance Ratio Light"))
                hcol = next(c for c in rdr.fieldnames if c.strip().startswith("Abundances Grouped Heavy"))
                lcol = next(c for c in rdr.fieldnames if c.strip().startswith("Abundances Grouped Light"))
                best = {}
                for r in rdr:
                    if (r.get("Confidence") or "").strip().lower() != "high":
                        continue
                    seq = (r.get("Sequence") or "").strip().upper()
                    if not (8 <= len(seq) <= 14) or set(seq) - STD_AA:
                        continue
                    def _flt(col):
                        try:
                            v = float(r[col])
                            return v if np.isfinite(v) and v > 0 else np.nan
                        except (TypeError, ValueError):
                            return np.nan
                    ratio, hval, lval = _flt(rcol), _flt(hcol), _flt(lcol)
                    prev = best.get(seq)
                    if prev is None or (np.isfinite(ratio) and not np.isfinite(prev[0])):
                        best[seq] = (ratio, hval, lval)
                for seq, vals in best.items():
                    pep_recs[seq].append(vals)
        rows = []
        for seq, vals in pep_recs.items():
            ratios = [v[0] for v in vals if np.isfinite(v[0])]
            hvals = [v[1] for v in vals if np.isfinite(v[1])]
            lvals = [v[2] for v in vals if np.isfinite(v[2])]
            if ratios and hvals:
                rows.append({"peptide": seq, "status": "quant_both", "y": float(np.mean([np.log2(x) for x in ratios])), "wt_abundance": float(np.mean(hvals))})
            elif hvals and not lvals:
                rows.append({"peptide": seq, "status": "wt_only", "y": np.nan, "wt_abundance": float(np.mean(hvals))})
            elif lvals and not hvals:
                rows.append({"peptide": seq, "status": "pert_only", "y": np.nan, "wt_abundance": np.nan})
        datasets[arm_name] = rows

    return datasets


def run_test_a(
    data_dir: Path, config_dir: Path, out_dir: Path, p3_snps: pd.DataFrame, ny_snps: pd.DataFrame
) -> dict:
    """Run global vs. ancestry-controlled ERAP x HLA orthogonality tests (Phase 3 & NYGC)."""
    geno_df = pd.read_parquet(data_dir / "processed/phase2/genotypes_1000g.parquet")
    panel_df = pd.read_parquet(data_dir / "processed/phase2/hla_panel_126.parquet")
    igsr = pd.read_csv(data_dir / "public/phase2/integrated_call_samples_v3.20130502.ALL.panel", sep="\t")
    af_df = pd.read_csv(config_dir / "erap_allele_features.tsv", sep="\t")

    geno_p3 = geno_df.merge(igsr[["sample", "pop", "super_pop"]], left_on="sample_id", right_on="sample", how="inner")
    geno_ny = geno_df.copy()
    geno_ny["super_pop"] = geno_ny["region"]

    def _run_cohort(cohort_name: str, snp_df: pd.DataFrame, g_sub: pd.DataFrame) -> dict:
        df = g_sub.merge(snp_df, on="sample_id", how="inner").copy()
        n = len(df)
        hapA_lbl, hapB_lbl = [], []
        for _, r in df.iterrows():
            hapA_lbl.append(decode_hap_aa(r, 0)[0])
            hapB_lbl.append(decode_hap_aa(r, 1)[0])
        df["erap1_hapA"], df["erap1_hapB"] = hapA_lbl, hapB_lbl
        df["erap2_A_dosage"] = df["rs2248374"].map(lambda s: s.replace("|", "/").split("/").count("A"))
        df["erap2_null_gg"] = (df["erap2_A_dosage"] == 0).astype(int)
        df["erap2_pos"] = (df["erap2_A_dosage"] >= 1).astype(int)
        df["erap1_k528_dosage"] = df["rs30187"].map(lambda s: s.replace("|", "/").split("/").count("T"))
        df["erap1_hap2_dosage"] = (df["erap1_hapA"] == "Hap2").astype(int) + (df["erap1_hapB"] == "Hap2").astype(int)
        df["erap1_hap10_dosage"] = (df["erap1_hapA"] == "Hap10").astype(int) + (df["erap1_hapB"] == "Hap10").astype(int)
        df["erap1_hap8_dosage"] = (df["erap1_hapA"] == "Hap8").astype(int) + (df["erap1_hapB"] == "Hap8").astype(int)
        df["erap1_hap10_hom"] = (df["erap1_hap10_dosage"] == 2).astype(int)
        df["erap1_no_k528"] = (df["erap1_k528_dosage"] == 0).astype(int)

        superpops = ["AFR", "AMR", "EAS", "EUR", "SAS"]
        sp_rows = [
            {
                "superpop": sp,
                "n_donors": len(sub),
                "erap2_null_gg_pct": float(sub["erap2_null_gg"].mean() * 100.0),
                "erap1_hap2_af": float(sub["erap1_hap2_dosage"].mean() / 2.0),
                "erap1_hap10_af": float(sub["erap1_hap10_dosage"].mean() / 2.0),
                "erap1_hap10_carrier_pct": float((sub["erap1_hap10_dosage"] >= 1).mean() * 100.0),
                "erap1_k528_af": float(sub["erap1_k528_dosage"].mean() / 2.0),
            }
            for sp in superpops + ["ALL"]
            for sub in [df if sp == "ALL" else df[df["super_pop"] == sp]]
        ]
        pd.DataFrame(sp_rows).to_csv(out_dir / f"test_a_{cohort_name}_erap_by_superpop.tsv", sep="\t", index=False)

        alleles_std = panel_df["allele_std"].tolist()
        std_to_idx = {a: i for i, a in enumerate(alleles_std)}
        certain_mat = np.zeros((n, len(alleles_std)), dtype=bool)
        for d_i, idxs in enumerate(df["certain_indices"]):
            for idx in idxs:
                certain_mat[d_i, int(idx)] = True

        hla_features: dict[str, np.ndarray] = {}
        for st in sorted(panel_df["supertype"].unique()):
            cols = np.flatnonzero((panel_df["supertype"] == st).to_numpy())
            hla_features[f"ST:{st}"] = certain_mat[:, cols].any(axis=1).astype(np.float64)
        for j, a in enumerate(alleles_std):
            if certain_mat[:, j].mean() >= 0.02 or a in {"HLA-A*29:02", "HLA-B*27:05", "HLA-B*51:01", "HLA-B*57:01"}:
                hla_features[f"AL:{a}"] = certain_mat[:, j].astype(np.float64)
        af_map = af_df.set_index("allele").to_dict(orient="index")
        for metric in ["pi_erap1", "pi_erap2_continuous", "T_erap1", "T_erap2"]:
            vals = np.full(n, np.nan, dtype=np.float64)
            for d_i in range(n):
                rv = [af_map[alleles_std[j]][metric] for j in np.flatnonzero(certain_mat[d_i]) if alleles_std[j] in af_map and np.isfinite(af_map[alleles_std[j]][metric])]
                if rv:
                    vals[d_i] = float(np.mean(rv))
            hla_features[f"HLA_MEAN:{metric}"] = vals

        erap_vars = [
            "erap2_null_gg", "erap2_A_dosage", "erap1_k528_dosage", "erap1_hap10_dosage",
            "erap1_hap10_hom", "erap1_hap2_dosage", "erap1_hap8_dosage", "erap1_no_k528",
        ]
        sp_dummies = pd.get_dummies(df["super_pop"], drop_first=True, dtype=float)
        pop_dummies = pd.get_dummies(df["population"], drop_first=True, dtype=float)
        assoc_rows = []
        for ev in erap_vars:
            x_full = df[ev].to_numpy(dtype=np.float64)
            for hf, y_full in hla_features.items():
                mask = np.isfinite(x_full) & np.isfinite(y_full)
                rg, pg, r2g = partial_corr_ols(x_full[mask], y_full[mask], None)
                rs, ps, _ = partial_corr_ols(x_full[mask], y_full[mask], sp_dummies.iloc[mask])
                rp, pp, _ = partial_corr_ols(x_full[mask], y_full[mask], pop_dummies.iloc[mask])
                assoc_rows.append({
                    "erap_var": ev, "hla_feature": hf, "n": int(mask.sum()),
                    "r_global": rg, "p_global": pg, "r2_global": r2g,
                    "r_adj_superpop": rs, "p_adj_superpop": ps,
                    "r_adj_pop26": rp, "p_adj_pop26": pp,
                })
        assoc_df = pd.DataFrame(assoc_rows)
        assoc_df["q_global"] = bh_fdr(assoc_df["p_global"].to_numpy())
        assoc_df["q_adj_superpop"] = bh_fdr(assoc_df["p_adj_superpop"].to_numpy())
        assoc_df["q_adj_pop26"] = bh_fdr(assoc_df["p_adj_pop26"].to_numpy())
        assoc_df.to_csv(out_dir / f"test_a_{cohort_name}_erap_hla_associations.tsv", sep="\t", index=False)

        df["has_A0201"] = certain_mat[:, std_to_idx["HLA-A*02:01"]].astype(int)
        joint_rows = [
            {
                "superpop": sp,
                "n": len(sub),
                "pct_A0201": float(sub["has_A0201"].mean() * 100.0),
                "pct_ERAP2_null_gg": float(sub["erap2_null_gg"].mean() * 100.0),
                "pct_ERAP2_pos": float(sub["erap2_pos"].mean() * 100.0),
                "pct_A0201_and_ERAP2_pos": float(((sub["has_A0201"] == 1) & (sub["erap2_pos"] == 1)).mean() * 100.0),
                "pct_ERAP1_Hap10_carrier": float((sub["erap1_hap10_dosage"] >= 1).mean() * 100.0),
            }
            for sp in superpops + ["ALL"]
            for sub in [df if sp == "ALL" else df[df["super_pop"] == sp]]
        ]
        pd.DataFrame(joint_rows).to_csv(out_dir / f"test_a_{cohort_name}_joint_hla_erap_profiles.tsv", sep="\t", index=False)

        sub_sp = df[df["super_pop"].isin(superpops)]
        chi_e2 = stats.chi2_contingency(pd.crosstab(sub_sp["super_pop"], sub_sp["erap2_null_gg"]))
        chi_h10 = stats.chi2_contingency(pd.crosstab(sub_sp["super_pop"], sub_sp["erap1_hap10_dosage"] >= 1))
        return {
            "cohort": cohort_name,
            "n_donors": n,
            "n_tests": len(assoc_df),
            "n_fdr05_global": int((assoc_df["q_global"] < 0.05).sum()),
            "n_fdr05_adj_superpop": int((assoc_df["q_adj_superpop"] < 0.05).sum()),
            "n_fdr05_adj_pop26": int((assoc_df["q_adj_pop26"] < 0.05).sum()),
            "max_r2_global": float(assoc_df["r2_global"].max()),
            "max_r2_adj_pop26": float((assoc_df["r_adj_pop26"] ** 2).max()),
            "chi2_superpop_erap2_null": {"chi2": float(chi_e2[0]), "p": float(chi_e2[1])},
            "chi2_superpop_hap10_carrier": {"chi2": float(chi_h10[0]), "p": float(chi_h10[1])},
        }

    res = {
        "phase3_unrelated_2504": _run_cohort("phase3_2504", p3_snps, geno_p3),
        "nygc3202_overlap_2568": _run_cohort("nygc_2568", ny_snps, geno_ny),
    }
    (out_dir / "test_a_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def run_test_b(data_dir: Path, config_dir: Path, out_dir: Path, erap_dir: Path) -> dict | None:
    """Evaluate residualized intra-protein sibling ICC across 4 isogenic ERAP MS cohorts."""
    datasets = parse_isogenic_ms_cohorts(erap_dir)
    if not datasets:
        return None
    weights = load_weights(config_dir)
    prots = load_canonical_proteome(data_dir)
    all_peps = sorted({r["peptide"] for rows in datasets.values() for r in rows})
    uniq_map = map_peptides_uniquely(set(all_peps), prots)
    genotypes = {
        "A375_Hap10_vs_Hap2": (["HLA-A*01:01", "HLA-A*02:01", "HLA-B*44:03", "HLA-B*57:01", "HLA-C*06:02", "HLA-C*16:02"], "erap1"),
        "HAP1_ERAP1_KO_vs_WT": (["HLA-A*02:01", "HLA-B*40:01", "HLA-C*03:04"], "erap1"),
        "B51_ERAP1_KO_vs_WT": (["HLA-B*51:01"], "erap1"),
        "B51_ERAP2_KO_vs_WT": (["HLA-B*51:01"], "erap2"),
        "B51_DOUBLE_KO_c1_vs_WT": (["HLA-B*51:01"], "erap1"),
        "B51_CloneControl_c1_vs_c19": (["HLA-B*51:01"], "erap1"),
        "SILAC_W632_ERAP2_KO": (["HLA-A*29:02", "HLA-A*03:01", "HLA-B*40:01", "HLA-B*44:03", "HLA-C*16:01", "HLA-C*03:04"], "erap2"),
        "SILAC_A29_ERAP2_KO": (["HLA-A*29:02", "HLA-A*03:01", "HLA-B*40:01", "HLA-B*44:03", "HLA-C*16:01", "HLA-C*03:04"], "erap2"),
    }
    from mhcflurry import Class1PresentationPredictor
    pred = Class1PresentationPredictor.load()
    mapped_peps = sorted(uniq_map.keys())
    all_alleles = sorted({a for s in datasets for a in genotypes[s][0]})
    ranks_by_allele = {
        a: dict(zip(df_p.peptide, df_p.presentation_percentile))
        for a in all_alleles
        for df_p in [pred.predict(peptides=mapped_peps, alleles={"s": [a]}, verbose=0)]
    }

    rng = np.random.default_rng(20261119)
    res_all, res_9 = [], []
    for name, rows in datasets.items():
        geno, enz = genotypes[name]
        for nine_only, bucket in ((False, res_all), (True, res_9)):
            recs = []
            for r in rows:
                p = r["peptide"]
                if (nine_only and len(p) != 9) or p not in uniq_map:
                    continue
                acc, pos, flank = uniq_map[p]
                scored = sorted((ranks_by_allele[a].get(p, 100.0), a) for a in geno)
                r1, h1 = scored[0]
                r2 = scored[1][0] if len(scored) > 1 else 100.0
                allele = h1 if (r1 <= 2.0 and (len(geno) == 1 or r2 >= 2.0 * r1)) else "UNASSIGNED"
                w_vec = weights["erap1"] if enz == "erap1" else weights["erap2"]
                pm1 = flank[-1]
                recs.append({
                    **r, "acc": acc, "pos": pos, "length": len(p), "allele": allele,
                    "best_rank": float(r1), "w_p1": w_vec[p[0]],
                    "w_pm1": w_vec.get(pm1, np.nan) if pm1 in STD_AA else np.nan,
                })
            df = pd.DataFrame(recs)
            wt_df = df[df["status"].isin(["quant_both", "wt_only"])].copy()
            qb_df = df[df["status"] == "quant_both"].copy()
            wt_df["is_lost"] = (wt_df["status"] == "wt_only") | (wt_df["y"] <= -1.0)
            wt_df["is_resilient"] = (wt_df["status"] == "quant_both") & (wt_df["y"] > -1.0)
            if len(qb_df) >= 50:
                covs = [qb_df["length"].to_numpy(float), np.log10(np.maximum(qb_df["wt_abundance"].to_numpy(float), 1e-6))]
                if qb_df["allele"].nunique() > 1:
                    adum = pd.get_dummies(qb_df["allele"], drop_first=True, dtype=float)
                    covs.extend(adum[c].to_numpy() for c in adum.columns)
                X = sm.add_constant(np.column_stack(covs))
                qb_df["y_resid"] = sm.OLS(qb_df["y"].to_numpy(), X).fit().resid
            else:
                qb_df["y_resid"] = np.nan

            qb_groups = [g for _, grp in qb_df.groupby("acc") if len(grp) >= 2 for g in [greedy_nonoverlapping_subset(grp.to_dict("records"))] if len(g) >= 2]
            icc_yres = compute_icc_oneway([np.array([x["y_resid"] for x in g]) for g in qb_groups])
            p_icc = float("nan")
            if len(qb_groups) >= 10:
                flat = [x for g in qb_groups for x in g]
                g_sz = [len(g) for g in qb_groups]
                strata = collections.defaultdict(list)
                for idx_i, x in enumerate(flat):
                    strata[(x["allele"], x["length"])].append(idx_i)
                arr = np.array([x["y_resid"] for x in flat], float)
                null_iccs = []
                for _ in range(499):
                    pv = arr.copy()
                    for idxs in strata.values():
                        if len(idxs) > 1:
                            sub = pv[idxs].copy()
                            rng.shuffle(sub)
                            pv[idxs] = sub
                    ptr = 0
                    null_iccs.append(compute_icc_oneway([pv[ptr : (ptr := ptr + sz)] for sz in g_sz]))
                null_arr = np.array(null_iccs)
                p_icc = float((1 + np.sum(np.abs(null_arr) >= abs(icc_yres))) / (1 + len(null_arr)))

            wt_groups = [g for _, grp in wt_df.groupby("acc") if len(grp) >= 2 for g in [greedy_nonoverlapping_subset(grp.to_dict("records"))] if len(g) >= 2]
            k3 = [g for g in wt_groups if len(g) >= 3]
            bucket.append({
                "system": name, "nine_mer_only": nine_only, "erap_enzyme": enz,
                "n_nonov_qb_proteins": len(qb_groups), "icc_y_resid_nonov": icc_yres, "p_icc_y_resid_perm": p_icc,
                "n_wt_k_ge3_proteins": len(k3),
                "surv_k3_m1_pct": float(np.mean([max(g, key=lambda x: x["wt_abundance"])["is_resilient"] for g in k3]) * 100.0) if k3 else float("nan"),
                "surv_k3_m2_pct": float(np.mean([any(x["is_resilient"] for x in sorted(g, key=lambda z: -z["wt_abundance"])[:2]) for g in k3]) * 100.0) if k3 else float("nan"),
                "surv_k3_m3_pct": float(np.mean([any(x["is_resilient"] for x in sorted(g, key=lambda z: -z["wt_abundance"])[:3]) for g in k3]) * 100.0) if k3 else float("nan"),
            })
    pd.DataFrame(res_all).to_csv(out_dir / "test_b_all_lengths_8to14.tsv", sep="\t", index=False)
    pd.DataFrame(res_9).to_csv(out_dir / "test_b_strict_9mers.tsv", sep="\t", index=False)
    out_obj = {"all_8to14": res_all, "strict_9mers": res_9}
    (out_dir / "test_b_summary.json").write_text(json.dumps(out_obj, indent=2) + "\n")
    return out_obj


def _logistic(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def run_test_c(
    data_dir: Path, config_dir: Path, out_dir: Path, erap_dir: Path, p3_snps: pd.DataFrame
) -> dict | None:
    """Fit measured ERAP survival logits and evaluate joint HLA x ERAP reach & submodular hedging."""
    datasets = parse_isogenic_ms_cohorts(erap_dir)
    if "SILAC_W632_ERAP2_KO" not in datasets or "A375_Hap10_vs_Hap2" not in datasets:
        return None
    weights = load_weights(config_dir)
    prots_raw = load_canonical_proteome(data_dir)
    peps_9 = sorted({r["peptide"] for rows in datasets.values() for r in rows if len(r["peptide"]) == 9})
    uniq_map = map_peptides_uniquely(set(peps_9), prots_raw)

    def _build_df(sys_name: str) -> pd.DataFrame:
        recs = []
        for r in datasets[sys_name]:
            p = r["peptide"]
            if len(p) != 9 or p not in uniq_map:
                continue
            pm1 = uniq_map[p][2][-1]
            if pm1 not in STD_AA:
                continue
            y, st = r["y"], r["status"]
            recs.append({
                "p1_erap1_fav": float(weights["erap1"][p[0]] >= 0.25),
                "p1_erap1_refrac": float(weights["erap1"][p[0]] <= 0.07),
                "p1_erap2_rk": float(p[0] in ("R", "K")),
                "pm1_erap2_rk": float(pm1 in ("R", "K")),
                "dep_low": int(st == "wt_only" or (np.isfinite(y) and y <= -1.0)),
                "dep_high": int(st == "pert_only" or (np.isfinite(y) and y >= 1.0)),
            })
        return pd.DataFrame(recs)

    df_e2 = _build_df("SILAC_W632_ERAP2_KO")
    df_e1 = _build_df("A375_Hap10_vs_Hap2")
    X_e2 = sm.add_constant(df_e2[["p1_erap2_rk", "pm1_erap2_rk"]])
    fit_e2_null = sm.Logit(df_e2["dep_low"], X_e2).fit(disp=False)
    fit_e2_wt = sm.Logit(df_e2["dep_high"], X_e2).fit(disp=False)
    X_e1 = sm.add_constant(df_e1[["p1_erap1_fav", "p1_erap1_refrac"]])
    fit_e1_hi = sm.Logit(df_e1["dep_high"], X_e1).fit(disp=False)
    fit_e1_lo = sm.Logit(df_e1["dep_low"], X_e1).fit(disp=False)

    models = {
        "e2_null_dep_params": fit_e2_null.params.to_dict(),
        "e2_wt_dest_params": fit_e2_wt.params.to_dict(),
        "e1_high_dest_params": fit_e1_hi.params.to_dict(),
        "e1_low_dep_params": fit_e1_lo.params.to_dict(),
    }
    (out_dir / "test_c_calibrated_models.json").write_text(json.dumps(models, indent=2) + "\n")

    geno_df = pd.read_parquet(data_dir / "processed/phase2/genotypes_1000g.parquet")
    igsr = pd.read_csv(data_dir / "public/phase2/integrated_call_samples_v3.20130502.ALL.panel", sep="\t")
    donors = geno_df.merge(igsr[["sample", "pop", "super_pop"]], left_on="sample_id", right_on="sample", how="inner")
    donors = donors.merge(p3_snps, on="sample_id", how="inner").reset_index(drop=True)
    n_donors = len(donors)

    erap2_pos = donors["rs2248374"].map(lambda s: "A" in s).to_numpy(dtype=bool)
    erap1_k528_pos = donors["rs30187"].map(lambda s: "T" in s).to_numpy(dtype=bool)
    donor_reg_idx = np.where(
        erap2_pos & erap1_k528_pos, 0,
        np.where(erap2_pos & (~erap1_k528_pos), 1, np.where((~erap2_pos) & erap1_k528_pos, 2, 3))
    )
    panel_df = pd.read_parquet(data_dir / "processed/phase2/hla_panel_126.parquet")
    certain_mat = np.zeros((n_donors, len(panel_df)), dtype=bool)
    for d_i, idxs in enumerate(donors["certain_indices"]):
        for idx in idxs:
            certain_mat[d_i, int(idx)] = True

    pmap = pd.read_parquet(data_dir / "processed/phase2/peptide_map_phase2.parquet")
    prots = pd.read_parquet(data_dir / "processed/phase2/proteins_phase2.parquet")
    cohorts = pd.read_parquet(data_dir / "processed/phase2/gene_cohorts.parquet")
    skin1000_genes = set(cohorts.loc[cohorts["top1000_skin"], "gene_id"])
    alpha3 = {"HSV1", "HSV2", "VZV"}
    sub_map = pmap.loc[((pmap["species"] == "human") & pmap["gene_id"].isin(skin1000_genes)) | (pmap["species"].isin(alpha3))].copy()
    sub_map["source_id"] = sub_map["species"].astype(str) + ":" + sub_map["protein_id"].astype(str)
    pseq_map = dict(zip(prots["species"].astype(str) + ":" + prots["protein_id"].astype(str), prots["sequence"].astype(str)))
    src_pep_pm1 = {
        (r.source_id, r.peptide): pseq_map[r.source_id][int(r.position) - 2]
        for r in sub_map[["source_id", "peptide", "position"]].drop_duplicates().itertuples(index=False)
        if int(r.position) > 1 and (r.source_id in pseq_map) and (int(r.position) - 2 < len(pseq_map[r.source_id]))
    }
    npz_path = data_dir / "processed/phase2/netmhcpan_phase2_126.npz"
    if not npz_path.exists():
        return {"models": models, "note": "netmhcpan_phase2_126.npz absent; skipped proteome-wide C2 hedging"}

    with np.load(npz_path, allow_pickle=False) as d:
        all_peps, alleles_net, ranks = d["peptides"].astype(str).tolist(), d["alleles"].astype(str).tolist(), d["rank"]
    p2i = {p: i for i, p in enumerate(all_peps)}
    compat_all = np.isfinite(ranks) & (ranks <= 2.0)
    s_df, v_df = sub_map[sub_map["species"] == "human"], sub_map[sub_map["species"].isin(alpha3)]
    s_peps, v_peps = sorted(s_df["peptide"].unique()), sorted(v_df["peptide"].unique())
    s_comp, v_comp = compat_all[[p2i[p] for p in s_peps]], compat_all[[p2i[p] for p in v_peps]]
    ii, jj, _, _ = enumerate_pairs_general(s_peps, v_peps, s_comp, v_comp, mode="central47")
    p_comp = s_comp[ii] & v_comp[jj]

    def _src_lists(df_m, plist):
        pi = {p: i for i, p in enumerate(plist)}
        out = [[] for _ in range(len(plist))]
        for r in df_m[["peptide", "source_id"]].drop_duplicates().itertuples(index=False):
            if (idx := pi.get(r.peptide)) is not None:
                out[idx].append(r.source_id)
        return out

    src_df, members = source_pair_decomposition_general(ii, jj, p_comp, _src_lists(s_df, s_peps), _src_lists(v_df, v_peps))
    pair_hla_donors = (p_comp.astype(np.float32) @ certain_mat.T.astype(np.float32)) > 0.5
    pair_widths = p_comp.sum(axis=1)
    pe2_n, pe2_w, pe1_h, pe1_l = models["e2_null_dep_params"], models["e2_wt_dest_params"], models["e1_high_dest_params"], models["e1_low_dep_params"]

    def _pep_surv(pep: str, pm1: str | None) -> tuple[float, float, float, float]:
        p1_rk = 1.0 if pep[0] in ("R", "K") else 0.0
        pm1_rk = 1.0 if (pm1 is not None and pm1 in ("R", "K")) else 0.0
        p1_e1f = 1.0 if weights["erap1"][pep[0]] >= 0.25 else 0.0
        p1_e1r = 1.0 if weights["erap1"][pep[0]] <= 0.07 else 0.0
        se2_p = 1.0 - float(_logistic(pe2_w["const"] + pe2_w["p1_erap2_rk"] * p1_rk + pe2_w["pm1_erap2_rk"] * pm1_rk))
        se2_n = 1.0 - float(_logistic(pe2_n["const"] + pe2_n["p1_erap2_rk"] * p1_rk + pe2_n["pm1_erap2_rk"] * pm1_rk))
        se1_h = 1.0 - float(_logistic(pe1_h["const"] + pe1_h["p1_erap1_fav"] * p1_e1f + pe1_h["p1_erap1_refrac"] * p1_e1r))
        se1_l = 1.0 - float(_logistic(pe1_l["const"] + pe1_l["p1_erap1_fav"] * p1_e1f + pe1_l["p1_erap1_refrac"] * p1_e1r))
        return (se2_p * se1_h, se2_p * se1_l, se2_n * se1_h, se2_n * se1_l)

    multi_idx = np.flatnonzero((src_df["molecular_pair_count"] >= 3).to_numpy())
    c2_rows = []
    for m_budget in [1, 2, 3, 4]:
        hla_covs, joint_covs = [], []
        for s_i in multi_idx:
            p_idxs = members[int(s_i)]
            u_src, v_src = str(src_df.iloc[int(s_i)]["self_source"]), str(src_df.iloc[int(s_i)]["viral_source"])
            hla_d = pair_hla_donors[p_idxs]
            surv = np.array([
                [a * b for a, b in zip(_pep_surv(s_peps[int(ii[p])], src_pep_pm1.get((u_src, s_peps[int(ii[p])]))),
                                       _pep_surv(v_peps[int(jj[p])], src_pep_pm1.get((v_src, v_peps[int(jj[p])]))))]
                for p in p_idxs
            ])
            p_both = hla_d.astype(np.float64) * surv[:, donor_reg_idx]
            cov_h, chosen, rem = np.zeros(n_donors, dtype=bool), [], list(range(len(p_idxs)))
            while len(chosen) < min(m_budget, len(p_idxs)) and rem:
                bc = max(rem, key=lambda c: (int((hla_d[c] & ~cov_h).sum()), int(pair_widths[p_idxs[c]])))
                chosen.append(bc); cov_h |= hla_d[bc]; rem.remove(bc)
            hla_covs.append(float(cov_h.mean() * 100.0))
            joint_covs.append(float((1.0 - np.prod(1.0 - p_both[chosen], axis=0)).mean() * 100.0))
        c2_rows.append({"budget_m": m_budget, "n_sources_k_ge3": len(multi_idx), "strategy": "hla_submodular", "hla_cov_all": float(np.mean(hla_covs)), "joint_both_all": float(np.mean(joint_covs))})
    out_obj = {"models": models, "c2_panel_table": c2_rows}
    (out_dir / "test_c_summary.json").write_text(json.dumps(out_obj, indent=2) + "\n")
    return out_obj


def run_erap_pipeline(
    data_dir: Path | None = None,
    results_dir: Path | None = None,
    config_dir: Path | None = None,
    erap_raw_dir: Path | None = None,
) -> dict:
    ddir = data_dir or get_data_dir()
    rdir = results_dir or get_results_dir()
    cdir = config_dir or get_config_dir()
    edat = erap_raw_dir or (ddir / "public/erap")
    out_dir = rdir / "erap_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    p3_snps, ny_snps = fetch_1000g_erap_snps(out_dir)
    res_a = run_test_a(ddir, cdir, out_dir, p3_snps, ny_snps)
    res_b = run_test_b(ddir, cdir, out_dir, edat)
    res_c = run_test_c(ddir, cdir, out_dir, edat, p3_snps)
    return {"test_a": res_a, "test_b": res_b, "test_c": res_c}


def main() -> None:
    p = argparse.ArgumentParser(description="Run Section S4 / Table S10 ERAP1/ERAP2 analyses.")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--config-dir", type=Path, default=None)
    p.add_argument("--erap-raw-dir", type=Path, default=None)
    args = p.parse_args()
    res = run_erap_pipeline(args.data_dir, args.results_dir, args.config_dir, args.erap_raw_dir)
    print(json.dumps({"test_a_cohorts": list(res["test_a"].keys()), "test_b_ran": res["test_b"] is not None}, indent=2))


if __name__ == "__main__":
    main()
