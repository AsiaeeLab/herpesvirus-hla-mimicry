#!/usr/bin/env python3
"""Run Phase 2 predictions (126 global HLA class I allotypes) for NetMHCpan 4.2c and MHCflurry 2.2.0.

Features:
1. Reuses validated Phase 1 caches for the 24 Phase 1 allotypes on the 903,352 shared peptides,
   predicting only the delta peptides for those 24 allotypes.
2. Verifies bit-for-bit output equivalence on a 256-peptide test batch before sharing predictions
   across NetMHCpan pseudosequence-identical allotypes; if any value differs, predicts separately.
3. Caps CPU concurrency strictly at `--workers` (default 20, `OMP_NUM_THREADS=1`) for NetMHCpan,
   and runs MHCflurry 2.2.0 on GPU (`CUDA_VISIBLE_DEVICES=1`) with fast vectorized indexing.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.paths import get_config_dir, get_data_dir, get_netmhcpan_bin, get_scratch_dir
DATA_DIR = get_data_dir()
CONFIG_DIR = get_config_dir()
PROC1 = DATA_DIR / "processed"
PROC2 = DATA_DIR / "processed/phase2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_netmhcpan_multi_stdout(
    stdout_path: Path,
    peptides: np.ndarray,
    expected_alleles: list[str],
) -> np.ndarray:
    """Parse multi-allele NetMHCpan 4.2 stdout into float32 shape (n_peps, n_alleles, 3)."""
    n_p = len(peptides)
    n_a = len(expected_alleles)
    a_lookup = {a: j for j, a in enumerate(expected_alleles)}
    matrix = np.full((n_p, n_a, 3), np.nan, dtype=np.float32)
    seen = np.zeros((n_p, n_a), dtype=bool)

    with stdout_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or (line[0] != " " and not line[0].isdigit()):
                continue
            fields = line.split()
            if len(fields) < 16 or not fields[0].isdigit() or not fields[1].startswith("HLA-"):
                continue
            pos0 = int(fields[0]) - 1
            if pos0 < 0 or pos0 >= n_p:
                raise ValueError(f"Position {fields[0]} out of bounds for {n_p} peptides")
            a_net = fields[1].replace("*", "")
            j = a_lookup.get(a_net)
            if j is None:
                raise ValueError(f"Unexpected allele {a_net} in NetMHCpan output")
            if fields[2] != peptides[pos0]:
                raise ValueError(f"Peptide order mismatch at pos {pos0}: got {fields[2]}, expected {peptides[pos0]}")
            if seen[pos0, j]:
                raise ValueError(f"Duplicate predictor row for {a_net} {fields[2]}")
            matrix[pos0, j, 0] = float(fields[12])  # %Rank_EL
            matrix[pos0, j, 1] = float(fields[14])  # %Rank_BA
            matrix[pos0, j, 2] = float(fields[15])  # Aff(nM)
            seen[pos0, j] = True

    if not seen.all():
        missing = int((~seen).sum())
        raise ValueError(f"NetMHCpan batch missing {missing} (peptide, allele) predictions")
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite predictions in NetMHCpan batch")
    if not ((matrix[:, :, :2] >= 0.0).all() and (matrix[:, :, :2] <= 100.0).all()):
        raise ValueError("Percentile rank outside [0, 100] in NetMHCpan batch")
    return matrix


def run_netmhcpan_multi_file(
    executable: str,
    alleles_batch: list[str],
    pep_list: np.ndarray,
    workdir: Path,
) -> np.ndarray:
    workdir.mkdir(parents=True, exist_ok=True)
    pep_file = workdir / "in.pep"
    pep_file.write_text("\n".join(pep_list.tolist()) + "\n")
    stdout_path = workdir / "out.txt"
    stderr_path = workdir / "err.txt"
    env = os.environ.copy()
    env.update(TMPDIR=str(workdir), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [executable, "-p", "-f", str(pep_file), "-a", ",".join(alleles_batch), "-BA"]
    with stdout_path.open("w") as out, stderr_path.open("w") as err:
        subprocess.run(cmd, env=env, stdout=out, stderr=err, check=True)
    mat = parse_netmhcpan_multi_stdout(stdout_path, pep_list, alleles_batch)
    pep_file.unlink(missing_ok=True)
    stdout_path.unlink(missing_ok=True)
    stderr_path.unlink(missing_ok=True)
    try:
        workdir.rmdir()
    except OSError:
        pass
    return mat


def run_netmhcpan_phase2(workers: int = 18) -> None:
    t0 = time.monotonic()
    cfg1 = json.loads((CONFIG_DIR / "study.json").read_text())
    cfg2 = json.loads((CONFIG_DIR / "study_phase2.json").read_text())
    executable = get_netmhcpan_bin(cfg2.get("netmhcpan_executable"))
    alleles_net = cfg2["alleles_netmhcpan"]
    panel_df = pd.read_parquet(PROC2 / "hla_panel_126.parquet")

    pep_file_full = PROC2 / "peptides_phase2.txt"
    pep_file_delta = PROC2 / "peptides_phase2_delta.txt"
    peps_full = np.array(pep_file_full.read_text().splitlines(), dtype="<U9")
    peps_delta = np.array(pep_file_delta.read_text().splitlines(), dtype="<U9")
    peps_phase1 = np.array((PROC1 / "peptides.txt").read_text().splitlines(), dtype="<U9")

    full_hash = sha256_file(pep_file_full)
    out_file = PROC2 / "netmhcpan_phase2_126.npz"
    meta_file = PROC2 / "netmhcpan_phase2_126.json"
    if out_file.exists() and meta_file.exists():
        meta = json.loads(meta_file.read_text())
        if meta.get("input_sha256") == full_hash and meta.get("output_sha256") == sha256_file(out_file):
            print(f"Reusing validated NetMHCpan Phase 2 cache: {out_file}", flush=True)
            return

    cache_dir = PROC2 / "prediction_cache_netmhcpan" / full_hash[:12]
    cache_dir.mkdir(parents=True, exist_ok=True)
    scratch_root = get_scratch_dir() / "phase2_netmhcpan" / full_hash[:12]
    shard_dir = scratch_root / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    full_idx = {str(p): i for i, p in enumerate(peps_full)}
    idx_p1_in_full = np.array([full_idx[str(p)] for p in peps_phase1], dtype=np.int32)
    idx_delta_in_full = np.array([full_idx[str(p)] for p in peps_delta], dtype=np.int32)

    p1_hash = sha256_file(PROC1 / "peptides.txt")
    p1_cache_dir = PROC1 / "prediction_cache" / p1_hash[:12]
    p1_alleles_set = set(cfg1["alleles"])

    # Verify pseudosequence collision groups on a 256-peptide smoke batch in one multi-allele call
    smoke_peps = peps_full[:256]
    pseq_to_members: dict[str, list[str]] = {}
    for _, r in panel_df.iterrows():
        pseq_to_members.setdefault(str(r["pseudosequence"]), []).append(str(r["allele_netmhcpan"]))

    collision_alleles = [m for members in pseq_to_members.values() if len(members) > 1 for m in members]
    smoke_lookup: dict[str, np.ndarray] = {}
    if collision_alleles:
        smoke_mat = run_netmhcpan_multi_file(
            executable, collision_alleles, smoke_peps, scratch_root / "smoke_collision"
        )
        for j, a_net in enumerate(collision_alleles):
            smoke_lookup[a_net] = smoke_mat[:, j, :]

    canonical_rep: dict[str, str] = {}
    verified_aliases: list[dict] = []
    for pseq, members in pseq_to_members.items():
        rep = next((m for m in members if m in p1_alleles_set), members[0])
        canonical_rep[rep] = rep
        if len(members) > 1:
            ref_mat = smoke_lookup[rep]
            for m in members:
                if m == rep:
                    continue
                if np.array_equal(ref_mat, smoke_lookup[m]):
                    canonical_rep[m] = rep
                    verified_aliases.append({"allele": m, "representative": rep, "exact_256_match": True})
                else:
                    canonical_rep[m] = m
                    verified_aliases.append({"allele": m, "representative": m, "exact_256_match": False})

    unique_reps = sorted(set(canonical_rep.values()))
    reps_p1 = [
        r for r in unique_reps
        if r in p1_alleles_set
        and (p1_cache_dir / f"{r.replace(':', '').replace('*', '').replace('HLA-', '')}.npz").exists()
    ]
    reps_new = [r for r in unique_reps if r not in set(reps_p1)]

    # Group alleles into ~46-allele comma batches (~17x faster than 1-allele calls due to shared C model load)
    allele_groups: list[tuple[str, np.ndarray, list[str]]] = []
    if reps_p1 and len(peps_delta) > 0:
        allele_groups.append(("delta_p1", peps_delta, reps_p1))
    batch_width = 46
    for gi, start_a in enumerate(range(0, len(reps_new), batch_width)):
        allele_groups.append((f"full_g{gi}", peps_full, reps_new[start_a : start_a + batch_width]))

    shard_size = 25000
    tasks: list[tuple[str, int, int, np.ndarray, list[str]]] = []
    for gname, pep_arr, a_batch in allele_groups:
        for lo in range(0, len(pep_arr), shard_size):
            hi = min(lo + shard_size, len(pep_arr))
            tasks.append((gname, lo, hi, pep_arr[lo:hi], a_batch))

    print(
        f"NetMHCpan Phase 2 (comma-batched): {len(alleles_net)} alleles -> {len(unique_reps)} distinct reps "
        f"({len(reps_p1)} Phase-1 delta + {len(reps_new)} full-Phase-2; {len(verified_aliases)} alias checks), "
        f"{len(tasks)} shard tasks across {workers} workers.",
        flush=True,
    )

    def run_shard(task: tuple[str, int, int, np.ndarray, list[str]]) -> str:
        gname, lo, hi, sub_peps, a_batch = task
        chk = shard_dir / f"{gname}_{lo:08d}_{hi:08d}.npz"
        if chk.exists():
            return f"{gname}[{lo}:{hi}] cached"
        ts = time.monotonic()
        mat = run_netmhcpan_multi_file(
            executable, a_batch, sub_peps, scratch_root / f"work_{gname}_{lo:08d}"
        )
        np.savez(chk, mat=mat)
        el = round(time.monotonic() - ts, 1)
        return f"{gname}[{lo}:{hi}] x {len(a_batch)} alleles in {el}s"

    done_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_shard, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            msg = fut.result()
            done_count += 1
            if done_count <= 5 or done_count % 10 == 0 or done_count == len(tasks):
                print(f"  [NetMHCpan {done_count}/{len(tasks)}] {msg}", flush=True)

    # Assemble representative arrays in RAM and map to 126 columns
    print("Assembling compressed Phase 2 NetMHCpan matrices...", flush=True)
    n_p, n_a = len(peps_full), len(alleles_net)
    rep_to_cols: dict[str, list[int]] = {}
    for j, a_net in enumerate(alleles_net):
        rep_to_cols.setdefault(canonical_rep[a_net], []).append(j)

    rank_mat = np.empty((n_p, n_a), dtype=np.float32)
    ba_rank_mat = np.empty((n_p, n_a), dtype=np.float32)
    aff_mat = np.empty((n_p, n_a), dtype=np.float32)

    # 1. Fill reps_p1 (Phase 1 cached + delta shards)
    if reps_p1:
        delta_block = np.empty((len(peps_delta), len(reps_p1), 3), dtype=np.float32)
        for lo in range(0, len(peps_delta), shard_size):
            hi = min(lo + shard_size, len(peps_delta))
            with np.load(shard_dir / f"delta_p1_{lo:08d}_{hi:08d}.npz") as d:
                delta_block[lo:hi] = d["mat"]
        for aj, rep in enumerate(reps_p1):
            short = rep.replace(":", "").replace("*", "").replace("HLA-", "")
            full_single = np.empty((n_p, 3), dtype=np.float32)
            with np.load(p1_cache_dir / f"{short}.npz") as d1:
                full_single[idx_p1_in_full, 0] = d1["rank"]
                full_single[idx_p1_in_full, 1] = d1["ba_rank"]
                full_single[idx_p1_in_full, 2] = d1["affinity"]
            full_single[idx_delta_in_full] = delta_block[:, aj, :]
            for col in rep_to_cols[rep]:
                rank_mat[:, col] = full_single[:, 0]
                ba_rank_mat[:, col] = full_single[:, 1]
                aff_mat[:, col] = full_single[:, 2]

    # 2. Fill reps_new (full Phase 2 shards)
    for gi, start_a in enumerate(range(0, len(reps_new), batch_width)):
        a_batch = reps_new[start_a : start_a + batch_width]
        gname = f"full_g{gi}"
        for lo in range(0, n_p, shard_size):
            hi = min(lo + shard_size, n_p)
            with np.load(shard_dir / f"{gname}_{lo:08d}_{hi:08d}.npz") as d:
                blk = d["mat"]
            for aj, rep in enumerate(a_batch):
                for col in rep_to_cols[rep]:
                    rank_mat[lo:hi, col] = blk[:, aj, 0]
                    ba_rank_mat[lo:hi, col] = blk[:, aj, 1]
                    aff_mat[lo:hi, col] = blk[:, aj, 2]

    if not (np.isfinite(rank_mat).all() and np.isfinite(ba_rank_mat).all() and np.isfinite(aff_mat).all()):
        raise ValueError("Non-finite values in assembled NetMHCpan Phase 2 matrix")

    np.savez_compressed(
        out_file,
        peptides=peps_full,
        alleles=np.array(alleles_net),
        rank=rank_mat,
        ba_rank=ba_rank_mat,
        affinity=aff_mat,
    )
    summary = {
        "n_peptides": n_p,
        "n_alleles": n_a,
        "unique_representatives_predicted": len(unique_reps),
        "reused_phase1_representatives": len(reps_p1),
        "new_phase2_representatives": len(reps_new),
        "pseudosequence_aliases": verified_aliases,
        "shard_tasks": len(tasks),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "input_sha256": full_hash,
        "output_sha256": sha256_file(out_file),
    }
    meta_file.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_file} in {summary['elapsed_seconds']}s!", flush=True)


def run_mhcflurry_phase2() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    import torch
    import mhcflurry
    from mhcflurry import Class1PresentationPredictor
    from mhcflurry.common import configure_pytorch, get_pytorch_device

    t0 = time.monotonic()
    cfg2 = json.loads((CONFIG_DIR / "study_phase2.json").read_text())
    alleles_net = cfg2["alleles_netmhcpan"]
    alleles_std = cfg2["alleles_std"]

    pep_file_full = PROC2 / "peptides_phase2.txt"
    peps_full = np.array(pep_file_full.read_text().splitlines(), dtype="<U9")
    full_hash = sha256_file(pep_file_full)

    out_file = PROC2 / "mhcflurry_phase2_126.npz"
    meta_file = PROC2 / "mhcflurry_phase2_126.json"
    if out_file.exists() and meta_file.exists():
        meta = json.loads(meta_file.read_text())
        if meta.get("input_sha256") == full_hash and meta.get("output_sha256") == sha256_file(out_file):
            print(f"Reusing validated MHCflurry Phase 2 cache: {out_file}", flush=True)
            return

    configure_pytorch(backend="gpu", num_threads=2)
    m_env = os.environ.get("MHCFLURRY_MODELS_DIR")
    predictor = Class1PresentationPredictor.load(m_env) if m_env else Class1PresentationPredictor.load()
    names = {a_net: [a_std] for a_net, a_std in zip(alleles_net, alleles_std)}
    col_map = {a_net: j for j, a_net in enumerate(alleles_net)}

    n_p, n_a = len(peps_full), len(alleles_net)
    rank_mat = np.empty((n_p, n_a), dtype=np.float32)
    aff_mat = np.empty((n_p, n_a), dtype=np.float32)

    scratch = get_scratch_dir() / "phase2_mhcflurry" / full_hash[:12]
    scratch.mkdir(parents=True, exist_ok=True)
    chunk_size = 10000
    print(
        f"MHCflurry 2.2.0 GPU ({get_pytorch_device()} / {torch.cuda.get_device_name(0)}): "
        f"{n_p:,} peptides x {n_a} alleles in chunks of {chunk_size:,}...",
        flush=True,
    )

    for lo in range(0, n_p, chunk_size):
        hi = min(lo + chunk_size, n_p)
        chk = scratch / f"chunk_{lo:08d}.npz"
        tc = time.monotonic()
        if chk.exists():
            with np.load(chk) as d:
                r_blk = d["rank"]
                a_blk = d["affinity"]
        else:
            df = predictor.predict(peptides=peps_full[lo:hi].tolist(), alleles=names, verbose=0)
            r_blk = np.empty((hi - lo, n_a), dtype=np.float32)
            a_blk = np.empty((hi - lo, n_a), dtype=np.float32)
            # Vectorized group scatter using sample_name and peptide_num
            p_nums = df["peptide_num"].to_numpy(dtype=np.int32)
            s_cols = df["sample_name"].map(col_map).to_numpy(dtype=np.int32)
            r_blk[p_nums, s_cols] = df["presentation_percentile"].to_numpy(dtype=np.float32)
            a_blk[p_nums, s_cols] = df["affinity"].to_numpy(dtype=np.float32)
            np.savez_compressed(chk, rank=r_blk, affinity=a_blk)

        if not (np.isfinite(r_blk).all() and np.isfinite(a_blk).all()):
            raise ValueError(f"Non-finite MHCflurry predictions in chunk {lo}:{hi}")
        rank_mat[lo:hi] = r_blk
        aff_mat[lo:hi] = a_blk
        if (lo // chunk_size) % 15 == 0 or hi == n_p:
            print(f"  [MHCflurry] {hi:,}/{n_p:,} peptides ({round(time.monotonic()-tc, 2)}s last chunk)", flush=True)

    np.savez_compressed(
        out_file,
        peptides=peps_full,
        alleles=np.array(alleles_net),
        rank=rank_mat,
        affinity=aff_mat,
    )
    meta = {
        "package_version": mhcflurry.__version__,
        "n_peptides": n_p,
        "n_alleles": n_a,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "input_sha256": full_hash,
        "output_sha256": sha256_file(out_file),
        "rank_type": "MHCflurry 2.2.0 presentation_percentile (no flanks)",
    }
    meta_file.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved {out_file} in {meta['elapsed_seconds']}s!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictor", choices=["netmhcpan", "mhcflurry", "both"], required=True)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    if args.predictor in ("mhcflurry", "both"):
        run_mhcflurry_phase2()
    if args.predictor in ("netmhcpan", "both"):
        run_netmhcpan_phase2(args.workers)


if __name__ == "__main__":
    main()
