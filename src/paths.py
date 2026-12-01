"""Centralized path resolution via CLI overrides or environment variables.

All filesystem locations default to subdirectories under the repository root
and may be overridden via DATA_DIR, RESULTS_DIR, FIGURES_DIR, CONFIG_DIR,
SCRATCH_DIR, NETMHCPAN_BIN, and NETMHCPAN_TRAIN_ARCHIVE.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def get_data_dir(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env = os.environ.get("DATA_DIR")
    return Path(env).expanduser().resolve() if env else repo_root() / "data"


def get_results_dir(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env = os.environ.get("RESULTS_DIR")
    return Path(env).expanduser().resolve() if env else repo_root() / "results"


def get_figures_dir(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env = os.environ.get("FIGURES_DIR")
    return Path(env).expanduser().resolve() if env else repo_root() / "figures"


def get_config_dir(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env = os.environ.get("CONFIG_DIR")
    return Path(env).expanduser().resolve() if env else repo_root() / "config"


def get_scratch_dir(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env = os.environ.get("SCRATCH_DIR")
    return Path(env).expanduser().resolve() if env else repo_root() / "scratch"


def get_netmhcpan_bin(cfg_value: str | None = None) -> str:
    env = os.environ.get("NETMHCPAN_BIN")
    if env:
        return env
    found = shutil.which(cfg_value or "netMHCpan")
    return found or (cfg_value or "netMHCpan")


def get_netmhcpan_train_archive(data_dir: Path | None = None) -> Path:
    env = os.environ.get("NETMHCPAN_TRAIN_ARCHIVE")
    if env:
        return Path(env).expanduser().resolve()
    base = data_dir or get_data_dir()
    for cand in (
        base / "public" / "NetMHCpan_train.tar.gz",
        base / "public" / "phase2" / "NetMHCpan_train.tar.gz",
        get_scratch_dir() / "NetMHCpan_train.tar.gz",
    ):
        if cand.exists():
            return cand
    return base / "public" / "NetMHCpan_train.tar.gz"
