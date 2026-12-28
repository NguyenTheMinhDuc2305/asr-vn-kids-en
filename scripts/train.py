#!/usr/bin/env python3
"""Main training entrypoint invoked from Colab notebook or CLI.

Sets oneDNN/MKLDNN cache limits BEFORE PyTorch loads to prevent variable-length audio
CPU conv1d caching leaks, and supervises automatic low-RAM worker recycling if needed.
"""
from __future__ import annotations

import os

# Must be set before importing torch so Intel oneDNN / MKLDNN does not cache
# unbounded CPU conv1d primitive descriptors across thousands of audio lengths!
os.environ.setdefault("LRU_CACHE_CAPACITY", "1")
os.environ.setdefault("DNNL_PRIMITIVE_CACHE_CAPACITY", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from asr_vn_kids.config import load_config
from asr_vn_kids.training.runner import EXIT_CODE_RAM_RECYCLE, run_finetune


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Finetune offline Zipformer English ASR on Lhotse Shar.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train_zipformer_offline.yaml"),
        help="Path to YAML training configuration.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading Lhotse Shar dataset from HF Hub (use existing local_dir).",
    )
    parser.add_argument(
        "--max-ram-gb",
        type=float,
        default=8.5,
        help="Cleanly checkpoint & recycle worker if CPU RSS reaches this limit (0 to disable).",
    )
    parser.add_argument(
        "--worker",
        action="store_true",
        help="Internal flag: run training directly in this process without supervisor loop.",
    )
    args = parser.parse_args()

    if args.worker or args.max_ram_gb <= 0:
        cfg = load_config(args.config)
        rc = run_finetune(cfg, skip_download=args.skip_download, max_ram_gb=args.max_ram_gb)
        sys.exit(rc)

    # Supervisor loop: automatically respawns a fresh low-RAM worker if exit code == 42
    attempt = 0
    while True:
        attempt += 1
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--config",
            str(args.config),
            "--max-ram-gb",
            str(args.max_ram_gb),
            "--worker",
        ]
        if args.skip_download or attempt > 1:
            cmd.append("--skip-download")

        proc = subprocess.run(cmd, env=os.environ.copy())
        if proc.returncode == 0:
            return
        if proc.returncode == EXIT_CODE_RAM_RECYCLE:
            logging.getLogger("train_supervisor").warning(
                "Worker recycled cleanly to reclaim CPU RAM (attempt=%d); respawning immediately...",
                attempt,
            )
            continue
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
