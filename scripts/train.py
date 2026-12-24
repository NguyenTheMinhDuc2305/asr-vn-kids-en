#!/usr/bin/env python3
"""Main training entrypoint invoked from Colab notebook or CLI."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from asr_vn_kids.config import load_config
from asr_vn_kids.training.runner import run_finetune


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
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_finetune(cfg, skip_download=args.skip_download)


if __name__ == "__main__":
    main()
