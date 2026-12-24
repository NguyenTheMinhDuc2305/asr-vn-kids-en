#!/usr/bin/env python3
"""Export finetuned offline Zipformer checkpoint(s) to ONNX (FP32 + INT8) for sherpa-onnx."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from asr_vn_kids.config import load_config
from asr_vn_kids.export.onnx_exporter import export_zipformer_to_onnx


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Export Zipformer checkpoint to sherpa-onnx bundle.")
    parser.add_argument("--config", type=Path, default=Path("configs/train_zipformer_offline.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional explicit local .pt checkpoint.")
    parser.add_argument(
        "--average-recent",
        action="store_true",
        help="Average the last K checkpoints from MinIO instead of exporting best.pt.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = export_zipformer_to_onnx(
        cfg,
        checkpoint_path=args.checkpoint,
        use_best=not args.average_recent,
    )
    print(f"Exported ONNX bundle to: {out_dir}")


if __name__ == "__main__":
    main()
