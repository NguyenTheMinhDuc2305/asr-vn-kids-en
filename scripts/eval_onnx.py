#!/usr/bin/env python3
"""Benchmark exported ONNX (FP32 & INT8) Zipformer model on CPU using sherpa-onnx."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from asr_vn_kids.config import load_config
from asr_vn_kids.export.evaluate_onnx import evaluate_onnx_bundle
from asr_vn_kids.storage.minio_store import MinioCheckpointStore
from asr_vn_kids.training.wandb_logger import WandbTracker


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Evaluate ONNX FP32/INT8 Zipformer on CPU.")
    parser.add_argument("--config", type=Path, default=Path("configs/train_zipformer_offline.yaml"))
    parser.add_argument("--onnx-dir", type=Path, default=None)
    parser.add_argument("--precision", choices=("fp32", "int8", "both"), default="both")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    onnx_dir = args.onnx_dir or Path(cfg.export.output_dir)

    precisions = ("fp32", "int8") if args.precision == "both" else (args.precision,)
    all_metrics: dict[str, float] = {}
    for prec in precisions:
        metrics = evaluate_onnx_bundle(
            cfg,
            onnx_dir=onnx_dir,
            precision=prec,
            num_threads=args.threads,
            max_samples=args.max_samples,
        )
        all_metrics.update(metrics)

    print(json.dumps(all_metrics, indent=2))

    # Optionally attach final ONNX eval metrics to the same W&B run
    resume_run_id = None
    if cfg.minio.is_configured:
        latest = MinioCheckpointStore(cfg.minio).get_latest_state()
        resume_run_id = latest.wandb_run_id if latest else None
    tracker = WandbTracker(cfg, resume_run_id=resume_run_id)
    tracker.log_summary(all_metrics)
    tracker.finish()


if __name__ == "__main__":
    main()
