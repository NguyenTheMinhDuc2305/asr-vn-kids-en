#!/usr/bin/env python3
"""Convert local CSV/TSV audio manifests into Lhotse Shar shards and optionally push to Hugging Face Hub.

Input CSV format (header required):
    audio_path,text
    /path/to/clip_001.wav,hello my name is minh
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_shar_from_csv(
    csv_path: Path,
    output_dir: Path,
    shard_size: int = 2000,
    sampling_rate: int = 16000,
) -> Path:
    from lhotse import CutSet, Recording, SupervisionSegment

    cuts = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            audio_path = Path(row["audio_path"].strip())
            text = row["text"].strip()
            if not audio_path.exists() or not text:
                continue
            rec_id = f"{csv_path.stem}_{idx:07d}"
            rec = Recording.from_file(audio_path, recording_id=rec_id)
            if rec.sampling_rate != sampling_rate:
                rec = rec.resample(sampling_rate)
            sup = SupervisionSegment(
                id=rec_id,
                recording_id=rec_id,
                start=0.0,
                duration=rec.duration,
                channel=0,
                text=text,
                language="en",
            )
            cuts.append(rec.to_cut().with_supervision(sup))

    if not cuts:
        raise ValueError(f"No valid audio/text rows loaded from {csv_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    cut_set = CutSet.from_cuts(cuts)
    logger.info("Exporting %d cuts to Lhotse Shar at %s (shard_size=%d)...", len(cut_set), output_dir, shard_size)
    cut_set.to_shar(
        output_dir=output_dir,
        fields={"recording": "flac"},
        shard_size=shard_size,
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Lhotse Shar dataset and optionally push to Hugging Face.")
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--valid-csv", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("./shar_dataset"))
    parser.add_argument("--shard-size", type=int, default=2000)
    parser.add_argument("--sampling-rate", type=int, default=16000)
    parser.add_argument("--hf-repo", type=str, default=None, help="Optional HF dataset repo to upload (e.g. org/vn-kids-en-shar)")
    parser.add_argument("--private", action="store_true", default=True)
    args = parser.parse_args()

    build_shar_from_csv(args.train_csv, args.output_dir / "train", args.shard_size, args.sampling_rate)
    build_shar_from_csv(args.valid_csv, args.output_dir / "valid", args.shard_size, args.sampling_rate)
    if args.test_csv is not None:
        build_shar_from_csv(args.test_csv, args.output_dir / "test", args.shard_size, args.sampling_rate)

    if args.hf_repo:
        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN")
        api = HfApi(token=token)
        api.create_repo(repo_id=args.hf_repo, repo_type="dataset", private=args.private, exist_ok=True)
        logger.info("Uploading Lhotse Shar directory %s -> hf://datasets/%s", args.output_dir, args.hf_repo)
        api.upload_folder(
            folder_path=str(args.output_dir),
            repo_id=args.hf_repo,
            repo_type="dataset",
        )
        logger.info("Upload complete.")


if __name__ == "__main__":
    main()
