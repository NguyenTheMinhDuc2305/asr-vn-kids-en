#!/usr/bin/env python3
"""Run Phase B Data Pipeline (Steps 3.5 -> 6) on Colab GPU with MinIO Shard-by-Shard Auto-Resume.

Stages:
  - Step 3.5 (stitch):      Stitch over-fragmented adjacent VAD segments per doc_id into full utterances.
  - Step 4   (label):       2-Teacher Consensus Pseudo-Labeling (faster-whisper large-v3-turbo + Parakeet-TDT-0.6B-v2)
                            + English Language ID filter (en >= 0.75) + MinIO shard-level checkpoint resume.
  - Step 5   (mix_publish): Template capping on train + 20% commercial-friendly open English mixing
                            (Speechocean762 + LibriSpeech CC-BY 4.0) + valid/test Gold Review CSV export.
  - Step 6   (mix_publish): Package final training-ready Lhotse Shar & upload to PRIVATE Hugging Face dataset repo.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

from asr_vn_kids.config import MinioConfig
from asr_vn_kids.dataprep.dataset_mixer import (
    MixPublishConfig,
    build_labeled_shar_dataset,
    upload_labeled_shar_to_private_hf,
)
from asr_vn_kids.dataprep.pseudo_labeler import (
    ConsensusConfig,
    FasterWhisperTeacher,
    build_teacher2,
    label_split_shards,
)
from asr_vn_kids.dataprep.stitcher import StitchConfig, stitch_split_shar
from asr_vn_kids.storage.minio_store import MinioCheckpointStore

logger = logging.getLogger("dataprep_stage4_6")


def _configure_logging(log_file: Optional[Path]) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def _is_placeholder(val: str) -> bool:
    v = val.strip()
    return (not v) or v.startswith("YOUR_") or "your-domain.com" in v


def _build_minio_store_from_env() -> Optional[MinioCheckpointStore]:
    endpoint = os.getenv("MINIO_ENDPOINT", "").strip()
    access_key = os.getenv("MINIO_ACCESS_KEY", "").strip()
    secret_key = os.getenv("MINIO_SECRET_KEY", "").strip()
    bucket = (os.getenv("MINIO_BUCKET") or os.getenv("BUCKET_NAME") or "").strip()
    prefix = os.getenv("MINIO_PREFIX", "phase_b_v1_50h").strip()
    verify_ssl = os.getenv("MINIO_VERIFY_SSL", "true").strip().lower() not in {"0", "false", "no"}

    if any(_is_placeholder(x) for x in (endpoint, access_key, secret_key, bucket)):
        logger.warning("MinIO credentials not configured (placeholder/empty) — running without MinIO shard resume.")
        return None
    if not endpoint.startswith(("http://", "https://")):
        secure = os.getenv("MINIO_SECURE", "true").strip().lower() in {"1", "true", "yes"}
        endpoint = f"{'https' if secure else 'http'}://{endpoint}"

    cfg = MinioConfig(
        endpoint=endpoint,
        access_key=access_key,
        secret_key=secret_key,
        bucket=bucket,
        prefix=prefix,
        verify_ssl=verify_ssl,
    )
    return MinioCheckpointStore(cfg)


def _download_input_shar(repo_id: str, revision: str, local_dir: Path, token: str) -> Path:
    from huggingface_hub import snapshot_download

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    local_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading input Stage 1-3 Shar %s@%s -> %s", repo_id, revision, local_dir)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=str(local_dir),
        allow_patterns=["train/*", "valid/*", "test/*"],
        token=token,
    )
    return local_dir


def _upload_review_artifacts_to_minio(
    minio_store: Optional[MinioCheckpointStore],
    review_dir: Path,
    report_path: Path,
) -> None:
    if minio_store is None:
        return
    try:
        minio_store.ensure_bucket()
        if review_dir.exists():
            minio_store.upload_directory(review_dir, "gold_review_csv")
        if report_path.exists():
            key = minio_store._key("reports", report_path.name)
            minio_store.client.upload_file(str(report_path), minio_store.config.bucket, key)
            logger.info("Uploaded Phase B report & Gold Review CSVs to MinIO (%s)", key)
    except Exception as exc:
        logger.warning("Could not upload review artifacts to MinIO: %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase B (Steps 3.5 -> 6): Stitch, 2-Teacher Label, Mix & Publish")
    parser.add_argument(
        "--stages",
        type=str,
        default="all",
        choices=["all", "stitch", "label", "mix_publish"],
        help="Which stage(s) to execute",
    )
    parser.add_argument("--batch-id", type=str, default=os.getenv("BATCH_ID", "v1_50h"))
    parser.add_argument("--work-dir", type=Path, default=Path(os.getenv("WORK_DIR", "/content/work_phase_b")))

    # HF Input & Output
    parser.add_argument("--input-hf-repo", type=str, default=os.getenv("HF_INPUT_REPO", ""))
    parser.add_argument("--input-hf-revision", type=str, default=os.getenv("HF_INPUT_REVISION", "v1-50h-stage1-3"))
    parser.add_argument("--output-hf-repo", type=str, default=os.getenv("HF_OUTPUT_REPO", ""))
    parser.add_argument("--output-hf-tag", type=str, default=os.getenv("HF_OUTPUT_TAG", "v1-50h-labeled"))
    parser.add_argument("--skip-hf-upload", action="store_true")

    # Step 3.5 Stitching
    parser.add_argument("--stitch-max-gap", type=float, default=0.85)
    parser.add_argument("--stitch-max-sec", type=float, default=14.0)
    parser.add_argument("--shard-size", type=int, default=1000)

    # Step 4 Pseudo-Labeling
    parser.add_argument("--teacher1-model", type=str, default=os.getenv("TEACHER1_MODEL", "large-v3-turbo"))
    parser.add_argument("--teacher1-compute-type", type=str, default=os.getenv("TEACHER1_COMPUTE_TYPE", "auto"))
    parser.add_argument(
        "--teacher2-backend",
        type=str,
        default=os.getenv("TEACHER2_BACKEND", "onnx_parakeet"),
        choices=["onnx_parakeet", "nemo_parakeet", "hf_asr"],
    )
    parser.add_argument("--teacher2-model", type=str, default=os.getenv("TEACHER2_MODEL", ""))
    parser.add_argument("--teacher2-batch-size", type=int, default=16)
    parser.add_argument("--min-en-prob", type=float, default=0.75)
    parser.add_argument("--max-teacher-wer", type=float, default=0.12)
    parser.add_argument("--min-words", type=int, default=2)
    parser.add_argument("--min-wps", type=float, default=0.5)
    parser.add_argument("--max-wps", type=float, default=5.5)
    parser.add_argument(
        "--seed-labels-prefix",
        type=str,
        default=os.getenv("SEED_LABELS_PREFIX", ""),
        help="Optional comma-separated MinIO prefix(es) from prior batches (e.g. phase_b_v1_50h) to reuse cut_id labels",
    )

    # Step 5-6 Capping, Open Mixing & Gold Overrides
    parser.add_argument("--max-template-count", type=int, default=80)
    parser.add_argument("--open-mix-ratio", type=float, default=0.20)
    parser.add_argument("--valid-gold-csv", type=Path, default=None)
    parser.add_argument("--test-gold-csv", type=Path, default=None)
    parser.add_argument("--casing", type=str, default="upper", choices=["upper", "lower"])

    args = parser.parse_args()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    _configure_logging(work_dir / f"phase_b_{args.batch_id}.log")

    hf_token = os.getenv("HF_TOKEN", "").strip()
    if _is_placeholder(hf_token):
        raise RuntimeError("Please set a real HF_TOKEN (placeholder detected).")

    raw_shar_dir = work_dir / "stage1_3_raw"
    stitched_dir = work_dir / "stage3_5_stitched"
    labels_dir = work_dir / "stage4_labels"
    labeled_shar_dir = work_dir / "stage6_labeled_shar"
    review_csv_dir = work_dir / "gold_review_csv"
    report_path = work_dir / f"phase_b_report_{args.batch_id}.json"

    minio_store = _build_minio_store_from_env()
    report: dict[str, Any] = {
        "batch_id": args.batch_id,
        "input_hf_repo": args.input_hf_repo,
        "input_hf_revision": args.input_hf_revision,
        "output_hf_repo": args.output_hf_repo,
        "output_hf_tag": args.output_hf_tag,
    }
    if report_path.exists():
        try:
            report.update(json.loads(report_path.read_text(encoding="utf-8")))
        except Exception:
            pass

    # --- STEP 3.5: Download Stage 1-3 Shar & Stitch ---
    if args.stages in ("all", "stitch"):
        if _is_placeholder(args.input_hf_repo):
            raise RuntimeError("Please set --input-hf-repo / HF_INPUT_REPO.")
        _download_input_shar(args.input_hf_repo, args.input_hf_revision, raw_shar_dir, hf_token)

        stitch_cfg = StitchConfig(
            max_gap_sec=args.stitch_max_gap,
            max_stitched_sec=args.stitch_max_sec,
            shard_size=args.shard_size,
        )
        stitch_stats: dict[str, Any] = {}
        for split in ("valid", "test", "train"):
            in_split = raw_shar_dir / split
            if in_split.exists():
                stitch_stats[split] = stitch_split_shar(in_split, stitched_dir / split, stitch_cfg)
        report["step3_5_stitch"] = stitch_stats
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- STEP 4: 2-Teacher Consensus Pseudo-Labeling (GPU + MinIO Shard Resume) ---
    if args.stages in ("all", "label"):
        consensus_cfg = ConsensusConfig(
            min_en_prob=args.min_en_prob,
            max_teacher_wer=args.max_teacher_wer,
            min_words=args.min_words,
            min_wps=args.min_wps,
            max_wps=args.max_wps,
            casing=args.casing,
            teacher2_batch_size=args.teacher2_batch_size,
        )
        teacher1 = FasterWhisperTeacher(
            model_id=args.teacher1_model,
            compute_type=args.teacher1_compute_type,
        )
        teacher2 = build_teacher2(
            backend=args.teacher2_backend,
            model_name=args.teacher2_model or None,
        )

        seed_prefixes = [p.strip() for p in args.seed_labels_prefix.split(",") if p.strip()]
        label_stats: dict[str, Any] = {}
        for split in ("valid", "test", "train"):
            in_split = stitched_dir / split
            if not in_split.exists():
                logger.warning("Stitched split %s not found at %s; skipping.", split, in_split)
                continue
            label_stats[split] = label_split_shards(
                split=split,
                stitched_split_dir=in_split,
                labels_out_dir=labels_dir,
                teacher1=teacher1,
                teacher2=teacher2,
                cfg=consensus_cfg,
                minio_store=minio_store,
                run_teacher2_on_all=(split in ("valid", "test")),
                seed_labels_prefixes=seed_prefixes,
            )
        report["step4_consensus_labeling"] = label_stats
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- STEPS 5 & 6: Template Cap + Open EN Mix + Gold CSV + Publish Private HF Shar ---
    if args.stages in ("all", "mix_publish"):
        mix_cfg = MixPublishConfig(
            max_template_count=args.max_template_count,
            open_mix_ratio=args.open_mix_ratio,
            shard_size=args.shard_size,
            casing=args.casing,
        )
        gold_overrides: dict[str, Path] = {}
        if args.valid_gold_csv:
            gold_overrides["valid"] = args.valid_gold_csv
        if args.test_gold_csv:
            gold_overrides["test"] = args.test_gold_csv

        mix_summary = build_labeled_shar_dataset(
            stitched_dir=stitched_dir,
            labels_dir=labels_dir,
            output_shar_dir=labeled_shar_dir,
            review_csv_dir=review_csv_dir,
            cfg=mix_cfg,
            gold_csv_overrides=gold_overrides,
            hf_token=hf_token,
        )
        report["step5_6_mix_and_shar"] = mix_summary
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        _upload_review_artifacts_to_minio(minio_store, review_csv_dir, report_path)

        if not args.skip_hf_upload:
            if _is_placeholder(args.output_hf_repo):
                raise RuntimeError("Please set --output-hf-repo / HF_OUTPUT_REPO to publish private labeled Shar.")
            hf_url = upload_labeled_shar_to_private_hf(
                shar_dir=labeled_shar_dir,
                repo_id=args.output_hf_repo,
                report=report,
                batch_id=args.batch_id,
                create_tag=args.output_hf_tag or None,
                token=hf_token,
                replace_splits=True,
            )
            report["output_hf_url"] = hf_url
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            logger.info("Phase B completed! Private labeled dataset: %s (tag=%s)", hf_url, args.output_hf_tag)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
