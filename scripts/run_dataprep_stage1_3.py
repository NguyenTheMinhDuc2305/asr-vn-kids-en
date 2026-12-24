#!/usr/bin/env python3
"""Run Stage 1-3 Data Preparation Pipeline and upload Private Lhotse Shar dataset to Hugging Face.

Pipeline:
  1. Load .env (HF_TOKEN, optional MinIO credentials) and local/MinIO registry.sqlite.
  2. Stratified sampling from MongoDB edupia_ai (excluding already-processed doc_ids).
  3. Parallel download -> ffmpeg 16kHz mono extraction -> Silero VAD -> SNR/volume filtering -> FLAC.
  4. Pack clean segments into incremental Lhotse Shar shards (cuts.*.jsonl.gz + recording.*.tar).
  5. Upload to a PRIVATE Hugging Face dataset repository & sync registry.sqlite to MinIO (optional).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from asr_vn_kids.config import MinioConfig
from asr_vn_kids.dataprep.audio_cleaner import (
    CleaningThresholds,
    download_and_clean_document,
    ensure_silero_vad_model,
)
from asr_vn_kids.dataprep.hf_uploader import (
    package_segments_to_shar_shards,
    upload_shar_to_private_hf,
)
from asr_vn_kids.dataprep.mongo_sampler import (
    CandidateDocument,
    resolve_mongodb_uri,
    sample_edupia_candidates,
)
from asr_vn_kids.dataprep.registry import DataRegistry
from asr_vn_kids.storage.minio_store import MinioCheckpointStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("dataprep_stage1_3")


def _load_env_files(explicit_env: Optional[Path]) -> None:
    candidates = []
    if explicit_env:
        candidates.append(explicit_env)
    candidates.extend([
        Path.cwd() / ".env",
        Path.cwd().parent / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ])
    for path in candidates:
        if path.exists():
            load_dotenv(path, override=False)
            logger.info("Loaded environment variables from %s", path)
            break


def _build_minio_store_from_env() -> Optional[MinioCheckpointStore]:
    endpoint = os.getenv("MINIO_ENDPOINT", "").strip()
    access_key = os.getenv("MINIO_ACCESS_KEY", "").strip()
    secret_key = os.getenv("MINIO_SECRET_KEY", "").strip()
    bucket = os.getenv("MINIO_BUCKET") or os.getenv("BUCKET_NAME") or ""
    if not (endpoint and access_key and secret_key and bucket):
        return None
    if not endpoint.startswith(("http://", "https://")):
        secure = os.getenv("MINIO_SECURE", "true").strip().lower() in {"1", "true", "yes"}
        scheme = "https" if secure else "http"
        endpoint = f"{scheme}://{endpoint}"
    cfg = MinioConfig(
        endpoint=endpoint,
        access_key=access_key,
        secret_key=secret_key,
        bucket=bucket.strip(),
        prefix="data_registry",
    )
    return MinioCheckpointStore(cfg)


def _resolve_hf_repo_id(explicit_repo: Optional[str]) -> str:
    if explicit_repo:
        return explicit_repo
    from huggingface_hub import HfApi

    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing from environment / .env.")
    user = HfApi(token=token).whoami().get("name")
    if not user:
        raise RuntimeError("Could not resolve Hugging Face username from HF_TOKEN.")
    return f"{user}/vn-kids-en-asr-shar"


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1-3 Data Prep -> Private Hugging Face Lhotse Shar")
    parser.add_argument("--batch-id", type=str, default="v1_stage1_3")
    parser.add_argument("--target-hours", type=float, default=1.0, help="Stop once clean audio reaches this many hours")
    parser.add_argument("--max-docs", type=int, default=200, help="Maximum MongoDB docs to sample in this run")
    parser.add_argument(
        "--max-docs-per-speaker",
        type=int,
        default=2,
        help="Max docs per speaker in this batch (set 0 for unlimited)",
    )
    parser.add_argument("--min-score", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--work-dir", type=Path, default=Path("data_prep"))
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--mongo-uri", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=None, help="Private HF dataset repo (default: <user>/vn-kids-en-asr-shar)")
    parser.add_argument("--hf-tag", type=str, default=None, help="Optional HF dataset Git tag after upload")
    parser.add_argument("--skip-hf-upload", action="store_true")
    parser.add_argument("--sync-minio", action="store_true", help="Pull/push registry.sqlite to MinIO")
    args = parser.parse_args()

    _load_env_files(args.env_file)
    work_dir = args.work_dir.resolve()
    audio_root = work_dir / "clean_audio"
    shar_dir = work_dir / "shar_staging" / args.batch_id
    registry_path = work_dir / "registry.sqlite"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Optional MinIO sync of registry.sqlite before starting
    minio_store = _build_minio_store_from_env() if args.sync_minio else None
    if minio_store is not None and not registry_path.exists():
        try:
            minio_store.download_checkpoint("data_registry/registry.sqlite", registry_path)
            logger.info("Restored registry.sqlite from MinIO.")
        except Exception as exc:
            logger.info("No existing registry.sqlite on MinIO (starting fresh): %s", exc)

    registry = DataRegistry(registry_path)
    vad_model_path = ensure_silero_vad_model()
    thresholds = CleaningThresholds()

    existing_batch_sec = registry.total_clean_seconds(args.batch_id)
    target_sec = args.target_hours * 3600.0
    logger.info(
        "Batch=%s | existing_clean=%.2f min | target=%.2f min (%.2f h)",
        args.batch_id,
        existing_batch_sec / 60.0,
        target_sec / 60.0,
        args.target_hours,
    )

    if existing_batch_sec < target_sec:
        mongo_uri = resolve_mongodb_uri(args.mongo_uri)
        seen_ids = registry.seen_doc_ids()
        spk_counts = registry.speaker_counts_in_batch(args.batch_id)
        max_spk = None if args.max_docs_per_speaker <= 0 else args.max_docs_per_speaker

        candidates = sample_edupia_candidates(
            mongo_uri,
            seen_doc_ids=seen_ids,
            speaker_counts=spk_counts,
            max_docs_per_speaker_per_batch=max_spk,
            min_pronunciation_score=args.min_score,
            max_candidates=args.max_docs,
        )

        stop_event = threading.Event()
        acc_lock = threading.Lock()
        accumulated_sec = existing_batch_sec
        processed_docs = 0

        def _worker(cand: CandidateDocument):
            if stop_event.is_set():
                return cand, None
            res = download_and_clean_document(
                url=cand.media_url,
                doc_id=cand.doc_id,
                collection=cand.collection,
                split=cand.split,
                audio_out_root=audio_root,
                vad_model_path=vad_model_path,
                thresholds=thresholds,
            )
            return cand, res

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_worker, c) for c in candidates]
            for fut in as_completed(futures):
                cand, res = fut.result()
                if res is None:
                    continue

                registry.upsert_document(
                    {
                        "doc_id": cand.doc_id,
                        "collection": cand.collection,
                        "speaker_hash": cand.speaker_hash,
                        "split": cand.split,
                        "grade": cand.grade,
                        "topic_name": cand.topic_name,
                        "pronunciation_score": cand.pronunciation_score,
                        "media_url": cand.media_url,
                        "raw_duration_sec": res.raw_duration_sec or cand.raw_duration_sec,
                        "batch_id": args.batch_id,
                        "status": res.status,
                        "error_detail": res.error_detail,
                        "mean_db": res.mean_db,
                        "peak_db": res.peak_db,
                        "clip_ratio": res.clip_ratio,
                        "kept_speech_sec": res.kept_speech_sec,
                        "num_segments": len(res.segments),
                    }
                )
                if res.segments:
                    registry.insert_segments(
                        [
                            {
                                "segment_id": s.segment_id,
                                "doc_id": cand.doc_id,
                                "collection": cand.collection,
                                "speaker_hash": cand.speaker_hash,
                                "split": cand.split,
                                "grade": cand.grade,
                                "topic_name": cand.topic_name,
                                "pronunciation_score": cand.pronunciation_score,
                                "batch_id": args.batch_id,
                                "start_sec": s.start_sec,
                                "end_sec": s.end_sec,
                                "duration_sec": s.duration_sec,
                                "audio_relpath": s.audio_relpath,
                                "mean_db": s.mean_db,
                                "peak_db": s.peak_db,
                                "snr_db": s.snr_db,
                                "speech_ratio": s.speech_ratio,
                            }
                            for s in res.segments
                        ]
                    )

                with acc_lock:
                    processed_docs += 1
                    accumulated_sec += res.kept_speech_sec
                    if processed_docs % 10 == 0 or accumulated_sec >= target_sec:
                        logger.info(
                            "Progress: %d/%d docs | clean_audio=%.2f min / %.2f min (last=%s status=%s segs=%d)",
                            processed_docs,
                            len(candidates),
                            accumulated_sec / 60.0,
                            target_sec / 60.0,
                            cand.doc_id[:8],
                            res.status,
                            len(res.segments),
                        )
                    if accumulated_sec >= target_sec:
                        stop_event.set()

    # Package clean segments into Lhotse Shar shards
    hf_repo = None if args.skip_hf_upload else _resolve_hf_repo_id(args.hf_repo)
    shar_summary = package_segments_to_shar_shards(
        registry,
        batch_id=args.batch_id,
        audio_root=audio_root,
        shar_out_dir=shar_dir,
        shard_size=args.shard_size,
        hf_repo=hf_repo,
        hf_tag=args.hf_tag,
    )

    audit_report = {
        "batch_summary": registry.summary_stats(args.batch_id),
        "cumulative_summary": registry.summary_stats(None),
        "shar_export": shar_summary,
    }
    report_path = work_dir / f"audit_report_{args.batch_id}.json"
    report_path.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Upload to PRIVATE Hugging Face Dataset
    hf_url = None
    if not args.skip_hf_upload and hf_repo and shar_summary:
        hf_url = upload_shar_to_private_hf(
            shar_dir,
            repo_id=hf_repo,
            audit_report=audit_report,
            batch_id=args.batch_id,
            create_tag=args.hf_tag,
        )
        logger.info("Uploaded private Hugging Face dataset: %s", hf_url)

    # Optional MinIO sync of registry.sqlite after finishing
    if minio_store is not None:
        snap = registry.snapshot_copy(work_dir / "registry_snapshot.sqlite")
        minio_store.ensure_bucket()
        minio_store.client.upload_file(str(snap), minio_store.config.bucket, "data_registry/registry.sqlite")
        snap.unlink(missing_ok=True)
        logger.info("Synced registry.sqlite snapshot to MinIO.")

    registry.close()
    print(json.dumps({"hf_dataset_url": hf_url, "audit_report": audit_report}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
