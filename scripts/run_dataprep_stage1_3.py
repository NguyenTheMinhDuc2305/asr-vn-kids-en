#!/usr/bin/env python3
"""Run Stage 1-3 Production Data Prep in crash-safe waves and upload Private Lhotse Shar to Hugging Face.

Key production guarantees for 50h+ runs:
  - Processes in waves (e.g. 250 docs / wave): extracts -> VAD -> packs Lhotse Shar shards
    -> uploads ONLY new shards to PRIVATE Hugging Face repo -> deletes local raw FLACs & tar staging
    so disk usage stays under ~1 GB even for 500 hours of audio.
  - Tracks every seen MongoDB doc_id and shard index in registry.sqlite (local + optional MinIO sync),
    so stopping and restarting at any point resumes with zero duplicates and zero lost progress.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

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

logger = logging.getLogger("dataprep_stage1_3")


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


def _cleanup_packaged_flacs(audio_root: Path, registry: DataRegistry, batch_id: str) -> int:
    """Remove local FLAC files whose segments have already been packed into Shar tarballs & uploaded."""
    with registry._lock:
        rows = registry._conn.execute(
            "SELECT audio_relpath FROM segments WHERE batch_id = ? AND status = 'packaged'",
            (batch_id,),
        ).fetchall()
    removed = 0
    for r in rows:
        p = audio_root / r["audio_relpath"]
        if p.exists():
            p.unlink(missing_ok=True)
            removed += 1
    return removed


def _sync_registry_to_minio(minio_store: Optional[MinioCheckpointStore], registry: DataRegistry, work_dir: Path) -> None:
    if minio_store is None:
        return
    try:
        snap = registry.snapshot_copy(work_dir / "registry_snapshot.sqlite")
        minio_store.ensure_bucket()
        minio_store.client.upload_file(str(snap), minio_store.config.bucket, "data_registry/registry.sqlite")
        snap.unlink(missing_ok=True)
        logger.info("Synced registry.sqlite snapshot to MinIO.")
    except Exception as exc:
        logger.warning("Failed to sync registry.sqlite to MinIO (continuing locally): %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1-3 Data Prep -> Private Hugging Face Lhotse Shar")
    parser.add_argument("--batch-id", type=str, default="v1_50h")
    parser.add_argument("--target-hours", type=float, default=50.0, help="Stop once clean audio reaches this many hours")
    parser.add_argument("--wave-docs", type=int, default=250, help="Docs per wave before packing & uploading to HF")
    parser.add_argument("--max-docs", type=int, default=15000, help="Upper cap on total MongoDB docs scanned in this run")
    parser.add_argument(
        "--max-docs-per-speaker",
        type=int,
        default=2,
        help="Max docs per speaker in this batch (set 0 for unlimited)",
    )
    parser.add_argument("--min-score", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--work-dir", type=Path, default=Path("data_prep"))
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--mongo-uri", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=None, help="Private HF dataset repo (default: <user>/vn-kids-en-asr-shar)")
    parser.add_argument("--hf-tag", type=str, default=None, help="Optional HF dataset Git tag created when target is reached")
    parser.add_argument("--skip-hf-upload", action="store_true")
    parser.add_argument("--keep-local-flacs", action="store_true", help="Do not delete local FLACs after HF upload")
    parser.add_argument("--sync-minio", action="store_true", help="Pull/push registry.sqlite to MinIO")
    parser.add_argument("--log-file", type=Path, default=None)
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    log_file = args.log_file or (work_dir / f"run_{args.batch_id}.log")
    _configure_logging(log_file)
    _load_env_files(args.env_file)

    audio_root = work_dir / "clean_audio"
    registry_path = work_dir / "registry.sqlite"
    work_dir.mkdir(parents=True, exist_ok=True)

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
    hf_repo = None if args.skip_hf_upload else _resolve_hf_repo_id(args.hf_repo)
    mongo_uri = resolve_mongodb_uri(args.mongo_uri)

    target_sec = args.target_hours * 3600.0
    max_spk = None if args.max_docs_per_speaker <= 0 else args.max_docs_per_speaker
    start_wall = time.monotonic()
    total_scanned = 0
    wave_num = 0
    hf_url: Optional[str] = None

    logger.info(
        "Starting Stage 1-3 Production Run | batch=%s | target=%.2fh | wave_docs=%d | workers=%d | hf_repo=%s | thresholds=(mean>=%.1fdB, snr>=%.1fdB)",
        args.batch_id,
        args.target_hours,
        args.wave_docs,
        args.workers,
        hf_repo,
        thresholds.min_mean_db,
        thresholds.min_snr_db,
    )

    try:
        while total_scanned < args.max_docs:
            accumulated_sec = registry.total_clean_seconds(args.batch_id)
            if accumulated_sec >= target_sec:
                logger.info(
                    "Target reached: %.2f / %.2f hours clean audio!",
                    accumulated_sec / 3600.0,
                    args.target_hours,
                )
                break

            wave_num += 1
            remaining_docs = min(args.wave_docs, args.max_docs - total_scanned)
            seen_ids = registry.seen_doc_ids()
            spk_counts = registry.speaker_counts_in_batch(args.batch_id)

            candidates = sample_edupia_candidates(
                mongo_uri,
                seen_doc_ids=seen_ids,
                speaker_counts=spk_counts,
                max_docs_per_speaker_per_batch=max_spk,
                min_pronunciation_score=args.min_score,
                max_candidates=remaining_docs,
            )
            if not candidates:
                logger.warning("No more unseen candidate documents available in MongoDB; stopping.")
                break

            logger.info(
                "=== Wave %d: processing %d docs (accumulated=%.2fh / %.2fh) ===",
                wave_num,
                len(candidates),
                accumulated_sec / 3600.0,
                args.target_hours,
            )

            stop_event = threading.Event()
            acc_lock = threading.Lock()
            wave_processed = 0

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
                        wave_processed += 1
                        total_scanned += 1
                        accumulated_sec += res.kept_speech_sec
                        if wave_processed % 20 == 0 or accumulated_sec >= target_sec:
                            elapsed_h = max((time.monotonic() - start_wall) / 3600.0, 1e-6)
                            rate_h_per_h = (accumulated_sec / 3600.0) / elapsed_h
                            eta_h = max(0.0, (args.target_hours - accumulated_sec / 3600.0) / max(rate_h_per_h, 1e-4))
                            logger.info(
                                "Wave %d [%d/%d] | total_clean=%.3fh / %.2fh | rate=%.2f clean-h/h | ETA=%.1fh | last=%s(%s)",
                                wave_num,
                                wave_processed,
                                len(candidates),
                                accumulated_sec / 3600.0,
                                args.target_hours,
                                rate_h_per_h,
                                eta_h,
                                cand.doc_id[:8],
                                res.status,
                            )
                        if accumulated_sec >= target_sec:
                            stop_event.set()

            # End of wave: pack new segments -> upload ONLY this wave's shards to PRIVATE HF -> free disk!
            wave_shar_dir = work_dir / "shar_staging" / f"{args.batch_id}_wave_{wave_num:04d}"
            shar_summary = package_segments_to_shar_shards(
                registry,
                batch_id=args.batch_id,
                audio_root=audio_root,
                shar_out_dir=wave_shar_dir,
                shard_size=args.shard_size,
                hf_repo=hf_repo,
                hf_tag=None,
            )

            audit_report = {
                "wave": wave_num,
                "batch_summary": registry.summary_stats(args.batch_id),
                "cumulative_summary": registry.summary_stats(None),
                "last_wave_shar_export": shar_summary,
            }
            (work_dir / f"audit_report_{args.batch_id}.json").write_text(
                json.dumps(audit_report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            if not args.skip_hf_upload and hf_repo and shar_summary:
                reached = registry.total_clean_seconds(args.batch_id) >= target_sec
                for attempt in range(1, 6):
                    try:
                        hf_url = upload_shar_to_private_hf(
                            wave_shar_dir,
                            repo_id=hf_repo,
                            audit_report=audit_report,
                            batch_id=args.batch_id,
                            create_tag=args.hf_tag if reached else None,
                        )
                        break
                    except Exception as exc:
                        if attempt >= 5:
                            raise
                        wait_s = min(60, 10 * attempt)
                        logger.warning(
                            "HF upload attempt %d/5 failed (%s); retrying in %ds...",
                            attempt,
                            exc,
                            wait_s,
                        )
                        time.sleep(wait_s)
                logger.info(
                    "Wave %d uploaded to private HF (%s) | cumulative_clean=%.3fh",
                    wave_num,
                    hf_url,
                    audit_report["batch_summary"]["total_clean_hours"],
                )
                # Free local staging tarballs + individual FLACs already uploaded safely to HF
                shutil.rmtree(wave_shar_dir, ignore_errors=True)
                if not args.keep_local_flacs:
                    removed = _cleanup_packaged_flacs(audio_root, registry, args.batch_id)
                    logger.info("Cleaned up %d uploaded local FLAC files to save disk space.", removed)

            _sync_registry_to_minio(minio_store, registry, work_dir)

        # If target reached or loop finished and tag wasn't applied yet, apply tag now
        if not args.skip_hf_upload and hf_repo and args.hf_tag:
            from huggingface_hub import HfApi

            HfApi(token=os.environ["HF_TOKEN"]).create_tag(
                repo_id=hf_repo,
                repo_type="dataset",
                tag=args.hf_tag,
                exist_ok=True,
            )
            logger.info("Applied final HF dataset tag: %s", args.hf_tag)

        final_report = {
            "hf_dataset_url": hf_url or (f"https://huggingface.co/datasets/{hf_repo}" if hf_repo else None),
            "batch_summary": registry.summary_stats(args.batch_id),
            "cumulative_summary": registry.summary_stats(None),
        }
        (work_dir / f"audit_report_{args.batch_id}.json").write_text(
            json.dumps(final_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps(final_report, indent=2, ensure_ascii=False))
    finally:
        _sync_registry_to_minio(minio_store, registry, work_dir)
        registry.close()


if __name__ == "__main__":
    main()
