from __future__ import annotations

import gzip
import io
import json
import logging
import os
import tarfile
from pathlib import Path
from typing import Any, Optional

from asr_vn_kids.dataprep.registry import DataRegistry

logger = logging.getLogger(__name__)


def package_segments_to_shar_shards(
    registry: DataRegistry,
    *,
    batch_id: str,
    audio_root: Path,
    shar_out_dir: Path,
    shard_size: int = 1000,
    sampling_rate: int = 16000,
    hf_repo: Optional[str] = None,
    hf_tag: Optional[str] = None,
) -> dict[str, Any]:
    """Pack Stage 1-3 clean FLAC segments into Lhotse-Shar-compatible shards per split.

    Produces per split (train/valid/test):
      - cuts.<XXXXXX>.jsonl.gz     (valid Lhotse MonoCut JSONL with custom metadata; ready for Stage 4 labels)
      - recording.<XXXXXX>.tar     (clean 16kHz mono FLAC audio files)
    Continues shard numbering from registry.batches so previous batches never need re-packing.
    """
    shar_out_dir.mkdir(parents=True, exist_ok=True)
    export_summary: dict[str, Any] = {}

    for split in ("train", "valid", "test"):
        segs = registry.fetch_unpacked_segments(batch_id=batch_id, split=split)
        if not segs:
            continue

        split_dir = shar_out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        start_idx = registry.next_shard_index(split)
        cur_idx = start_idx
        total_sec_split = 0.0
        total_segs_split = 0

        for offset in range(0, len(segs), shard_size):
            chunk = segs[offset : offset + shard_size]
            cuts_path = split_dir / f"cuts.{cur_idx:06d}.jsonl.gz"
            rec_tar_path = split_dir / f"recording.{cur_idx:06d}.tar"

            packaged_ids: list[str] = []
            with gzip.open(cuts_path, "wt", encoding="utf-8") as cuts_f, tarfile.open(
                rec_tar_path, "w"
            ) as tar_f:
                for seg in chunk:
                    audio_path = audio_root / seg["audio_relpath"]
                    if not audio_path.exists():
                        logger.warning("Missing FLAC file for segment %s: %s", seg["segment_id"], audio_path)
                        continue
                    arcname = f"{seg['segment_id']}.flac"
                    tar_f.add(str(audio_path), arcname=arcname)

                    dur = float(seg["duration_sec"])
                    num_samples = int(round(dur * sampling_rate))
                    cut_obj = {
                        "id": seg["segment_id"],
                        "start": 0.0,
                        "duration": round(dur, 4),
                        "channel": 0,
                        "type": "MonoCut",
                        "supervisions": [],
                        "recording": {
                            "id": seg["segment_id"],
                            "sources": [
                                {
                                    "type": "shar",
                                    "channels": [0],
                                    "source": "",
                                }
                            ],
                            "sampling_rate": sampling_rate,
                            "num_samples": num_samples,
                            "duration": round(dur, 4),
                            "channel_ids": [0],
                        },
                        "custom": {
                            "doc_id": seg["doc_id"],
                            "collection": seg["collection"],
                            "speaker_hash": seg["speaker_hash"],
                            "grade": seg["grade"],
                            "topic_name": seg["topic_name"],
                            "pronunciation_score": seg["pronunciation_score"],
                            "batch_id": seg["batch_id"],
                            "source_start_sec": seg["start_sec"],
                            "source_end_sec": seg["end_sec"],
                            "mean_db": seg["mean_db"],
                            "peak_db": seg["peak_db"],
                            "snr_db": seg["snr_db"],
                            "speech_ratio": seg["speech_ratio"],
                            "stage": "stage1_3_clean_unlabeled",
                        },
                    }
                    cuts_f.write(json.dumps(cut_obj, ensure_ascii=False) + "\n")
                    rec_bytes = (json.dumps(cut_obj["recording"], ensure_ascii=False) + "\n").encode("utf-8")
                    meta_info = tarfile.TarInfo(name=f"{seg['segment_id']}.json")
                    meta_info.size = len(rec_bytes)
                    tar_f.addfile(meta_info, io.BytesIO(rec_bytes))
                    packaged_ids.append(seg["segment_id"])
                    total_sec_split += dur
                    total_segs_split += 1

            registry.mark_segments_packaged(packaged_ids, shard_idx=cur_idx)
            logger.info(
                "Packed %s shard %06d: %d segments (%.2f MB tar)",
                split,
                cur_idx,
                len(packaged_ids),
                rec_tar_path.stat().st_size / (1024 * 1024),
            )
            cur_idx += 1

        end_idx = cur_idx - 1
        hours_split = round(total_sec_split / 3600.0, 4)
        registry.record_batch_export(
            batch_id=batch_id,
            split=split,
            shard_start_idx=start_idx,
            shard_end_idx=end_idx,
            num_segments=total_segs_split,
            total_hours=hours_split,
            hf_repo=hf_repo,
            hf_tag=hf_tag,
        )
        export_summary[split] = {
            "shard_start_idx": start_idx,
            "shard_end_idx": end_idx,
            "num_segments": total_segs_split,
            "hours": hours_split,
        }

    return export_summary


def upload_shar_to_private_hf(
    shar_dir: Path,
    *,
    repo_id: str,
    audit_report: dict[str, Any],
    batch_id: str,
    token: Optional[str] = None,
    create_tag: Optional[str] = None,
) -> str:
    """Create (if needed) a PRIVATE Hugging Face dataset repository and upload Lhotse Shar shards."""
    from huggingface_hub import HfApi

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    hf_token = token or os.getenv("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN is required to upload dataset to Hugging Face Hub.")

    api = HfApi(token=hf_token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=True,
        exist_ok=True,
    )

    # Verify the repo is strictly private before uploading any student audio!
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    if not info.private:
        raise RuntimeError(
            f"Refusing to upload student audio to non-private Hugging Face dataset repo '{repo_id}'!"
        )

    # Write audit report & dataset card
    (shar_dir / f"audit_report_{batch_id}.json").write_text(
        json.dumps(audit_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    readme = shar_dir / "README.md"
    if not readme.exists():
        readme.write_text(
            (
                "---\n"
                "language:\n"
                "- en\n"
                "task_categories:\n"
                "- automatic-speech-recognition\n"
                "tags:\n"
                "- lhotse-shar\n"
                "- zipformer\n"
                "- vietnamese-children-english\n"
                "---\n\n"
                f"# {repo_id}\n\n"
                "Private Lhotse Shar dataset for Vietnamese children's English ASR (Stage 1-3 cleaned 16kHz mono FLAC segments).\n\n"
                "## Structure\n"
                "- `train/cuts.*.jsonl.gz` + `train/recording.*.tar`\n"
                "- `valid/cuts.*.jsonl.gz` + `valid/recording.*.tar`\n"
                "- `test/cuts.*.jsonl.gz` + `test/recording.*.tar`\n"
                "- `audit_report_*.json`: extraction, VAD, and filtering statistics per batch.\n"
            ),
            encoding="utf-8",
        )

    logger.info("Uploading private Lhotse Shar shards from %s -> hf://datasets/%s", shar_dir, repo_id)
    api.upload_folder(
        folder_path=str(shar_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Add Stage 1-3 clean Lhotse Shar batch {batch_id}",
    )

    if create_tag:
        api.create_tag(
            repo_id=repo_id,
            repo_type="dataset",
            tag=create_tag,
            exist_ok=True,
        )
        logger.info("Tagged HF dataset %s with %s", repo_id, create_tag)

    return f"https://huggingface.co/datasets/{repo_id}"
