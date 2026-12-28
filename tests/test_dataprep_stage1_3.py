import gzip
import json
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

from asr_vn_kids.dataprep.audio_cleaner import (
    CleaningThresholds,
    compute_signal_stats,
    estimate_segment_snr_db,
    merge_and_bound_intervals,
)
from asr_vn_kids.dataprep.hf_uploader import package_segments_to_shar_shards
from asr_vn_kids.dataprep.registry import DataRegistry, deterministic_split, hash_speaker


def test_deterministic_split_is_invariant_and_balanced():
    s1 = deterministic_split("student_abc_123")
    assert s1 == deterministic_split("student_abc_123")
    assert hash_speaker("student_abc_123") == hash_speaker("student_abc_123")
    assert len(hash_speaker("student_abc_123")) == 16

    counts = {"train": 0, "valid": 0, "test": 0}
    for i in range(5000):
        counts[deterministic_split(f"user_{i}")] += 1
    assert counts["test"] > 50 and counts["valid"] > 50 and counts["train"] > 4500


def test_signal_stats_and_merge_intervals():
    sr = 16000
    t = np.linspace(0, 2.0, 2 * sr, dtype=np.float32)
    sine = 0.2 * np.sin(2 * np.pi * 440 * t)
    mean_db, peak_db, clip = compute_signal_stats(sine)
    assert -20.0 < mean_db < -12.0
    assert -15.0 < peak_db < -13.0
    assert clip == 0.0

    # Quiet noise + loud speech -> high SNR
    noise = 0.002 * np.random.default_rng(0).standard_normal(2 * sr).astype(np.float32)
    mixed = np.concatenate([noise[: sr // 2], sine[:sr] + noise[:sr], noise[: sr // 2]])
    assert estimate_segment_snr_db(mixed) > 20.0

    thresh = CleaningThresholds(segment_min_sec=1.5, segment_max_sec=15.0, merge_gap_sec=0.6, segment_pad_sec=0.1)
    merged = merge_and_bound_intervals([(1.0, 2.0), (2.4, 3.5), (6.0, 6.5)], total_duration=10.0, thresholds=thresh)
    assert len(merged) == 1
    assert merged[0][0] == 0.9
    assert merged[0][1] == 3.6


def test_registry_and_incremental_shar_packaging(tmp_path: Path):
    reg = DataRegistry(tmp_path / "registry.sqlite")
    audio_root = tmp_path / "clean_audio"
    (audio_root / "train").mkdir(parents=True)

    # Create 2 fake clean FLAC segments
    sr = 16000
    wav = 0.1 * np.sin(2 * np.pi * 300 * np.linspace(0, 2.0, 2 * sr, dtype=np.float32))
    sf.write(str(audio_root / "train" / "doc1_000.flac"), wav, sr, format="FLAC", subtype="PCM_16")
    sf.write(str(audio_root / "train" / "doc2_000.flac"), wav, sr, format="FLAC", subtype="PCM_16")

    for doc_id, batch in (("doc1", "v1"), ("doc2", "v2")):
        reg.upsert_document(
            {
                "doc_id": doc_id,
                "collection": "speaking_score_evaluation",
                "speaker_hash": hash_speaker(doc_id),
                "split": "train",
                "grade": "GRADE_4",
                "topic_name": "My school",
                "pronunciation_score": 7.0,
                "media_url": f"https://static-exam-speak.edupia.vn/{doc_id}.mp4",
                "raw_duration_sec": 30.0,
                "batch_id": batch,
                "status": "extracted",
                "kept_speech_sec": 2.0,
                "num_segments": 1,
            }
        )
        reg.insert_segments(
            [
                {
                    "segment_id": f"{doc_id}_000",
                    "doc_id": doc_id,
                    "collection": "speaking_score_evaluation",
                    "speaker_hash": hash_speaker(doc_id),
                    "split": "train",
                    "grade": "GRADE_4",
                    "topic_name": "My school",
                    "pronunciation_score": 7.0,
                    "batch_id": batch,
                    "start_sec": 0.0,
                    "end_sec": 2.0,
                    "duration_sec": 2.0,
                    "audio_relpath": f"train/{doc_id}_000.flac",
                    "mean_db": -20.0,
                    "peak_db": -10.0,
                    "snr_db": 25.0,
                    "speech_ratio": 0.9,
                }
            ]
        )

    assert reg.seen_doc_ids() == {"doc1", "doc2"}

    # Batch v1 -> shard 000000
    s1 = package_segments_to_shar_shards(
        reg, batch_id="v1", audio_root=audio_root, shar_out_dir=tmp_path / "shar_v1", shard_size=10
    )
    assert s1["train"]["shard_start_idx"] == 0
    assert s1["train"]["shard_end_idx"] == 0

    # Batch v2 -> automatically continues at shard 000001!
    s2 = package_segments_to_shar_shards(
        reg, batch_id="v2", audio_root=audio_root, shar_out_dir=tmp_path / "shar_v2", shard_size=10
    )
    assert s2["train"]["shard_start_idx"] == 1
    assert s2["train"]["shard_end_idx"] == 1

    # Verify valid Lhotse JSONL & FLAC inside tar
    cuts_file = tmp_path / "shar_v2" / "train" / "cuts.000001.jsonl.gz"
    tar_file = tmp_path / "shar_v2" / "train" / "recording.000001.tar"
    with gzip.open(cuts_file, "rt", encoding="utf-8") as f:
        cut = json.loads(f.readline())
    assert cut["id"] == "doc2_000"
    assert cut["recording"]["sources"][0]["type"] == "shar"
    with tarfile.open(tar_file, "r") as tf:
        assert tf.getnames() == ["doc2_000.flac", "doc2_000.json"]

    reg.close()
