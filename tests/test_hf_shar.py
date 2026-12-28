import gzip
import io
import json
import tarfile
from pathlib import Path
import pytest

from asr_vn_kids.data.hf_shar import discover_shar_fields, ensure_lhotse_shar_tar_pairs


def test_discover_shar_recording_shards(tmp_path: Path):
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    for i in range(2):
        (train_dir / f"cuts.{i:06d}.jsonl.gz").write_bytes(b"")
        (train_dir / f"recording.{i:06d}.tar").write_bytes(b"")

    fields = discover_shar_fields(train_dir, require_features=False)
    assert len(fields["cuts"]) == 2
    assert len(fields["recording"]) == 2
    assert "features" not in fields


def test_discover_shar_mismatch_raises(tmp_path: Path):
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    (train_dir / "cuts.000000.jsonl.gz").write_bytes(b"")
    (train_dir / "cuts.000001.jsonl.gz").write_bytes(b"")
    (train_dir / "recording.000000.tar").write_bytes(b"")

    with pytest.raises(ValueError, match="Shard count mismatch"):
        discover_shar_fields(train_dir)


def test_auto_upgrade_legacy_single_entry_tar_to_lhotse_pairs(tmp_path: Path):
    split_dir = tmp_path / "test"
    split_dir.mkdir()
    cuts_path = split_dir / "cuts.000000.jsonl.gz"
    tar_path = split_dir / "recording.000000.tar"

    cuts = [
        {
            "id": f"utt_{i}",
            "start": 0.0,
            "duration": 2.0,
            "channel": 0,
            "type": "MonoCut",
            "supervisions": [],
            "recording": {
                "id": f"utt_{i}",
                "sources": [{"type": "shar", "channels": [0], "source": ""}],
                "sampling_rate": 16000,
                "num_samples": 32000,
                "duration": 2.0,
                "channel_ids": [0],
            },
        }
        for i in range(2)
    ]
    with gzip.open(cuts_path, "wt", encoding="utf-8") as cf:
        for c in cuts:
            cf.write(json.dumps(c) + "\n")

    # Legacy 1-entry-per-cut tar (missing .json sidecars)
    with tarfile.open(tar_path, "w") as tf:
        for i in range(2):
            data = f"fake-flac-{i}".encode("utf-8")
            info = tarfile.TarInfo(name=f"utt_{i}.flac")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

    fields = discover_shar_fields(split_dir, require_features=False)
    assert len(fields["recording"]) == 1

    with tarfile.open(tar_path, "r") as tf:
        names = tf.getnames()
        assert names == ["utt_0.flac", "utt_0.json", "utt_1.flac", "utt_1.json"]
        rec0 = json.loads(tf.extractfile("utt_0.json").read().decode("utf-8"))
        assert rec0["id"] == "utt_0"
        assert rec0["sources"][0]["type"] == "shar"

    # Second call is a no-op (idempotent)
    assert ensure_lhotse_shar_tar_pairs(fields["cuts"], fields["recording"]) == 0
