from pathlib import Path
import pytest

from asr_vn_kids.data.hf_shar import discover_shar_fields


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
