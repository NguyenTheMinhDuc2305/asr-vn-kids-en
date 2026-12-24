import io
from datetime import datetime, timedelta, timezone
from pathlib import Path

from asr_vn_kids.config import MinioConfig
from asr_vn_kids.storage.minio_store import MinioCheckpointStore


class _FakeS3Error(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class _FakeS3Client:
    def __init__(self):
        self.buckets: set[str] = set()
        self.objects: dict[tuple[str, str], tuple[bytes, datetime]] = {}
        self._tick = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def _next_time(self) -> datetime:
        self._tick += timedelta(seconds=10)
        return self._tick

    def head_bucket(self, Bucket: str):
        if Bucket not in self.buckets:
            raise _FakeS3Error("404")

    def create_bucket(self, Bucket: str):
        self.buckets.add(Bucket)

    def get_object(self, Bucket: str, Key: str):
        if (Bucket, Key) not in self.objects:
            raise _FakeS3Error("NoSuchKey")
        data, _ = self.objects[(Bucket, Key)]
        return {"Body": io.BytesIO(data)}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **_kwargs):
        self.objects[(Bucket, Key)] = (Body, self._next_time())

    def upload_file(self, Filename: str, Bucket: str, Key: str):
        self.objects[(Bucket, Key)] = (Path(Filename).read_bytes(), self._next_time())

    def download_file(self, Bucket: str, Key: str, Filename: str):
        data, _ = self.objects[(Bucket, Key)]
        Path(Filename).write_bytes(data)

    def list_objects_v2(self, Bucket: str, Prefix: str):
        contents = [
            {"Key": key, "LastModified": ts}
            for (bucket, key), (_, ts) in self.objects.items()
            if bucket == Bucket and key.startswith(Prefix)
        ]
        return {"Contents": contents}

    def delete_object(self, Bucket: str, Key: str):
        self.objects.pop((Bucket, Key), None)


def test_minio_atomic_resume_and_pruning(tmp_path: Path):
    fake_s3 = _FakeS3Client()
    cfg = MinioConfig(
        endpoint="https://minio.example.com",
        access_key="ak",
        secret_key="sk",
        bucket="asr-training",
        prefix="exp-v1",
    )
    store = MinioCheckpointStore(cfg, s3_client=fake_s3)
    store.ensure_bucket()
    assert store.get_latest_state() is None

    for step in (100, 200, 300, 400):
        ckpt = tmp_path / f"checkpoint-step-{step:07d}.pt"
        ckpt.write_bytes(f"weights-{step}".encode("utf-8"))
        store.upload_checkpoint(
            ckpt,
            epoch=1,
            global_step=step,
            batch_idx_train=step,
            best_valid_loss=0.5 - step * 0.0001,
            is_best=(step == 300),
            wandb_run_id="wandb-run-abc",
            keep_last_k=2,
        )

    latest = store.get_latest_state()
    assert latest is not None
    assert latest.global_step == 400
    assert latest.wandb_run_id == "wandb-run-abc"
    assert latest.best_checkpoint_key == "exp-v1/checkpoints/best.pt"

    # Oldest checkpoint (step 100) should have been pruned; latest (400) and best.pt protected
    remaining_keys = {k for (_, k) in fake_s3.objects}
    assert "exp-v1/checkpoints/checkpoint-step-0000100.pt" not in remaining_keys
    assert "exp-v1/checkpoints/checkpoint-step-0000400.pt" in remaining_keys
    assert "exp-v1/checkpoints/best.pt" in remaining_keys

    # Verify atomic download
    restored = store.download_checkpoint(latest.checkpoint_key, tmp_path / "restored.pt")
    assert restored.read_bytes() == b"weights-400"
