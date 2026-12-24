from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

from asr_vn_kids.config import MinioConfig

logger = logging.getLogger(__name__)


def _s3_error_code(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        return str(response.get("Error", {}).get("Code", ""))
    return ""


class LatestState(BaseModel):
    """Atomic resume pointer persisted as latest.json in MinIO."""

    checkpoint_key: str
    checkpoint_filename: str
    epoch: int
    global_step: int
    batch_idx_train: int
    best_valid_loss: Optional[float] = None
    best_checkpoint_key: Optional[str] = None
    wandb_run_id: Optional[str] = None
    updated_at: str


class MinioCheckpointStore:
    """S3-compatible MinIO store for atomic checkpoint sync, auto-resume, and ONNX uploads."""

    def __init__(self, config: MinioConfig, s3_client: Any = None) -> None:
        self.config = config
        self.prefix = config.prefix.strip("/")
        if s3_client is not None:
            self.client = s3_client
        else:
            import boto3
            from botocore.config import Config as BotoConfig

            self.client = boto3.client(
                "s3",
                endpoint_url=config.endpoint,
                aws_access_key_id=config.access_key,
                aws_secret_access_key=config.secret_key,
                region_name=config.region,
                verify=config.verify_ssl,
                config=BotoConfig(
                    signature_version="s3v4",
                    s3={"addressing_style": "path"},
                    retries={"max_attempts": 5, "mode": "standard"},
                ),
            )

    def _key(self, *parts: str) -> str:
        cleaned = [p.strip("/") for p in parts if p and p.strip("/")]
        if self.prefix:
            return "/".join([self.prefix, *cleaned])
        return "/".join(cleaned)

    @property
    def latest_pointer_key(self) -> str:
        return self._key("latest.json")

    def ensure_bucket(self) -> None:
        """Verify bucket exists, or create it if permitted."""
        try:
            self.client.head_bucket(Bucket=self.config.bucket)
        except Exception as exc:
            error_code = _s3_error_code(exc)
            if error_code in {"404", "NoSuchBucket"}:
                logger.info("Creating MinIO bucket %s", self.config.bucket)
                self.client.create_bucket(Bucket=self.config.bucket)
            else:
                raise

    def get_latest_state(self) -> Optional[LatestState]:
        """Fetch latest.json pointer from MinIO if a previous session exists."""
        try:
            response = self.client.get_object(
                Bucket=self.config.bucket,
                Key=self.latest_pointer_key,
            )
            payload = response["Body"].read().decode("utf-8")
            return LatestState.model_validate(json.loads(payload))
        except Exception as exc:
            code = _s3_error_code(exc)
            if code in {"NoSuchKey", "404", "NotFound"}:
                return None
            raise

    def download_checkpoint(self, remote_key: str, local_path: Path) -> Path:
        """Download a checkpoint file atomically using a temporary .part file."""
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = local_path.with_suffix(local_path.suffix + ".part")
        logger.info("Downloading s3://%s/%s -> %s", self.config.bucket, remote_key, local_path)
        self.client.download_file(self.config.bucket, remote_key, str(tmp_path))
        tmp_path.replace(local_path)
        return local_path

    def upload_checkpoint(
        self,
        local_ckpt_path: Path,
        *,
        epoch: int,
        global_step: int,
        batch_idx_train: int,
        best_valid_loss: Optional[float] = None,
        is_best: bool = False,
        wandb_run_id: Optional[str] = None,
        keep_last_k: int = 5,
    ) -> LatestState:
        """Upload checkpoint first, then atomically update latest.json so interrupted uploads never corrupt resume."""
        filename = local_ckpt_path.name
        ckpt_key = self._key("checkpoints", filename)
        logger.info("Uploading %s -> s3://%s/%s", local_ckpt_path, self.config.bucket, ckpt_key)
        self.client.upload_file(str(local_ckpt_path), self.config.bucket, ckpt_key)

        prev_state = self.get_latest_state()
        best_key = prev_state.best_checkpoint_key if prev_state else None
        if is_best:
            best_key = self._key("checkpoints", "best.pt")
            self.client.upload_file(str(local_ckpt_path), self.config.bucket, best_key)

        state = LatestState(
            checkpoint_key=ckpt_key,
            checkpoint_filename=filename,
            epoch=epoch,
            global_step=global_step,
            batch_idx_train=batch_idx_train,
            best_valid_loss=best_valid_loss,
            best_checkpoint_key=best_key,
            wandb_run_id=wandb_run_id,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        self.client.put_object(
            Bucket=self.config.bucket,
            Key=self.latest_pointer_key,
            Body=state.model_dump_json(indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        logger.info(
            "Updated latest.json (epoch=%d, step=%d, wandb_run_id=%s)",
            epoch,
            global_step,
            wandb_run_id,
        )

        if keep_last_k > 0:
            self.prune_old_checkpoints(
                keep_last_k=keep_last_k,
                protected_keys={k for k in (ckpt_key, best_key) if k},
            )
        return state

    def prune_old_checkpoints(self, keep_last_k: int, protected_keys: set[str]) -> list[str]:
        """Keep the newest keep_last_k checkpoints plus protected keys (latest/best)."""
        ckpt_prefix = self._key("checkpoints") + "/"
        response = self.client.list_objects_v2(
            Bucket=self.config.bucket,
            Prefix=ckpt_prefix,
        )
        contents = response.get("Contents", [])
        candidates = [
            obj
            for obj in contents
            if obj["Key"].endswith(".pt") and obj["Key"] not in protected_keys
        ]
        candidates.sort(key=lambda o: o["LastModified"], reverse=True)
        to_delete = [obj["Key"] for obj in candidates[keep_last_k:]]
        for key in to_delete:
            logger.info("Pruning old remote checkpoint s3://%s/%s", self.config.bucket, key)
            self.client.delete_object(Bucket=self.config.bucket, Key=key)
        return to_delete

    def list_recent_checkpoints(self, limit: int = 5) -> list[str]:
        """Return newest checkpoint keys under checkpoints/ (excluding best.pt)."""
        ckpt_prefix = self._key("checkpoints") + "/"
        response = self.client.list_objects_v2(
            Bucket=self.config.bucket,
            Prefix=ckpt_prefix,
        )
        contents = [
            obj
            for obj in response.get("Contents", [])
            if obj["Key"].endswith(".pt") and not obj["Key"].endswith("/best.pt")
        ]
        contents.sort(key=lambda o: o["LastModified"], reverse=True)
        return [obj["Key"] for obj in contents[:limit]]

    def upload_directory(self, local_dir: Path, remote_subdir: str) -> list[str]:
        """Upload all files in a local directory (e.g., exported ONNX bundle) to MinIO."""
        uploaded: list[str] = []
        for path in sorted(local_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(local_dir).as_posix()
            key = self._key(remote_subdir, rel)
            logger.info("Uploading artifact %s -> s3://%s/%s", path, self.config.bucket, key)
            self.client.upload_file(str(path), self.config.bucket, key)
            uploaded.append(key)
        return uploaded
