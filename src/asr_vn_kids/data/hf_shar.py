from __future__ import annotations

import gzip
import io
import json
import logging
import os
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from asr_vn_kids.config import BaseModelConfig, DataConfig

logger = logging.getLogger(__name__)


@dataclass
class BaseModelArtifacts:
    checkpoint_path: Path
    bpe_model_path: Path
    tokens_path: Path


def download_shar_dataset(data_cfg: DataConfig, token: Optional[str] = None) -> Path:
    """Download a Lhotse Shar dataset repository from Hugging Face Hub to local disk."""
    from huggingface_hub import snapshot_download

    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    local_dir = Path(data_cfg.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    hf_token = token or os.getenv("HF_TOKEN")

    logger.info(
        "Downloading Lhotse Shar dataset %s (rev=%s) -> %s",
        data_cfg.hf_dataset_repo,
        data_cfg.hf_revision,
        local_dir,
    )
    snapshot_download(
        repo_id=data_cfg.hf_dataset_repo,
        repo_type="dataset",
        revision=data_cfg.hf_revision,
        local_dir=str(local_dir),
        allow_patterns=["train/*", "valid/*", "test/*", "*.json", "README.md"],
        token=hf_token,
    )
    return local_dir


def download_base_model(
    base_cfg: BaseModelConfig,
    cache_dir: Path,
    token: Optional[str] = None,
) -> BaseModelArtifacts:
    """Download pretrained icefall Zipformer English checkpoint + BPE/tokens from HF Hub."""
    from huggingface_hub import HfApi, hf_hub_download

    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    cache_dir.mkdir(parents=True, exist_ok=True)
    hf_token = token or os.getenv("HF_TOKEN")
    api = HfApi(token=hf_token)

    ckpt_rel_path = base_cfg.checkpoint_path
    if not ckpt_rel_path:
        files = api.list_repo_files(repo_id=base_cfg.hf_repo_id, repo_type="model")
        candidates = sorted(
            f for f in files if f.startswith("exp/pretrained") and f.endswith(".pt")
        )
        if not candidates:
            candidates = sorted(
                f for f in files if f.startswith("exp/") and f.endswith(".pt")
            )
        if not candidates:
            raise FileNotFoundError(
                f"No .pt checkpoint found under exp/ in Hugging Face repo '{base_cfg.hf_repo_id}'."
            )
        ckpt_rel_path = candidates[0]
        logger.info("Auto-discovered base checkpoint: %s", ckpt_rel_path)

    ckpt_local = Path(
        hf_hub_download(
            repo_id=base_cfg.hf_repo_id,
            filename=ckpt_rel_path,
            local_dir=str(cache_dir),
            token=hf_token,
        )
    )
    bpe_local = Path(
        hf_hub_download(
            repo_id=base_cfg.hf_repo_id,
            filename=base_cfg.bpe_model_path,
            local_dir=str(cache_dir),
            token=hf_token,
        )
    )
    tokens_local = Path(
        hf_hub_download(
            repo_id=base_cfg.hf_repo_id,
            filename=base_cfg.tokens_path,
            local_dir=str(cache_dir),
            token=hf_token,
        )
    )
    return BaseModelArtifacts(
        checkpoint_path=ckpt_local,
        bpe_model_path=bpe_local,
        tokens_path=tokens_local,
    )


def _tar_has_lhotse_json_pairs(tar_path: Path) -> bool:
    """Return True if a Lhotse Shar recording tar already stores (audio, .json) pairs."""
    if not tar_path.exists() or tar_path.stat().st_size == 0:
        return True
    with tarfile.open(tar_path, "r") as tf:
        first = tf.next()
        if first is None:
            return True
        second = tf.next()
        if second is None:
            return False
        return second.name.endswith(".json") or second.name.endswith(".nometa")


def ensure_lhotse_shar_tar_pairs(cuts_paths: list[str], recording_paths: list[str]) -> int:
    """Ensure every recording.*.tar contains native Lhotse Shar (audio, .json) member pairs.

    Upgrades legacy 1-entry-per-cut tars (containing only `<id>.flac`) in-place atomically
    so `lhotse.CutSet.from_shar` can read them natively without re-uploading to Hugging Face.
    """
    upgraded = 0
    for c_str, t_str in zip(cuts_paths, recording_paths):
        cuts_path = Path(c_str)
        tar_path = Path(t_str)
        if _tar_has_lhotse_json_pairs(tar_path):
            continue

        logger.info("Upgrading %s to native Lhotse Shar (flac + json) pair format...", tar_path.name)
        rec_by_id: dict[str, dict] = {}
        with gzip.open(cuts_path, "rt", encoding="utf-8") as cf:
            for line in cf:
                line = line.strip()
                if not line:
                    continue
                cut = json.loads(line)
                rec = cut.get("recording")
                if rec is not None:
                    rec_by_id[str(cut["id"])] = rec

        tmp_tar = tar_path.with_suffix(".tar.upgrade.tmp")
        with tarfile.open(tar_path, "r") as src_tf, tarfile.open(tmp_tar, "w") as dst_tf:
            for member in src_tf:
                if not member.isfile() or member.name.endswith(".json"):
                    continue
                fobj = src_tf.extractfile(member)
                if fobj is None:
                    continue
                audio_bytes = fobj.read()
                stem = Path(member.name).stem
                rec = rec_by_id.get(stem)
                if rec is None:
                    raise KeyError(
                        f"Cannot build Lhotse Recording JSON for '{member.name}' in {tar_path.name}: "
                        f"cut id '{stem}' not found in {cuts_path.name}"
                    )

                # 1. Audio entry
                audio_info = tarfile.TarInfo(name=member.name)
                audio_info.size = len(audio_bytes)
                dst_tf.addfile(audio_info, io.BytesIO(audio_bytes))

                # 2. Companion Lhotse Recording JSON entry immediately after audio
                meta_bytes = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
                meta_info = tarfile.TarInfo(name=f"{stem}.json")
                meta_info.size = len(meta_bytes)
                dst_tf.addfile(meta_info, io.BytesIO(meta_bytes))

        tmp_tar.replace(tar_path)
        upgraded += 1

    if upgraded:
        logger.info("Upgraded %d recording shard tar(s) to native Lhotse Shar pair format.", upgraded)
    return upgraded


def discover_shar_fields(split_dir: Path, require_features: bool = False) -> dict[str, list[str]]:
    """Discover Lhotse Shar shard files (cuts + recording/features) inside a split directory.

    Expected layout inside split_dir (e.g. /content/data/shar/train):
      - cuts.000000.jsonl.gz, cuts.000001.jsonl.gz, ...
      - recording.000000.tar, recording.000001.tar, ...   (or features.000000.tar, ...)
    """
    if not split_dir.exists():
        raise FileNotFoundError(f"Lhotse Shar split directory not found: {split_dir}")

    cuts = sorted(str(p) for p in split_dir.glob("cuts.*.jsonl.gz"))
    if not cuts:
        cuts = sorted(str(p) for p in split_dir.glob("cuts*.jsonl.gz"))
    if not cuts:
        raise FileNotFoundError(f"No Lhotse Shar cuts.*.jsonl.gz files found in {split_dir}")

    fields: dict[str, list[str]] = {"cuts": cuts}

    features = sorted(str(p) for p in split_dir.glob("features.*.tar"))
    recordings = sorted(str(p) for p in split_dir.glob("recording.*.tar"))

    if require_features:
        if not features:
            raise FileNotFoundError(
                f"precomputed_features=True but no features.*.tar shards found in {split_dir}"
            )
        fields["features"] = features
    else:
        if features:
            fields["features"] = features
        if recordings:
            fields["recording"] = recordings
        if "features" not in fields and "recording" not in fields:
            raise FileNotFoundError(
                f"Neither recording.*.tar nor features.*.tar shards found in {split_dir}"
            )

    for name, paths in fields.items():
        if len(paths) != len(cuts):
            raise ValueError(
                f"Shard count mismatch in {split_dir}: cuts={len(cuts)}, {name}={len(paths)}"
            )

    if "recording" in fields:
        ensure_lhotse_shar_tar_pairs(fields["cuts"], fields["recording"])

    return fields
