from __future__ import annotations

import ctypes
import gzip
import io
import json
import logging
import os
import shutil
import site
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

import numpy as np
import soundfile as sf

from asr_vn_kids.dataprep.text_norm import (
    compute_word_wer,
    is_whisper_hallucination,
    normalize_for_consensus,
    normalize_for_training,
)
from asr_vn_kids.storage.minio_store import MinioCheckpointStore, _s3_error_code

logger = logging.getLogger(__name__)


@dataclass
class TeacherPrediction:
    raw_text: str
    detected_lang: Optional[str] = None
    lang_prob: Optional[float] = None
    no_speech_prob: Optional[float] = None


@dataclass
class ConsensusConfig:
    min_en_prob: float = 0.75
    max_no_speech_prob: float = 0.85
    max_teacher_wer: float = 0.12
    min_words: int = 2
    min_wps: float = 0.5
    max_wps: float = 5.5
    casing: str = "upper"
    teacher2_batch_size: int = 16


class ASRTeacher(Protocol):
    name: str

    def transcribe_batch(
        self,
        waveforms: list[np.ndarray],
        sampling_rate: int = 16000,
    ) -> list[TeacherPrediction]:
        ...


def _preload_cuda12_libs() -> list[str]:
    """Preload pip-installed CUDA 12 shared libs (cublas/cudnn) via RTLD_GLOBAL for ctranslate2.

    Colab runtimes on newer CUDA (e.g. CUDA 13) may not have `libcublas.so.12` in `/usr/lib`,
    even when `nvidia-cublas-cu12` / `nvidia-cudnn-cu12` are installed in site-packages.
    """
    if sys.platform != "linux":
        return []
    candidate_roots: list[Path] = []
    for sp in site.getsitepackages():
        nvidia_dir = Path(sp) / "nvidia"
        if nvidia_dir.exists():
            candidate_roots.extend(nvidia_dir.glob("*/lib"))
    for p in (Path("/usr/local/cuda-12/lib64"), Path("/usr/local/cuda/lib64")):
        if p.exists():
            candidate_roots.append(p)

    # Load order matters: libcublasLt before libcublas; cudnn core before ops/cnn
    target_names = (
        "libcublasLt.so.12",
        "libcublas.so.12",
        "libcudnn.so.9",
        "libcudnn_graph.so.9",
        "libcudnn_ops.so.9",
        "libcudnn_cnn.so.9",
        "libcudnn_adv.so.9",
        "libcudnn_heuristic.so.9",
        "libcudnn_engines_precompiled.so.9",
        "libcudnn_engines_runtime_compiled.so.9",
    )
    loaded: list[str] = []
    for name in target_names:
        for root in candidate_roots:
            so_path = root / name
            if so_path.exists():
                try:
                    ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
                    loaded.append(str(so_path))
                    break
                except OSError:
                    continue
    return loaded


class FasterWhisperTeacher:
    """Teacher 1: faster-whisper (large-v3-turbo / large-v3) with Language ID & no-speech detection."""

    def __init__(
        self,
        model_id: str = "large-v3-turbo",
        device: str = "auto",
        compute_type: str = "auto",
        beam_size: int = 5,
    ) -> None:
        loaded_libs = _preload_cuda12_libs()
        if loaded_libs:
            logger.info("Preloaded CUDA 12 libraries for faster-whisper: %d lib(s)", len(loaded_libs))
        from faster_whisper import WhisperModel

        resolved_device = device
        if device == "auto":
            try:
                import torch

                resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                resolved_device = "cpu"

        resolved_compute = compute_type
        if compute_type == "auto":
            resolved_compute = "float16" if resolved_device == "cuda" else "int8"

        self.name = f"faster-whisper:{model_id}"
        self.beam_size = beam_size
        logger.info(
            "Loading Teacher 1 (%s) on device=%s compute_type=%s",
            self.name,
            resolved_device,
            resolved_compute,
        )
        self.model = WhisperModel(model_id, device=resolved_device, compute_type=resolved_compute)

    def transcribe_batch(
        self,
        waveforms: list[np.ndarray],
        sampling_rate: int = 16000,
    ) -> list[TeacherPrediction]:
        results: list[TeacherPrediction] = []
        for wav in waveforms:
            audio = np.ascontiguousarray(wav, dtype=np.float32)
            segments_iter, info = self.model.transcribe(
                audio,
                beam_size=self.beam_size,
                language=None,  # Auto-detect language to filter Vietnamese off-topic chatter
                vad_filter=False,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
            )
            segs = list(segments_iter)
            raw_text = " ".join(s.text.strip() for s in segs if s.text and s.text.strip()).strip()
            no_speech = (
                float(np.mean([getattr(s, "no_speech_prob", 0.0) for s in segs]))
                if segs
                else 1.0
            )
            results.append(
                TeacherPrediction(
                    raw_text=raw_text,
                    detected_lang=getattr(info, "language", None),
                    lang_prob=round(float(getattr(info, "language_probability", 0.0)), 4),
                    no_speech_prob=round(no_speech, 4),
                )
            )
        return results


def _materialize_hf_onnx_symlinks(hf_hub_cache: Optional[Path] = None) -> int:
    """Replace symlinks with hardlinks/copies in cached onnx-asr HF snapshot dirs.

    Works around ONNX Runtime >=1.24 rejecting external `.onnx.data` weights when
    `encoder-model.onnx` and `encoder-model.onnx.data` are symlinks resolving to
    different Hugging Face blob subdirectories.
    """
    if hf_hub_cache is None:
        env_hub = os.getenv("HF_HUB_CACHE")
        env_home = os.getenv("HF_HOME")
        if env_hub:
            hf_hub_cache = Path(env_hub)
        elif env_home:
            hf_hub_cache = Path(env_home) / "hub"
        else:
            hf_hub_cache = Path.home() / ".cache" / "huggingface" / "hub"

    if not hf_hub_cache.exists():
        return 0

    fixed = 0
    for model_dir in hf_hub_cache.glob("models--istupakov--*"):
        snapshots_dir = model_dir / "snapshots"
        if not snapshots_dir.exists():
            continue
        for entry in snapshots_dir.rglob("*"):
            if not entry.is_symlink():
                continue
            target = entry.resolve()
            if not target.is_file():
                continue
            tmp = entry.with_name(entry.name + ".mat.tmp")
            try:
                os.link(target, tmp)
            except OSError:
                shutil.copy2(target, tmp)
            tmp.replace(entry)
            fixed += 1
    return fixed


class OnnxParakeetTeacher:
    """Teacher 2 (Default): NVIDIA Parakeet-TDT-0.6B-v2 via onnx-asr (zero NeMo conflicts, ~1.2GB VRAM)."""

    def __init__(
        self,
        model_name: str = "nemo-parakeet-tdt-0.6b-v2",
        use_cuda: bool = True,
    ) -> None:
        import onnx_asr

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_cuda
            else ["CPUExecutionProvider"]
        )
        self.name = f"onnx-asr:{model_name}"
        logger.info("Loading Teacher 2 (%s) with providers=%s", self.name, providers)
        try:
            self.model = onnx_asr.load_model(model_name, providers=providers)
        except Exception as exc:
            if "External data path" not in str(exc):
                raise
            fixed = _materialize_hf_onnx_symlinks()
            logger.warning(
                "ONNX Runtime rejected HF cache symlinks; materialized %d file(s) in-place and retrying...",
                fixed,
            )
            self.model = onnx_asr.load_model(model_name, providers=providers)

    def transcribe_batch(
        self,
        waveforms: list[np.ndarray],
        sampling_rate: int = 16000,
    ) -> list[TeacherPrediction]:
        if not waveforms:
            return []
        try:
            texts = self.model.recognize(
                [np.ascontiguousarray(w, dtype=np.float32) for w in waveforms],
                sample_rate=sampling_rate,
            )
            if isinstance(texts, str):
                texts_list = [texts]
            else:
                texts_list = list(texts)
            return [TeacherPrediction(raw_text=(str(t) if t else "").strip()) for t in texts_list]
        except Exception:
            preds: list[TeacherPrediction] = []
            with tempfile.TemporaryDirectory(prefix="onnx_asr_") as td:
                td_path = Path(td)
                for idx, wav in enumerate(waveforms):
                    arr = np.ascontiguousarray(wav, dtype=np.float32)
                    try:
                        text = self.model.recognize(arr, sample_rate=sampling_rate)
                    except Exception:
                        wav_file = td_path / f"{idx}.wav"
                        sf.write(str(wav_file), arr, sampling_rate, subtype="PCM_16")
                        text = self.model.recognize(str(wav_file))
                    preds.append(TeacherPrediction(raw_text=(str(text) if text else "").strip()))
            return preds


class NemoParakeetTeacher:
    """Teacher 2 (Optional): Native NVIDIA NeMo Parakeet-TDT-0.6B-v2."""

    def __init__(self, model_name: str = "nvidia/parakeet-tdt-0.6b-v2") -> None:
        import nemo.collections.asr as nemo_asr

        self.name = f"nemo:{model_name}"
        logger.info("Loading Teacher 2 (%s)", self.name)
        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_name)
        self.model.eval()

    def transcribe_batch(
        self,
        waveforms: list[np.ndarray],
        sampling_rate: int = 16000,
    ) -> list[TeacherPrediction]:
        if not waveforms:
            return []
        with tempfile.TemporaryDirectory(prefix="nemo_asr_") as td:
            paths: list[str] = []
            for idx, wav in enumerate(waveforms):
                p = Path(td) / f"{idx}.wav"
                sf.write(str(p), wav, sampling_rate, subtype="PCM_16")
                paths.append(str(p))
            outputs = self.model.transcribe(paths, batch_size=len(paths), verbose=False)
            preds: list[TeacherPrediction] = []
            for item in outputs:
                text = getattr(item, "text", item)
                preds.append(TeacherPrediction(raw_text=str(text or "").strip()))
            return preds


class HfAsrTeacher:
    """Teacher 2 (Optional Fallback): Hugging Face transformers ASR pipeline."""

    def __init__(self, model_id: str = "openai/whisper-large-v3") -> None:
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.name = f"hf-asr:{model_id}"
        logger.info("Loading Teacher 2 (%s) on device=%s", self.name, device)
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_id,
            device=device,
            torch_dtype=dtype,
        )

    def transcribe_batch(
        self,
        waveforms: list[np.ndarray],
        sampling_rate: int = 16000,
    ) -> list[TeacherPrediction]:
        if not waveforms:
            return []
        inputs = [{"array": np.ascontiguousarray(w, dtype=np.float32), "sampling_rate": sampling_rate} for w in waveforms]
        outputs = self.pipe(inputs, batch_size=len(inputs))
        if isinstance(outputs, dict):
            outputs = [outputs]
        return [TeacherPrediction(raw_text=str(o.get("text", "")).strip()) for o in outputs]


def build_teacher2(backend: str, model_name: Optional[str] = None) -> ASRTeacher:
    backend = backend.strip().lower()
    if backend == "onnx_parakeet":
        return OnnxParakeetTeacher(model_name=model_name or "nemo-parakeet-tdt-0.6b-v2")
    if backend == "nemo_parakeet":
        return NemoParakeetTeacher(model_name=model_name or "nvidia/parakeet-tdt-0.6b-v2")
    if backend == "hf_asr":
        return HfAsrTeacher(model_id=model_name or "openai/whisper-large-v3")
    raise ValueError(f"Unsupported teacher2 backend: {backend!r} (expected onnx_parakeet|nemo_parakeet|hf_asr)")


def evaluate_consensus(
    *,
    cut_id: str,
    duration_sec: float,
    t1: TeacherPrediction,
    t2: Optional[TeacherPrediction],
    cfg: ConsensusConfig,
) -> dict[str, Any]:
    """Apply Stage 4 Language ID, hallucination, speaking-rate, and 2-teacher consensus gates."""
    t1_train = normalize_for_training(t1.raw_text, casing=cfg.casing)
    t1_cons = normalize_for_consensus(t1.raw_text)
    t2_raw = t2.raw_text if t2 is not None else ""
    t2_train = normalize_for_training(t2_raw, casing=cfg.casing) if t2_raw else ""
    t2_cons = normalize_for_consensus(t2_raw) if t2_raw else ""

    base = {
        "cut_id": cut_id,
        "duration_sec": round(duration_sec, 4),
        "raw_text": t1.raw_text.strip(),
        "teacher1_text": t1_train,
        "teacher2_text": t2_train,
        "detected_lang": t1.detected_lang,
        "lang_prob": t1.lang_prob,
        "no_speech_prob": t1.no_speech_prob,
        "teacher_wer": None,
        "words_per_sec": 0.0,
        "final_text": "",
        "status": "rejected",
        "reject_reason": "",
    }

    # Gate 1: No speech
    if (t1.no_speech_prob is not None and t1.no_speech_prob > cfg.max_no_speech_prob) or not t1_train:
        base["status"] = "rejected_no_speech"
        base["reject_reason"] = f"no_speech(prob={t1.no_speech_prob})"
        return base

    # Gate 2: English Language ID (filters Vietnamese off-topic parent/child chatter)
    if t1.detected_lang is not None:
        if t1.detected_lang != "en":
            base["status"] = "rejected_non_english"
            base["reject_reason"] = f"lang={t1.detected_lang}(p={t1.lang_prob})"
            return base
        if t1.lang_prob is not None and t1.lang_prob < cfg.min_en_prob:
            base["status"] = "rejected_non_english"
            base["reject_reason"] = f"low_en_prob({t1.lang_prob}<{cfg.min_en_prob})"
            return base

    # Gate 3: Hallucination check
    if is_whisper_hallucination(t1_train):
        base["status"] = "rejected_hallucination"
        base["reject_reason"] = "whisper_hallucination_pattern"
        return base

    # Gate 4: Minimum word count & speaking rate sanity
    words = t1_train.split()
    wps = len(words) / max(duration_sec, 1e-3)
    base["words_per_sec"] = round(wps, 3)

    if len(words) < cfg.min_words:
        base["status"] = "rejected_too_few_words"
        base["reject_reason"] = f"words={len(words)}<{cfg.min_words}"
        return base

    if wps < cfg.min_wps or wps > cfg.max_wps:
        base["status"] = "rejected_speaking_rate"
        base["reject_reason"] = f"wps={wps:.2f}_outside_[{cfg.min_wps},{cfg.max_wps}]"
        return base

    # Gate 5: 2-Teacher Consensus WER
    if t2 is None or not t2_cons:
        base["status"] = "rejected_consensus"
        base["reject_reason"] = "teacher2_empty"
        base["teacher_wer"] = 1.0
        return base

    wer = compute_word_wer(t1_cons, t2_cons)
    base["teacher_wer"] = wer
    if wer > cfg.max_teacher_wer:
        base["status"] = "rejected_consensus"
        base["reject_reason"] = f"teacher_wer={wer:.4f}>{cfg.max_teacher_wer}"
        return base

    base["final_text"] = t1_train
    base["status"] = "labeled_ok"
    base["reject_reason"] = ""
    return base


def _minio_label_key(minio_store: MinioCheckpointStore, split: str, shard_idx: int) -> str:
    return minio_store._key("stage4_labels", split, f"labels.{shard_idx:06d}.jsonl.gz")


def _try_download_shard_labels(
    minio_store: Optional[MinioCheckpointStore],
    split: str,
    shard_idx: int,
    local_path: Path,
) -> bool:
    if local_path.exists() and local_path.stat().st_size > 20:
        return True
    if minio_store is None:
        return False
    remote_key = _minio_label_key(minio_store, split, shard_idx)
    try:
        minio_store.download_checkpoint(remote_key, local_path)
        return True
    except Exception as exc:
        code = _s3_error_code(exc)
        if code in {"404", "NoSuchKey", "NotFound"}:
            return False
        logger.warning("Could not fetch cached shard labels %s from MinIO: %s", remote_key, exc)
        return False


def _upload_shard_labels(
    minio_store: Optional[MinioCheckpointStore],
    split: str,
    shard_idx: int,
    local_path: Path,
) -> None:
    if minio_store is None:
        return
    remote_key = _minio_label_key(minio_store, split, shard_idx)
    try:
        minio_store.ensure_bucket()
        minio_store.client.upload_file(str(local_path), minio_store.config.bucket, remote_key)
    except Exception as exc:
        logger.warning("Failed to upload shard labels %s to MinIO: %s", remote_key, exc)


def _read_shard_audio(tar_path: Path) -> dict[str, tuple[np.ndarray, int]]:
    audio_map: dict[str, tuple[np.ndarray, int]] = {}
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".flac"):
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            wav, sr = sf.read(io.BytesIO(fobj.read()), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            audio_map[Path(member.name).stem] = (wav, int(sr))
    return audio_map


def _load_seed_labels_from_minio(
    minio_store: Optional[MinioCheckpointStore],
    seed_prefixes: Optional[list[str]],
    split: str,
) -> dict[str, dict[str, Any]]:
    """Load previously computed cut_id -> label records from prior batch MinIO prefix(es).

    Used when scaling from v1 -> v2 so already-labeled v1 cuts are reused in milliseconds
    with zero redundant GPU inference, even across boundary shards.
    """
    if minio_store is None or not seed_prefixes:
        return {}

    seeded: dict[str, dict[str, Any]] = {}
    paginator = minio_store.client.get_paginator("list_objects_v2")
    for raw_prefix in seed_prefixes:
        pfx = raw_prefix.strip().strip("/")
        if not pfx or pfx == minio_store.prefix:
            continue
        remote_prefix = f"{pfx}/stage4_labels/{split}/"
        file_count = 0
        try:
            for page in paginator.paginate(Bucket=minio_store.config.bucket, Prefix=remote_prefix):
                for obj in page.get("Contents", []):
                    key = str(obj["Key"])
                    if not key.endswith(".jsonl.gz"):
                        continue
                    resp = minio_store.client.get_object(Bucket=minio_store.config.bucket, Key=key)
                    with gzip.open(io.BytesIO(resp["Body"].read()), "rt", encoding="utf-8") as gf:
                        for line in gf:
                            line = line.strip()
                            if not line:
                                continue
                            rec = json.loads(line)
                            cid = rec.get("cut_id")
                            if cid:
                                seeded[cid] = rec
                    file_count += 1
            if file_count:
                logger.info(
                    "[%s] Loaded %d reusable seed labels from MinIO prefix '%s' (%d shard file(s))",
                    split,
                    len(seeded),
                    pfx,
                    file_count,
                )
        except Exception as exc:
            logger.warning("Could not load seed labels from MinIO prefix '%s': %s", pfx, exc)
    return seeded


def label_split_shards(
    *,
    split: str,
    stitched_split_dir: Path,
    labels_out_dir: Path,
    teacher1: ASRTeacher,
    teacher2: ASRTeacher,
    cfg: Optional[ConsensusConfig] = None,
    minio_store: Optional[MinioCheckpointStore] = None,
    run_teacher2_on_all: bool = False,
    seed_labels_prefixes: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Run crash-safe, shard-by-shard 2-Teacher Consensus Pseudo-Labeling for a split.

    Completed shards are persisted as `labels.<XXXXXX>.jsonl.gz` locally and synced to MinIO
    so Colab disconnects resume from the exact next unfinished shard.
    """
    cfg = cfg or ConsensusConfig()
    split_labels_dir = labels_out_dir / split
    split_labels_dir.mkdir(parents=True, exist_ok=True)

    cuts_files = sorted(stitched_split_dir.glob("cuts.*.jsonl.gz"))
    if not cuts_files:
        return {"split": split, "shards": 0, "total_cuts": 0, "kept_cuts": 0, "kept_hours": 0.0}

    seed_labels = _load_seed_labels_from_minio(minio_store, seed_labels_prefixes, split)

    status_counts: dict[str, int] = {}
    status_seconds: dict[str, float] = {}
    wer_values: list[float] = []
    resumed_shards = 0
    seeded_cuts_reused = 0
    processed_shards = 0

    for cuts_path in cuts_files:
        parts = cuts_path.name.split(".")
        shard_idx = next(int(p) for p in parts if p.isdigit())
        tar_path = stitched_split_dir / f"recording.{shard_idx:06d}.tar"
        label_path = split_labels_dir / f"labels.{shard_idx:06d}.jsonl.gz"

        if _try_download_shard_labels(minio_store, split, shard_idx, label_path):
            resumed_shards += 1
            with gzip.open(label_path, "rt", encoding="utf-8") as lf:
                for line in lf:
                    rec = json.loads(line)
                    st = rec["status"]
                    status_counts[st] = status_counts.get(st, 0) + 1
                    status_seconds[st] = status_seconds.get(st, 0.0) + float(rec["duration_sec"])
                    if st == "labeled_ok" and rec.get("teacher_wer") is not None:
                        wer_values.append(float(rec["teacher_wer"]))
            logger.info("[%s] Resumed cached shard %06d (%s)", split, shard_idx, label_path.name)
            continue

        t0 = time.monotonic()
        cuts: list[dict[str, Any]] = []
        with gzip.open(cuts_path, "rt", encoding="utf-8") as cf:
            for line in cf:
                line = line.strip()
                if line:
                    cuts.append(json.loads(line))

        # Separate cuts that already have cached labels from prior batch (seed_labels)
        reused_map: dict[str, dict[str, Any]] = {}
        new_cuts: list[dict[str, Any]] = []
        for cut in cuts:
            cid = cut["id"]
            if cid in seed_labels:
                reused_map[cid] = seed_labels[cid]
            else:
                new_cuts.append(cut)

        new_records: dict[str, dict[str, Any]] = {}
        if new_cuts:
            audio_map = _read_shard_audio(tar_path)
            waveforms: list[np.ndarray] = []
            valid_cuts: list[dict[str, Any]] = []
            for cut in new_cuts:
                item = audio_map.get(cut["id"])
                if item is None:
                    logger.warning("Missing audio for cut %s in %s", cut["id"], tar_path.name)
                    continue
                waveforms.append(item[0])
                valid_cuts.append(cut)

            if valid_cuts:
                # Pass 1: Teacher 1 (Whisper large-v3-turbo with auto Language ID)
                t1_preds = teacher1.transcribe_batch(waveforms, sampling_rate=16000)

                # Pass 2: Teacher 2 (Parakeet-TDT-0.6B-v2) in GPU batches
                # For train split, skip Teacher 2 on obvious non-English / empty cuts to save ~15-20% GPU time.
                t2_indices: list[int] = []
                for idx, pred in enumerate(t1_preds):
                    if run_teacher2_on_all:
                        t2_indices.append(idx)
                        continue
                    if pred.raw_text.strip() and (pred.detected_lang in (None, "en")):
                        if pred.lang_prob is None or pred.lang_prob >= cfg.min_en_prob:
                            t2_indices.append(idx)

                t2_map: dict[int, TeacherPrediction] = {}
                bs = max(1, cfg.teacher2_batch_size)
                for off in range(0, len(t2_indices), bs):
                    batch_idx = t2_indices[off : off + bs]
                    batch_wavs = [waveforms[i] for i in batch_idx]
                    batch_preds = teacher2.transcribe_batch(batch_wavs, sampling_rate=16000)
                    for i, p in zip(batch_idx, batch_preds):
                        t2_map[i] = p

                for idx, (cut, t1_pred) in enumerate(zip(valid_cuts, t1_preds)):
                    rec = evaluate_consensus(
                        cut_id=cut["id"],
                        duration_sec=float(cut["duration"]),
                        t1=t1_pred,
                        t2=t2_map.get(idx),
                        cfg=cfg,
                    )
                    rec["teacher1_model"] = teacher1.name
                    rec["teacher2_model"] = teacher2.name
                    new_records[cut["id"]] = rec

        # Write merged shard label file atomically in exact cuts order
        tmp_path = label_path.with_suffix(".gz.part")
        shard_kept = 0
        shard_written = 0
        with gzip.open(tmp_path, "wt", encoding="utf-8") as out_f:
            for cut in cuts:
                cid = cut["id"]
                rec = reused_map.get(cid) or new_records.get(cid)
                if rec is None:
                    continue
                if cid in reused_map:
                    seeded_cuts_reused += 1
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                shard_written += 1

                st = rec["status"]
                status_counts[st] = status_counts.get(st, 0) + 1
                status_seconds[st] = status_seconds.get(st, 0.0) + float(rec["duration_sec"])
                if st == "labeled_ok":
                    shard_kept += 1
                    if rec.get("teacher_wer") is not None:
                        wer_values.append(float(rec["teacher_wer"]))

        tmp_path.replace(label_path)
        _upload_shard_labels(minio_store, split, shard_idx, label_path)
        processed_shards += 1

        elapsed = time.monotonic() - t0
        logger.info(
            "[%s] Labeled shard %06d: %d/%d kept (%.1f%% | reused=%d, new=%d) in %.1fs",
            split,
            shard_idx,
            shard_kept,
            shard_written,
            100.0 * shard_kept / max(shard_written, 1),
            len(reused_map),
            len(new_records),
            elapsed,
        )

    total_cuts = sum(status_counts.values())
    kept_cuts = status_counts.get("labeled_ok", 0)
    total_sec = sum(status_seconds.values())
    kept_sec = status_seconds.get("labeled_ok", 0.0)
    return {
        "split": split,
        "total_shards": len(cuts_files),
        "resumed_shards": resumed_shards,
        "seeded_cuts_reused": seeded_cuts_reused,
        "processed_shards": processed_shards,
        "total_cuts": total_cuts,
        "kept_cuts": kept_cuts,
        "keep_rate_pct": round(100.0 * kept_cuts / max(total_cuts, 1), 2),
        "total_hours": round(total_sec / 3600.0, 4),
        "kept_hours": round(kept_sec / 3600.0, 4),
        "mean_kept_teacher_wer": round(float(np.mean(wer_values)), 4) if wer_values else 0.0,
        "counts_by_status": status_counts,
        "hours_by_status": {k: round(v / 3600.0, 4) for k, v in status_seconds.items()},
    }
