from __future__ import annotations

import csv
import gzip
import io
import json
import logging
import os
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import soundfile as sf

from asr_vn_kids.dataprep.text_norm import normalize_for_consensus, normalize_for_training

logger = logging.getLogger(__name__)


@dataclass
class MixPublishConfig:
    max_template_count: int = 80
    open_mix_ratio: float = 0.20  # 20% of final train hours (Speechocean762 + LibriSpeech CC-BY 4.0)
    speechocean_share_of_open: float = 0.50
    min_duration_sec: float = 1.5
    max_duration_sec: float = 15.0
    sampling_rate: int = 16000
    shard_size: int = 1000
    casing: str = "upper"
    seed: int = 42


def _load_split_labels(labels_split_dir: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for lpath in sorted(labels_split_dir.glob("labels.*.jsonl.gz")):
        with gzip.open(lpath, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                labels[rec["cut_id"]] = rec
    return labels


def _load_gold_overrides(csv_path: Path, casing: str) -> dict[str, tuple[bool, str]]:
    """Load optional human-reviewed Gold Set CSV overrides: cut_id -> (keep, normalized_text)."""
    overrides: dict[str, tuple[bool, str]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = (row.get("cut_id") or "").strip()
            if not cid:
                continue
            keep_raw = (row.get("keep") or "").strip().lower()
            keep = keep_raw in {"1", "true", "yes", "y"}
            human = (row.get("human_gold_text") or "").strip()
            auto = (row.get("auto_final_text") or "").strip()
            chosen = human if human else auto
            norm = normalize_for_training(chosen, casing=casing) if chosen else ""
            overrides[cid] = (keep and bool(norm), norm)
    return overrides


def export_gold_review_csv(
    *,
    split: str,
    stitched_split_dir: Path,
    labels_map: dict[str, dict[str, Any]],
    out_csv_path: Path,
) -> Path:
    """Export valid/test draft transcripts to an Excel-friendly CSV for optional human Gold Set review."""
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for cpath in sorted(stitched_split_dir.glob("cuts.*.jsonl.gz")):
        with gzip.open(cpath, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                cut = json.loads(line)
                cid = cut["id"]
                custom = cut.get("custom") or {}
                lbl = labels_map.get(cid, {})
                status = lbl.get("status", "missing")
                rows.append(
                    {
                        "cut_id": cid,
                        "split": split,
                        "duration_sec": round(float(cut["duration"]), 2),
                        "grade": custom.get("grade") or "",
                        "snr_db": custom.get("snr_db") or "",
                        "detected_lang": lbl.get("detected_lang") or "",
                        "lang_prob": lbl.get("lang_prob") if lbl.get("lang_prob") is not None else "",
                        "status": status,
                        "teacher_wer": lbl.get("teacher_wer") if lbl.get("teacher_wer") is not None else "",
                        "teacher1_text": lbl.get("teacher1_text") or "",
                        "teacher2_text": lbl.get("teacher2_text") or "",
                        "auto_final_text": lbl.get("final_text") or "",
                        "human_gold_text": "",
                        "keep": 1 if status == "labeled_ok" else 0,
                    }
                )

    # Sort so kept items come first, then borderline consensus items for easy manual auditing
    rows.sort(key=lambda r: (0 if r["status"] == "labeled_ok" else 1, str(r["status"]), r["cut_id"]))

    fieldnames = [
        "cut_id",
        "split",
        "duration_sec",
        "grade",
        "snr_db",
        "detected_lang",
        "lang_prob",
        "status",
        "teacher_wer",
        "teacher1_text",
        "teacher2_text",
        "auto_final_text",
        "human_gold_text",
        "keep",
    ]
    with out_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Exported %d %s review rows -> %s", len(rows), split, out_csv_path)
    return out_csv_path


def select_train_ids_with_template_cap(
    cuts_meta: list[dict[str, Any]],
    labels_map: dict[str, dict[str, Any]],
    max_template_count: int,
) -> tuple[set[str], dict[str, Any]]:
    """Step 5A: Cap over-represented template utterances in train while maximizing speaker diversity."""
    by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for cut in cuts_meta:
        cid = cut["id"]
        lbl = labels_map.get(cid)
        if not lbl or lbl.get("status") != "labeled_ok":
            continue
        text = (lbl.get("final_text") or "").strip()
        if not text:
            continue
        canon = normalize_for_consensus(text)
        custom = cut.get("custom") or {}
        by_template[canon].append(
            {
                "cut_id": cid,
                "speaker_hash": str(custom.get("speaker_hash") or ""),
                "teacher_wer": float(lbl.get("teacher_wer") or 0.0),
                "snr_db": float(custom.get("snr_db") or 0.0),
                "duration": float(cut["duration"]),
            }
        )

    kept_ids: set[str] = set()
    capped_count = 0
    capped_details: list[dict[str, Any]] = []

    for canon, items in by_template.items():
        if max_template_count <= 0 or len(items) <= max_template_count:
            for it in items:
                kept_ids.add(it["cut_id"])
            continue

        # Sort by quality: lowest teacher_wer, highest SNR, longest utterance
        items.sort(key=lambda x: (x["teacher_wer"], -x["snr_db"], -x["duration"], x["cut_id"]))

        # Pass 1: maximize unique speakers first
        selected: list[dict[str, Any]] = []
        seen_speakers: set[str] = set()
        overflow: list[dict[str, Any]] = []
        for it in items:
            spk = it["speaker_hash"]
            if spk and spk not in seen_speakers and len(selected) < max_template_count:
                seen_speakers.add(spk)
                selected.append(it)
            else:
                overflow.append(it)

        # Pass 2: fill any remaining quota up to max_template_count
        if len(selected) < max_template_count:
            need = max_template_count - len(selected)
            selected.extend(overflow[:need])

        for it in selected:
            kept_ids.add(it["cut_id"])

        dropped = len(items) - len(selected)
        capped_count += dropped
        capped_details.append(
            {
                "template": canon,
                "before": len(items),
                "after": len(selected),
                "dropped": dropped,
            }
        )

    capped_details.sort(key=lambda d: -d["dropped"])
    report = {
        "max_template_count": max_template_count,
        "unique_canonical_utterances": len(by_template),
        "kept_after_cap": len(kept_ids),
        "dropped_by_cap": capped_count,
        "top_capped_templates": capped_details[:20],
    }
    return kept_ids, report


def _build_labeled_monocut(
    *,
    cut_id: str,
    duration_sec: float,
    num_samples: int,
    sampling_rate: int,
    text: str,
    speaker: str,
    raw_text: str,
    label_source: str,
    custom: dict[str, Any],
) -> dict[str, Any]:
    dur = round(float(duration_sec), 4)
    return {
        "id": cut_id,
        "start": 0.0,
        "duration": dur,
        "channel": 0,
        "type": "MonoCut",
        "supervisions": [
            {
                "id": cut_id,
                "recording_id": cut_id,
                "start": 0.0,
                "duration": dur,
                "channel": 0,
                "text": text,
                "language": "English",
                "speaker": speaker,
                "custom": {
                    "raw_text": raw_text,
                    "label_source": label_source,
                },
            }
        ],
        "recording": {
            "id": cut_id,
            "sources": [{"type": "shar", "channels": [0], "source": ""}],
            "sampling_rate": sampling_rate,
            "num_samples": int(num_samples),
            "duration": dur,
            "channel_ids": [0],
        },
        "custom": custom,
    }


def _resample_if_needed(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if orig_sr == target_sr or samples.size == 0:
        return np.ascontiguousarray(samples, dtype=np.float32)
    # Linear interpolation fallback when datasets.Audio didn't resample
    n_out = int(round(len(samples) * target_sr / orig_sr))
    x_old = np.linspace(0.0, 1.0, len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def _encode_flac_bytes(samples: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def iter_open_english_cuts(
    *,
    target_open_sec: float,
    cfg: MixPublishConfig,
    hf_token: Optional[str] = None,
) -> Iterator[tuple[dict[str, Any], bytes, str]]:
    """Step 5B: Stream commercial-friendly CC-BY 4.0 English datasets (Speechocean762 + LibriSpeech).

    Yields (labeled_monocut_dict, flac_bytes, source_name).
    """
    if target_open_sec <= 0:
        return

    from datasets import Audio, load_dataset

    speechocean_budget = target_open_sec * cfg.speechocean_share_of_open
    accumulated_total = 0.0

    # Source 1: mispeech/speechocean762 (CC-BY 4.0, non-native English learners incl. children)
    so_sec = 0.0
    so_idx = 0
    try:
        logger.info(
            "Streaming Speechocean762 (CC-BY-4.0) up to %.2fh...",
            speechocean_budget / 3600.0,
        )
        ds_so = load_dataset(
            "mispeech/speechocean762",
            split="train",
            streaming=True,
            token=hf_token,
        ).cast_column("audio", Audio(sampling_rate=cfg.sampling_rate))

        for row in ds_so:
            if so_sec >= speechocean_budget or accumulated_total >= target_open_sec:
                break
            raw_text = str(row.get("text") or "").strip()
            norm = normalize_for_training(raw_text, casing=cfg.casing)
            if len(norm.split()) < 2:
                continue
            audio_info = row["audio"]
            wav = _resample_if_needed(
                audio_info["array"], int(audio_info["sampling_rate"]), cfg.sampling_rate
            )
            dur = len(wav) / cfg.sampling_rate
            if dur < cfg.min_duration_sec or dur > cfg.max_duration_sec:
                continue
            flac_bytes = _encode_flac_bytes(wav, cfg.sampling_rate)
            cut_id = f"open_so762_{so_idx:06d}"
            spk = f"so762_{row.get('speaker', 'unk')}"
            cut_obj = _build_labeled_monocut(
                cut_id=cut_id,
                duration_sec=dur,
                num_samples=len(wav),
                sampling_rate=cfg.sampling_rate,
                text=norm,
                speaker=spk,
                raw_text=raw_text,
                label_source="speechocean762_human",
                custom={
                    "source": "speechocean762",
                    "license": "CC-BY-4.0",
                    "speaker_hash": spk,
                    "stage": "stage6_labeled_ready",
                },
            )
            so_idx += 1
            so_sec += dur
            accumulated_total += dur
            yield cut_obj, flac_bytes, "speechocean762"
        logger.info("Added %.2fh (%d cuts) from Speechocean762.", so_sec / 3600.0, so_idx)
    except Exception as exc:
        logger.warning("Could not stream mispeech/speechocean762 (falling back to LibriSpeech): %s", exc)

    # Source 2: openslr/librispeech_asr clean train.100 (CC-BY 4.0)
    remaining = target_open_sec - accumulated_total
    if remaining <= 60.0:
        return

    ls_sec = 0.0
    ls_idx = 0
    try:
        logger.info(
            "Streaming LibriSpeech train.100 (CC-BY-4.0) up to %.2fh...",
            remaining / 3600.0,
        )
        ds_ls = load_dataset(
            "openslr/librispeech_asr",
            "clean",
            split="train.100",
            streaming=True,
            token=hf_token,
        ).cast_column("audio", Audio(sampling_rate=cfg.sampling_rate))

        for row in ds_ls:
            if ls_sec >= remaining:
                break
            raw_text = str(row.get("text") or "").strip()
            norm = normalize_for_training(raw_text, casing=cfg.casing)
            if len(norm.split()) < 2:
                continue
            audio_info = row["audio"]
            wav = _resample_if_needed(
                audio_info["array"], int(audio_info["sampling_rate"]), cfg.sampling_rate
            )
            dur = len(wav) / cfg.sampling_rate
            if dur < cfg.min_duration_sec or dur > cfg.max_duration_sec:
                continue
            flac_bytes = _encode_flac_bytes(wav, cfg.sampling_rate)
            cut_id = f"open_libri_{ls_idx:06d}"
            spk = f"libri_{row.get('speaker_id', 'unk')}"
            cut_obj = _build_labeled_monocut(
                cut_id=cut_id,
                duration_sec=dur,
                num_samples=len(wav),
                sampling_rate=cfg.sampling_rate,
                text=norm,
                speaker=spk,
                raw_text=raw_text,
                label_source="librispeech_human",
                custom={
                    "source": "librispeech_clean_100",
                    "license": "CC-BY-4.0",
                    "speaker_hash": spk,
                    "stage": "stage6_labeled_ready",
                },
            )
            ls_idx += 1
            ls_sec += dur
            accumulated_total += dur
            yield cut_obj, flac_bytes, "librispeech_clean_100"
        logger.info("Added %.2fh (%d cuts) from LibriSpeech train.100.", ls_sec / 3600.0, ls_idx)
    except Exception as exc:
        logger.warning("Could not stream openslr/librispeech_asr: %s", exc)


class _ShardWriter:
    """Streaming Lhotse Shar writer enforcing 1-to-1 order between cuts JSONL and recording TAR."""

    def __init__(self, split_dir: Path, shard_size: int) -> None:
        self.split_dir = split_dir
        self.split_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.shard_idx = 0
        self.count_in_shard = 0
        self.total_cuts = 0
        self.total_sec = 0.0
        self._cf: Any = None
        self._tf: Any = None

    def _open_next(self) -> None:
        self._close_current()
        cuts_path = self.split_dir / f"cuts.{self.shard_idx:06d}.jsonl.gz"
        tar_path = self.split_dir / f"recording.{self.shard_idx:06d}.tar"
        self._cf = gzip.open(cuts_path, "wt", encoding="utf-8")
        self._tf = tarfile.open(tar_path, "w")
        self.count_in_shard = 0

    def _close_current(self) -> None:
        if self._cf is not None:
            self._cf.close()
            self._cf = None
        if self._tf is not None:
            self._tf.close()
            self._tf = None
            self.shard_idx += 1

    def write(self, cut_obj: dict[str, Any], flac_bytes: bytes) -> None:
        if self._cf is None or self.count_in_shard >= self.shard_size:
            self._open_next()
        self._cf.write(json.dumps(cut_obj, ensure_ascii=False) + "\n")
        # Native Lhotse Shar recording tar expects (audio_file, json_manifest) pairs
        info = tarfile.TarInfo(name=f"{cut_obj['id']}.flac")
        info.size = len(flac_bytes)
        self._tf.addfile(info, io.BytesIO(flac_bytes))

        rec_bytes = (json.dumps(cut_obj["recording"], ensure_ascii=False) + "\n").encode("utf-8")
        meta_info = tarfile.TarInfo(name=f"{cut_obj['id']}.json")
        meta_info.size = len(rec_bytes)
        self._tf.addfile(meta_info, io.BytesIO(rec_bytes))

        self.count_in_shard += 1
        self.total_cuts += 1
        self.total_sec += float(cut_obj["duration"])

    def close(self) -> dict[str, Any]:
        self._close_current()
        return {
            "num_shards": self.shard_idx,
            "num_cuts": self.total_cuts,
            "hours": round(self.total_sec / 3600.0, 4),
        }


def build_labeled_shar_dataset(
    *,
    stitched_dir: Path,
    labels_dir: Path,
    output_shar_dir: Path,
    review_csv_dir: Path,
    cfg: Optional[MixPublishConfig] = None,
    gold_csv_overrides: Optional[dict[str, Path]] = None,
    hf_token: Optional[str] = None,
) -> dict[str, Any]:
    """Execute Steps 5 & 6: Template Cap + Open English Mixing + Gold CSV export + Final Lhotse Shar."""
    cfg = cfg or MixPublishConfig()
    output_shar_dir.mkdir(parents=True, exist_ok=True)
    review_csv_dir.mkdir(parents=True, exist_ok=True)
    gold_csv_overrides = gold_csv_overrides or {}

    summary: dict[str, Any] = {
        "splits": {},
        "template_cap": {},
        "open_english_mix": {},
        "gold_review_csvs": {},
    }

    for split in ("valid", "test", "train"):
        in_split_dir = stitched_dir / split
        lbl_split_dir = labels_dir / split
        if not in_split_dir.exists() or not lbl_split_dir.exists():
            logger.warning("Skipping missing split %s", split)
            continue

        labels_map = _load_split_labels(lbl_split_dir)

        # Export Excel-friendly Gold Review CSV for valid & test
        if split in ("valid", "test"):
            csv_path = review_csv_dir / f"{split}_gold_review.csv"
            export_gold_review_csv(
                split=split,
                stitched_split_dir=in_split_dir,
                labels_map=labels_map,
                out_csv_path=csv_path,
            )
            summary["gold_review_csvs"][split] = str(csv_path)

        # Collect metadata for selection / capping
        all_cuts_meta: list[dict[str, Any]] = []
        shard_pairs: list[tuple[Path, Path]] = []
        for cpath in sorted(in_split_dir.glob("cuts.*.jsonl.gz")):
            idx = next(int(p) for p in cpath.name.split(".") if p.isdigit())
            tpath = in_split_dir / f"recording.{idx:06d}.tar"
            shard_pairs.append((cpath, tpath))
            with gzip.open(cpath, "rt", encoding="utf-8") as cf:
                for line in cf:
                    line = line.strip()
                    if line:
                        all_cuts_meta.append(json.loads(line))

        gold_overrides: dict[str, tuple[bool, str]] = {}
        if split in gold_csv_overrides and gold_csv_overrides[split].exists():
            gold_overrides = _load_gold_overrides(gold_csv_overrides[split], cfg.casing)
            logger.info("Loaded %d human Gold overrides for %s", len(gold_overrides), split)

        selected_train_ids: Optional[set[str]] = None
        if split == "train":
            selected_train_ids, cap_report = select_train_ids_with_template_cap(
                all_cuts_meta, labels_map, cfg.max_template_count
            )
            summary["template_cap"] = cap_report

        writer = _ShardWriter(output_shar_dir / split, shard_size=cfg.shard_size)
        vn_sec = 0.0
        vn_cuts = 0

        for cpath, tpath in shard_pairs:
            # Load cut metadata for this shard
            shard_cuts: list[dict[str, Any]] = []
            with gzip.open(cpath, "rt", encoding="utf-8") as cf:
                for line in cf:
                    line = line.strip()
                    if line:
                        shard_cuts.append(json.loads(line))

            # Identify kept cuts in this shard before reading tar
            kept_in_shard: list[tuple[dict[str, Any], str, str, str]] = []
            for cut in shard_cuts:
                cid = cut["id"]
                lbl = labels_map.get(cid)
                if cid in gold_overrides:
                    keep_flag, norm_text = gold_overrides[cid]
                    if not keep_flag:
                        continue
                    raw_text = (lbl or {}).get("raw_text") or norm_text
                    src = "human_gold_csv"
                else:
                    if not lbl or lbl.get("status") != "labeled_ok":
                        continue
                    if selected_train_ids is not None and cid not in selected_train_ids:
                        continue
                    norm_text = (lbl.get("final_text") or "").strip()
                    if not norm_text:
                        continue
                    raw_text = lbl.get("raw_text") or norm_text
                    src = "consensus_2teacher"
                kept_in_shard.append((cut, norm_text, raw_text, src))

            if not kept_in_shard:
                continue

            needed_ids = {c["id"] for c, _, _, _ in kept_in_shard}
            tar_bytes: dict[str, bytes] = {}
            with tarfile.open(tpath, "r") as tf:
                for member in tf.getmembers():
                    if not member.isfile() or not member.name.endswith(".flac"):
                        continue
                    stem = Path(member.name).stem
                    if stem in needed_ids:
                        fobj = tf.extractfile(member)
                        if fobj is not None:
                            tar_bytes[stem] = fobj.read()

            for cut, norm_text, raw_text, label_source in kept_in_shard:
                cid = cut["id"]
                flac_bytes = tar_bytes.get(cid)
                if flac_bytes is None:
                    logger.warning("Missing FLAC bytes for %s in %s", cid, tpath.name)
                    continue
                lbl = labels_map.get(cid, {})
                custom = dict(cut.get("custom") or {})
                custom.update(
                    {
                        "source": "edupia_vn_kids",
                        "detected_lang": lbl.get("detected_lang"),
                        "lang_prob": lbl.get("lang_prob"),
                        "teacher_wer": lbl.get("teacher_wer"),
                        "teacher1_model": lbl.get("teacher1_model"),
                        "teacher2_model": lbl.get("teacher2_model"),
                        "stage": "stage6_labeled_ready",
                    }
                )
                rec = cut.get("recording") or {}
                labeled_cut = _build_labeled_monocut(
                    cut_id=cid,
                    duration_sec=float(cut["duration"]),
                    num_samples=int(rec.get("num_samples") or round(float(cut["duration"]) * cfg.sampling_rate)),
                    sampling_rate=int(rec.get("sampling_rate") or cfg.sampling_rate),
                    text=norm_text,
                    speaker=str(custom.get("speaker_hash") or "unknown"),
                    raw_text=raw_text,
                    label_source=label_source,
                    custom=custom,
                )
                writer.write(labeled_cut, flac_bytes)
                vn_cuts += 1
                vn_sec += float(cut["duration"])

        # Step 5B: Mix commercial-friendly Open English into train split only
        open_stats: dict[str, dict[str, Any]] = {}
        if split == "train" and cfg.open_mix_ratio > 0.0 and vn_sec > 0.0:
            ratio = min(max(cfg.open_mix_ratio, 0.0), 0.5)
            target_open_sec = vn_sec * ratio / (1.0 - ratio)
            for open_cut, flac_bytes, src_name in iter_open_english_cuts(
                target_open_sec=target_open_sec,
                cfg=cfg,
                hf_token=hf_token,
            ):
                writer.write(open_cut, flac_bytes)
                st = open_stats.setdefault(src_name, {"cuts": 0, "sec": 0.0})
                st["cuts"] += 1
                st["sec"] += float(open_cut["duration"])

            summary["open_english_mix"] = {
                "target_ratio": ratio,
                "target_open_hours": round(target_open_sec / 3600.0, 4),
                "vn_kids_train_hours": round(vn_sec / 3600.0, 4),
                "sources": {
                    k: {"cuts": v["cuts"], "hours": round(v["sec"] / 3600.0, 4)}
                    for k, v in open_stats.items()
                },
            }

        split_res = writer.close()
        split_res["vn_kids_cuts"] = vn_cuts
        split_res["vn_kids_hours"] = round(vn_sec / 3600.0, 4)
        summary["splits"][split] = split_res
        logger.info(
            "Built final labeled Shar [%s]: %d cuts (%.2fh total, %.2fh VN kids, %d shards)",
            split,
            split_res["num_cuts"],
            split_res["hours"],
            split_res["vn_kids_hours"],
            split_res["num_shards"],
        )

    return summary


def upload_labeled_shar_to_private_hf(
    *,
    shar_dir: Path,
    repo_id: str,
    report: dict[str, Any],
    batch_id: str,
    create_tag: Optional[str] = None,
    token: Optional[str] = None,
    replace_splits: bool = True,
) -> str:
    """Publish training-ready Lhotse Shar shards to a strictly PRIVATE Hugging Face dataset repo."""
    from huggingface_hub import HfApi

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    hf_token = token or os.getenv("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN is required to upload labeled dataset to Hugging Face Hub.")

    api = HfApi(token=hf_token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=True,
        exist_ok=True,
    )
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    if not info.private:
        raise RuntimeError(
            f"Refusing to upload private student dataset to public Hugging Face repo '{repo_id}'!"
        )

    (shar_dir / f"phase_b_report_{batch_id}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    readme = shar_dir / "README.md"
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
            "- pseudo-labeled\n"
            "---\n\n"
            f"# {repo_id}\n\n"
            "Private training-ready **Lhotse Shar** dataset for Vietnamese children's English ASR.\n\n"
            "## Pipeline Provenance (Phase B — Steps 3.5 to 6)\n"
            "- **Step 3.5:** Adjacent VAD segments stitched per document (natural sentence length).\n"
            "- **Step 4:** 2-Teacher Consensus Pseudo-Labeling (`faster-whisper large-v3-turbo` + `Parakeet-TDT-0.6B-v2`) + English Language ID filter.\n"
            "- **Step 5:** Template capping on `train` + 20% commercial-friendly open English mixing (`Speechocean762` + `LibriSpeech`, CC-BY 4.0).\n"
            "- **Step 6:** Standardized ALL-UPPERCASE transcripts (Vietnamese diacritics stripped) matching pretrained icefall English 500-BPE Zipformer.\n"
        ),
        encoding="utf-8",
    )

    delete_patterns = ["train/*", "valid/*", "test/*"] if replace_splits else None
    logger.info("Uploading labeled Lhotse Shar %s -> hf://datasets/%s", shar_dir, repo_id)
    api.upload_folder(
        folder_path=str(shar_dir),
        repo_id=repo_id,
        repo_type="dataset",
        delete_patterns=delete_patterns,
        commit_message=f"Publish Phase B labeled Lhotse Shar ({batch_id})",
    )

    if create_tag:
        try:
            api.delete_tag(repo_id=repo_id, repo_type="dataset", tag=create_tag)
        except Exception:
            pass
        api.create_tag(
            repo_id=repo_id,
            repo_type="dataset",
            tag=create_tag,
            revision="main",
            exist_ok=True,
        )
        logger.info("Tagged HF dataset %s with %s (pointing to latest main)", repo_id, create_tag)

    return f"https://huggingface.co/datasets/{repo_id}"
