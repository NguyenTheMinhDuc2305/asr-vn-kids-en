from __future__ import annotations

import gzip
import io
import json
import logging
import math
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


@dataclass
class StitchConfig:
    max_gap_sec: float = 0.85
    max_stitched_sec: float = 14.0
    min_stitched_sec: float = 1.5
    max_inserted_silence_sec: float = 0.35
    crossfade_ms: float = 10.0
    sampling_rate: int = 16000
    shard_size: int = 1000
    skip_collections: tuple[str, ...] = ("free_trial_video_service",)


@dataclass
class _CutRef:
    cut: dict[str, Any]
    shard_idx: int
    recording_tar: Path


def _parse_shard_index(path: Path) -> int:
    # cuts.000012.jsonl.gz -> 12
    parts = path.name.split(".")
    for part in parts:
        if part.isdigit():
            return int(part)
    raise ValueError(f"Cannot parse shard index from {path.name}")


def _discover_split_shards(split_dir: Path) -> list[tuple[int, Path, Path]]:
    cuts_files = sorted(split_dir.glob("cuts.*.jsonl.gz"))
    shards: list[tuple[int, Path, Path]] = []
    for cpath in cuts_files:
        idx = _parse_shard_index(cpath)
        tpath = split_dir / f"recording.{idx:06d}.tar"
        if not tpath.exists():
            raise FileNotFoundError(f"Missing matching recording tar for {cpath}: {tpath}")
        shards.append((idx, cpath, tpath))
    return shards


def _concat_waveforms_smooth(
    waveforms: list[np.ndarray],
    gaps_sec: list[float],
    cfg: StitchConfig,
) -> np.ndarray:
    """Concatenate adjacent audio segments with smooth silence/crossfade and no clicks."""
    if len(waveforms) == 1:
        return np.ascontiguousarray(waveforms[0], dtype=np.float32)

    sr = cfg.sampling_rate
    fade_samples = max(1, int(round(sr * cfg.crossfade_ms / 1000.0)))
    out = np.ascontiguousarray(waveforms[0], dtype=np.float32)

    for seg, gap in zip(waveforms[1:], gaps_sec):
        seg = np.ascontiguousarray(seg, dtype=np.float32)
        if len(seg) == 0:
            continue
        if gap > 0.02:
            # Cap inserted pause to avoid long empty silence while preserving natural rhythm
            sil_sec = min(gap, cfg.max_inserted_silence_sec)
            sil_n = int(round(sil_sec * sr))
            f = min(fade_samples, len(out) // 4, len(seg) // 4)
            if f > 1:
                ramp_out = np.linspace(1.0, 0.0, f, dtype=np.float32)
                ramp_in = np.linspace(0.0, 1.0, f, dtype=np.float32)
                out = out.copy()
                seg = seg.copy()
                out[-f:] *= ramp_out
                seg[:f] *= ramp_in
            silence = np.zeros(sil_n, dtype=np.float32)
            out = np.concatenate([out, silence, seg])
        else:
            # Touching or slightly overlapping padded intervals: short linear crossfade
            f = min(fade_samples, len(out) // 4, len(seg) // 4)
            if f > 1:
                ramp_out = np.linspace(1.0, 0.0, f, dtype=np.float32)
                ramp_in = np.linspace(0.0, 1.0, f, dtype=np.float32)
                blended = out[-f:] * ramp_out + seg[:f] * ramp_in
                out = np.concatenate([out[:-f], blended, seg[f:]])
            else:
                out = np.concatenate([out, seg])
    return out


def _group_doc_cuts(refs: list[_CutRef], cfg: StitchConfig) -> list[list[_CutRef]]:
    """Group consecutive segments from the same doc_id whose pause gap <= max_gap_sec."""
    if not refs:
        return []

    # Sort by original timeline start
    ordered = sorted(
        refs,
        key=lambda r: (
            float((r.cut.get("custom") or {}).get("source_start_sec", 0.0)),
            str(r.cut["id"]),
        ),
    )

    collection = str((ordered[0].cut.get("custom") or {}).get("collection", ""))
    if collection in cfg.skip_collections:
        return [[r] for r in ordered]

    groups: list[list[_CutRef]] = [[ordered[0]]]
    cur_dur = float(ordered[0].cut["duration"])

    for ref in ordered[1:]:
        prev_custom = groups[-1][-1].cut.get("custom") or {}
        cur_custom = ref.cut.get("custom") or {}

        prev_end = prev_custom.get("source_end_sec")
        cur_start = cur_custom.get("source_start_sec")
        seg_dur = float(ref.cut["duration"])

        if prev_end is None or cur_start is None:
            groups.append([ref])
            cur_dur = seg_dur
            continue

        gap = float(cur_start) - float(prev_end)
        inserted_gap = min(max(gap, 0.0), cfg.max_inserted_silence_sec)
        projected_dur = cur_dur + inserted_gap + seg_dur

        if -0.5 <= gap <= cfg.max_gap_sec and projected_dur <= cfg.max_stitched_sec:
            groups[-1].append(ref)
            cur_dur = projected_dur
        else:
            groups.append([ref])
            cur_dur = seg_dur

    return groups


class _TarAudioCache:
    """Tiny LRU cache of extracted audio dicts for up to max_open_tars shards."""

    def __init__(self, max_open_tars: int = 3) -> None:
        self.max_open_tars = max_open_tars
        self._cache: dict[Path, dict[str, bytes]] = {}
        self._order: list[Path] = []

    def get_flac_bytes(self, tar_path: Path, cut_id: str) -> bytes:
        if tar_path not in self._cache:
            if len(self._order) >= self.max_open_tars:
                oldest = self._order.pop(0)
                self._cache.pop(oldest, None)
            members: dict[str, bytes] = {}
            with tarfile.open(tar_path, "r") as tf:
                for member in tf.getmembers():
                    if member.isfile() and member.name.endswith(".flac"):
                        fobj = tf.extractfile(member)
                        if fobj is not None:
                            key = Path(member.name).stem
                            members[key] = fobj.read()
            self._cache[tar_path] = members
            self._order.append(tar_path)
        data = self._cache[tar_path].get(cut_id)
        if data is None:
            raise KeyError(f"Audio {cut_id}.flac not found inside {tar_path}")
        return data


def _write_stitched_shard(
    out_split_dir: Path,
    shard_idx: int,
    entries: list[tuple[dict[str, Any], bytes]],
) -> tuple[Path, Path]:
    cuts_path = out_split_dir / f"cuts.{shard_idx:06d}.jsonl.gz"
    tar_path = out_split_dir / f"recording.{shard_idx:06d}.tar"
    with gzip.open(cuts_path, "wt", encoding="utf-8") as cf, tarfile.open(tar_path, "w") as tf:
        for cut_obj, flac_bytes in entries:
            cf.write(json.dumps(cut_obj, ensure_ascii=False) + "\n")
            info = tarfile.TarInfo(name=f"{cut_obj['id']}.flac")
            info.size = len(flac_bytes)
            tf.addfile(info, io.BytesIO(flac_bytes))
    return cuts_path, tar_path


def stitch_split_shar(
    input_split_dir: Path,
    output_split_dir: Path,
    cfg: Optional[StitchConfig] = None,
) -> dict[str, Any]:
    """Step 3.5: Stitch over-fragmented adjacent VAD segments per doc_id into full utterances.

    Reads Stage 1-3 Lhotse Shar shards from `input_split_dir` and writes stitched Shar shards
    into `output_split_dir`, preserving exact Lhotse MonoCut schema + provenance metadata.
    """
    cfg = cfg or StitchConfig()
    output_split_dir.mkdir(parents=True, exist_ok=True)
    shards = _discover_split_shards(input_split_dir)
    if not shards:
        return {
            "input_segments": 0,
            "output_segments": 0,
            "input_hours": 0.0,
            "output_hours": 0.0,
            "avg_input_sec": 0.0,
            "avg_output_sec": 0.0,
            "num_shards": 0,
        }

    # 1. Load metadata for all cuts in split (lightweight JSONL) and group by doc_id
    by_doc: dict[str, list[_CutRef]] = defaultdict(list)
    input_count = 0
    input_sec = 0.0

    for shard_idx, cuts_path, tar_path in shards:
        with gzip.open(cuts_path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                cut = json.loads(line)
                custom = cut.get("custom") or {}
                doc_id = str(custom.get("doc_id") or cut["id"])
                by_doc[doc_id].append(_CutRef(cut=cut, shard_idx=shard_idx, recording_tar=tar_path))
                input_count += 1
                input_sec += float(cut["duration"])

    # Order docs by earliest shard index so TarAudioCache hits nearly 100% sequentially
    ordered_docs = sorted(by_doc.items(), key=lambda kv: (min(r.shard_idx for r in kv[1]), kv[0]))

    cache = _TarAudioCache(max_open_tars=3)
    pending_entries: list[tuple[dict[str, Any], bytes]] = []
    out_shard_idx = 0
    output_count = 0
    output_sec = 0.0
    stitched_groups_merged = 0

    for doc_id, refs in ordered_docs:
        groups = _group_doc_cuts(refs, cfg)
        for g_idx, grp in enumerate(groups):
            if len(grp) == 1:
                ref = grp[0]
                cut = ref.cut
                dur = float(cut["duration"])
                if dur < cfg.min_stitched_sec:
                    continue
                flac_bytes = cache.get_flac_bytes(ref.recording_tar, cut["id"])
                new_cut = json.loads(json.dumps(cut))
                new_custom = new_cut.setdefault("custom", {})
                new_custom["source_segment_ids"] = [cut["id"]]
                new_custom["num_stitched"] = 1
                new_custom["stage"] = "stage3_5_stitched"
                pending_entries.append((new_cut, flac_bytes))
                output_count += 1
                output_sec += dur
            else:
                stitched_groups_merged += 1
                waveforms: list[np.ndarray] = []
                gaps: list[float] = []
                prev_end: Optional[float] = None
                for ref in grp:
                    raw = cache.get_flac_bytes(ref.recording_tar, ref.cut["id"])
                    samples, sr = sf.read(io.BytesIO(raw), dtype="float32")
                    if samples.ndim > 1:
                        samples = samples.mean(axis=1)
                    if sr != cfg.sampling_rate:
                        raise ValueError(
                            f"Unexpected sample rate {sr} != {cfg.sampling_rate} in {ref.cut['id']}"
                        )
                    waveforms.append(samples)
                    cur_custom = ref.cut.get("custom") or {}
                    cur_start = float(cur_custom.get("source_start_sec", 0.0))
                    if prev_end is not None:
                        gaps.append(cur_start - prev_end)
                    prev_end = float(cur_custom.get("source_end_sec", cur_start + float(ref.cut["duration"])))

                merged_wav = _concat_waveforms_smooth(waveforms, gaps, cfg)
                dur = len(merged_wav) / cfg.sampling_rate
                if dur < cfg.min_stitched_sec:
                    continue

                buf = io.BytesIO()
                sf.write(buf, merged_wav, cfg.sampling_rate, format="FLAC", subtype="PCM_16")
                flac_bytes = buf.getvalue()

                first_custom = grp[0].cut.get("custom") or {}
                last_custom = grp[-1].cut.get("custom") or {}
                new_id = f"{doc_id}_s{g_idx:03d}"

                rms = float(np.sqrt(np.mean(np.square(merged_wav, dtype=np.float64))))
                peak = float(np.max(np.abs(merged_wav))) if merged_wav.size else 0.0
                mean_db = round(20.0 * math.log10(max(rms, 1e-6)), 2)
                peak_db = round(20.0 * math.log10(max(peak, 1e-6)), 2)

                dur_sum = sum(float(r.cut["duration"]) for r in grp)
                snr_vals = [
                    float((r.cut.get("custom") or {}).get("snr_db", 15.0)) * float(r.cut["duration"])
                    for r in grp
                ]
                avg_snr = round(sum(snr_vals) / max(dur_sum, 1e-6), 2)

                new_cut = {
                    "id": new_id,
                    "start": 0.0,
                    "duration": round(dur, 4),
                    "channel": 0,
                    "type": "MonoCut",
                    "supervisions": [],
                    "recording": {
                        "id": new_id,
                        "sources": [{"type": "shar", "channels": [0], "source": ""}],
                        "sampling_rate": cfg.sampling_rate,
                        "num_samples": len(merged_wav),
                        "duration": round(dur, 4),
                        "channel_ids": [0],
                    },
                    "custom": {
                        "doc_id": doc_id,
                        "collection": first_custom.get("collection"),
                        "speaker_hash": first_custom.get("speaker_hash"),
                        "grade": first_custom.get("grade"),
                        "topic_name": first_custom.get("topic_name"),
                        "pronunciation_score": first_custom.get("pronunciation_score"),
                        "batch_id": first_custom.get("batch_id"),
                        "source_start_sec": first_custom.get("source_start_sec"),
                        "source_end_sec": last_custom.get("source_end_sec"),
                        "source_segment_ids": [r.cut["id"] for r in grp],
                        "num_stitched": len(grp),
                        "mean_db": mean_db,
                        "peak_db": peak_db,
                        "snr_db": avg_snr,
                        "speech_ratio": first_custom.get("speech_ratio"),
                        "stage": "stage3_5_stitched",
                    },
                }
                pending_entries.append((new_cut, flac_bytes))
                output_count += 1
                output_sec += dur

            if len(pending_entries) >= cfg.shard_size:
                _write_stitched_shard(output_split_dir, out_shard_idx, pending_entries)
                pending_entries.clear()
                out_shard_idx += 1

    if pending_entries:
        _write_stitched_shard(output_split_dir, out_shard_idx, pending_entries)
        pending_entries.clear()
        out_shard_idx += 1

    stats = {
        "input_segments": input_count,
        "output_segments": output_count,
        "stitched_groups_merged": stitched_groups_merged,
        "input_hours": round(input_sec / 3600.0, 4),
        "output_hours": round(output_sec / 3600.0, 4),
        "avg_input_sec": round(input_sec / max(input_count, 1), 2),
        "avg_output_sec": round(output_sec / max(output_count, 1), 2),
        "num_shards": out_shard_idx,
    }
    logger.info(
        "Stitched %s: %d -> %d segments (avg %.2fs -> %.2fs, %.2fh -> %.2fh, %d shards)",
        input_split_dir.name,
        stats["input_segments"],
        stats["output_segments"],
        stats["avg_input_sec"],
        stats["avg_output_sec"],
        stats["input_hours"],
        stats["output_hours"],
        stats["num_shards"],
    )
    return stats
