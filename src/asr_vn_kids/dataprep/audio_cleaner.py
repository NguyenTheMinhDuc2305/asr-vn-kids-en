from __future__ import annotations

import logging
import math
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

SILERO_VAD_ONNX_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)


@dataclass
class CleaningThresholds:
    sample_rate: int = 16000
    min_mean_db: float = -35.0
    min_peak_db: float = -24.0
    max_clip_ratio: float = 0.02
    vad_threshold: float = 0.45
    vad_min_silence_sec: float = 0.45
    vad_min_speech_sec: float = 0.35
    segment_min_sec: float = 1.5
    segment_max_sec: float = 15.0
    segment_pad_sec: float = 0.20
    merge_gap_sec: float = 0.80
    min_speech_ratio: float = 0.35
    min_snr_db: float = 10.0
    http_timeout_sec: int = 45


@dataclass
class CleanedSegment:
    segment_id: str
    start_sec: float
    end_sec: float
    duration_sec: float
    audio_relpath: str
    mean_db: float
    peak_db: float
    snr_db: float
    speech_ratio: float


@dataclass
class DocumentCleanResult:
    status: str  # extracted | failed_404 | failed_decode | rejected_quality | rejected_no_speech
    error_detail: Optional[str] = None
    mean_db: Optional[float] = None
    peak_db: Optional[float] = None
    clip_ratio: Optional[float] = None
    raw_duration_sec: float = 0.0
    kept_speech_sec: float = 0.0
    segments: list[CleanedSegment] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.segments is None:
            self.segments = []


def ensure_silero_vad_model(cache_dir: Optional[Path] = None) -> Path:
    """Download the 2MB silero_vad.onnx model once for sherpa-onnx C++ CPU VAD."""
    target_dir = cache_dir or (Path.home() / ".cache" / "asr-vn-kids")
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / "silero_vad.onnx"
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path

    tmp_path = model_path.with_suffix(".onnx.part")
    logger.info("Downloading silero_vad.onnx -> %s", model_path)
    req = urllib.request.Request(SILERO_VAD_ONNX_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        tmp_path.write_bytes(resp.read())
    tmp_path.replace(model_path)
    return model_path


def compute_signal_stats(samples: np.ndarray) -> tuple[float, float, float]:
    """Compute (mean_db, peak_db, clip_ratio) on float32 mono waveform in [-1, 1]."""
    if samples.size == 0:
        return -120.0, -120.0, 0.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    peak = float(np.max(np.abs(samples)))
    clip_ratio = float(np.mean(np.abs(samples) >= 0.995))
    mean_db = 20.0 * math.log10(max(rms, 1e-6))
    peak_db = 20.0 * math.log10(max(peak, 1e-6))
    return round(mean_db, 2), round(peak_db, 2), round(clip_ratio, 5)


def estimate_segment_snr_db(
    samples: np.ndarray,
    full_audio_noise_rms: Optional[float] = None,
    frame_len: int = 320,
) -> float:
    """Estimate SNR (dB) of a speech segment using frame energy percentiles / document noise floor."""
    if samples.size < frame_len * 2:
        return 0.0
    n_frames = samples.size // frame_len
    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    speech_rms = float(np.percentile(frame_rms, 85))
    local_noise_rms = float(np.percentile(frame_rms, 10))
    noise_rms = local_noise_rms
    if full_audio_noise_rms is not None and full_audio_noise_rms > 1e-6:
        noise_rms = min(local_noise_rms, full_audio_noise_rms) if local_noise_rms > 1e-6 else full_audio_noise_rms
    snr = 20.0 * math.log10(max(speech_rms, 1e-6) / max(noise_rms, 1e-6))
    return round(snr, 2)


def run_silero_vad_intervals(
    samples: np.ndarray,
    vad_model_path: Path,
    thresholds: CleaningThresholds,
) -> list[tuple[float, float]]:
    """Run Silero VAD via sherpa-onnx and return raw speech (start_sec, end_sec) intervals."""
    import sherpa_onnx

    sr = thresholds.sample_rate
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(vad_model_path)
    cfg.silero_vad.threshold = thresholds.vad_threshold
    cfg.silero_vad.min_silence_duration = thresholds.vad_min_silence_sec
    cfg.silero_vad.min_speech_duration = thresholds.vad_min_speech_sec
    # Allow VAD to find natural pauses up to 25s; we split >15s at lowest-energy troughs ourselves
    cfg.silero_vad.max_speech_duration = max(thresholds.segment_max_sec + 10.0, 25.0)
    cfg.silero_vad.window_size = 512
    cfg.sample_rate = sr
    cfg.num_threads = 1
    cfg.provider = "cpu"

    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=180)
    win = cfg.silero_vad.window_size
    audio = np.ascontiguousarray(samples, dtype=np.float32)

    for offset in range(0, len(audio), win):
        chunk = audio[offset : offset + win]
        if len(chunk) < win:
            chunk = np.pad(chunk, (0, win - len(chunk)))
        vad.accept_waveform(chunk)
    vad.flush()

    intervals: list[tuple[float, float]] = []
    while not vad.empty():
        seg = vad.front
        start_sec = float(seg.start) / sr
        end_sec = start_sec + len(seg.samples) / sr
        intervals.append((start_sec, end_sec))
        vad.pop()
    return intervals


def _find_lowest_energy_cut(
    samples: np.ndarray,
    sr: int,
    window_start_sec: float,
    window_end_sec: float,
    frame_ms: int = 120,
    hop_ms: int = 20,
) -> float:
    """Find the quietest pause inside [window_start_sec, window_end_sec] to avoid mid-word splits."""
    s_idx = max(0, int(window_start_sec * sr))
    e_idx = min(len(samples), int(window_end_sec * sr))
    frame_len = max(1, int(sr * frame_ms / 1000))
    hop_len = max(1, int(sr * hop_ms / 1000))
    if e_idx - s_idx <= frame_len:
        return (window_start_sec + window_end_sec) / 2.0

    best_pos = (s_idx + e_idx) // 2
    best_energy = float("inf")
    for pos in range(s_idx, e_idx - frame_len + 1, hop_len):
        seg = samples[pos : pos + frame_len]
        energy = float(np.mean(np.square(seg, dtype=np.float64)))
        if energy < best_energy:
            best_energy = energy
            best_pos = pos + frame_len // 2
    return best_pos / sr


def merge_and_bound_intervals(
    raw_intervals: list[tuple[float, float]],
    total_duration: float,
    thresholds: CleaningThresholds,
    samples: Optional[np.ndarray] = None,
) -> list[tuple[float, float, float]]:
    """Merge nearby VAD intervals into [segment_min_sec, segment_max_sec] utterances.

    Avoids mid-word cuts by splitting long intervals at the lowest-energy pause trough.
    Returns list of (padded_start, padded_end, speech_ratio).
    """
    if not raw_intervals:
        return []

    # Soft target when merging multiple intervals so sentences stay natural (~<= 12s)
    merge_target_max = min(thresholds.segment_max_sec, 12.0)

    groups: list[list[tuple[float, float]]] = [[raw_intervals[0]]]
    for s, e in raw_intervals[1:]:
        cur_start = groups[-1][0][0]
        prev_end = groups[-1][-1][1]
        if (s - prev_end) <= thresholds.merge_gap_sec and (e - cur_start) <= merge_target_max:
            groups[-1].append((s, e))
        else:
            groups.append([(s, e)])

    bounded: list[tuple[float, float, float]] = []
    for idx_g, grp in enumerate(groups):
        g_start = grp[0][0]
        g_end = grp[-1][1]
        speech_sum = sum(e - s for s, e in grp)

        # Avoid padding past midpoint into neighbor speech groups
        prev_bound = (groups[idx_g - 1][-1][1] + g_start) / 2.0 if idx_g > 0 else 0.0
        next_bound = (
            (g_end + groups[idx_g + 1][0][0]) / 2.0
            if idx_g + 1 < len(groups)
            else total_duration
        )
        pad_start = max(prev_bound, g_start - thresholds.segment_pad_sec)
        pad_end = min(next_bound, g_end + thresholds.segment_pad_sec)
        dur = pad_end - pad_start
        if dur < thresholds.segment_min_sec:
            continue

        if dur > thresholds.segment_max_sec:
            t = pad_start
            while t < pad_end:
                remaining = pad_end - t
                if remaining <= thresholds.segment_max_sec:
                    t_end = pad_end
                elif samples is not None:
                    win_lo = t + max(thresholds.segment_min_sec + 2.0, thresholds.segment_max_sec * 0.55)
                    win_hi = min(pad_end, t + thresholds.segment_max_sec)
                    t_end = _find_lowest_energy_cut(samples, thresholds.sample_rate, win_lo, win_hi)
                else:
                    t_end = min(pad_end, t + thresholds.segment_max_sec)
                sub_dur = t_end - t
                if sub_dur >= thresholds.segment_min_sec:
                    ratio = min(1.0, speech_sum / max(dur, 1e-6))
                    bounded.append((round(t, 4), round(t_end, 4), round(ratio, 3)))
                if t_end <= t:
                    break
                t = t_end
        else:
            ratio = min(1.0, speech_sum / max(dur, 1e-6))
            bounded.append((round(pad_start, 4), round(pad_end, 4), round(ratio, 3)))

    return bounded


def clean_audio_waveform(
    samples: np.ndarray,
    *,
    doc_id: str,
    split: str,
    audio_out_root: Path,
    vad_model_path: Path,
    thresholds: CleaningThresholds,
    is_free_trial: bool = False,
) -> DocumentCleanResult:
    """Run Steps 2-3 (signal quality gate + Silero VAD + SNR filter + 16kHz mono FLAC export)."""
    sr = thresholds.sample_rate
    total_duration = len(samples) / sr
    mean_db, peak_db, clip_ratio = compute_signal_stats(samples)

    if mean_db < thresholds.min_mean_db or peak_db < thresholds.min_peak_db:
        return DocumentCleanResult(
            status="rejected_quality",
            error_detail=f"too_quiet(mean={mean_db}dB,peak={peak_db}dB)",
            mean_db=mean_db,
            peak_db=peak_db,
            clip_ratio=clip_ratio,
            raw_duration_sec=total_duration,
        )
    if clip_ratio > thresholds.max_clip_ratio:
        return DocumentCleanResult(
            status="rejected_quality",
            error_detail=f"clipping(ratio={clip_ratio})",
            mean_db=mean_db,
            peak_db=peak_db,
            clip_ratio=clip_ratio,
            raw_duration_sec=total_duration,
        )

    raw_intervals = run_silero_vad_intervals(samples, vad_model_path, thresholds)
    if not raw_intervals:
        return DocumentCleanResult(
            status="rejected_no_speech",
            error_detail="vad_empty",
            mean_db=mean_db,
            peak_db=peak_db,
            clip_ratio=clip_ratio,
            raw_duration_sec=total_duration,
        )

    # Estimate document-level non-speech noise floor from samples outside VAD intervals
    mask = np.ones(len(samples), dtype=bool)
    for s, e in raw_intervals:
        mask[int(s * sr) : int(e * sr)] = False
    non_speech = samples[mask]
    doc_noise_rms: Optional[float] = None
    if non_speech.size >= sr // 4:
        doc_noise_rms = float(np.sqrt(np.mean(np.square(non_speech, dtype=np.float64))))

    # For free_trial_video_service, avoid merging separate parent/child repetition turns
    local_thresh = thresholds
    if is_free_trial:
        local_thresh = CleaningThresholds(
            **{
                **thresholds.__dict__,
                "merge_gap_sec": 0.15,
                "segment_min_sec": 0.8,
                "segment_max_sec": 6.0,
            }
        )

    bounded = merge_and_bound_intervals(raw_intervals, total_duration, local_thresh, samples=samples)
    if not bounded:
        return DocumentCleanResult(
            status="rejected_no_speech",
            error_detail="all_vad_segments_too_short",
            mean_db=mean_db,
            peak_db=peak_db,
            clip_ratio=clip_ratio,
            raw_duration_sec=total_duration,
        )

    split_audio_dir = audio_out_root / split
    split_audio_dir.mkdir(parents=True, exist_ok=True)

    kept_segments: list[CleanedSegment] = []
    kept_sec = 0.0

    for idx, (start_sec, end_sec, speech_ratio) in enumerate(bounded):
        if speech_ratio < local_thresh.min_speech_ratio:
            continue
        seg_samples = samples[int(start_sec * sr) : int(end_sec * sr)]
        seg_mean_db, seg_peak_db, seg_clip = compute_signal_stats(seg_samples)
        if seg_mean_db < local_thresh.min_mean_db or seg_clip > local_thresh.max_clip_ratio:
            continue

        snr_db = estimate_segment_snr_db(seg_samples, full_audio_noise_rms=doc_noise_rms)
        if snr_db < local_thresh.min_snr_db:
            continue

        seg_id = f"{doc_id}_{idx:03d}"
        rel_path = f"{split}/{seg_id}.flac"
        out_path = audio_out_root / rel_path
        sf.write(str(out_path), seg_samples, sr, format="FLAC", subtype="PCM_16")

        dur = len(seg_samples) / sr
        kept_sec += dur
        kept_segments.append(
            CleanedSegment(
                segment_id=seg_id,
                start_sec=start_sec,
                end_sec=end_sec,
                duration_sec=round(dur, 4),
                audio_relpath=rel_path,
                mean_db=seg_mean_db,
                peak_db=seg_peak_db,
                snr_db=snr_db,
                speech_ratio=speech_ratio,
            )
        )

    if not kept_segments:
        return DocumentCleanResult(
            status="rejected_quality",
            error_detail="all_segments_filtered_by_snr_or_volume",
            mean_db=mean_db,
            peak_db=peak_db,
            clip_ratio=clip_ratio,
            raw_duration_sec=total_duration,
        )

    return DocumentCleanResult(
        status="extracted",
        mean_db=mean_db,
        peak_db=peak_db,
        clip_ratio=clip_ratio,
        raw_duration_sec=total_duration,
        kept_speech_sec=round(kept_sec, 4),
        segments=kept_segments,
    )


def download_and_clean_document(
    *,
    url: str,
    doc_id: str,
    collection: str,
    split: str,
    audio_out_root: Path,
    vad_model_path: Path,
    thresholds: CleaningThresholds,
) -> DocumentCleanResult:
    """Download media to a temp file, extract 16kHz mono audio via ffmpeg, delete temp media, and run Steps 2-3."""
    with tempfile.TemporaryDirectory(prefix=f"asr_{doc_id}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        ext = Path(url.split("?")[0]).suffix or ".bin"
        raw_media = tmp_path / f"input{ext}"
        wav_16k = tmp_path / "audio_16k.wav"

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=thresholds.http_timeout_sec) as resp:
                if resp.status != 200:
                    return DocumentCleanResult(status="failed_404", error_detail=f"http_{resp.status}")
                with raw_media.open("wb") as out_f:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
        except Exception as exc:
            msg = str(exc)
            status = "failed_404" if "404" in msg or "403" in msg else "failed_download"
            return DocumentCleanResult(status=status, error_detail=msg[:200])

        # Extract audio stream only (-vn) -> 16kHz mono 16-bit PCM WAV
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_media),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(thresholds.sample_rate),
            "-sample_fmt",
            "s16",
            str(wav_16k),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        # Immediately remove heavy video file before running VAD
        raw_media.unlink(missing_ok=True)

        if proc.returncode != 0 or not wav_16k.exists():
            return DocumentCleanResult(
                status="failed_decode",
                error_detail=(proc.stderr or "ffmpeg_failed").strip()[:200],
            )

        try:
            samples, sr = sf.read(str(wav_16k), dtype="float32")
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
        except Exception as exc:
            return DocumentCleanResult(status="failed_decode", error_detail=str(exc)[:200])

        return clean_audio_waveform(
            samples,
            doc_id=doc_id,
            split=split,
            audio_out_root=audio_out_root,
            vad_model_path=vad_model_path,
            thresholds=thresholds,
            is_free_trial=(collection == "free_trial_video_service"),
        )
