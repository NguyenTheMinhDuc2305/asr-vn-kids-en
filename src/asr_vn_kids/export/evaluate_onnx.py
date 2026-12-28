from __future__ import annotations

import logging
import re
import time
from pathlib import Path

from asr_vn_kids.config import PipelineConfig
from asr_vn_kids.data.hf_shar import discover_shar_fields

logger = logging.getLogger(__name__)


def _norm_eval(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9'\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def evaluate_onnx_bundle(
    cfg: PipelineConfig,
    onnx_dir: Path,
    precision: str = "int8",
    num_threads: int = 4,
    max_samples: int = 0,
) -> dict[str, float]:
    """Evaluate exported sherpa-onnx Zipformer bundle on CPU against Lhotse Shar test split."""
    import jiwer
    import numpy as np
    import sherpa_onnx
    from lhotse import CutSet

    suffix = ".int8.onnx" if precision == "int8" else ".onnx"
    encoder = onnx_dir / f"encoder{suffix}"
    decoder = onnx_dir / f"decoder{suffix}"
    joiner = onnx_dir / f"joiner{suffix}"
    tokens = onnx_dir / "tokens.txt"

    for f in (encoder, decoder, joiner, tokens):
        if not f.exists():
            raise FileNotFoundError(f"Missing ONNX bundle file: {f}")

    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(encoder),
        decoder=str(decoder),
        joiner=str(joiner),
        tokens=str(tokens),
        num_threads=num_threads,
        sample_rate=cfg.data.sampling_rate,
        feature_dim=80,
        decoding_method="modified_beam_search",
        max_active_paths=4,
        provider="cpu",
    )

    test_dir = Path(cfg.data.local_dir) / cfg.data.test_subdir
    fields = discover_shar_fields(test_dir, require_features=False)
    cuts = CutSet.from_shar(fields=fields, shuffle_shards=False)

    refs: list[str] = []
    hyps: list[str] = []
    examples: list[tuple[str, str, str]] = []
    total_audio_sec = 0.0
    total_infer_sec = 0.0

    for idx, cut in enumerate(cuts):
        if max_samples > 0 and idx >= max_samples:
            break
        if not cut.supervisions or not cut.supervisions[0].text:
            continue
        samples = cut.load_audio()
        if samples.ndim == 2:
            samples = samples.mean(axis=0)
        samples = np.ascontiguousarray(samples, dtype=np.float32)

        t0 = time.perf_counter()
        stream = recognizer.create_stream()
        stream.accept_waveform(cfg.data.sampling_rate, samples)
        recognizer.decode_stream(stream)
        total_infer_sec += time.perf_counter() - t0
        total_audio_sec += len(samples) / cfg.data.sampling_rate

        ref_norm = _norm_eval(cut.supervisions[0].text)
        hyp_norm = _norm_eval(stream.result.text)
        refs.append(ref_norm)
        hyps.append(hyp_norm)
        if len(examples) < 5:
            examples.append((cut.id, ref_norm.upper(), hyp_norm.upper()))

    wer = float(jiwer.wer(refs, hyps)) if refs else 1.0
    cer = float(jiwer.cer(refs, hyps)) if refs else 1.0
    rtf = total_infer_sec / max(total_audio_sec, 1e-6)
    result = {
        f"eval_{precision}/wer": round(wer, 4),
        f"eval_{precision}/cer": round(cer, 4),
        f"eval_{precision}/rtf_cpu": round(rtf, 4),
        f"eval_{precision}/samples": float(len(refs)),
        f"eval_{precision}/audio_seconds": round(total_audio_sec, 2),
    }
    logger.info(
        "[%s CPU] samples=%d WER=%.2f%% CER=%.2f%% RTF=%.4f (%.1fx realtime)",
        precision.upper(),
        len(refs),
        wer * 100,
        cer * 100,
        rtf,
        1.0 / max(rtf, 1e-6),
    )
    for cid, r_txt, h_txt in examples:
        logger.info("  [%s sample %s]\n    REF: %s\n    HYP: %s", precision.upper(), cid, r_txt, h_txt)
    return result
