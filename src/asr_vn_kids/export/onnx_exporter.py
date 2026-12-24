from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from asr_vn_kids.config import PipelineConfig
from asr_vn_kids.data.hf_shar import download_base_model
from asr_vn_kids.storage.minio_store import MinioCheckpointStore

logger = logging.getLogger(__name__)


def _average_checkpoints(ckpt_paths: list[Path], output_path: Path) -> Path:
    import torch

    if len(ckpt_paths) == 1:
        shutil.copy2(ckpt_paths[0], output_path)
        return output_path

    avg_state = None
    for path in ckpt_paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt["model"] if "model" in ckpt else ckpt
        if avg_state is None:
            avg_state = {k: v.clone().float() if v.is_floating_point() else v.clone() for k, v in state.items()}
        else:
            for k, v in state.items():
                if v.is_floating_point():
                    avg_state[k] += v.float()
    assert avg_state is not None
    n = float(len(ckpt_paths))
    for k, v in avg_state.items():
        if v.is_floating_point():
            avg_state[k] = v / n
    torch.save({"model": avg_state}, output_path)
    logger.info("Averaged %d checkpoints -> %s", len(ckpt_paths), output_path)
    return output_path


def export_zipformer_to_onnx(
    cfg: PipelineConfig,
    checkpoint_path: Optional[Path] = None,
    use_best: bool = True,
) -> Path:
    """Export trained offline Zipformer PyTorch checkpoint(s) to sherpa-onnx FP32 + INT8 bundle."""
    icefall_dir = Path(cfg.icefall_dir)
    export_script = icefall_dir / "egs" / "librispeech" / "ASR" / "zipformer" / "export-onnx.py"
    if not export_script.exists():
        raise FileNotFoundError(f"icefall export-onnx.py not found at {export_script}")

    work_dir = Path(cfg.work_dir)
    exp_dir = work_dir / "exp" / cfg.experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(cfg.export.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_artifacts = download_base_model(cfg.base_model, work_dir / "base_model")
    minio_store = MinioCheckpointStore(cfg.minio) if cfg.minio.is_configured else None

    # Resolve source checkpoint(s)
    selected_ckpts: list[Path] = []
    if checkpoint_path is not None:
        selected_ckpts = [checkpoint_path]
    elif minio_store is not None:
        latest_state = minio_store.get_latest_state()
        if use_best and latest_state and latest_state.best_checkpoint_key:
            best_local = exp_dir / "best.pt"
            minio_store.download_checkpoint(latest_state.best_checkpoint_key, best_local)
            selected_ckpts = [best_local]
        else:
            keys = minio_store.list_recent_checkpoints(limit=cfg.export.avg_checkpoints)
            for idx, key in enumerate(keys):
                local_p = exp_dir / f"avg_src_{idx}.pt"
                minio_store.download_checkpoint(key, local_p)
                selected_ckpts.append(local_p)
    else:
        local_ckpts = sorted(exp_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        selected_ckpts = local_ckpts[: cfg.export.avg_checkpoints]

    if not selected_ckpts:
        raise FileNotFoundError("No checkpoints found locally or in MinIO for ONNX export.")

    export_epoch = 999
    target_ckpt = exp_dir / f"epoch-{export_epoch}.pt"
    _average_checkpoints(selected_ckpts, target_ckpt)

    m = cfg.model
    cmd = [
        sys.executable,
        str(export_script),
        "--exp-dir", str(exp_dir),
        "--tokens", str(base_artifacts.tokens_path),
        "--epoch", str(export_epoch),
        "--avg", "1",
        "--use-averaged-model", "0",
        "--causal", "1" if m.causal else "0",
        "--use-transducer", "1" if m.use_transducer else "0",
        "--use-ctc", "1" if m.use_ctc else "0",
        "--num-encoder-layers", m.num_encoder_layers,
        "--downsampling-factor", m.downsampling_factor,
        "--feedforward-dim", m.feedforward_dim,
        "--num-heads", m.num_heads,
        "--encoder-dim", m.encoder_dim,
        "--query-head-dim", m.query_head_dim,
        "--value-head-dim", m.value_head_dim,
        "--pos-head-dim", m.pos_head_dim,
        "--pos-dim", str(m.pos_dim),
        "--encoder-unmasked-dim", m.encoder_unmasked_dim,
        "--cnn-module-kernel", m.cnn_module_kernel,
        "--decoder-dim", str(m.decoder_dim),
        "--joiner-dim", str(m.joiner_dim),
        "--context-size", str(m.context_size),
    ]
    env = dict(**{"PYTHONPATH": str(icefall_dir)}, **__import__("os").environ)
    logger.info("Running icefall ONNX export: %s", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)

    # Collect exported FP32 + INT8 artifacts into clean sherpa-onnx deployment bundle
    exported_files: dict[str, str] = {}
    for role in ("encoder", "decoder", "joiner"):
        fp32_src = exp_dir / f"{role}-epoch-{export_epoch}-avg-1.onnx"
        int8_src = exp_dir / f"{role}-epoch-{export_epoch}-avg-1.int8.onnx"
        if fp32_src.exists():
            dst = out_dir / f"{role}.onnx"
            shutil.copy2(fp32_src, dst)
            exported_files[f"{role}_fp32"] = dst.name
        if int8_src.exists():
            dst_i8 = out_dir / f"{role}.int8.onnx"
            shutil.copy2(int8_src, dst_i8)
            exported_files[f"{role}_int8"] = dst_i8.name

    # If icefall did not emit int8 automatically and quantize_int8 is enabled, quantize now
    if cfg.export.quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        for role in ("encoder", "decoder", "joiner"):
            fp32_dst = out_dir / f"{role}.onnx"
            int8_dst = out_dir / f"{role}.int8.onnx"
            if fp32_dst.exists() and not int8_dst.exists():
                quantize_dynamic(
                    model_input=str(fp32_dst),
                    model_output=str(int8_dst),
                    weight_type=QuantType.QInt8,
                )
                exported_files[f"{role}_int8"] = int8_dst.name

    shutil.copy2(base_artifacts.tokens_path, out_dir / "tokens.txt")
    exported_files["tokens"] = "tokens.txt"

    manifest = {
        "experiment_name": cfg.experiment_name,
        "base_model": cfg.base_model.hf_repo_id,
        "causal": cfg.model.causal,
        "source_checkpoints": [p.name for p in selected_ckpts],
        "files": exported_files,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("ONNX deployment bundle ready at %s", out_dir)

    if cfg.export.upload_to_minio and minio_store is not None:
        minio_store.ensure_bucket()
        uploaded = minio_store.upload_directory(out_dir, remote_subdir="onnx")
        logger.info("Uploaded %d ONNX bundle files to MinIO.", len(uploaded))

    return out_dir
