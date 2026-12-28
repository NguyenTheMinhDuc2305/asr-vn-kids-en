from __future__ import annotations

import ctypes
import gc
import inspect
import logging
import os
import re
import signal
import sys
import time
from pathlib import Path
from typing import Any, Optional

from asr_vn_kids.config import PipelineConfig
from asr_vn_kids.data.hf_shar import download_base_model, download_shar_dataset
from asr_vn_kids.data.shar_datamodule import build_shar_dataloaders
from asr_vn_kids.storage.minio_store import LatestState, MinioCheckpointStore
from asr_vn_kids.training.wandb_logger import WandbTracker

logger = logging.getLogger(__name__)

EXIT_CODE_RAM_RECYCLE = 42


def _ensure_icefall_on_path(icefall_dir: Path) -> Path:
    recipe_dir = icefall_dir / "egs" / "librispeech" / "ASR" / "zipformer"
    if not recipe_dir.exists():
        raise FileNotFoundError(
            f"icefall Zipformer recipe not found at {recipe_dir}. "
            "Run scripts/setup_colab_env.py or clone https://github.com/k2-fsa/icefall first."
        )
    for p in (str(icefall_dir), str(recipe_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return recipe_dir


def _detect_bpe_casing(sp) -> str:
    """Detect whether the SentencePiece vocabulary expects UPPERCASE or lowercase English text."""
    upper_count = 0
    lower_count = 0
    for idx in range(min(sp.get_piece_size(), 500)):
        piece = sp.id_to_piece(idx)
        if piece.startswith("<") and piece.endswith(">"):
            continue
        for ch in piece:
            if ch.isalpha():
                if ch.isupper():
                    upper_count += 1
                elif ch.islower():
                    lower_count += 1
    return "upper" if upper_count >= lower_count else "lower"


def _normalize_text(text: str, casing: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.upper() if casing == "upper" else text.lower()


def _build_icefall_params(cfg: PipelineConfig, sp, exp_dir: Path):
    import argparse
    import train as icefall_train  # from icefall/egs/librispeech/ASR/zipformer/train.py

    params = icefall_train.get_params()
    if hasattr(icefall_train, "add_model_arguments"):
        model_parser = argparse.ArgumentParser()
        icefall_train.add_model_arguments(model_parser)
        params.update(vars(model_parser.parse_args([])))

    m = cfg.model
    t = cfg.training

    params.exp_dir = exp_dir
    params.vocab_size = sp.get_piece_size()
    params.blank_id = sp.piece_to_id("<blk>") if sp.piece_to_id("<blk>") >= 0 else 0
    params.unk_id = sp.unk_id()
    params.feature_dim = 80

    # Architecture (must match base pretrained checkpoint)
    params.causal = m.causal
    params.chunk_size = getattr(params, "chunk_size", "16,32,64,-1")
    params.left_context_frames = getattr(params, "left_context_frames", "64,128,256,-1")
    params.use_transducer = m.use_transducer
    params.use_ctc = m.use_ctc
    params.use_attention_decoder = False
    params.use_cr_ctc = False
    params.num_encoder_layers = m.num_encoder_layers
    params.downsampling_factor = m.downsampling_factor
    params.feedforward_dim = m.feedforward_dim
    params.num_heads = m.num_heads
    params.encoder_dim = m.encoder_dim
    params.query_head_dim = m.query_head_dim
    params.value_head_dim = m.value_head_dim
    params.pos_head_dim = m.pos_head_dim
    params.pos_dim = m.pos_dim
    params.encoder_unmasked_dim = m.encoder_unmasked_dim
    params.cnn_module_kernel = m.cnn_module_kernel
    params.decoder_dim = m.decoder_dim
    params.joiner_dim = m.joiner_dim
    params.context_size = m.context_size

    # Optimization & loss params
    params.num_epochs = t.num_epochs
    params.base_lr = t.base_lr
    params.lr_epochs = t.lr_epochs
    params.lr_batches = t.lr_batches
    params.warm_step = t.warm_step
    params.use_fp16 = t.use_fp16
    params.simple_loss_scale = t.simple_loss_scale
    params.prune_range = t.prune_range
    params.lm_scale = t.lm_scale
    params.am_scale = t.am_scale
    params.spec_aug_time_warp_factor = 80
    params.batch_idx_train = 0
    return params


def _call_model_forward(model, feature, feature_lens, y, params, is_training: bool):
    """Call icefall Zipformer model.forward while staying resilient to minor upstream kwarg changes."""
    sig = inspect.signature(model.forward)
    kwargs: dict[str, Any] = {
        "x": feature,
        "x_lens": feature_lens,
        "y": y,
        "prune_range": params.prune_range,
        "am_scale": params.am_scale,
        "lm_scale": params.lm_scale,
    }
    if "use_cr_ctc" in sig.parameters:
        kwargs["use_cr_ctc"] = False
    if "use_spec_aug" in sig.parameters:
        kwargs["use_spec_aug"] = False

    outputs = model(**kwargs)
    if isinstance(outputs, tuple):
        simple_loss = outputs[0]
        pruned_loss = outputs[1]
        ctc_loss = outputs[2] if len(outputs) > 2 else None
    else:
        raise RuntimeError(f"Unexpected Zipformer model output type: {type(outputs)}")
    return simple_loss, pruned_loss, ctc_loss


def _compute_total_loss(simple_loss, pruned_loss, ctc_loss, params, batch_idx_train: int):
    warm_step = max(1, int(params.warm_step))
    s = float(params.simple_loss_scale)
    simple_scale = s if batch_idx_train >= warm_step else 1.0 - (batch_idx_train / warm_step) * (1.0 - s)
    pruned_scale = 1.0 if batch_idx_train >= warm_step else 0.1 + 0.9 * (batch_idx_train / warm_step)

    loss = 0.0
    if params.use_transducer:
        loss = loss + simple_scale * simple_loss + pruned_scale * pruned_loss
    if params.use_ctc and ctc_loss is not None:
        loss = loss + 0.3 * ctc_loss
    return loss


def _get_process_rss_gb() -> float:
    """Read current Linux process RSS (GB) from /proc/self/status without external deps."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def _trim_memory(clear_cuda: bool = False) -> None:
    """Reclaim Python objects and ask glibc to return freed heap arenas to Linux OS."""
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
    if clear_cuda:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _prune_local_checkpoints(exp_dir: Path, keep_last_k: int, protected: set[Path]) -> None:
    if keep_last_k <= 0:
        return
    ckpts = sorted(
        (p for p in exp_dir.glob("checkpoint-step-*.pt") if p not in protected),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old_ckpt in ckpts[keep_last_k:]:
        logger.info("Removing old local checkpoint %s", old_ckpt)
        old_ckpt.unlink(missing_ok=True)


def run_finetune(
    cfg: PipelineConfig,
    skip_download: bool = False,
    max_ram_gb: float = 8.5,
) -> int:
    """Main offline Zipformer finetuning orchestration loop with MinIO auto-resume and W&B logging.

    Returns 0 on normal completion, or EXIT_CODE_RAM_RECYCLE (42) if process RAM exceeds `max_ram_gb`
    after cleanly saving a checkpoint so the supervisor can respawn a fresh low-RAM worker.
    """
    # Prevent Intel oneDNN / MKLDNN from caching unbounded CPU conv1d descriptors
    # for every variable-length PerturbSpeed / Fbank audio utterance!
    os.environ.setdefault("LRU_CACHE_CAPACITY", "1")
    os.environ.setdefault("DNNL_PRIMITIVE_CACHE_CAPACITY", "1")

    import k2
    import lhotse
    import sentencepiece as spm
    import torch

    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = False
    torch.set_num_threads(1)
    lhotse.set_caching_enabled(False)
    try:
        lhotse.set_current_audio_backend("LibsndfileBackend")
    except Exception:
        pass

    icefall_dir = Path(cfg.icefall_dir)
    _ensure_icefall_on_path(icefall_dir)
    import train as icefall_train

    try:
        from optim import Eden, ScaledAdam
    except ImportError:
        from icefall.optim import Eden, ScaledAdam

    get_param_groups = getattr(icefall_train, "get_parameter_groups_with_lrs", None)
    if get_param_groups is None:
        from icefall.utils import get_parameter_groups_with_lrs as get_param_groups

    def _amp_autocast(enabled: bool):
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", enabled=enabled)
        return torch.cuda.amp.autocast(enabled=enabled)

    def _make_grad_scaler(enabled: bool):
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            return torch.amp.GradScaler("cuda", enabled=enabled)
        return torch.cuda.amp.GradScaler(enabled=enabled)

    work_dir = Path(cfg.work_dir)
    exp_dir = work_dir / "exp" / cfg.experiment_name
    base_cache_dir = work_dir / "base_model"
    exp_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.training.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Running Zipformer offline finetune on device=%s", device)

    # 1. Pull Lhotse Shar dataset + base pretrained English Zipformer from Hugging Face
    if not skip_download:
        download_shar_dataset(cfg.data)
    base_artifacts = download_base_model(cfg.base_model, base_cache_dir)

    sp = spm.SentencePieceProcessor()
    sp.load(str(base_artifacts.bpe_model_path))
    casing = _detect_bpe_casing(sp)
    logger.info("Loaded BPE model (%d pieces, detected casing=%s)", sp.get_piece_size(), casing)

    # 2. Initialize MinIO store & check for previous checkpoint to auto-resume
    minio_store: Optional[MinioCheckpointStore] = None
    latest_state: Optional[LatestState] = None
    if cfg.minio.is_configured:
        minio_store = MinioCheckpointStore(cfg.minio)
        minio_store.ensure_bucket()
        latest_state = minio_store.get_latest_state()
        if latest_state:
            logger.info(
                "Found existing MinIO checkpoint to resume: %s (epoch=%d, step=%d)",
                latest_state.checkpoint_key,
                latest_state.epoch,
                latest_state.global_step,
            )
    else:
        logger.warning("MinIO is not configured; checkpoints will only be saved locally in %s", exp_dir)

    # 3. Initialize W&B (reusing previous wandb_run_id if resuming from MinIO!)
    tracker = WandbTracker(cfg, resume_run_id=latest_state.wandb_run_id if latest_state else None)

    # 4. Build icefall Zipformer model, ScaledAdam optimizer, Eden scheduler
    params = _build_icefall_params(cfg, sp, exp_dir)
    model = icefall_train.get_model(params).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    logger.info("Zipformer model initialized: %.2fM parameters", num_params / 1e6)

    optimizer = ScaledAdam(
        get_param_groups(model, lr=params.base_lr, include_names=True),
        lr=params.base_lr,
        clipping_scale=2.0,
    )
    scheduler = Eden(optimizer, params.lr_batches, params.lr_epochs)
    scaler = _make_grad_scaler(enabled=(cfg.training.use_fp16 and device.type == "cuda"))

    start_epoch = 1
    global_step = 0
    batch_idx_train = 0
    best_valid_loss = float("inf")

    if latest_state is not None and minio_store is not None:
        local_resume_path = exp_dir / latest_state.checkpoint_filename
        if not local_resume_path.exists():
            minio_store.download_checkpoint(latest_state.checkpoint_key, local_resume_path)
        ckpt = torch.load(local_resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            for opt_state in optimizer.state.values():
                if isinstance(opt_state, dict):
                    for k, v in opt_state.items():
                        if isinstance(v, torch.Tensor):
                            opt_state[k] = v.to(device)
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "grad_scaler" in ckpt and ckpt["grad_scaler"] is not None:
            scaler.load_state_dict(ckpt["grad_scaler"])
        start_epoch = int(ckpt.get("epoch", latest_state.epoch))
        if latest_state.checkpoint_filename.startswith("epoch-"):
            start_epoch += 1
        global_step = int(ckpt.get("global_step", latest_state.global_step))
        batch_idx_train = int(ckpt.get("batch_idx_train", latest_state.batch_idx_train))
        # Ensure epoch advances properly even when mid-epoch RAM recycles occur
        approx_steps_per_epoch = 520
        inferred_epoch = 1 + (global_step // approx_steps_per_epoch)
        start_epoch = max(start_epoch, inferred_epoch)
        if latest_state.best_valid_loss is not None:
            best_valid_loss = float(latest_state.best_valid_loss)
        del ckpt
        _trim_memory(clear_cuda=True)
        logger.info(
            "Resumed full training state from %s (start_epoch=%d, step=%d, best_valid_loss=%.4f, ram=%.2fGB)",
            local_resume_path.name,
            start_epoch,
            global_step,
            best_valid_loss,
            _get_process_rss_gb(),
        )
    else:
        logger.info("Loading pretrained English Zipformer weights from %s", base_artifacts.checkpoint_path)
        base_ckpt = torch.load(base_artifacts.checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = base_ckpt["model"] if "model" in base_ckpt else base_ckpt
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        del base_ckpt, state_dict
        _trim_memory(clear_cuda=True)
        logger.info(
            "Pretrained weights loaded (missing=%d, unexpected=%d, ram=%.2fGB)",
            len(missing),
            len(unexpected),
            _get_process_rss_gb(),
        )

    train_loader, valid_loader = build_shar_dataloaders(
        cfg.data,
        seed=cfg.training.seed + global_step,
    )

    # Graceful shutdown hook for Colab preemption / KeyboardInterrupt
    stop_requested = {"flag": False}

    def _handle_stop(signum, _frame):
        logger.warning("Received signal %s; saving emergency checkpoint before exit...", signum)
        stop_requested["flag"] = True

    signal.signal(signal.SIGTERM, _handle_stop)

    def _save_and_sync(epoch: int, is_best: bool = False, tag: Optional[str] = None) -> Path:
        filename = tag or f"checkpoint-step-{global_step:07d}.pt"
        ckpt_path = exp_dir / filename
        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "grad_scaler": scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "batch_idx_train": batch_idx_train,
            "best_valid_loss": best_valid_loss if best_valid_loss < float("inf") else None,
        }
        torch.save(payload, ckpt_path)
        del payload
        _trim_memory(clear_cuda=False)
        logger.info("Saved local checkpoint %s (ram=%.2fGB)", ckpt_path, _get_process_rss_gb())
        if minio_store is not None:
            minio_store.upload_checkpoint(
                ckpt_path,
                epoch=epoch,
                global_step=global_step,
                batch_idx_train=batch_idx_train,
                best_valid_loss=best_valid_loss if best_valid_loss < float("inf") else None,
                is_best=is_best,
                wandb_run_id=tracker.run_id,
                keep_last_k=cfg.training.keep_last_k_remote,
            )
        _prune_local_checkpoints(
            exp_dir,
            keep_last_k=cfg.training.keep_last_k_local,
            protected={ckpt_path},
        )
        _trim_memory(clear_cuda=True)
        return ckpt_path

    def _evaluate_valid() -> dict[str, float]:
        model.eval()
        total_loss = 0.0
        total_simple = 0.0
        total_pruned = 0.0
        total_frames = 0
        with torch.no_grad():
            for batch in valid_loader:
                feature = batch["inputs"].to(device)
                supervisions = batch["supervisions"]
                feature_lens = supervisions["num_frames"].to(device)
                texts = [_normalize_text(t, casing) for t in supervisions["text"]]
                y_ids = sp.encode(texts, out_type=int)
                y = k2.RaggedTensor(y_ids).to(device)
                with _amp_autocast(enabled=(cfg.training.use_fp16 and device.type == "cuda")):
                    s_loss, p_loss, c_loss = _call_model_forward(
                        model, feature, feature_lens, y, params, is_training=False
                    )
                    loss = _compute_total_loss(s_loss, p_loss, c_loss, params, batch_idx_train)
                frames = int(feature_lens.sum().item())
                total_loss += float(loss.item())
                total_simple += float(s_loss.item())
                total_pruned += float(p_loss.item())
                total_frames += max(1, frames)
        model.train()
        _trim_memory(clear_cuda=True)
        return {
            "valid/loss": total_loss / max(1, total_frames),
            "valid/simple_loss": total_simple / max(1, total_frames),
            "valid/pruned_loss": total_pruned / max(1, total_frames),
        }

    if hasattr(icefall_train, "set_batch_count"):
        # Keep Zipformer2 ScheduledFloat modules in converged regime during finetuning
        icefall_train.set_batch_count(model, 100000.0 + float(batch_idx_train))

    last_save_time = time.monotonic()
    save_interval_sec = cfg.training.save_every_n_minutes * 60
    approx_steps_per_epoch = 520
    max_total_steps = cfg.training.num_epochs * approx_steps_per_epoch
    exit_code = 0

    try:
        if global_step >= max_total_steps or start_epoch > cfg.training.num_epochs:
            logger.info(
                "Target training budget already reached (step=%d/%d, epoch=%d/%d); exiting cleanly.",
                global_step,
                max_total_steps,
                start_epoch,
                cfg.training.num_epochs,
            )
            return 0

        if global_step == 0:
            init_valid = _evaluate_valid()
            best_valid_loss = init_valid["valid/loss"]
            logger.info("Baseline pretrained validation @ step=0: valid/loss=%.4f", best_valid_loss)
            tracker.log(init_valid, step=0)
            tracker.log_summary({"baseline_valid_loss": best_valid_loss, "best_valid_loss": best_valid_loss})

        for epoch in range(start_epoch, cfg.training.num_epochs + 1):
            model.train()
            if hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            scheduler.step_epoch(epoch - 1)
            logger.info("=== Starting Epoch %d / %d (step %d / %d) ===", epoch, cfg.training.num_epochs, global_step, max_total_steps)

            for batch in train_loader:
                if stop_requested["flag"]:
                    _save_and_sync(epoch=epoch)
                    return 0

                if batch_idx_train % 10 == 0 and hasattr(icefall_train, "set_batch_count"):
                    icefall_train.set_batch_count(model, 100000.0 + float(batch_idx_train))

                feature = batch["inputs"].to(device)
                supervisions = batch["supervisions"]
                feature_lens = supervisions["num_frames"].to(device)
                texts = [_normalize_text(t, casing) for t in supervisions["text"]]
                y_ids = sp.encode(texts, out_type=int)
                if any(len(seq) == 0 for seq in y_ids):
                    continue
                y = k2.RaggedTensor(y_ids).to(device)

                optimizer.zero_grad()
                with _amp_autocast(enabled=(cfg.training.use_fp16 and device.type == "cuda")):
                    s_loss, p_loss, c_loss = _call_model_forward(
                        model, feature, feature_lens, y, params, is_training=True
                    )
                    loss = _compute_total_loss(s_loss, p_loss, c_loss, params, batch_idx_train)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                batch_idx_train += 1
                global_step += 1
                params.batch_idx_train = batch_idx_train
                scheduler.step_batch(batch_idx_train)

                frames = max(1, int(feature_lens.sum().item()))
                loss_val = float(loss.item()) / frames
                simple_val = float(s_loss.item()) / frames
                pruned_val = float(p_loss.item()) / frames
                del batch, feature, supervisions, feature_lens, y, s_loss, p_loss, c_loss, loss

                if global_step % 50 == 0:
                    _trim_memory(clear_cuda=False)

                if global_step % cfg.training.log_interval == 0:
                    cur_lr = float(max(scheduler.get_last_lr()))
                    rss_gb = _get_process_rss_gb()
                    vram_gb = (
                        torch.cuda.memory_allocated(device) / (1024.0**3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    metrics = {
                        "train/loss": loss_val,
                        "train/simple_loss": simple_val,
                        "train/pruned_loss": pruned_val,
                        "train/lr": cur_lr,
                        "train/epoch": epoch,
                        "sys/ram_gb": round(rss_gb, 3),
                        "sys/vram_gb": round(vram_gb, 3),
                    }
                    logger.info(
                        "epoch=%d step=%d loss=%.4f simple=%.4f pruned=%.4f lr=%.6f ram=%.2fGB vram=%.2fGB",
                        epoch,
                        global_step,
                        metrics["train/loss"],
                        metrics["train/simple_loss"],
                        metrics["train/pruned_loss"],
                        cur_lr,
                        rss_gb,
                        vram_gb,
                    )
                    tracker.log(metrics, step=global_step)

                # Periodic validation
                is_best = False
                if global_step % cfg.training.valid_interval == 0:
                    valid_metrics = _evaluate_valid()
                    val_loss = valid_metrics["valid/loss"]
                    logger.info("Validation @ step=%d: valid/loss=%.4f", global_step, val_loss)
                    tracker.log(valid_metrics, step=global_step)
                    if val_loss < best_valid_loss:
                        best_valid_loss = val_loss
                        is_best = True
                        tracker.log_summary({"best_valid_loss": best_valid_loss})

                # Periodic checkpoint + MinIO sync (by step, time, or new best)
                elapsed = time.monotonic() - last_save_time
                if (
                    is_best
                    or (global_step % cfg.training.save_every_n_steps == 0)
                    or (save_interval_sec > 0 and elapsed >= save_interval_sec)
                ):
                    _save_and_sync(epoch=epoch, is_best=is_best)
                    last_save_time = time.monotonic()

                # Stop cleanly once total step budget is reached (even across mid-epoch RAM recycles)
                if global_step >= max_total_steps:
                    valid_metrics = _evaluate_valid()
                    val_loss = valid_metrics["valid/loss"]
                    is_best = val_loss < best_valid_loss
                    if is_best:
                        best_valid_loss = val_loss
                        tracker.log_summary({"best_valid_loss": best_valid_loss})
                    tracker.log({**valid_metrics, "train/epoch": epoch}, step=global_step)
                    logger.info(
                        "Reached target max_total_steps=%d: final valid/loss=%.4f (best=%.4f)",
                        max_total_steps,
                        val_loss,
                        best_valid_loss,
                    )
                    _save_and_sync(epoch=cfg.training.num_epochs, is_best=is_best, tag=f"epoch-{cfg.training.num_epochs}.pt")
                    return 0

                # RAM watchdog: cleanly checkpoint & recycle worker before Linux OOM killer (-9)
                if max_ram_gb > 0 and global_step % 25 == 0:
                    cur_rss = _get_process_rss_gb()
                    if cur_rss >= max_ram_gb:
                        effective_epoch = max(epoch, 1 + (global_step // approx_steps_per_epoch))
                        logger.warning(
                            "Process RSS %.2fGB >= %.2fGB limit at epoch=%d step=%d; "
                            "saving checkpoint and recycling worker process cleanly...",
                            cur_rss,
                            max_ram_gb,
                            effective_epoch,
                            global_step,
                        )
                        _save_and_sync(epoch=effective_epoch, is_best=False)
                        exit_code = EXIT_CODE_RAM_RECYCLE
                        return exit_code

            # End-of-epoch validation and checkpoint sync
            logger.info(
                "Finished epoch %d training batches (step=%d); running end-of-epoch validation...",
                epoch,
                global_step,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
            valid_metrics = _evaluate_valid()
            val_loss = valid_metrics["valid/loss"]
            is_best = val_loss < best_valid_loss
            if is_best:
                best_valid_loss = val_loss
                tracker.log_summary({"best_valid_loss": best_valid_loss})
            tracker.log({**valid_metrics, "train/epoch": epoch}, step=global_step)
            logger.info("End of epoch %d: valid/loss=%.4f (best=%.4f)", epoch, val_loss, best_valid_loss)
            _save_and_sync(epoch=epoch, is_best=is_best, tag=f"epoch-{epoch}.pt")
            last_save_time = time.monotonic()
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user; saving checkpoint to MinIO...")
        _save_and_sync(epoch=epoch if "epoch" in locals() else start_epoch)
    finally:
        tracker.finish()
    return exit_code
