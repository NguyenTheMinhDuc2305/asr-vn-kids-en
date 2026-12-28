from __future__ import annotations

import logging
import os
from typing import Any, Optional

from asr_vn_kids.config import PipelineConfig

logger = logging.getLogger(__name__)


class WandbTracker:
    """Thin Weights & Biases wrapper that persists/resumes run_id across Colab sessions."""

    def __init__(self, cfg: PipelineConfig, resume_run_id: Optional[str] = None) -> None:
        self.cfg = cfg
        api_key = (os.getenv("WANDB_API_KEY") or os.getenv("WANDB_KEY") or "").strip()
        is_valid_key = bool(api_key) and not api_key.startswith("YOUR_")
        self.enabled = cfg.wandb.enabled and is_valid_key
        self.run = None
        self.run_id: Optional[str] = resume_run_id

        if not cfg.wandb.enabled:
            logger.info("W&B logging disabled via config.")
            return
        if not is_valid_key:
            logger.warning("WANDB_API_KEY not set (or still placeholder); skipping W&B logging.")
            return

        import wandb

        wandb.login(key=api_key, relogin=True)
        self.run = wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.wandb.run_name,
            id=resume_run_id,
            resume="allow",
            tags=cfg.wandb.tags,
            config=cfg.model_dump(exclude={"minio": {"access_key", "secret_key"}}),
        )
        self.run_id = self.run.id
        logger.info(
            "W&B run active: project=%s id=%s resumed=%s",
            cfg.wandb.project,
            self.run_id,
            bool(resume_run_id),
        )

    def log(self, metrics: dict[str, Any], step: Optional[int] = None) -> None:
        if self.run is not None:
            self.run.log(metrics, step=step)

    def log_summary(self, summary: dict[str, Any]) -> None:
        if self.run is not None:
            for k, v in summary.items():
                self.run.summary[k] = v

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
            self.run = None
