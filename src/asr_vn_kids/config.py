from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


class BaseModelConfig(BaseModel):
    hf_repo_id: str = "yfyeung/icefall-asr-gigaspeech-zipformer-2023-10-17"
    bpe_model_path: str = "data/lang_bpe_500/bpe.model"
    tokens_path: str = "data/lang_bpe_500/tokens.txt"
    checkpoint_path: Optional[str] = None


class DataConfig(BaseModel):
    hf_dataset_repo: str = "YOUR_ORG/vn-kids-en-shar"
    hf_revision: str = "main"
    local_dir: str = "/content/data/shar"
    train_subdir: str = "train"
    valid_subdir: str = "valid"
    test_subdir: str = "test"
    sampling_rate: int = 16000
    min_duration: float = 0.5
    max_duration_cut: float = 20.0
    max_duration_batch: float = 180.0
    valid_max_duration_batch: float = 180.0
    num_workers: int = 2
    enable_spec_aug: bool = True
    enable_speed_perturb: bool = True
    precomputed_features: bool = False


class ZipformerModelConfig(BaseModel):
    causal: bool = False
    use_transducer: bool = True
    use_ctc: bool = False
    num_encoder_layers: str = "2,2,3,4,3,2"
    downsampling_factor: str = "1,2,4,8,4,2"
    feedforward_dim: str = "512,768,1024,1536,1024,768"
    num_heads: str = "4,4,4,8,4,4"
    encoder_dim: str = "192,256,384,512,384,256"
    query_head_dim: str = "32"
    value_head_dim: str = "12"
    pos_head_dim: str = "4"
    pos_dim: int = 48
    encoder_unmasked_dim: str = "192,192,256,256,256,192"
    cnn_module_kernel: str = "31,31,15,15,15,31"
    decoder_dim: int = 512
    joiner_dim: int = 512
    context_size: int = 2


class TrainingConfig(BaseModel):
    num_epochs: int = 15
    base_lr: float = 0.0025
    lr_epochs: float = 3.5
    lr_batches: int = 5000
    warm_step: int = 200
    use_fp16: bool = True
    simple_loss_scale: float = 0.5
    prune_range: int = 5
    lm_scale: float = 0.25
    am_scale: float = 0.0
    log_interval: int = 25
    valid_interval: int = 500
    save_every_n_steps: int = 500
    save_every_n_minutes: int = 20
    keep_last_k_local: int = 2
    keep_last_k_remote: int = 5
    seed: int = 42


class MinioConfig(BaseModel):
    endpoint: str = ""
    access_key: str = ""
    secret_key: str = ""
    bucket: str = "asr-training"
    prefix: str = "zipformer-en-vn-kids-v1"
    region: str = "us-east-1"
    verify_ssl: bool = True

    @property
    def is_configured(self) -> bool:
        vals = (self.endpoint, self.access_key, self.secret_key, self.bucket)
        if not all(vals):
            return False
        for v in vals:
            s = v.strip()
            if "YOUR_" in s or "your-domain.com" in s:
                return False
        return True


class WandbConfig(BaseModel):
    enabled: bool = True
    project: str = "asr-vn-kids-en"
    entity: Optional[str] = None
    run_name: str = "zipformer-offline-v1"
    tags: list[str] = Field(default_factory=lambda: ["zipformer", "offline", "vn-kids-en"])


class ExportConfig(BaseModel):
    avg_checkpoints: int = 3
    quantize_int8: bool = True
    opset_version: int = 14
    output_dir: str = "/content/work/onnx_export"
    upload_to_minio: bool = True


class PipelineConfig(BaseModel):
    experiment_name: str = "zipformer-en-vn-kids-v1"
    work_dir: str = "/content/work"
    icefall_dir: str = "/content/third_party/icefall"
    base_model: BaseModelConfig = Field(default_factory=BaseModelConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    model: ZipformerModelConfig = Field(default_factory=ZipformerModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    minio: MinioConfig = Field(default_factory=MinioConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or val == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def load_config(config_path: str | Path) -> PipelineConfig:
    """Load YAML pipeline config and apply environment variable overrides."""
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = PipelineConfig.model_validate(raw)

    # Apply environment variable overrides (populated from Colab notebook placeholders)
    if os.getenv("EXPERIMENT_NAME"):
        cfg.experiment_name = os.environ["EXPERIMENT_NAME"]
    if os.getenv("WORK_DIR"):
        cfg.work_dir = os.environ["WORK_DIR"]
    if os.getenv("ICEFALL_DIR"):
        cfg.icefall_dir = os.environ["ICEFALL_DIR"]

    if os.getenv("HF_DATASET_REPO"):
        cfg.data.hf_dataset_repo = os.environ["HF_DATASET_REPO"]
    if os.getenv("HF_DATASET_REVISION"):
        cfg.data.hf_revision = os.environ["HF_DATASET_REVISION"]
    if os.getenv("DATA_LOCAL_DIR"):
        cfg.data.local_dir = os.environ["DATA_LOCAL_DIR"]

    if os.getenv("BASE_MODEL_HF_REPO"):
        cfg.base_model.hf_repo_id = os.environ["BASE_MODEL_HF_REPO"]

    if os.getenv("MINIO_ENDPOINT"):
        cfg.minio.endpoint = os.environ["MINIO_ENDPOINT"].strip()
    if cfg.minio.endpoint and not cfg.minio.endpoint.startswith(("http://", "https://")):
        secure = _env_bool("MINIO_SECURE", True)
        cfg.minio.endpoint = f"{'https' if secure else 'http'}://{cfg.minio.endpoint}"
    if os.getenv("MINIO_ACCESS_KEY"):
        cfg.minio.access_key = os.environ["MINIO_ACCESS_KEY"].strip()
    if os.getenv("MINIO_SECRET_KEY"):
        cfg.minio.secret_key = os.environ["MINIO_SECRET_KEY"].strip()
    if os.getenv("MINIO_BUCKET") or os.getenv("BUCKET_NAME"):
        cfg.minio.bucket = (os.getenv("MINIO_BUCKET") or os.environ["BUCKET_NAME"]).strip()
    if os.getenv("MINIO_PREFIX"):
        cfg.minio.prefix = os.environ["MINIO_PREFIX"]
    cfg.minio.verify_ssl = _env_bool("MINIO_VERIFY_SSL", cfg.minio.verify_ssl)

    if os.getenv("WANDB_PROJECT"):
        cfg.wandb.project = os.environ["WANDB_PROJECT"]
    if os.getenv("WANDB_ENTITY"):
        cfg.wandb.entity = os.environ["WANDB_ENTITY"]
    if os.getenv("WANDB_RUN_NAME"):
        cfg.wandb.run_name = os.environ["WANDB_RUN_NAME"]
    cfg.wandb.enabled = _env_bool("WANDB_ENABLED", cfg.wandb.enabled)

    return cfg
