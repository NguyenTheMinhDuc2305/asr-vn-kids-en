from pathlib import Path

from asr_vn_kids.config import load_config


def test_load_default_yaml_and_env_overrides(monkeypatch):
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "train_zipformer_offline.yaml"
    monkeypatch.setenv("HF_DATASET_REPO", "edupia/vn-kids-en-shar")
    monkeypatch.setenv("MINIO_ENDPOINT", "https://minio.example.com")
    monkeypatch.setenv("MINIO_ACCESS_KEY", "ak-test")
    monkeypatch.setenv("MINIO_SECRET_KEY", "sk-test")
    monkeypatch.setenv("MINIO_BUCKET", "asr-bucket")
    monkeypatch.setenv("MINIO_VERIFY_SSL", "false")
    monkeypatch.setenv("WANDB_PROJECT", "custom-wandb-project")

    cfg = load_config(cfg_path)
    assert cfg.model.causal is False
    assert cfg.data.hf_dataset_repo == "edupia/vn-kids-en-shar"
    assert cfg.minio.is_configured is True
    assert cfg.minio.endpoint == "https://minio.example.com"
    assert cfg.minio.verify_ssl is False
    assert cfg.wandb.project == "custom-wandb-project"
