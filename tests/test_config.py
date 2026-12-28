import importlib.util
import json
import re
from pathlib import Path

from asr_vn_kids.config import load_config


def test_load_default_yaml_and_env_overrides(monkeypatch):
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "train_zipformer_offline.yaml"
    monkeypatch.setenv("HF_DATASET_REPO", "edupia/vn-kids-en-shar")
    monkeypatch.setenv("MINIO_ENDPOINT", "minio.example.com")  # bare hostname auto-prefixed with https://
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

    # Placeholders are treated as unconfigured rather than crashing boto3
    monkeypatch.setenv("MINIO_ENDPOINT", "https://YOUR_MINIO_ENDPOINT")
    cfg2 = load_config(cfg_path)
    assert cfg2.minio.is_configured is False


def test_k2_wheel_regex_matches_cp313_manylinux():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "setup_colab_env.py"
    spec = importlib.util.spec_from_file_location("setup_colab_env", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sample_html = (
        '<a href="https://huggingface.co/csukuangfj2/k2/resolve/main/ubuntu-cuda/1.24.4.dev20260625/'
        'k2-1.24.4.dev20261125+cuda12.8.torch2.9.1-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl">whl</a>'
    )
    m = mod.WHEEL_RE.search(sample_html)
    assert m is not None
    assert m.group("py") == "313"
    assert m.group("cuda") == "12.8"
    assert m.group("torch") == "2.9.1"


def test_colab_train_notebook_valid_and_placeholders():
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_train.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 15
    cell1_src = "".join(nb["cells"][2]["source"])
    for expected in (
        "YOUR_GITHUB_TOKEN_IF_PRIVATE",
        "YOUR_HF_TOKEN",
        "YOUR_MINIO_ENDPOINT",
        "YOUR_MINIO_ACCESS_KEY",
        "YOUR_MINIO_SECRET_KEY",
        "YOUR_MINIO_BUCKET",
        "YOUR_WANDB_API_KEY",
        "NguyenTheMinhDuc/vn-kids-en-asr-shar-labeled",
        "v1-50h-labeled",
    ):
        assert expected in cell1_src
    assert not re.search(r"hf_[A-Za-z0-9]{15,}", cell1_src)
    assert not re.search(r"ghp_[A-Za-z0-9]{15,}", cell1_src)
