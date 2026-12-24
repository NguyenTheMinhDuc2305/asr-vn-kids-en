#!/usr/bin/env python3
"""Bootstrap Google Colab GPU runtime for k2 + icefall + Lhotse Shar + MinIO + W&B.

Automatically matches a prebuilt k2 CUDA wheel from https://k2-fsa.github.io/k2/cuda.html
for the active Colab Python ABI so you never have to compile k2 from source.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

K2_CUDA_INDEX = "https://k2-fsa.github.io/k2/cuda.html"
WHEEL_RE = re.compile(
    r'href="(?P<url>[^"]*k2-(?P<k2ver>[^+]+)\+cuda(?P<cuda>\d+\.\d+)\.torch(?P<torch>\d+\.\d+\.\d+)-cp(?P<py>\d+)-[^"]*linux_x86_64\.whl)"'
)


def _run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _fetch_k2_wheels(py_tag: str) -> list[dict[str, str]]:
    with urllib.request.urlopen(K2_CUDA_INDEX, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    matches = []
    for m in WHEEL_RE.finditer(html):
        if m.group("py") == py_tag:
            matches.append(m.groupdict())
    return matches


def _version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v))


def install_k2_and_torch() -> None:
    py_tag = f"{sys.version_info.major}{sys.version_info.minor}"
    wheels = _fetch_k2_wheels(py_tag)
    if not wheels:
        raise RuntimeError(
            f"No prebuilt Linux x86_64 k2 CUDA wheel found for Python cp{py_tag} at {K2_CUDA_INDEX}"
        )

    cur_torch = None
    cur_cuda = None
    try:
        import torch

        cur_torch = torch.__version__.split("+")[0]
        cur_cuda = torch.version.cuda
        print(f"Detected Colab runtime: Python cp{py_tag}, PyTorch {cur_torch}, CUDA {cur_cuda}")
    except ImportError:
        print(f"PyTorch not installed yet (Python cp{py_tag}).")

    # 1. Try exact match with currently installed PyTorch + CUDA
    exact = [w for w in wheels if w["torch"] == cur_torch and w["cuda"] == cur_cuda]
    if exact:
        exact.sort(key=lambda w: _version_tuple(w["k2ver"]), reverse=True)
        chosen = exact[0]
        print(f"Exact k2 wheel match found: {chosen['url']}")
        _run([sys.executable, "-m", "pip", "install", "-q", chosen["url"]])
        return

    # 2. Fall back to newest PyTorch + CUDA wheel available for this Python ABI
    wheels.sort(
        key=lambda w: (_version_tuple(w["torch"]), _version_tuple(w["cuda"]), _version_tuple(w["k2ver"])),
        reverse=True,
    )
    chosen = wheels[0]
    cuda_short = chosen["cuda"].replace(".", "")
    torch_ver = chosen["torch"]
    print(
        f"No exact k2 wheel for PyTorch {cur_torch}+cu{cur_cuda}. "
        f"Aligning to PyTorch {torch_ver}+cu{cuda_short} + k2 {chosen['k2ver']}..."
    )
    _run([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        f"torch=={torch_ver}",
        f"torchaudio=={torch_ver}",
        "--index-url",
        f"https://download.pytorch.org/whl/cu{cuda_short}",
    ])
    _run([sys.executable, "-m", "pip", "install", "-q", chosen["url"]])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--icefall-dir", type=Path, default=Path("/content/third_party/icefall"))
    parser.add_argument("--skip-k2", action="store_true")
    args = parser.parse_args()

    if not args.skip_k2:
        install_k2_and_torch()

    req_file = args.repo_dir / "requirements-colab.txt"
    _run([sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file)])
    _run([sys.executable, "-m", "pip", "install", "-q", "-e", str(args.repo_dir), "--no-deps"])

    if not args.icefall_dir.exists():
        args.icefall_dir.parent.mkdir(parents=True, exist_ok=True)
        _run([
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/k2-fsa/icefall.git",
            str(args.icefall_dir),
        ])

    # Quick sanity verification
    _run([
        sys.executable,
        "-c",
        (
            "import torch, k2, lhotse, boto3, wandb, huggingface_hub; "
            "print('READY:', 'torch=', torch.__version__, 'cuda=', torch.cuda.is_available(), "
            "'k2=', k2.__version__, 'k2_cuda=', k2.with_cuda)"
        ),
    ])


if __name__ == "__main__":
    main()
