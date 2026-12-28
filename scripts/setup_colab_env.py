#!/usr/bin/env python3
"""Bootstrap Google Colab GPU runtime for k2 + icefall + Lhotse Shar + MinIO + W&B.

Automatically matches a prebuilt k2 CUDA wheel from https://k2-fsa.github.io/k2/cuda.html
(and csukuangfj/k2) for the active Colab Python ABI (including Python 3.12 / 3.13)
so you never have to compile k2 from source.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Optional

K2_CUDA_INDEX = "https://k2-fsa.github.io/k2/cuda.html"
# Matches both legacy linux_x86_64.whl and modern manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
WHEEL_RE = re.compile(
    r'href="(?P<url>[^"]*k2-(?P<k2ver>[^+]+)\+cuda(?P<cuda>\d+\.\d+)\.torch(?P<torch>\d+\.\d+\.\d+)-cp(?P<py>\d+)-[^"]*x86_64\.whl)"'
)


def _run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v))


def _detect_max_driver_cuda() -> Optional[tuple[int, ...]]:
    """Query nvidia-smi for the maximum CUDA version supported by the host NVIDIA driver."""
    try:
        out = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT)
        m = re.search(r"CUDA Version:\s*(\d+\.\d+)", out)
        if m:
            return _version_tuple(m.group(1))
    except Exception:
        pass
    return None


def _fetch_k2_wheels(py_tag: str) -> list[dict[str, str]]:
    req = urllib.request.Request(K2_CUDA_INDEX, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    matches = []
    seen_urls: set[str] = set()
    for m in WHEEL_RE.finditer(html):
        if m.group("py") == py_tag:
            d = m.groupdict()
            if not d["url"].startswith("http"):
                d["url"] = f"https://k2-fsa.github.io/k2/{d['url'].lstrip('/')}"
            if d["url"] not in seen_urls:
                seen_urls.add(d["url"])
                matches.append(d)
    return matches


def install_k2_and_torch() -> None:
    try:
        import k2
        import torch

        if getattr(k2, "with_cuda", False) and torch.cuda.is_available():
            k2_ver = getattr(k2, "__version__", getattr(k2, "__dev_version__", "installed"))
            print(f"k2 {k2_ver} (CUDA) + PyTorch {torch.__version__} already installed.")
            return
    except Exception:
        pass

    py_tag = f"{sys.version_info.major}{sys.version_info.minor}"
    wheels = _fetch_k2_wheels(py_tag)
    if not wheels:
        raise RuntimeError(
            f"No prebuilt Linux x86_64 k2 CUDA wheel found for Python cp{py_tag} at {K2_CUDA_INDEX}"
        )

    driver_cuda = _detect_max_driver_cuda()
    if driver_cuda is not None:
        compatible = [w for w in wheels if _version_tuple(w["cuda"]) <= driver_cuda]
        if compatible:
            wheels = compatible

    cur_torch = None
    cur_cuda = None
    try:
        import torch

        cur_torch = torch.__version__.split("+")[0]
        cur_cuda = torch.version.cuda
        print(
            f"Detected Colab runtime: Python cp{py_tag}, PyTorch {cur_torch}, "
            f"torch.cuda={cur_cuda}, driver_max_cuda={driver_cuda}"
        )
    except ImportError:
        print(f"PyTorch not installed yet (Python cp{py_tag}, driver_max_cuda={driver_cuda}).")

    # 1. Exact match with pre-installed Colab PyTorch + CUDA -> zero PyTorch reinstall!
    if cur_torch and cur_cuda:
        exact = [w for w in wheels if w["torch"] == cur_torch and w["cuda"] == cur_cuda]
        if exact:
            exact.sort(key=lambda w: _version_tuple(w["k2ver"]), reverse=True)
            chosen = exact[0]
            print(f"Exact k2 wheel match found: {chosen['url']}")
            _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", chosen["url"]])
            return

        # 1b. Same PyTorch version and same CUDA major version (e.g. torch 2.9.0+cu128 with cuda12.8/12.6 wheel)
        same_torch = [
            w
            for w in wheels
            if w["torch"] == cur_torch and w["cuda"].split(".")[0] == cur_cuda.split(".")[0]
        ]
        if same_torch:
            same_torch.sort(
                key=lambda w: (_version_tuple(w["cuda"]), _version_tuple(w["k2ver"])),
                reverse=True,
            )
            chosen = same_torch[0]
            print(f"Same-PyTorch k2 wheel match found ({chosen['cuda']}): {chosen['url']}")
            try:
                _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", chosen["url"]])
                subprocess.run(
                    [sys.executable, "-c", "import torch, k2; assert k2.with_cuda"],
                    check=True,
                )
                return
            except subprocess.CalledProcessError:
                print("Minor CUDA ABI mismatch; proceeding to align PyTorch + k2 versions...")

    # 2. Fall back to installing matching PyTorch + torchaudio + k2 wheel
    # Group candidate (torch, cuda) pairs, prioritizing wheels closest to current CUDA/PyTorch
    by_pair: dict[tuple[str, str], dict[str, str]] = {}
    for w in sorted(wheels, key=lambda x: _version_tuple(x["k2ver"]), reverse=True):
        pair = (w["torch"], w["cuda"])
        if pair not in by_pair:
            by_pair[pair] = w

    def _pair_rank(pair: tuple[str, str]) -> tuple[int, int, tuple[int, ...], tuple[int, ...]]:
        t_ver, c_ver = pair
        same_cuda = 1 if (cur_cuda and c_ver == cur_cuda) else 0
        # torchaudio wheels on PyTorch cu130 index currently top out at 2.11.x
        has_torchaudio = 1 if _version_tuple(t_ver) <= (2, 11, 99) else 0
        return (same_cuda, has_torchaudio, _version_tuple(t_ver), _version_tuple(c_ver))

    candidates = sorted(by_pair.keys(), key=_pair_rank, reverse=True)
    last_err: Optional[Exception] = None
    for torch_ver, cuda_ver in candidates[:8]:
        chosen = by_pair[(torch_ver, cuda_ver)]
        cuda_short = cuda_ver.replace(".", "")
        print(f"Trying PyTorch {torch_ver}+cu{cuda_short} with k2 {chosen['k2ver']}...")
        try:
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
            _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", chosen["url"]])
            return
        except subprocess.CalledProcessError as exc:
            last_err = exc
            print(f"Wheel pair torch=={torch_ver}+cu{cuda_short} unavailable on PyTorch index, trying next...")

    raise RuntimeError(f"Could not align PyTorch and k2 CUDA wheel: {last_err}")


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

    _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(args.icefall_dir)])
    _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(args.repo_dir)])

    # Quick sanity verification (including icefall Zipformer recipe imports)
    zipformer_recipe = args.icefall_dir / "egs" / "librispeech" / "ASR" / "zipformer"
    _run([
        sys.executable,
        "-c",
        (
            f"import sys; sys.path.insert(0, {str(zipformer_recipe)!r}); "
            "import torch, torchaudio, k2, lhotse, icefall, pypinyin, kaldialign, boto3, wandb, sherpa_onnx, train; "
            "print('READY:', 'torch=', torch.__version__, 'cuda=', torch.cuda.is_available(), "
            "'k2=', getattr(k2, '__version__', getattr(k2, '__dev_version__', 'installed')), 'k2_cuda=', k2.with_cuda)"
        ),
    ])


if __name__ == "__main__":
    main()
