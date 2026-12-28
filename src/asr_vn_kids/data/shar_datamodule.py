from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from asr_vn_kids.config import DataConfig
from asr_vn_kids.data.hf_shar import discover_shar_fields

logger = logging.getLogger(__name__)


def build_shar_dataloaders(data_cfg: DataConfig, seed: int = 42):
    """Build Lhotse Shar train and valid DataLoaders compatible with icefall Zipformer.

    Supports both:
      - Precomputed fbank shards (`features.*.tar`)
      - Raw audio shards (`recording.*.tar`) with on-the-fly 80-dim Kaldi Fbank extraction.
    """
    from lhotse import CutSet, Fbank, FbankConfig
    from lhotse.dataset import (
        DynamicBucketingSampler,
        K2SpeechRecognitionDataset,
        OnTheFlyFeatures,
        PrecomputedFeatures,
        SpecAugment,
    )
    from lhotse.dataset.cut_transforms import PerturbSpeed
    from torch.utils.data import DataLoader

    root = Path(data_cfg.local_dir)
    train_dir = root / data_cfg.train_subdir
    valid_dir = root / data_cfg.valid_subdir

    train_fields = discover_shar_fields(train_dir, require_features=data_cfg.precomputed_features)
    valid_fields = discover_shar_fields(valid_dir, require_features=data_cfg.precomputed_features)

    use_precomputed = data_cfg.precomputed_features or (
        "features" in train_fields and "recording" not in train_fields
    )
    logger.info(
        "Loading Lhotse Shar splits (train_shards=%d, valid_shards=%d, precomputed_features=%s)",
        len(train_fields["cuts"]),
        len(valid_fields["cuts"]),
        use_precomputed,
    )

    def _filter_cut(c) -> bool:
        if c.duration < data_cfg.min_duration or c.duration > data_cfg.max_duration_cut:
            return False
        if not c.supervisions:
            return False
        text = (c.supervisions[0].text or "").strip()
        return len(text) > 0

    train_cuts = CutSet.from_shar(
        fields=train_fields,
        shuffle_shards=True,
        seed=seed,
    ).filter(_filter_cut)

    valid_cuts = CutSet.from_shar(
        fields=valid_fields,
        shuffle_shards=False,
    ).filter(_filter_cut)

    cut_transforms = []
    if data_cfg.enable_speed_perturb and not use_precomputed:
        cut_transforms.append(PerturbSpeed(factors=[0.9, 1.1], p=0.67))

    if use_precomputed:
        input_strategy = PrecomputedFeatures()
    else:
        fbank = Fbank(
            FbankConfig(
                sampling_rate=data_cfg.sampling_rate,
                num_mel_bins=80,
            )
        )
        input_strategy = OnTheFlyFeatures(fbank)

    input_transforms = []
    if data_cfg.enable_spec_aug:
        input_transforms.append(
            SpecAugment(
                time_warp_factor=80,
                num_frame_masks=2,
                features_mask_size=27,
                num_feature_masks=2,
                frames_mask_size=100,
                max_frames_mask_fraction=0.15,
            )
        )

    train_dataset = K2SpeechRecognitionDataset(
        input_strategy=input_strategy,
        cut_transforms=cut_transforms,
        input_transforms=input_transforms,
        return_cuts=False,
    )
    valid_dataset = K2SpeechRecognitionDataset(
        input_strategy=input_strategy,
        return_cuts=False,
    )

    train_sampler = DynamicBucketingSampler(
        train_cuts,
        max_duration=data_cfg.max_duration_batch,
        shuffle=True,
        num_buckets=10,
        buffer_size=400,
        seed=seed,
    )
    valid_sampler = DynamicBucketingSampler(
        valid_cuts,
        max_duration=data_cfg.valid_max_duration_batch,
        shuffle=False,
    )

    train_loader_kwargs = {
        "sampler": train_sampler,
        "batch_size": None,
        "num_workers": data_cfg.num_workers,
        "persistent_workers": False,
    }
    if data_cfg.num_workers > 0:
        # Never use fork() in a multi-threaded CUDA + W&B + boto3 process
        train_loader_kwargs["multiprocessing_context"] = "spawn"

    train_loader = DataLoader(train_dataset, **train_loader_kwargs)
    valid_loader = DataLoader(
        valid_dataset,
        sampler=valid_sampler,
        batch_size=None,
        num_workers=0,
        persistent_workers=False,
    )
    return train_loader, valid_loader
