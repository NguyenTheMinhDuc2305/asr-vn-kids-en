from __future__ import annotations

import csv
import gzip
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

from asr_vn_kids.dataprep.dataset_mixer import (
    MixPublishConfig,
    build_labeled_shar_dataset,
    select_train_ids_with_template_cap,
)
from asr_vn_kids.dataprep.pseudo_labeler import (
    ConsensusConfig,
    TeacherPrediction,
    evaluate_consensus,
    label_split_shards,
)
from asr_vn_kids.dataprep.stitcher import StitchConfig, stitch_split_shar
from asr_vn_kids.dataprep.text_norm import (
    compute_word_wer,
    is_whisper_hallucination,
    normalize_for_consensus,
    normalize_for_training,
    strip_vietnamese_diacritics,
)


def _make_flac_bytes(duration_sec: float, freq_hz: float = 440.0, sr: int = 16000) -> bytes:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / sr
    wav = 0.2 * np.sin(2.0 * np.pi * freq_hz * t).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def _write_stage1_3_shard(split_dir: Path, shard_idx: int, items: list[tuple[dict, bytes]]) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    cuts_path = split_dir / f"cuts.{shard_idx:06d}.jsonl.gz"
    tar_path = split_dir / f"recording.{shard_idx:06d}.tar"
    with gzip.open(cuts_path, "wt", encoding="utf-8") as cf, tarfile.open(tar_path, "w") as tf:
        for cut, flac_bytes in items:
            cf.write(json.dumps(cut, ensure_ascii=False) + "\n")
            info = tarfile.TarInfo(name=f"{cut['id']}.flac")
            info.size = len(flac_bytes)
            tf.addfile(info, io.BytesIO(flac_bytes))


def _make_cut(
    cut_id: str,
    doc_id: str,
    start_sec: float,
    end_sec: float,
    speaker: str = "spk_a",
    collection: str = "speaking_score_evaluation",
    snr_db: float = 20.0,
) -> dict:
    dur = round(end_sec - start_sec, 4)
    return {
        "id": cut_id,
        "start": 0.0,
        "duration": dur,
        "channel": 0,
        "type": "MonoCut",
        "supervisions": [],
        "recording": {
            "id": cut_id,
            "sources": [{"type": "shar", "channels": [0], "source": ""}],
            "sampling_rate": 16000,
            "num_samples": int(round(dur * 16000)),
            "duration": dur,
            "channel_ids": [0],
        },
        "custom": {
            "doc_id": doc_id,
            "collection": collection,
            "speaker_hash": speaker,
            "grade": "GRADE_5",
            "topic_name": "My Hometown",
            "pronunciation_score": 8.5,
            "batch_id": "v1_50h",
            "source_start_sec": start_sec,
            "source_end_sec": end_sec,
            "mean_db": -22.0,
            "peak_db": -4.0,
            "snr_db": snr_db,
            "speech_ratio": 0.9,
        },
    }


def test_text_normalization_vietnamese_names_numbers_and_consensus() -> None:
    # Diacritics including Đ/đ -> D/d
    assert strip_vietnamese_diacritics("Đà Nẵng & Hà Nội - Nguyễn Minh Anh") == "Da Nang & Ha Noi - Nguyen Minh Anh"

    # All-uppercase BPE normalization (no mixed-case proper nouns)
    norm = normalize_for_training("Hi, I'm Minh from Đà Nẵng! I wake up at 7:30 on June 1st, 2024.")
    assert norm == "HI I'M MINH FROM DA NANG I WAKE UP AT SEVEN THIRTY ON JUNE FIRST TWO THOUSAND TWENTY FOUR"

    # Decimal, percent, currency, ampersand
    assert normalize_for_training("Score is 8.5, 100% & $5.") == "SCORE IS EIGHT POINT FIVE ONE HUNDRED PERCENT AND FIVE DOLLARS"

    # Vietnamese place-name canonicalization + contraction consensus equality
    c1 = normalize_for_consensus("Hi, I'm from Hanoi, Viet Nam. My favourite colour is blue.")
    c2 = normalize_for_consensus("hi i am from Ha Noi Vietnam my favorite color is blue")
    assert compute_word_wer(c1, c2) == 0.0

    # Hallucination detection
    assert is_whisper_hallucination("THANKS FOR WATCHING")
    assert is_whisper_hallucination("THE THE THE THE CAT")
    assert not is_whisper_hallucination("I LIKE PLAYING FOOTBALL WITH MY FRIENDS")


def test_stitch_split_shar_merges_adjacent_and_skips_free_trial(tmp_path: Path) -> None:
    in_dir = tmp_path / "raw" / "train"
    out_dir = tmp_path / "stitched" / "train"

    items = [
        # doc1: 3 adjacent segments (gaps 0.4s and 0.5s) -> should stitch into 1 utterance (~6.7s)
        (_make_cut("doc1_000", "doc1", 1.0, 3.0), _make_flac_bytes(2.0, 300.0)),
        (_make_cut("doc1_001", "doc1", 3.4, 5.4), _make_flac_bytes(2.0, 400.0)),
        (_make_cut("doc1_002", "doc1", 5.9, 7.9), _make_flac_bytes(2.0, 500.0)),
        # doc1: far segment (gap 2.5s > 0.85s) -> stays separate
        (_make_cut("doc1_003", "doc1", 10.4, 13.0), _make_flac_bytes(2.6, 600.0)),
        # free_trial: adjacent gap 0.3s -> MUST NOT be stitched
        (_make_cut("ft1_000", "ft1", 0.5, 2.5, collection="free_trial_video_service"), _make_flac_bytes(2.0)),
        (_make_cut("ft1_001", "ft1", 2.8, 4.8, collection="free_trial_video_service"), _make_flac_bytes(2.0)),
    ]
    _write_stage1_3_shard(in_dir, 0, items)

    stats = stitch_split_shar(in_dir, out_dir, StitchConfig(max_gap_sec=0.85, max_stitched_sec=14.0))
    assert stats["input_segments"] == 6
    assert stats["output_segments"] == 4  # 1 merged + 1 separate + 2 free_trial
    assert stats["stitched_groups_merged"] == 1

    # Verify 1-to-1 order between JSONL and TAR
    with gzip.open(out_dir / "cuts.000000.jsonl.gz", "rt", encoding="utf-8") as cf:
        cuts = [json.loads(line) for line in cf]
    with tarfile.open(out_dir / "recording.000000.tar", "r") as tf:
        tar_names = [Path(m.name).stem for m in tf.getmembers()]
    assert [c["id"] for c in cuts] == tar_names

    merged = next(c for c in cuts if c["custom"]["num_stitched"] == 3)
    assert merged["custom"]["source_segment_ids"] == ["doc1_000", "doc1_001", "doc1_002"]
    assert 6.5 <= merged["duration"] <= 7.0


def test_consensus_gates_and_resumable_labeling(tmp_path: Path) -> None:
    cfg = ConsensusConfig(min_en_prob=0.75, max_teacher_wer=0.12)

    # 1. Passing consensus (even with contraction & Hanoi spelling diff)
    ok = evaluate_consensus(
        cut_id="c1",
        duration_sec=3.5,
        t1=TeacherPrediction("Hi, I'm Minh from Hanoi.", detected_lang="en", lang_prob=0.96, no_speech_prob=0.05),
        t2=TeacherPrediction("Hi I am Minh from Ha Noi"),
        cfg=cfg,
    )
    assert ok["status"] == "labeled_ok"
    assert ok["final_text"] == "HI I'M MINH FROM HA NOI"
    assert ok["teacher_wer"] == 0.0

    # 2. Vietnamese off-topic chatter rejected by Language ID
    vi = evaluate_consensus(
        cut_id="c2",
        duration_sec=2.5,
        t1=TeacherPrediction("Mẹ quay chưa", detected_lang="vi", lang_prob=0.92, no_speech_prob=0.1),
        t2=TeacherPrediction("may quite sure"),
        cfg=cfg,
    )
    assert vi["status"] == "rejected_non_english"

    # 3. High Teacher 1 vs Teacher 2 disagreement rejected
    bad = evaluate_consensus(
        cut_id="c3",
        duration_sec=3.0,
        t1=TeacherPrediction("I like playing football every Sunday", detected_lang="en", lang_prob=0.90, no_speech_prob=0.05),
        t2=TeacherPrediction("I eat apples in school"),
        cfg=cfg,
    )
    assert bad["status"] == "rejected_consensus"

    # 4. End-to-end shard labeling + resume check
    stitched_split = tmp_path / "stitched" / "train"
    labels_dir = tmp_path / "labels"
    _write_stage1_3_shard(
        stitched_split,
        0,
        [
            (_make_cut("u1", "d1", 0.0, 3.0), _make_flac_bytes(3.0)),
            (_make_cut("u2", "d2", 0.0, 2.5), _make_flac_bytes(2.5)),
        ],
    )

    class _MockT1:
        name = "mock-t1"
        calls = 0

        def transcribe_batch(self, waveforms, sampling_rate=16000):
            self.calls += 1
            return [
                TeacherPrediction("Hello, my name is Linh.", detected_lang="en", lang_prob=0.98, no_speech_prob=0.02),
                TeacherPrediction("Mẹ ơi quay đi", detected_lang="vi", lang_prob=0.91, no_speech_prob=0.05),
            ]

    class _MockT2:
        name = "mock-t2"
        calls = 0

        def transcribe_batch(self, waveforms, sampling_rate=16000):
            self.calls += 1
            return [TeacherPrediction("hello my name is linh") for _ in waveforms]

    t1, t2 = _MockT1(), _MockT2()
    res1 = label_split_shards(
        split="train",
        stitched_split_dir=stitched_split,
        labels_out_dir=labels_dir,
        teacher1=t1,
        teacher2=t2,
        cfg=cfg,
    )
    assert res1["kept_cuts"] == 1
    assert res1["counts_by_status"]["rejected_non_english"] == 1
    assert t1.calls == 1 and t2.calls == 1

    # Second run resumes from cached labels without invoking teachers!
    res2 = label_split_shards(
        split="train",
        stitched_split_dir=stitched_split,
        labels_out_dir=labels_dir,
        teacher1=t1,
        teacher2=t2,
        cfg=cfg,
    )
    assert res2["resumed_shards"] == 1
    assert res2["processed_shards"] == 0
    assert t1.calls == 1 and t2.calls == 1


def test_template_cap_gold_override_and_labeled_shar_packaging(tmp_path: Path) -> None:
    # 1. Template capping prioritizes unique speakers
    cuts_meta = [
        _make_cut("t1", "d1", 0.0, 2.5, speaker="spk1", snr_db=25.0),
        _make_cut("t2", "d2", 0.0, 2.5, speaker="spk1", snr_db=24.0),
        _make_cut("t3", "d3", 0.0, 2.5, speaker="spk2", snr_db=20.0),
        _make_cut("t4", "d4", 0.0, 3.0, speaker="spk3", snr_db=18.0),
    ]
    labels = {
        "t1": {"cut_id": "t1", "status": "labeled_ok", "final_text": "THANK YOU FOR LISTENING", "raw_text": "Thank you for listening.", "teacher_wer": 0.0},
        "t2": {"cut_id": "t2", "status": "labeled_ok", "final_text": "THANK YOU FOR LISTENING", "raw_text": "Thank you for listening.", "teacher_wer": 0.0},
        "t3": {"cut_id": "t3", "status": "labeled_ok", "final_text": "THANK YOU FOR LISTENING", "raw_text": "Thank you for listening.", "teacher_wer": 0.0},
        "t4": {"cut_id": "t4", "status": "labeled_ok", "final_text": "I LOVE READING ENGLISH BOOKS", "raw_text": "I love reading English books.", "teacher_wer": 0.0},
    }
    kept, cap_rep = select_train_ids_with_template_cap(cuts_meta, labels, max_template_count=2)
    assert kept == {"t1", "t3", "t4"}  # spk1 + spk2 chosen over duplicate spk1!
    assert cap_rep["dropped_by_cap"] == 1

    # 2. Full Step 5-6 packaging (with open_mix_ratio=0.0 offline + Gold CSV override on valid)
    stitched_dir = tmp_path / "stitched"
    labels_dir = tmp_path / "labels"
    out_shar_dir = tmp_path / "labeled_shar"
    review_dir = tmp_path / "review"

    _write_stage1_3_shard(stitched_dir / "train", 0, [(c, _make_flac_bytes(c["duration"])) for c in cuts_meta])
    (labels_dir / "train").mkdir(parents=True, exist_ok=True)
    with gzip.open(labels_dir / "train" / "labels.000000.jsonl.gz", "wt", encoding="utf-8") as lf:
        for rec in labels.values():
            lf.write(json.dumps(rec) + "\n")

    val_cut = _make_cut("v1", "dv1", 0.0, 3.0, speaker="spk_val")
    _write_stage1_3_shard(stitched_dir / "valid", 0, [(val_cut, _make_flac_bytes(3.0))])
    (labels_dir / "valid").mkdir(parents=True, exist_ok=True)
    with gzip.open(labels_dir / "valid" / "labels.000000.jsonl.gz", "wt", encoding="utf-8") as lf:
        lf.write(json.dumps({"cut_id": "v1", "status": "labeled_ok", "final_text": "AUTO TEXT", "raw_text": "Auto text.", "teacher_wer": 0.05}) + "\n")

    # Gold override CSV correcting v1
    gold_csv = tmp_path / "valid_gold.csv"
    with gold_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cut_id", "auto_final_text", "human_gold_text", "keep"])
        w.writeheader()
        w.writerow({"cut_id": "v1", "auto_final_text": "AUTO TEXT", "human_gold_text": "My hometown is Đà Nẵng.", "keep": "1"})

    summary = build_labeled_shar_dataset(
        stitched_dir=stitched_dir,
        labels_dir=labels_dir,
        output_shar_dir=out_shar_dir,
        review_csv_dir=review_dir,
        cfg=MixPublishConfig(max_template_count=2, open_mix_ratio=0.0, shard_size=100),
        gold_csv_overrides={"valid": gold_csv},
    )
    assert summary["splits"]["train"]["num_cuts"] == 3
    assert summary["splits"]["valid"]["num_cuts"] == 1
    assert (review_dir / "valid_gold_review.csv").exists()

    # Check valid cut got human gold override normalized to ALL CAPS without diacritics
    with gzip.open(out_shar_dir / "valid" / "cuts.000000.jsonl.gz", "rt", encoding="utf-8") as cf:
        v_cuts = [json.loads(line) for line in cf]
    assert v_cuts[0]["supervisions"][0]["text"] == "MY HOMETOWN IS DA NANG"
    assert v_cuts[0]["supervisions"][0]["custom"]["label_source"] == "human_gold_csv"


def test_colab_label_notebook_valid_json_and_placeholders() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_label_data.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 10
    cell1_src = "".join(nb["cells"][2]["source"])
    for expected in (
        "YOUR_GITHUB_TOKEN_IF_PRIVATE",
        "YOUR_HF_TOKEN",
        "YOUR_MINIO_ENDPOINT",
        "YOUR_MINIO_ACCESS_KEY",
        "YOUR_MINIO_SECRET_KEY",
        "YOUR_MINIO_BUCKET",
    ):
        assert expected in cell1_src
    # Ensure no real secrets leaked
    import re

    assert not re.search(r"hf_[A-Za-z0-9]{15,}", cell1_src)
    assert not re.search(r"ghp_[A-Za-z0-9]{15,}", cell1_src)


def test_seed_labels_prefix_reuses_v1_cuts(tmp_path: Path) -> None:
    """When scaling v1 -> v2, previously labeled v1 cut_ids are reused from MinIO with zero GPU calls."""
    from asr_vn_kids.config import MinioConfig
    from asr_vn_kids.storage.minio_store import MinioCheckpointStore

    v1_label_line = json.dumps(
        {
            "cut_id": "v1_cut",
            "duration_sec": 3.0,
            "status": "labeled_ok",
            "final_text": "MY NAME IS AN",
            "raw_text": "My name is An.",
            "teacher_wer": 0.0,
        }
    )
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gf:
        gf.write((v1_label_line + "\n").encode("utf-8"))
    v1_gz_bytes = buf.getvalue()

    class _FakeS3:
        def __init__(self) -> None:
            self.uploaded: dict[str, bytes] = {}

        def head_bucket(self, Bucket: str) -> None:
            return None

        def get_paginator(self, name: str):
            assert name == "list_objects_v2"

            class _Pag:
                def paginate(self, Bucket: str, Prefix: str):
                    if Prefix == "phase_b_v1_50h/stage4_labels/train/":
                        yield {"Contents": [{"Key": "phase_b_v1_50h/stage4_labels/train/labels.000000.jsonl.gz"}]}
                    else:
                        yield {"Contents": []}

            return _Pag()

        def get_object(self, Bucket: str, Key: str):
            assert Key == "phase_b_v1_50h/stage4_labels/train/labels.000000.jsonl.gz"
            return {"Body": io.BytesIO(v1_gz_bytes)}

        def download_file(self, Bucket: str, Key: str, Filename: str):
            class _Err(Exception):
                response = {"Error": {"Code": "404"}}

            raise _Err("not found")

        def upload_file(self, Filename: str, Bucket: str, Key: str):
            self.uploaded[Key] = Path(Filename).read_bytes()

    store = MinioCheckpointStore(
        MinioConfig(endpoint="https://minio.local", access_key="a", secret_key="b", bucket="asr", prefix="phase_b_v2_150h"),
        s3_client=_FakeS3(),
    )

    stitched_split = tmp_path / "stitched" / "train"
    _write_stage1_3_shard(
        stitched_split,
        0,
        [
            (_make_cut("v1_cut", "d1", 0.0, 3.0), _make_flac_bytes(3.0)),
            (_make_cut("v2_cut", "d2", 0.0, 3.0), _make_flac_bytes(3.0)),
        ],
    )

    seen_lens: list[int] = []

    class _MockT1:
        name = "mock-t1"

        def transcribe_batch(self, waveforms, sampling_rate=16000):
            seen_lens.append(len(waveforms))
            return [TeacherPrediction("I like reading books.", detected_lang="en", lang_prob=0.97, no_speech_prob=0.02)] * len(waveforms)

    class _MockT2:
        name = "mock-t2"

        def transcribe_batch(self, waveforms, sampling_rate=16000):
            return [TeacherPrediction("i like reading books")] * len(waveforms)

    res = label_split_shards(
        split="train",
        stitched_split_dir=stitched_split,
        labels_out_dir=tmp_path / "labels_v2",
        teacher1=_MockT1(),
        teacher2=_MockT2(),
        cfg=ConsensusConfig(),
        minio_store=store,
        seed_labels_prefixes=["phase_b_v1_50h"],
    )
    assert res["seeded_cuts_reused"] == 1
    assert res["kept_cuts"] == 2
    assert seen_lens == [1]  # Only v2_cut was sent to GPU teachers!
