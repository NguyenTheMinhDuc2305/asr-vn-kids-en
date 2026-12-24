# Offline Zipformer English ASR (Vietnamese Children) — Training & ONNX Pipeline

Pipeline finetune mô hình ASR tiếng Anh **Offline Zipformer RNN-T** (cùng kiến trúc với BoxSpeech — hệ sinh thái `k2-fsa/icefall` + `sherpa-onnx`) dành riêng cho giọng trẻ em Việt Nam, tối ưu chạy trên **CPU / Edge devices**.

## Kiến trúc luồng hoạt động

```text
GitHub (Code) ──► Google Colab GPU (Thin Launcher Notebook)
                        │
                        ├── Pull Lhotse Shar Dataset ◄── Hugging Face Hub (hf_transfer)
                        ├── Auto-Resume & Sync Ckpts ◄──► MinIO (S3-compatible + latest.json)
                        ├── Continuous Metrics Log   ──► Weights & Biases (same run_id across sessions)
                        └── Export ONNX (FP32+INT8)  ──► MinIO / sherpa-onnx (CPU & Edge)
```

### Điểm nổi bật
- **Auto-resume xuyên suốt nhiều phiên Colab:** Lưu checkpoint định kỳ theo cả **số step** và **số phút** (mặc định 20 phút), cập nhật nguyên tử `latest.json` trên MinIO kèm `wandb_run_id`. Khi Colab ngắt phiên, chạy lại notebook là tự động tải checkpoint mới nhất và tiếp tục trên **cùng 1 biểu đồ W&B**.
- **Chuẩn Lhotse Shar:** Hỗ trợ cả shard chứa audio gốc (`recording.*.tar` — trích xuất 80-dim Fbank on-the-fly + SpeedPerturb + SpecAugment) lẫn shard chứa feature dựng sẵn (`features.*.tar`).
- **Tự động khớp bánh xe `k2` CUDA trên Colab:** `scripts/setup_colab_env.py` tự kiểm tra Python/PyTorch/CUDA trên Colab và cài đúng wheel dựng sẵn từ `k2-fsa.github.io/k2/cuda.html`.
- **Xuất thẳng sang `sherpa-onnx`:** `scripts/export_onnx.py` xuất bộ 3 file `encoder`, `decoder`, `joiner` cả **FP32** và **INT8** kèm `tokens.txt`, đẩy lên MinIO và đo WER/CER/RTF trên CPU bằng `scripts/eval_onnx.py`.

---

## Cấu trúc thư mục

```text
asr_vn_kids/
├── docs/
│   └── data_pipeline.md               # Đặc tả pipeline thu thập, clean, VAD, pseudo-label & Lhotse Shar
├── configs/
│   └── train_zipformer_offline.yaml   # Cấu hình model, data, MinIO, W&B, ONNX export
├── notebooks/
│   └── colab_train.ipynb              # Notebook mỏng chạy trên Colab (chứa ô điền keys placeholder)
├── scripts/
│   ├── setup_colab_env.py             # Cài k2 CUDA wheel + icefall + dependencies trên Colab
│   ├── prepare_shar.py                # Đóng gói CSV audio/text -> Lhotse Shar & push lên HF Hub
│   ├── train.py                       # Entrypoint training + MinIO auto-resume + W&B
│   ├── export_onnx.py                 # Average checkpoints -> ONNX FP32 + INT8 -> MinIO
│   └── eval_onnx.py                   # Benchmark WER/CER/RTF trên CPU bằng sherpa-onnx
├── src/asr_vn_kids/
│   ├── config.py                      # Pydantic config + env overrides
│   ├── storage/minio_store.py         # Atomic MinIO sync, latest.json, checkpoint rotation
│   ├── data/hf_shar.py                # Tải Lhotse Shar & base Zipformer model từ HF Hub
│   ├── data/shar_datamodule.py        # Lhotse Shar DataLoader + SpecAugment + SpeedPerturb
│   ├── training/wandb_logger.py       # W&B tracker hỗ trợ auto-resume run_id
│   ├── training/runner.py             # Vòng lặp finetune Zipformer (ScaledAdam + Eden + fp16)
│   └── export/onnx_exporter.py        # Export & quantize ONNX cho sherpa-onnx
└── tests/                             # Unit tests (config, MinIO store, Shar discovery)
```

---

## Định dạng Lhotse Shar kỳ vọng trên Hugging Face Dataset

```text
<hf_dataset_repo>/
├── train/
│   ├── cuts.000000.jsonl.gz
│   └── recording.000000.tar   (hoặc features.000000.tar)
├── valid/
│   ├── cuts.000000.jsonl.gz
│   └── recording.000000.tar
└── test/
    ├── cuts.000000.jsonl.gz
    └── recording.000000.tar
```

Nếu bạn mới có file CSV (`audio_path,text`), có thể đóng gói & đẩy lên HF Hub bằng:
```bash
export HF_TOKEN="hf_..."
python scripts/prepare_shar.py \
  --train-csv train.csv \
  --valid-csv valid.csv \
  --test-csv test.csv \
  --hf-repo YOUR_ORG/vn-kids-en-shar
```

---

## Cách chạy trên Google Colab

1. Mở `notebooks/colab_train.ipynb` trên Google Colab (chọn **Runtime → Change runtime type → T4 GPU**).
2. Điền các key/cấu hình thật vào **Cell 1 (Configuration & Keys)**:
   - `GITHUB_REPO_URL`, `GITHUB_TOKEN` (nếu repo private)
   - `HF_TOKEN`, `HF_DATASET_REPO`
   - `MINIO_ENDPOINT` *(lưu ý: phải là endpoint HTTPS public mà Colab truy cập được)*, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_BUCKET`
   - `WANDB_API_KEY`, `WANDB_PROJECT`, `WANDB_RUN_NAME`
3. Chạy lần lượt các cell:
   - **Cell 2:** Clone/pull repo từ GitHub.
   - **Cell 3:** Cài môi trường `k2` + `icefall` + dependencies (`scripts/setup_colab_env.py`).
   - **Cell 4:** Chạy finetune (`scripts/train.py`) — tự động resume nếu MinIO đã có `latest.json`.
   - **Cell 5:** Export ONNX (FP32 + INT8) & đẩy bundle lên MinIO (`scripts/export_onnx.py`).
   - **Cell 6:** Đánh giá WER/CER & tốc độ RTF trên CPU bằng `sherpa-onnx` (`scripts/eval_onnx.py`).

> **Bảo mật:** Chỉ lưu bản notebook đã điền key trên Google Drive cá nhân, không commit bản chứa key thật lên GitHub.

---

## Chạy inference trên CPU / Edge sau khi export

```python
import sherpa_onnx, soundfile as sf

recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder="onnx_export/encoder.int8.onnx",
    decoder="onnx_export/decoder.int8.onnx",
    joiner="onnx_export/joiner.int8.onnx",
    tokens="onnx_export/tokens.txt",
    num_threads=4,
    sample_rate=16000,
    feature_dim=80,
    decoding_method="modified_beam_search",
    provider="cpu",
)
audio, sr = sf.read("sample.wav", dtype="float32")
stream = recognizer.create_stream()
stream.accept_waveform(sr, audio)
recognizer.decode_stream(stream)
print(stream.result.text)
```
