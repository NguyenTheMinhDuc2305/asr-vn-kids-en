# Data Processing Pipeline — Vietnamese Children English ASR

Tài liệu đặc tả quy trình thu thập, làm sạch, gán nhãn và đóng gói dữ liệu (**Lhotse Shar**) để finetune mô hình **Offline Zipformer RNN-T** tiếng Anh dành cho trẻ em Việt Nam.

---

## 1. Kết quả khảo sát nguồn dữ liệu (`edupia_ai`) & Audit audio thực tế

### 1.1. Thống kê các collection chứa audio/video trong MongoDB `edupia_ai`

| Collection | Tổng docs | Nguồn media & tình trạng | Thời lượng ước tính | Vai trò trong pipeline |
| :--- | ---: | :--- | ---: | :--- |
| **`speaking_score_evaluation`** | 663,551 | • **449,181** docs `status=SUCCESS`, host `edupia.vn`, `pronunciationScore >= 3` (`.mp4` HD, **59–90 MB/file**, AAC 44.1/48kHz — **HTTP 200**), thuộc **117,987 học sinh** (TB **3.8 bài/HS**, max 50 bài)<br>• 12,973 docs `edupia.vn` có `pronunciationScore < 3`<br>• ~106,421 docs cũ ở `f*-zvc.dlmd.me` (nguy cơ 404) | **6,622 giờ thô** (nhóm `edupia.vn`, score ≥ 3, TB 53.1s/bài) | **Nguồn chủ lực.** Đủ `GRADE_1` → `GRADE_9`, có `grade`, `topicName`, `pronunciationScore`. Không có transcript (chỉ có `sampleAnswer`). |
| **`free_trial_video_service`** | 19,222 | • **10,765** docs `guardrailValid=true` (`.webm` Opus / `.m4a` AAC, ~100–300 KB; có một số link 404)<br>• **8,000 (41.6%)** docs bị `REJECTED` (im lặng, rỗng, tiếng ồn, đọc sai, người lớn nói bậy) | ~15–25 giờ thô (~6–10 giờ sau VAD) | **Nguồn bổ trợ.** **Không dùng thẳng `correctText`** làm nhãn train vì audio thường lặp nhiều lần và lẫn giọng phụ huynh. |
| **`ai_speaking_score_evaluation`** | 41,576 | Trỏ tới `f*-zvc.dlmd.me` — mẫu kiểm tra trả về **HTTP 404** | ~586 giờ (nếu còn sống) | **Loại trừ mặc định** (chỉ mở lại nếu kiểm tra HTTP HEAD thấy tỷ lệ link sống đáng kể). |

### 1.2. Các đặc thù thực tế phát hiện khi nghe mẫu audio học sinh
1. **Lẫn giọng phụ huynh & đọc lặp nhiều lần (`free_trial_video_service`):** Một bản ghi dài 17.5s cho câu mẫu `"This is a cup"` chứa 2 lượt phụ huynh đọc mớm + 3–4 lượt bé đọc lặp kiểu Việt hóa (*"zit i ơ cắp"*) + 5s rè mic ở cuối.
2. **Tạp âm môi trường mạnh (`speaking_score_evaluation`):** Xuất hiện tiếng gà gáy, xe máy chạy qua, tiếng quẹt/gõ vào mic điện thoại và các khoảng ngập ngừng dài 1–3 giây giữa câu.
3. **Phát âm L2 biến dạng & xen lẫn tên riêng tiếng Việt:**
   - Hầu hết bài có tên người & địa danh Việt Nam (*"Tuấn"*, *"Thái Nguyên"*, *"Linh"*, *"Nghệ An"*, *"Hoàng Mai"*, *"Hà Nội"*).
   - Ở dải `pronunciationScore` 4–6 (chiếm >65% tập dữ liệu), nhiều từ dài bị biến dạng mạnh (*`laboratory` → "la-bo-to-ri-ơ"*, *`facilities` → "fac-li-di-sis"*, *`listening` → "listen"*); ngay cả điểm 9 vẫn có *`talk` → "take"*, *`weekend` → "week-kết"*.
4. **Lặp khuôn mẫu (Template Bias):** Rất nhiều bài dùng chung câu mở đầu (*"Hi, I'm... I'm from... Today, I will talk about..."*) và câu kết (*"That's all. Thank you for listening. Goodbye!"*).
5. **Băng thông video khổng lồ:** Mỗi bài `.mp4` nặng **~60–90 MB** (~1.3 MB/giây video). Nếu tải toàn bộ 449k bài = **~31 TB** video gốc. Bắt buộc phải tách thẳng audio `16kHz mono FLAC` (~55 MB/giờ, nhẹ hơn **~140 lần**).

### 1.3. Quy mô & Dung lượng mục tiêu theo từng đợt

| Quy mô | Số bài nguồn cần quét | Băng thông `.mp4` qua mạng | Audio sạch sau VAD (~65%) | Lhotse Shar (`FLAC 16kHz`) | Phù hợp Colab + HF? |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Đợt 1 — PoC (`v1`)** | ~5,000 bài | ~350 GB | **~50 giờ** | **~2.8 GB** | ✅ Rất nhanh (<1 phút tải) |
| **Đợt 2 — Scale (`v2`)** | +15,000 bài | ~1.0 TB | **+150 giờ (tổng 200h)** | **~11 GB** | ✅ Rất gọn trên `/content` |
| **Đợt 3 — Production (`v3`)** | +20,000 bài | ~1.4 TB | **+200 giờ (tổng 400h)** | **~22 GB** | ✅ Đạt điểm bão hòa tốt nhất |
| *Toàn bộ kho (không khuyến nghị)* | *449,181 bài* | *~31 TB* | *~4,300 giờ* | *~235 GB* | ❌ Quá tải đĩa Colab & lặp template |

---

## 2. Cơ chế lấy dữ liệu tăng dần (Incremental) & Chống rò rỉ

Để lấy **50 giờ trước (`v1`)** rồi mở rộng lên **200 giờ (`v2`) → 400 giờ (`v3`)** mà không bao giờ lấy trùng hay phải đóng gói lại dữ liệu cũ, hệ thống áp dụng **3 nguyên tắc cố định**:

### 2.1. Chia `train / valid / test` bất biến theo học sinh (Deterministic Speaker Split)
Mỗi học sinh được xác định bằng `speaker_id` (lấy từ `username`, fallback sang `profileId` hoặc `phone` đã băm SHA-256). Phân tách tập được tính cố định bằng hàm băm:

```python
bucket = int(hashlib.sha256(f"edupia_asr_v1:{speaker_id}".encode()).hexdigest(), 16) % 100
# 0..1  -> test  (2% học sinh)
# 2..3  -> valid (2% học sinh)
# 4..99 -> train (96% học sinh)
```

- Một học sinh đã rơi vào `test` sẽ **mãi mãi ở `test`** across tất cả các đợt `v1`, `v2`, `v3`; ngược lại, **toàn bộ các audio của một học sinh thuộc `train` đều có thể được dùng hết cho `train`** (chỉ không để cùng 1 học sinh vừa ở `train` vừa ở `test`).
- Đảm bảo không bao giờ xảy ra *speaker leakage* và WER giữa các phiên bản model so sánh công bằng trên cùng 1 tập `test`.

### 2.2. Bảng theo dõi trung tâm (`registry.sqlite` — Local + Auto-sync MinIO)
File `data_prep/registry.sqlite` nằm trên máy local khi chạy để đọc/ghi nhanh (và có thể resume ngay nếu mất điện/ngắt mạng), đồng thời **tự động pull trước khi chạy & push sao lưu lên MinIO** (`s3://<bucket>/data_registry/registry.sqlite`, ~10–20 MB). File này nằm trong `.gitignore` (không đẩy lên GitHub).

**Schema 3 bảng chính trong `registry.sqlite`:**
1. **`documents`** (1 dòng / 1 MongoDB `_id` đã từng duyệt):
   - `doc_id` (PK), `collection`, `speaker_hash`, `split` (`train`/`valid`/`test`), `grade`, `topic_name`, `pronunciation_score`, `media_url`, `raw_duration_sec`, `batch_id` (`v1_50h`, `v2_200h`...), `status` (`pending`, `extracted`, `failed_404`, `failed_decode`, `rejected_quality`, `rejected_no_speech`, `labeled`, `packaged`), `kept_speech_sec`, `updated_at`.
2. **`segments`** (1 dòng / 1 đoạn câu sau khi cắt Silero VAD):
   - `segment_id` (PK), `doc_id` (FK), `split`, `batch_id`, `start_sec`, `end_sec`, `duration_sec`, `audio_relpath`, `mean_db`, `peak_db`, `snr_db`, `teacher1_text`, `teacher2_text`, `teacher_wer`, `final_text`, `label_source` (`consensus`, `human_gold`), `status` (`clean_unlabeled`, `labeled_ok`, `rejected_consensus`, `rejected_template_cap`, `packaged`).
3. **`batches`** (theo dõi số thứ tự shard đã xuất cho mỗi split):
   - `batch_id`, `split`, `shard_start_idx`, `shard_end_idx`, `num_segments`, `total_hours`, `hf_tag`, `created_at`.

### 2.3. Đóng gói Lhotse Shar nối tiếp (Incremental Sharding)
- Đợt `v1` xuất shard `000000` → `000014` lên Hugging Face Dataset và gắn tag **`v1-50h`**.
- Đợt `v2` đọc `shard_end_idx` từ bảng `batches`, xuất nối tiếp từ **`000015`** → `000059`, chỉ upload các shard mới và gắn tag **`v2-200h`**.
- Không cần xử lý lại hay upload lại 50 giờ của `v1`.

---

## 3. Luồng xử lý tổng thể (6 bước — 2 Giai đoạn)

```mermaid
flowchart TD
    M[(MongoDB edupia_ai)] --> S1
    R[(registry.sqlite<br/>Local + MinIO Sync)] <--> S1

    subgraph PhaseA ["Giai đoạn A: Thu thập & Làm sạch Audio (Làm trước)"]
        S1["Bước 1: Stratified Sampling<br/>& Loại trừ seen doc_id"]
        S2["Bước 2: Tách Audio 16kHz FLAC<br/>& Lọc lỗi HTTP / Volume / Clipping"]
        S3["Bước 3: Silero VAD cắt câu 1.5-15s<br/>& Lọc nhiễu / Tách giọng phụ huynh"]
        S1 --> S2 --> S3
    end

    S3 --> R
    S3 --> C1[("Kho audio sạch chưa gán nhãn<br/>(FLAC segments + metadata)")]

    subgraph PhaseB ["Giai đoạn B: Gán nhãn & Đóng gói Shar (Làm sau khi duyệt Giai đoạn A)"]
        S4["Bước 4: Consensus Pseudo-Labeling<br/>(2 Teacher) + Duyệt tay Gold valid/test"]
        S5["Bước 5: Giảm lặp Template<br/>& Trộn 20-25% tiếng Anh thương mại mở"]
        S6["Bước 6: Đóng gói Lhotse Shar nối tiếp<br/>& Push Hugging Face + Git Tag"]
        S4 --> S5 --> S6
    end

    C1 --> S4
    S6 --> HF[("Hugging Face Dataset<br/>(v1-50h, v2-200h, ...)")]
    S6 --> R
```

---

## 4. Đặc tả chi tiết từng bước

### Giai đoạn A — Thu thập, Tách audio & Cắt VAD (Bước 1 → Bước 3)

#### Bước 1: Lọc Metadata & Stratified Sampling
- **Nguồn lấy mặc định:**
  - `speaking_score_evaluation`: `status == "SUCCESS"`, `evaluationMediaUrl` khớp `static-exam-speak.edupia.vn` hoặc `static.edupia.vn`, `evaluationResult.summaryResult.pronunciationScore >= 3`, `evaluationResult.duration` trong `[10, 120]` giây.
  - `free_trial_video_service`: `guardrailValid == true`, `status == "SUCCESS"`.
- **Loại trừ trùng lặp:** Bỏ qua mọi `_id` đã tồn tại trong bảng `documents` của `registry.sqlite` (bao gồm cả các bài đã thất bại/bị loại ở đợt trước).
- **Lấy mẫu phân tầng (Stratified Sampling):**
  - Rải đều theo ma trận **`grade` (`GRADE_1`..`GRADE_9`) × `pronunciationScore` (nhóm 3–4, 5–6, 7–8, 9–10)**.
  - Tùy chọn **`max_docs_per_speaker_per_batch`** (mặc định `2` cho batch PoC nhỏ để ưu tiên nhiều chất giọng khác nhau trước; **các bài còn lại của học sinh đó KHÔNG bị bỏ** mà vẫn nằm trong MongoDB để lấy tiếp ở batch sau; đặt `null` nếu muốn gom hết toàn bộ bài của từng học sinh trong 1 lần).
  - Dừng tự động khi tổng thời lượng sạch tích lũy sau Bước 3 đạt mục tiêu (ví dụ: `target_hours = 50.0`, hoặc `null` để chạy toàn bộ).

#### Bước 2: Tách Audio chuẩn & Lọc lỗi kỹ thuật
- **Trích xuất audio nhẹ:** Chạy `ffmpeg` tách trực tiếp stream audio (bỏ video `-vn`), chuẩn hóa về **`16,000 Hz`, `mono`, `16-bit FLAC`** (tải tạm `.mp4` rồi xóa ngay lập tức sau khi extract xong để không đầy ổ đĩa).
- **Lọc lỗi tự động:**
  - HTTP ≠ 200 (404/403/timeout) → đánh dấu `failed_404` trong `registry.sqlite`.
  - File hỏng / không có audio stream → đánh dấu `failed_decode`.
  - Âm lượng quá nhỏ (`mean_volume < -35 dB`) hoặc không có tín hiệu (`max_volume < -24 dB`) → đánh dấu `rejected_quality`.
  - Tỷ lệ clipping quá cao (> 2% mẫu chạm ngưỡng đỉnh ±1.0) → đánh dấu `rejected_quality`.

#### Bước 3: Cắt đoạn câu bằng Silero VAD & Lọc rác âm thanh
- Chạy **Silero VAD** (`16kHz`, `threshold = 0.45`, `min_speech_duration = 0.35s`, `min_silence_duration = 0.30s`, padding `200ms` đầu/cuối có chặn không tràn sang đoạn kế tiếp).
- Gom các vùng speech gần nhau (`gap <= 0.25s`, trần gom mềm `12s`) thành từng **segment** dài từ **`1.5s` đến `15.0s`**. Nếu một đoạn liên tục vẫn vượt `15.0s`, tự động tìm **điểm năng lượng thấp nhất (khoảng nghỉ/nhịp thở)** trong cửa sổ `[8.25s..15.0s]` để cắt, tránh cắt cụt giữa từ.
- **Lọc chất lượng ở mức segment:**
  - Bỏ segment có tỷ lệ speech/tổng thời lượng quá thấp (`speech_ratio < 0.35`).
  - Ước lượng **SNR** (so sánh năng lượng vùng speech vs. vùng non-speech); bỏ các đoạn quá ồn/thì thầm (`snr_db < 10.0 dB`, `mean_db < -35.0 dB`).
  - Riêng với `free_trial_video_service`: chạy thêm kiểm tra số lượt nói/giọng (hoặc cắt tách từng lượt nói riêng lẻ, loại đoạn lặp quá ngắn) để không dính giọng phụ huynh mớm bài chung 1 đoạn với trẻ.
- **Đầu ra của Giai đoạn A:**
  - Thư mục audio sạch dạng `FLAC 16kHz mono` chia theo `split` (`train/`, `valid/`, `test/`).
  - Bảng `registry.sqlite` được cập nhật đầy đủ & sync lên MinIO.
  - Báo cáo thống kê tự động (`audit_report.json`): số bài đã duyệt, tỷ lệ 404/rejected, phân bố giờ theo `grade` và `pronunciationScore`, để bạn nghe kiểm tra ngẫu nhiên 20–30 segment trước khi sang Giai đoạn B.

---

### Giai đoạn B — Gán nhãn, Cân bằng & Đóng gói Lhotse Shar (Bước 4 → Bước 6)

#### Bước 4: Consensus Pseudo-Labeling (2 Teacher) + Gold Set duyệt tay
- **Tập `valid` (~2 giờ) & `test` (~2–5 giờ):**
  - Chạy Teacher tạo bản nháp → **bắt buộc rà soát/chỉnh tay (Gold Set)** để làm thước đo WER chuẩn cho toàn bộ dự án.
- **Tập `train`:**
  - Chạy **2 model Teacher độc lập** trên từng segment:
    - **Teacher 1:** `Whisper-large-v3` (hoặc `faster-whisper large-v3`, `language="en"`, tắt hallucination trên im lặng).
    - **Teacher 2:** `NVIDIA Parakeet-TDT-0.6B` / `Canary` (hoặc `Gemini Audio`).
  - Chuẩn hóa text cả 2 đầu ra (bỏ dấu câu, chữ thường/hoa đồng nhất, chuẩn hóa số sang chữ, bỏ dấu tiếng Việt ở tên riêng như `Ha Noi`, `Nghe An`).
  - **Lọc ngôn ngữ tiếng Anh (Language ID):** Loại bỏ các đoạn hội thoại **tiếng Việt ngoài lề** đầu/cuối video (kiểu *"Mẹ quay chưa"*, *"Nào..."*) bằng cách chỉ giữ các đoạn có `detected_language == "en"` và `lang_prob >= 0.75`.
  - Tính độ lệch **`teacher_wer`** giữa Teacher 1 & Teacher 2:
    - **Giữ (`labeled_ok`)** khi `teacher_wer <= 0.12` (12%) và số từ ≥ 2 và tốc độ nói hợp lý (`0.5 <= words_per_sec <= 5.5`).
    - **Loại (`rejected_consensus`)** khi 2 teacher phiên âm khác nhau nhiều (dấu hiệu học sinh đọc quá biến dạng không nhận diện được, tiếng Việt chen ngang, hoặc nhiễu nặng).

#### Bước 5: Giảm thiên lệch Template & Trộn dữ liệu tiếng Anh mở
- **Template Capping:** Giới hạn tối đa số lần xuất hiện của các câu khung lặp lại quá nhiều (*"thank you for listening"*, *"that is all"*, *"goodbye"*, *"hi i am..."*, *"this is a cup"*) — ví dụ tối đa 50–100 lần mỗi câu khung trong 50 giờ train để model tập trung học thân bài đa dạng.
- **Data Mixing (chống Catastrophic Forgetting):**
  - **75–80%:** Audio sạch trẻ em Việt Nam từ `edupia_ai`.
  - **20–25%:** Audio tiếng Anh thương mại mở (**Speechocean762** — CC-BY 4.0 + **LibriSpeech / Common Voice EN** — CC-BY 4.0 / CC0).

#### Bước 6: Đóng gói Incremental Lhotse Shar & Push lên Hugging Face Hub
- Dùng `lhotse` đóng gói từng split thành các shard `.tar` (`fields={"recording": "flac"}`, `shard_size = 2000` cuts/shard, ~150–250 MB/shard).
- Đánh số nối tiếp từ `shard_end_idx + 1` trong bảng `batches` của `registry.sqlite`.
- Đẩy shard mới lên repo Hugging Face Dataset (private) và tạo Git Tag (`v1-50h`, `v2-200h`, ...).

---

## 5. Bảng tham số mặc định cho Giai đoạn A (Bước 1 → Bước 3)

| Tham số | Giá trị mặc định (Đợt 1 PoC) | Ghi chú |
| :--- | :--- | :--- |
| `batch_id` | `v1_50h` | Tên định danh lô lấy dữ liệu |
| `target_clean_hours` | `50.0` giờ | Tổng thời lượng sạch sau VAD (`train` + `valid` + `test`) |
| `min_pronunciation_score` | `3` | Bỏ các bài điểm 0–2 (chủ yếu nhiễu/không nói được) |
| `max_docs_per_speaker_per_batch` | `2` (hoặc `null` = lấy hết) | Chỉ giới hạn *trong 1 batch nhỏ* để ưu tiên đa dạng giọng; các bài còn lại của học sinh đó vẫn được lấy ở các batch sau |
| `sample_rate` / `format` | `16000 Hz`, mono, `FLAC` | Chuẩn đầu vào Zipformer & Lhotse Shar |
| `min_mean_db` | `-35.0 dB` | Lọc audio quá nhỏ / thì thầm / im lặng |
| `max_clip_ratio` | `0.02` (2%) | Lọc audio bị rè/vỡ tiếng nặng |
| `vad_min_silence_sec` / `merge_gap_sec` | `0.30 s` / `0.25 s` | Tách gọn theo nhịp nghỉ câu, tránh dính cục 15s |
| `vad_segment_min_sec` / `max_sec` | `1.5 s` / `15.0 s` | Cắt tại điểm năng lượng thấp nhất nếu >15s |
| `min_snr_db` | `10.0 dB` | Lọc đoạn tạp âm nền quá lớn / rè mờ |
| `download_workers` | `4` | Số luồng tải + `ffmpeg` song song |
| `sync_registry_every_n` | `200` bài | Đồng bộ `registry.sqlite` lên MinIO định kỳ |
