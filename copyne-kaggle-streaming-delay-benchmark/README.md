# Benchmark Streaming Chunk + Cơ chế Delay với checkpoint CopyNE gốc trên Kaggle

Gói này kết hợp khung benchmark đa độ dài chunk của `copyne-kaggle-streaming-benchmark` với đầy đủ cơ chế trì hoãn commit (**delay**) của `copyne-kaggle-modular-v2`, thiết kế gọn nhẹ, dễ tinh chỉnh tham số và chạy trực tiếp trên Kaggle 1–4 GPU (offline wheelhouse).

## 1. Các chế độ trong benchmark mặc định (`benchmark_delay.json`)

| Condition | Audio được giải mã | Chính sách commit |
| --- | --- | --- |
| `OFFLINE_ORIGINAL` | Toàn bộ câu, một lần gọi | Cuối câu |
| `STREAM_<ms>MS_IMMEDIATE` | Prefix đã nhận mỗi `ms` (200, 300, 500, 1000 ms) | Commit ngay sau mỗi lần giải mã (`delay.enabled=False`) |
| `STREAM_<ms>MS_DELAY` | Prefix đã nhận mỗi `ms` (200, 300, 500, 1000 ms) | Giữ tentative và chỉ commit prefix ổn định theo các guard delay (`delay.enabled=True`), flush ở chunk cuối |

Tất cả condition dùng cùng checkpoint `avg.model`, cùng tập test, cùng từ điển NE gốc đầy đủ (không pruning, không verifier), cùng Fbank đã trích một lần cho mỗi câu và FP32.

## 2. Cơ chế Delay (từ `copyne-kaggle-modular-v2`) và tương tác với Chunk Streaming

Tại mỗi chunk đã nhận thêm frame Kaldi hoàn chỉnh (`end >= min_frames` và `end > transferred`), khi `delay.enabled=True` và chưa phải chunk cuối:

1. **Stability & Holdback (`commit_cut`)**: chỉ xét các token giữ nguyên qua ít nhất `stable_updates` lần cập nhật chunk liên tiếp, và chừa lại tối thiểu `hold_tokens` token ở cuối hypothesis.
2. **Acoustic Guard (`acoustic_guard`)**: chạy `model.ctc.log_softmax(enc)` trên output encoder của chính chunk hiện tại (không chạy lại encoder), đếm số token CTC greedy (đã gộp lặp & bỏ blank) rồi giới hạn `cut <= max(0, guard_count - acoustic_guard_tokens)`.
3. **Open-Entity-Prefix Guard (`protect_open_prefix`)**: dùng chỉ mục âm vị `pypinyin` của từ điển NE (xây sẵn 1 lần ngoài thời gian đo RTF) để không commit xuyên qua hậu tố đang mở có thể kéo dài thành một NE dài hơn trong từ điển.
4. **Không cắt giữa Copy Span (`avoid_split`)**: kiểm tra lại sau mọi guard để điểm cắt `cut` không bao giờ cắt đôi một copy action.
5. **Flush an toàn ở chunk cuối**: ở mốc nhận cuối cùng (`samples == num_samples`), toàn bộ phần tentative còn lại (kể cả trường hợp phần mẫu audio dư ở cuối không tạo thêm frame Kaldi hoàn chỉnh mới) đều được flush cùng đầy đủ copy event, đảm bảo không mất token và không đếm trùng copy event.

## 3. Tinh chỉnh tham số nhanh

Có 4 preset sẵn trong `configs/`:
- `configs/benchmark_delay.json` (mặc định): so sánh đầy đủ `OFFLINE_ORIGINAL` + `IMMEDIATE` + `DELAY` trên `[200, 300, 500, 1000]` ms.
- `configs/delay_only_chunks.json`: chỉ chạy `OFFLINE_ORIGINAL` + `DELAY` trên `[200, 300, 500, 1000]` ms (tiết kiệm thời gian GPU nếu đã có kết quả immediate).
- `configs/delay_sweep.json`: sweep nhiều cấu hình delay (`LIGHT`, `DEFAULT`, `STRICT`, `NO_GUARD`) qua `delay_profiles` trên `[300, 500, 1000]` ms.
- `configs/quick_smoke.json`: chạy thử nhanh 20 câu trên `[300, 500]` ms kèm `save_decision_trace=True`.

Ba cách tinh chỉnh trực tiếp trong notebook (`copyne-kaggle-streaming-delay.ipynb`) hoặc file JSON:

1. **Đổi độ dài chunk và bật/tắt nhóm condition**:
   ```python
   cfg.update(
       chunk_ms=[200, 300, 500, 1000, 2000],
       include_offline=True,
       include_immediate=True,
       include_delay=True,
   )
   ```
2. **Chỉnh từng tham số delay**:
   ```python
   cfg['delay'].update(
       hold_tokens=3,            # 0 để tắt holdback
       stable_updates=2,         # 1 để tắt stability check
       acoustic_guard=True,      # False để tắt CTC acoustic guard
       acoustic_guard_tokens=1,
       protect_open_prefix=True, # False để tắt open-prefix guard
       open_prefix_max_prefix=3,
   )
   ```
3. **Sweep nhiều cấu hình delay trên cùng tập `chunk_ms`** bằng `delay_profiles` (mỗi profile kế thừa mặc định từ `cfg['delay']`):
   ```python
   cfg['delay_profiles'] = [
       {'name': 'H2_S2', 'hold_tokens': 2, 'stable_updates': 2},
       {'name': 'H3_S2', 'hold_tokens': 3, 'stable_updates': 2},
       {'name': 'NO_GUARD', 'acoustic_guard': False, 'protect_open_prefix': False},
   ]
   ```
4. **Hoặc tự định nghĩa danh sách `cfg['experiments']`** nếu muốn cấu hình `delay`, `beam_size` hoặc `copy_threshold` khác nhau cho từng chunk.

Mọi khóa sai tên hoặc kiểu dữ liệu không hợp lệ đều báo lỗi ngay khi gọi `load_config(cfg)` trước khi khởi chạy GPU. Cell config trong notebook in sẵn bảng toàn bộ condition đã resolve (`format_experiments_table`) để kiểm tra trước khi chạy.

## 4. Chạy trên Kaggle

1. Upload folder `copyne-kaggle-streaming-delay-benchmark` dưới dạng Kaggle Dataset và import `copyne-kaggle-streaming-delay.ipynb`.
2. Attach các dataset: code này, source CopyNE gốc, checkpoint `avg.model`, AISHELL và wheelhouse offline.
3. Gói **không thêm dependency mới** so với `copyne-kaggle-streaming-benchmark` và `copyne-kaggle-modular-v2`, nên bạn có thể **dùng lại trực tiếp wheelhouse cũ** (`ENV_MODE='offline'`). Nếu môi trường Kaggle đổi Python/Torch, bật Internet và chạy `ENV_MODE='prepare'` một lần để tạo wheelhouse mới.
4. Sửa các đường dẫn trong cell config, thử trước với `max_samples=20` (hoặc `PRESET='quick_smoke'`), sau đó đặt `max_samples=None` cho toàn bộ split.
5. Để resume nếu phiên Kaggle hết giờ: attach thư mục kết quả cũ và đặt `cfg['resume_from']` trỏ đến thư mục chứa `manifest.json`. Các record đã hoàn tất sẽ được tái sử dụng.

Chạy bằng CLI khi môi trường đã sẵn sàng:

```bash
python -m copyne_runner --config configs/benchmark_delay.json
```

## 5. Kết quả đầu ra

Mọi file nằm trong `/kaggle/working/copyne_streaming_delay_benchmark/<run_id>/`:
- `summary_metrics.csv` / `summary_metrics.txt`: CER, WER jieba, NE-CER, NE exact recall, SER, S/D/I, `compute_RTF`, `commit_lag_mean/p50/p95_s`, `mean_revised_tokens`, `mean_audio_chunks`, `mean_decode_calls` cùng đầy đủ tham số `delay_*`.
- `paired_delay_vs_immediate.csv`: **so sánh cặp trực tiếp Delay vs Immediate cho từng `chunk_ms`** (delta CER/WER/NE-CER kèm 95% bootstrap CI, delta commit lag và delta RTF).
- `paired_bootstrap.csv`: so sánh cặp mọi condition với baseline chính (`OFFLINE_ORIGINAL` mặc định).
- `predictions_<condition>.jsonl`, `per_audio_metrics.csv`, `per_entity_metrics.csv`, `error_components*.csv`, `ne_error_patterns.csv`, `report.html`, `completion_status.json`.
