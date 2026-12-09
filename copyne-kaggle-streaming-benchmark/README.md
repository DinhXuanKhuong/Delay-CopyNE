# Benchmark streaming với checkpoint CopyNE gốc trên Kaggle

| Condition | Audio được giải mã | Phát kết quả |
| --- | --- | --- |
| `OFFLINE_ORIGINAL` | Toàn bộ câu, một lần gọi `copy_recognize` | Cuối câu |
| `STREAM_200MS` | Phần audio đã nhận, cập nhật mỗi 200 ms | Commit ngay sau mỗi lần giải mã |
| `STREAM_300MS` | Phần audio đã nhận, cập nhật mỗi 300 ms | Commit ngay sau mỗi lần giải mã |
| `STREAM_500MS` | Phần audio đã nhận, cập nhật mỗi 500 ms | Commit ngay sau mỗi lần giải mã |
| `STREAM_1000MS` | Phần audio đã nhận, cập nhật mỗi 1.000 ms | Commit ngay sau mỗi lần giải mã |

Mọi condition dùng cùng checkpoint `avg.model`, cùng test split, từ điển NE chính thức đầy đủ, beam size 10, copy threshold 0.9 và FP32. Baseline gọi encoder và beam search gốc trên toàn câu. Hook quan sát đường beam thắng để ghi lại copy event. Streaming dùng chính sách `STREAM_IMMEDIATE` của modular v2. Mỗi lần giải mã chỉ nhận các frame đã hoàn tất tại mốc hiện tại, giữ cố định token đã phát và commit ngay cả phần mới. EOS của một prefix kết thúc lần giải mã đó. Chunk cuối được tính theo độ dài audio thực tế và có thể ngắn hơn. Nếu chunk chưa đủ frame cho subsampling hoặc chưa bổ sung frame mới, nó giữ nguyên kết quả hiện tại.

Cấu hình CopyNE công bố dùng Conformer với convolution hai chiều và không bật static/dynamic chunk training. `forward_chunk_by_chunk` của WeNet yêu cầu một trong hai chế độ đó. Benchmark giữ encoder gốc và chạy lại encoder trên prefix đã nhận. Vì vậy encoder tính lại phần lịch sử ở các mốc và `compute_RTF` phản ánh chi phí này. Pipeline inference chỉ có CopyNE và commit ngay, với weights giữ nguyên qua strict load. [Cấu hình Conformer](https://github.com/zsLin177/CopyNE/blob/main/conf/copyne-conformer.yaml) · [API encoder](https://github.com/zsLin177/CopyNE/blob/main/wenet/transformer/encoder.py) · [Decoder CopyNE](https://github.com/zsLin177/CopyNE/blob/main/wenet/transformer/asr_model.py)

## Chạy trên Kaggle

1. Upload folder này dưới dạng Kaggle Dataset và import `copyne-kaggle-streaming.ipynb`. Attach các dataset chứa source CopyNE gốc, checkpoint và AISHELL. Source cần có `conf/copyne-conformer.yaml`, CMVN, char vocab, NE vocab và annotation của split đã chọn.
2. Chọn GPU rồi cập nhật `PROJECT_DIR`, `WHEEL_DIR`, `checkpoint`, `code_root` và `audio_root` trong notebook. `PROJECT_DIR` là folder chứa `copyne_runner/`.
3. Dùng `ENV_MODE='offline'` với wheelhouse modular v2 nếu Python ABI, Torch và TorchAudio khớp. Nếu cần tạo wheelhouse, bật Internet và chạy `ENV_MODE='prepare'` để tạo folder `/kaggle/working/copyne_wheelhouse`. Sau đó attach folder wheelhouse và chạy lại bằng `offline`. Dùng `RUN_EVALUATION=True` nếu muốn benchmark ngay trong phiên prepare.
4. Đặt `max_samples=20` để kiểm tra luồng chạy. Đặt `max_samples=None` cho toàn bộ `test_addne`. Có thể đổi sang `test-ne`, hoặc sửa `chunk_ms` để chọn lại lịch cập nhật. Mọi condition luôn có chung beam size và copy threshold. Bật `save_decision_trace` nếu cần đối chiếu transcript và số frame tại từng mốc.
5. Kết quả nằm dưới `/kaggle/working/copyne_streaming_benchmark/<run_id>/`. Để chạy tiếp ở phiên mới, attach kết quả dở và đặt `resume_from` đến thư mục có `manifest.json` với cùng cấu hình. Runner dùng lại record đã hoàn tất.

Có thể chạy bằng CLI sau khi môi trường đã sẵn sàng, từ thư mục chứa `copyne_runner/`.

```bash
python -m copyne_runner --config configs/benchmark.json
```

## GPU và cách tính thời gian

Runner chia utterance theo chi phí ước lượng từ độ dài WAV, dùng tới 4 GPU khả dụng với mặc định `gpu_ids='auto'`. Mỗi GPU có một tiến trình, một model và một context embedding dùng xuyên suốt shard. Fbank được tính một lần cho mỗi utterance và dùng chung cho mọi condition. Các chunk chỉ truyền phần frame mới từ bộ nhớ CPU đã pin. Copy trace giữ trên GPU đến khi beam search kết thúc. Các condition chạy độc lập về suy luận encoder/decoder để so sánh thời gian.

`compute_RTF` là tổng thời gian xử lý chia tổng thời lượng audio. Thời gian này gồm truyền tensor, encoder, giải mã và ghi nhận đường copy. Trích fbank, tạo context embedding, CTC forced alignment để chấm commit lag, I/O và tổng hợp báo cáo nằm ngoài phép đo. `execution.json` lưu wall time của các worker. Commit lag đo chênh lệch giữa mốc audio đã nhận khi commit và mốc CTC ước lượng hậu kiểm cho các ký tự khớp, tính cả timestamp cuối câu của baseline. `mean_audio_chunks` và `mean_decode_calls` giúp kiểm tra số lần nhận audio và số lần giải mã.

## Kết quả

- `summary_metrics.csv` và `summary_metrics.txt` lưu CER, WER jieba, NE-CER, NE exact recall, SER, S/D/I, các chỉ số dictionary/copy, RTF và commit lag. Các tỷ lệ GT pruning để trống vì từ điển giữ đầy đủ.
- `paired_bootstrap.csv` so sánh CER, WER và NE-CER với baseline offline trên cùng utterance hoàn tất. Cột delta trong bảng tổng hợp xuất hiện khi đã có baseline và chỉ điền cho condition có cùng tập utterance.
- `predictions_*.jsonl`, `per_audio_metrics.csv`, `per_entity_metrics.csv`, `report.html` và các CSV phân tích lỗi giữ công thức chấm điểm của modular v2. `completion_status.json` cho biết độ phủ của lần chạy.
