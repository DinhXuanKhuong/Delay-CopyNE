# Ghi chú bàn giao v2

- Notebook vẫn 7 cell; source inference engine/driver/verifier/model loader/features giữ nguyên v1.
- Thêm S/D/I counts/rates, global NE/non-NE alignment partition, pattern/entity/audio comparisons và report-only cho kết quả cũ.
- Bỏ `pack_run`, CLI `--zip` và ZIP tự động trong notebook, kể cả wheelhouse. ZIP bàn giao chỉ là gói source để upload Dataset. Pruning event JSONL gzip theo audio vẫn giữ như v1.
- Đã rà cú pháp Python/JSON/notebook và đối chiếu file inference giữa v1/v2. Không chạy thêm unit/integration test, full inference hoặc GPU benchmark trong lần bàn giao này.
- Không có S/D/I thật mới của run b058d662a27a23d8 được tính ở đây. Cần records/predictions hoặc per-audio + per-entity CSV để chạy report-only; hai summary CSV không đủ.
- Bản v2 không thêm dependency; wheelhouse cũ dùng lại khi môi trường khớp. Dùng thư mục output mới cho report-only để giữ nguyên kết quả cũ.
