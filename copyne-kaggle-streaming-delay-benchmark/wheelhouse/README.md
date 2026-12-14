# Wheelhouse được tạo trên Kaggle online

Thư mục này là vị trí dự kiến chứa wheel, **chưa có wheel binary trong gói code** vì chưa biết Python/torch/torchaudio thực tế của phiên Kaggle của bạn.

Notebook ngắn có chế độ `ENV_MODE="prepare"`: chạy khi có Internet để tạo `/kaggle/working/copyne_wheelhouse/` với toàn bộ add-on wheels, dependency wheels, lockfile, SHA256 và environment fingerprint. Công cụ dùng `pip wheel` nên jieba được build thành `.whl`, không để source tarball cho phiên offline.

Sau đó upload folder thành Kaggle Dataset, đặt `WHEEL_DIR` trỏ tới nó và chạy `ENV_MODE="offline"`. Không cần tải wheel lại mỗi lần.

Mặc định giữ torch/torchaudio/CUDA do Kaggle cung cấp, lưu phiên bản trong fingerprint để kiểm tra. Đây không phải bản sao toàn bộ Kaggle Docker image. Nếu cần lưu thêm torch/torchaudio và dependency wheels lớn, dùng `--include-torch`, có thể cần `--torch-index-url` khớp CUDA build. Tùy chọn này phải hoàn thành trên phiên online và cần đủ dung lượng. Khi đổi Python ABI hoặc Kaggle image khác, tạo wheelhouse mới.
