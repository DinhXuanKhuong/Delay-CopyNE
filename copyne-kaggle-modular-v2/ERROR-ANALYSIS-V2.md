# Bản v2: xem Substitution / Deletion / Insertion trên Kaggle

## 1. Thay đổi chính

- Thêm **số lỗi S/D/I** và **rate đóng góp** cho CER toàn câu và NE-CER.
- Giữ nguyên định nghĩa NE-CER cũ qua projected entity alignment; không đổi metric để làm số đẹp hơn.
- Bảng delta theo component trên **cùng tập audio**, mặc định so với `DELAY_ONLY` nếu có cấu hình đó.
- Thêm các ví dụ NE bị tăng lỗi và audio có CER tốt hơn nhưng NE-CER tệ hơn.
- Không ZIP kết quả tự động. Notebook hiển thị DataFrame ngay trong output cell; các file CSV, Markdown, HTML được giữ trực tiếp trong `/kaggle/working/`.
- Bản v2 không thêm thư viện mới. Wheelhouse cũ vẫn dùng được khi Python/torch/torchaudio và môi trường tương thích.

Gói ZIP bàn giao chỉ là **archive code để upload dataset**, không phải archive kết quả inference.

## 2. Cách nhanh nhất: dùng lại kết quả đã chạy

Update Kaggle Dataset code bằng folder `copyne-kaggle-modular-v2`, import notebook mới và chỉnh `PROJECT_DIR` trỏ tới folder chứa `copyne_runner/`.

Ở cell đầu:

```python
ENV_MODE = 'offline'
REPORT_ONLY_RUN_DIR = '/kaggle/working/copyne_modular/b058d662a27a23d8'
REPORT_OUTPUT_DIR = '/kaggle/working/copyne_error_reports_v2'
ANNOTATION_FILE = None
```

Nếu kết quả cũ đã được upload thành dataset chỉ đọc:

```python
REPORT_ONLY_RUN_DIR = '/kaggle/input/my-copyne-results/copyne_modular/b058d662a27a23d8'
```

Sau đó Run All. **Không load checkpoint, không đọc audio, không chạy encoder/decoder/GPU inference.** Tool chỉ đọc record, khôi phục các component và ghi báo cáo mới vào `REPORT_OUTPUT_DIR`. Dữ liệu cũ không bị sửa.

Cần một trong ba bộ dữ liệu:

1. `predictions_<condition>.jsonl` chứa record và `entity_details`; hoặc
2. `records/` cùng `config_resolved.json`; hoặc
3. **Cả** `per_audio_metrics.csv` và `per_entity_metrics.csv`.

Nên giữ thêm `summary_metrics.csv`, `pruning_audit_summary.csv` và `paired_bootstrap.csv` để bảng cũ/cờ completeness/audit/CI được giữ lại trong báo cáo mới. Tool đối chiếu số audio và rate khôi phục với summary cũ nếu có, để tránh trộn sai file.

**Chỉ hai file tổng hợp `summary_metrics.csv` và `pruning_audit_summary.csv` không thể khôi phục chính xác S/D/I.** Tổng lỗi S+D+I không xác định được ba thành phần riêng.

Nếu chỉ còn per-audio/per-entity CSV thì vẫn có CER/NE-CER S/D/I; có thể không có full prediction/reference để hiển thị toàn câu. Các chuỗi GT/projected NE trong per-entity CSV vẫn có thể dùng để xem lỗi tên riêng.

## 3. Muốn phân vùng lỗi trong/ngoài NE của alignment toàn câu

Cung cấp annotation JSONL gốc nếu tool không tự tìm được qua `code_root` trong config cũ:

```python
ANNOTATION_FILE = '/kaggle/input/.../copyne_code/data_to_upload/aishell_dataset/test_addne.json'
```

Annotation phải đúng split/nội dung đã dùng để chấm kết quả. Tool có thể tự dùng reference và start/end từ các record v2 mà không cần annotation ngoài.

Nếu thiếu reference hoặc span, phần GLOBAL không được dựng; code không gán giả là 0. Có reference nhưng không có full prediction thì cũng không thể tái căn toàn câu. CER/NE-CER component lấy từ số đã lưu vẫn được giữ.

## 4. Chạy inference mới

Để `REPORT_ONLY_RUN_DIR=None`, giữ cách cấu hình GPU, pruning, delay, verifier như trước rồi Run All. Bản v2 tự xuất báo cáo mới sau inference. **Không có `pack_run` hoặc `--zip` tự động nữa.**

Code scoring mới làm thay đổi hash manifest, vì vậy không dùng `resume_from` cũ để giả vờ đây là một inference run cùng version. Khi chỉ cần thêm báo cáo cho run cũ, dùng report-only thay vì chạy lại toàn test.

## 5. Các bảng được tạo

### `summary_metrics.csv`

Giữ metric cũ và bổ sung:

- `char_S`, `char_D`, `char_I`: tổng lỗi toàn câu.
- `char_ref`, `char_err`: mẫu số ký tự và tổng lỗi.
- `char_S_rate_%`, `char_D_rate_%`, `char_I_rate_%`.
- `ne_S`, `ne_D`, `ne_I`: tổng lỗi trên projected GT NE.
- `ne_ref_chars`, `ne_err`.
- `ne_S_rate_%`, `ne_D_rate_%`, `ne_I_rate_%`.

```text
CER = char_S_rate + char_D_rate + char_I_rate
NE-CER = ne_S_rate + ne_D_rate + ne_I_rate
```

Đều là corpus-level: cộng count rồi chia mẫu số, không trung bình rate từng câu.

Trong `ne_error_patterns.csv`, `EMPTY_PREDICTION` được đếm riêng khỏi `DELETION_ONLY`; tổng `ne_D` vẫn gồm cả lỗi xóa trong hai nhóm. `EMPTY_PREDICTION` nói về chuỗi projected, không chứng minh entity không xuất hiện ở bất cứ đâu trong hypothesis.

### `error_components.csv`

Mỗi condition có các scope:

| Scope | Ý nghĩa |
|---|---|
| ALL | CER toàn câu như trước |
| NE_PROJECTED | NE-CER như trước, projected entity rồi edit alignment |
| NE_GLOBAL | Lỗi ở vùng GT NE trong alignment toàn câu, hợp các span để tránh đếm lặp |
| NON_NE_GLOBAL | Phần còn lại của alignment toàn câu |
| WORDS | S/D/I theo tách từ jieba, tạo WER |

Các cột gồm count S/D/I, `errors`, `ref_units`, `N_audio_scored`, rate S/D/I, tổng error rate và share-of-errors.

**Hai loại phần trăm khác nhau:**

- `S_rate_% = 100 × S / ref_units`: phần đóng góp vào CER/NE-CER.
- `S_share_of_errors_% = 100 × S / (S+D+I)`: cơ cấu trong tổng lỗi.

Chỉ ba **rate** cộng thành CER/NE-CER; ba share cộng thành 100% nếu có lỗi.

### `error_components_vs_baseline.csv`

So với `DELAY_ONLY` khi có, nếu không có thì dùng condition đầu có record:

- S/D/I count và rate của baseline/candidate.
- `delta_count`, `delta_rate_pp`.
- `N_paired_audio`, `ref_units` để biết tập so sánh.

Delta âm là ít lỗi hơn, delta dương là nhiều lỗi hơn. Báo cáo không tự bỏ ứng viên hay chọn lại mô hình. Các paired bootstrap cũ có thể vẫn dùng baseline experiment đầu tiên; tên baseline luôn được ghi rõ trong từng bảng.

### `ne_error_patterns.csv`

Phân nhóm GT NE mention:

- `EXACT`: không có lỗi.
- `EMPTY_PREDICTION`: projected NE rỗng.
- `SUBSTITUTION_ONLY`: chỉ thay sai ký tự.
- `DELETION_ONLY`: chỉ bỏ ký tự, nhưng projected NE chưa rỗng.
- `INSERTION_ONLY`: chỉ chèn thêm ký tự.
- `MIXED`: nhiều loại lỗi kết hợp.

`EMPTY_PREDICTION` nói về projected span trong metric, không chứng minh chuỗi NE không xuất hiện ở bất kỳ đâu khác trong output.

### Các file ví dụ

- `paired_error_changes.csv`: delta toàn câu và NE theo audio, kèm prediction khi có.
- `cer_better_ne_worse_cases.csv`: chỉ audio có lỗi ký tự toàn câu giảm nhưng lỗi NE tăng.
- `paired_ne_changes.csv`: NE mention có projected text hoặc component thay đổi, kể cả tổng lỗi bằng nhau.
- `ne_harmed_cases.csv`: NE mention có tổng lỗi tăng so baseline.

NE mention được ghép theo key + mention index (thứ tự annotation), có kiểm tra gold entity/type. Entity trùng tên trong cùng câu không bị gộp chỉ vì cùng text.

## 6. Cách xem pattern CER giảm nhưng NE-CER tăng

1. So ALL-S/D/I của `VERIFY_DELAY_FULL` với `DELAY_ONLY`.
2. So NE_PROJECTED-S/D/I của cùng cặp.
3. Nếu ALL-I giảm mạnh nhưng NE-D tăng, đó là bằng chứng thành phần cho việc bớt chèn thừa toàn câu nhưng bỏ mất ký tự NE nhiều hơn. **Chưa tự chứng minh verifier gây từng lỗi**; cần nhìn các ví dụ.
4. Nếu NE-S tăng, xem tên nào bị thay chữ và xem projected text.
5. Nếu có GLOBAL breakdown, dùng NON_NE_GLOBAL để xem lỗi ngoài vùng NE có giảm không.
6. Xem các case có hai hiện tượng trên cùng audio. Nếu file case rỗng, sự cải thiện toàn câu và sự suy giảm NE vẫn có thể nằm ở các audio khác nhau trong corpus.

Không đoán trước S/D/I của run cũ chỉ từ CER/NE-CER. Bảng v2 sẽ đưa số thực tế từ record ra.

## 7. Không lấy hiệu CER và NE-CER để tính lỗi ngoài NE

Hai rate có mẫu số khác nhau. `ne_err` còn được tính qua projected entity alignment và có thể có span chồng lấn, nên **không lấy `char_err - ne_err`** để gọi là non-NE errors.

Phân vùng GLOBAL dùng cùng một alignment toàn câu, với chính sách rõ ràng:

- S/D được gán theo vị trí reference có thuộc hợp các NE span không.
- I được gán vào NE chỉ khi nằm nghiêm ngặt bên trong một span; insertion đúng ranh giới NE được xếp NON_NE_GLOBAL.
- Từng component NE_GLOBAL + NON_NE_GLOBAL bằng component ALL.
- NE_GLOBAL không thay thế hay đổi tên thành NE-CER gốc.

Các trường hợp có nhiều alignment tối ưu vẫn phụ thuộc quy tắc tie-break edit distance như metric cũ. Nếu so với paper/tool khác, phải giữ cùng quy tắc và cách gán boundary.

## 8. Xem trực tiếp, không tải ZIP

Cell cuối notebook gọi:

```python
from copyne_runner.view import display_report
display_report(RUN_DIR, max_examples=20)
```

Bảng count/rate/delta/pattern xuất trực tiếp trong notebook. Bảng ví dụ hiển thị giới hạn dòng để tránh notebook quá dài, CSV giữ toàn bộ. Ký hiệu `∅` trong bảng entity nghĩa projected text rỗng.

Trong panel Output, có thể mở:

- `report.html`: bảng HTML tự chứa, không cần Internet/CDN.
- `error_analysis.md`: diễn giải và component delta.
- Các CSV để xem từng dòng đầy đủ.

Không ZIP cả output inference và cũng không tự ZIP wheelhouse. Các pruning event chi tiết vẫn dùng JSONL **gzip** theo từng audio như v1 để hạn chế dung lượng; đây không phải bước đóng gói toàn báo cáo, và các bảng kết quả chính vẫn là file mở trực tiếp.

## 9. CLI cho report-only

Sau khi cài môi trường như cũ:

```bash
python /path/to/copyne-kaggle-modular-v2/tools/refresh_reports.py \
  --run /kaggle/input/old-results/copyne_modular/b058d662a27a23d8 \
  --output /kaggle/working/copyne_error_reports_v2
```

Có thể thêm `--annotations /path/to/test_addne.json` để phân vùng global. Không cần model/audio dataset khi chỉ khôi phục S/D/I từ record.
