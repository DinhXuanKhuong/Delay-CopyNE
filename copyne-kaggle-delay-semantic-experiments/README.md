# CopyNE — delay tối giản và thử nghiệm semantic query

Bản kế thừa riêng từ `copyne-kaggle-delay-semantic/`, dùng checkpoint CopyNE có sẵn, không train lại. Chạy Kaggle với 1–4 GPU nhìn thấy (tối đa 4 L4); mỗi process nạp CopyNE + Qwen3-Embedding-0.6B và xử lý shard audio riêng. Không sửa trọng số hoặc source của tác giả.

## Thay đổi chính

Delay chỉ còn **stability check** và **holdback 3 tokens** mặc định. `delay.copy_boundary_protection=False` mặc định; bật True để không commit giữa một copy action. Đã loại acoustic token-count guard, phonetic open-prefix guard và index pinyin khỏi runtime delay. Config có các key guard cũ sẽ bị từ chối khi inference để tránh bật nhầm. Chunk cuối luôn flush toàn hypothesis; committed prefix luôn bất biến. Holdback đếm token ASR, không phải word hoặc token Qwen.

Ba nguồn semantic query:

| `semantic.query_source` | Score NE_i |
|---|---|
| `committed` | cosine(Qwen(committed), Qwen(NE_i)) |
| `committed_concat_ne` | cosine(Qwen(committed + separator + NE_i), Qwen(NE_i)) |
| `tentative` | cosine(Qwen(tentative), Qwen(NE_i)) |

Qwen dùng last-token pooling và L2 normalization. Mỗi query được thêm `Instruct: ...\nQuery:` như bản kế thừa; phía entity không thêm instruction. Để `embedding.descriptions_path=None` nếu muốn so với đúng tên NE; nếu cấu hình mô tả thì vector entity là `NE: description`. `concat_separator` mặc định một khoảng trắng, có thể đặt `""` cho tiếng Trung.

Concat embed N query qua **toàn bộ dictionary** tại mỗi refresh, tính N cosine tương ứng theo từng batch (không N×N). Chi phí có thể lớn hơn committed/tentative nhiều lần. Query chứa chính tên NE có thể làm tăng cosine ngay cả với NE không liên quan; cần đo thực nghiệm và hiệu chỉnh threshold riêng.

## Tentative và tính nhân quả

`semantic.tentative_source`:

- `previous` (mặc định): dùng hypothesis chunk trước trừ committed prefix hiện tại. Không thêm decode. Query chỉ gồm suffix chưa commit, không trộn committed vào.
- `current_probe`: decode sơ bộ audio prefix đã nhận bằng shortlist trước (ban đầu full), ép committed prefix. Dùng suffix chưa commit của probe để lọc rồi decode chính lại trên cùng encoder output. Probe không commit, không tăng stability age và không ghi copy event chính thức. Đây là một lượt decode thêm mỗi chunk, kể cả warmup/chunk cuối; thời gian nằm trong RTF.

Warmup và lịch K của mọi biến thể vẫn dựa vào committed words: chưa đủ `min_committed_words` luôn dùng full dictionary. Tentative rỗng/chỉ dấu câu → phục hồi full dictionary, không embed chuỗi rỗng hoặc giữ shortlist cũ. Với delay OFF, mọi token được commit ngay, vì vậy tentative `previous` luôn rỗng và thực tế dùng full dictionary; chọn `current_probe` khi cần thử tentative + delay OFF.

Khi bật delay, stability so sánh hypothesis chính giữa các chunk. Nếu copy protection OFF, điểm commit có thể nằm trong copy span; provenance của copy được giữ qua chunk và chỉ tính copy event hoàn chỉnh nếu suffix còn khớp. Suffix bị sửa sẽ không được tính như một copy NE hoàn chỉnh.

## Token thường khi NE không phù hợp

Filter chỉ loại hành động copy của các NE ngoài shortlist; token vocabulary vẫn được giữ. Khi shortlist rỗng, adapter gọi native `forward_one_step(copy_forward=False)` với null context và cache, tránh phép `max()` trên attention không có NE. Khi còn NE, giữ nguyên native CopyNE: vocabulary cùng copy được xét và `copy_threshold` điều khiển việc kích hoạt copy. Vì vậy có thể sinh NE ngoài shortlist bằng các token thường. Không có oracle GT hoặc verifier ép chọn entity; việc sinh token vẫn có thể nhận sai.

`fallback_count` kế thừa đo fallback về full dictionary (hiện không kích hoạt), **không phải số token thường**. Nếu cần xem từng hành động, bật `save_decision_trace=True` và đọc `token_id`/`copy_id` trong trace.

## Chạy notebook Kaggle

Mở `copyne-kaggle.ipynb`, attach:

1. Folder code mới này làm Dataset (cả `copyne_runner`, `configs`, `tools`, notebook).
2. Source CopyNE, checkpoint pretrained, AISHELL, model Qwen local.
3. Wheelhouse offline tương thích Python/CUDA Kaggle đang dùng.

Sửa `PROJECT_DIR`, `WHEEL_DIR`, các đường dẫn checkpoint/code/audio/model ở cell config. Đường dẫn Dataset trong notebook chỉ là ví dụ; folder thực phải chứa `copyne_runner/`. Chọn GPU trong Kaggle Settings. `gpu_ids="auto"`, `max_workers=4` chỉ dùng tối đa số GPU nhìn thấy. Model được nạp local, `attention="sdpa"`, BF16 trên L4; không cần flash-attn.

Nếu có wheelhouse đang hoạt động từ bản gốc, dùng lại vì requirements không thay đổi. Folder `wheelhouse/` chỉ chứa hướng dẫn, không kèm binary wheels. Nếu chưa có, chạy `ENV_MODE="prepare"` với Internet để tạo wheelhouse, upload thành Dataset, restart kernel rồi đổi `offline`. Không thay torch/torchaudio CUDA Kaggle mặc định. `preflight.py` kiểm tra đường dẫn và API môi trường trước khi nạp trọng số; runtime load còn kiểm tra strict checkpoint/vocab và API native decoder.

Đặt `resume_from=None` khi đổi code hoặc tham số. Runtime/model/config được hash để ngăn resume lẫn kết quả. Khởi đầu bằng smoke rồi mới chạy full split; chưa có benchmark L4 thực trong gói này.

## Preset

| Preset | Audio / condition |
|---|---|
| `query_ablation_smoke` (notebook mặc định) | 16 × 6: full OFF/ON, committed, concat, tentative previous, tentative current_probe (bốn semantic bật delay) |
| `query_ablation` | Toàn split × cùng 6 conditions |
| `concat_smoke` | 16 × concat |
| `tentative_smoke` | 16 × tentative previous |
| `tentative_probe_smoke` | 16 × tentative current_probe |
| `delay_ablation_smoke`, `delay_ablation` | 16 hoặc full × full/semantic × delay OFF/ON |
| `smoke`, `evaluation`, `delay_only`, `threshold_t060` | Các preset kế thừa, đã cập nhật delay tối giản |

Preset query mới dùng hybrid T=0.8, `min_k=max_k=300`, `min_keep=0`, warmup 4 committed words. Không có threshold đã xác nhận tối ưu; hãy so sánh cả top-K và các ngưỡng khác.

## Tinh chỉnh

Notebook có `COPY_BOUNDARY_PROTECTION`, `HOLD_TOKENS=3`, `STABLE_UPDATES=2`, `SEMANTIC_OVERRIDES`, `DELAY_OVERRIDES`, `CONDITION_OVERRIDES` và `SELECT_CONDITIONS`. Override theo condition áp dụng sau override chung. Config được validate trước khi chạy; key sai gây lỗi rõ ràng.

| Config | Ý nghĩa |
|---|---|
| `delay.enabled` | Delay ON/OFF độc lập semantic |
| `hold_tokens`, `stable_updates` | Holdback và số lần liên tiếp token ổn định |
| `copy_boundary_protection` | True kéo điểm cut về đầu span nếu đang cắt giữa copy |
| `query_source`, `tentative_source` | Các nguồn mô tả ở trên |
| `query_window_words=64` | Giữ cửa sổ cuối của nguồn query, bảo toàn khoảng trắng |
| `min_committed_words=4` | Warmup dựa trên jieba, như bản AISHELL gốc |
| `refresh_every_words=2` | Cadence committed/concat khi query thay đổi |
| `refresh_every_chunks=1` | Cadence tentative khi query thay đổi, kể cả committed đứng yên |
| `selection_mode` | `top_k`, `threshold`, `hybrid` |
| `score_threshold` | Cosine tuyệt đối, inclusive ≥ T, không phải xác suất |
| `min_keep=0` | Số NE tối thiểu backfill dưới threshold; 0 để ngưỡng cứng |
| `min_k`, `max_k` | Sàn/trần budget K, không phải số tối thiểu sau threshold |
| `keep_ratio=0.5`, `decay_every_words=4` | Lịch giảm K theo committed word high-water count |
| `embedding.batch_size=64` | Giảm nếu OOM, nhất là concat |
| `embedding.max_length=256` | Độ dài token Qwen; query truncate bên trái để giữ suffix/NE |
| `embedding.instruction` | Instruction chung cho query, entity không có instruction |
| `beam_size=10`, `chunk_seconds=2.0` | Beam và độ dài chunk audio |
| `copy_threshold=0.9` | Ngưỡng native copy, độc lập semantic cosine |
| `max_workers=4`, `gpu_ids="auto"` | Tối đa bốn GPU worker |

Sau warmup: `stage=1+(words-min_committed_words)//decay_every_words`, `K=min(N,max_k,max(min_k,ceil(N*keep_ratio**stage)))`; max_k=None nghĩa là không cap. `min_k=max_k` cố định K. top_k lấy K score cao nhất. threshold không áp lịch K/cap. hybrid lọc ngưỡng rồi cap K. min_keep chỉ backfill trong threshold/hybrid và không vượt cap. Đổi budget vẫn kích hoạt refresh ngay; query không đổi và budget không đổi thì dùng lại shortlist. Mọi lần refresh rank full dictionary, nên NE bị loại có thể quay lại.

Giữ `max_length` đủ cho instruction + context window + NE dài nhất; truncation vẫn có thể cắt tên NE nếu riêng NE đã quá dài. Ví dụ tiếng Việt minh họa logic query; checkpoint/vocab và WER-jieba đang kế thừa AISHELL tiếng Trung, không tự biến thành ASR tiếng Việt.

## CLI và kiểm tra ranking

Chạy từ folder code mới:

```bash
python -m copyne_runner --config configs/query_ablation_smoke.json
python tools/semantic_probe.py --config configs/query_ablation_smoke.json --condition CONCAT_DELAY --prefix '今天讨论北京的交通情况'
python tools/semantic_probe.py --config configs/query_ablation_smoke.json --condition TENTATIVE_PREVIOUS_DELAY --prefix '今天讨论北京的交通情况' --tentative '北京地铁'
pytest -q tests
```

Probe dùng cùng scoring runtime; tentative trong CLI do người dùng nhập, không chạy acoustic probe. Có thể truyền nhiều cặp prefix/tentative theo thời gian; committed prefixes phải nối dài. `--dictionary` chấp nhận JSON `{entity: global_id}` liên tiếp từ 0.

## Kết quả và audit

Giữ CER, WER_jieba, NE-CER, RTF và commit lag từ bản gốc. Report ghi thêm nguồn query/tentative, tổng `tentative_probe_s`, số probe decodes. `elapsed_s`/compute RTF đã bao gồm retrieval và probe; không cộng thêm. RTF không gồm model load, precompute entity embeddings, fbank, GT scoring, ghi output; wall time tổng trong `execution.json`.

`shortlist_events/*.jsonl.gz`: committed/tentative trước lượt decode chính, nguồn query, query ở refresh, active IDs, reentry, probe shortlist/time và GT audit sau prediction. Probe shortlist chỉ phục vụ debug; GT membership audit xét shortlist decode chính. `traces/*/*.json.gz` được lưu khi bật decision trace, có committed/tentative sau chunk. Query là base context; với concat, NE_i được nối theo công thức đã ghi trong config, không lưu N chuỗi lặp lại.

GT chỉ dùng chấm sau khi mọi prediction của audio đã hoàn thành. `gt_ne_pruning_summary.csv`, `gt_ne_pruning_entities.csv`, `gt_ne_pruning_events.csv.gz` giữ thống kê loại/reentry, OOD và denominator. Chỉ số `GT_excluded_pruning_refreshes_%` xét event refresh thực sự có giảm list; warmup/reuse không pha loãng. Mẫu số 0 là N/A. Đây là GT toàn câu, không có onset alignment và không đồng nghĩa NE được/không được nhận đúng. `ablation_comparisons.csv`/`paired_bootstrap.csv` có cặp baseline, matched delay và matched query variants trên audio hoàn thành chung.

Chấm lại run đã lưu không cần GPU:

```bash
python tools/refresh_gt_audit.py --run /path/to/old_run --output /path/to/new_audit
```

Tool posthoc hỗ trợ config guard cũ bằng migration riêng cho audit; không thay đổi prediction/config gốc. Inference mới vẫn từ chối guard cũ. Xem `BUILD-NOTES.md` để biết phạm vi kiểm thử và giới hạn xác nhận Kaggle.
