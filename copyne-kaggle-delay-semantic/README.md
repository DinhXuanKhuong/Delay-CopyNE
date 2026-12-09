# CopyNE Kaggle — Delay + Semantic Shortlist

Bản mới độc lập, kế thừa `copyne-kaggle-modular-v2`, giữ checkpoint CopyNE và controller delay. **Đã bỏ phonetic pruning và CTC verifier**. Thêm Qwen3-Embedding-0.6B để chọn NE từ **transcript đã commit**. Không train/fine-tune và không đổi trọng số CopyNE.

## Bản 2.1.0: thống kê GT bị loại và semantic không delay

Có thể bật/tắt delay độc lập với semantic pruning:

```python
# Cho một experiment (mode='stream'):
e["semantic"]["enabled"] = True
e["delay"]["enabled"] = False  # True: dùng controller delay như cũ
```

Delay OFF commit ngay toàn bộ hypothesis sau mỗi chunk. Prefix đã commit vẫn bị ép giữ ở chunk sau. Holdback, stability, acoustic và open-prefix guards đều tắt; không tắt semantic. Retriever tiếp tục chỉ dùng transcript đã commit của chunk trước. Vì commit sớm hơn, query và shortlist có thể khác condition delay ON dù tham số semantic giống nhau. Đây là đối chứng streaming commit ngay, không phải offline hoặc cho sửa tự do transcript đã phát.

Preset mới `delay_ablation_smoke.json` (16 audio) và `delay_ablation.json` (full split) có bốn condition:

| Condition | Semantic | Delay |
|---|---|---|
| STREAM_FULL | OFF | OFF |
| DELAY_FULL | OFF | ON |
| SEMANTIC_IMMEDIATE | ON | OFF |
| SEMANTIC_DELAY | ON | ON |

Hai condition semantic cùng hybrid T=0.8, min_k=max_k=300, min_keep=0. Beam size, copy threshold, chunk size và các knob còn lại giống nhau. Notebook mặc định dùng preset smoke mới, giữ công tắc của từng condition; `DELAY_OVERRIDES` và `SEMANTIC_OVERRIDES` cho phép chỉnh rõ ràng, không ghi đè ngầm preset.

`ablation_comparisons.csv` có delta CER/NE-CER/WER, RTF, commit lag và GT loss trên **tập audio hoàn thành chung**. `paired_bootstrap.csv` có cả so sánh trực tiếp SEMANTIC_IMMEDIATE → SEMANTIC_DELAY và DELAY_FULL → SEMANTIC_DELAY, bên cạnh baseline condition đầu tiên. Chiều delta là condition trừ baseline. Các rate GT còn có thể dùng tập event khác nhau giữa condition do transcript khác nhau; không hiểu delta GT loss là hai shortlist có cùng query.

### Định nghĩa GT loss

Với audio u, G_u là tập **GT entity ID khác nhau đã có trong dictionary gốc**, sau lọc `min_ne_length`. S_ut là active IDs thực sự đưa vào CopyNE ở chunk/event t. Mỗi entity lặp nhiều lần trong cùng câu chỉ tính một ID/event; bảng entity vẫn ghi số mention. GT không có trong dictionary gốc là OOD, báo riêng, không gọi là bị pruning.

```text
loss_ut = |G_u \ S_ut| / |G_u|
```

Nếu không có eligible GT thì rate là N/A. Corpus rate dùng tổng tử số / tổng mẫu số, không lấy trung bình các phần trăm của câu/event.

| Metric | Phạm vi / cách tính |
|---|---|
| GT_excluded_pruning_refreshes_% | Metric chính: tổng GT ID bị loại / tổng GT ID eligible, chỉ khi vừa refresh và active_count < N |
| GT_excluded_reduced_chunks_% | Cùng phép tính, trên mọi chunk đã giảm list, kể cả dùng lại shortlist |
| GT_excluded_per_chunk_% | Trên mọi chunk, gồm full warmup; dùng đối chiếu, có thể bị pha loãng bởi full list |
| GT_excluded_refreshes_% | Chỉ lúc refresh, kể cả kết quả vẫn full |
| GT_reduced_chunks_with_any_loss_% | Số reduced chunk mất ít nhất một GT / số reduced chunk có eligible GT |
| GT_NE_ever_excluded_% | Số cặp (audio, GT-ID) từng bị loại / số cặp eligible trong audio có ít nhất một reduced chunk |
| GT_pruned_audio_with_any_loss_% | Số audio từng mất GT / số audio có eligible GT và ít nhất một reduced chunk |

Ví dụ một câu có 2 GT entity khác nhau; hai pruning refresh lần lượt loại 1 và 2 GT: rate chính = 100 × (1+2)/(2+2) = 75%. Chunk đầu full không tham gia mẫu số này. Baseline không pruning hoặc không có refresh giảm list thì rate chính là N/A, không gán 0 giả.

GT chỉ được đọc bởi audit **sau khi mọi condition đã ghi prediction**. Không dùng GT để chọn shortlist, query, threshold hay backfill. Các rate xét GT toàn câu, gồm entity chưa được nói và đã nhận dạng; đây là kiểm tra membership như yêu cầu, **không phải onset recall hoặc xác suất ASR nhận sai**. NE bị loại vẫn có thể được nhận bằng vocabulary; NE còn lại cũng chưa chắc được copy đúng.

### Các file để xem GT nào bị mất

- `gt_ne_pruning_summary.csv`: rate và tử số/mẫu số đầy đủ theo condition, số audio đã hoàn thành/yêu cầu.
- `gt_ne_pruning_per_audio.csv`: rate/counters của từng audio.
- `gt_ne_pruning_entities.csv`: từng (audio, GT entity), ID, số mention, số chunk bị loại, lần đầu bị loại, có quay lại sau khi bị loại không, có trong shortlist cuối không. OOD có `eligible_in_dictionary=False` và các trạng thái loss để trống.
- `gt_ne_pruning_events.csv.gz`: CSV phẳng từng chunk, committed prefix, số active NE, GT IDs/tên bị loại, `gt_excluded_fraction` trong [0,1], refreshed/reduced flags. `pandas.read_csv()` đọc trực tiếp file gzip.
- `shortlist_events/...jsonl.gz`: bản chi tiết, còn giữ toàn bộ active IDs để kiểm tra lại.

Toàn bộ audit thực hiện ngoài elapsed inference; không thêm reference alignment mới hoặc thêm forward model. Các report gốc CER/NE-CER/latency/RTF được giữ lại. Output ghi rõ khi mới hoàn thành một phần tập audio.

### Thống kê lại run cũ, không chạy GPU

Nếu đã lưu đầy đủ `records/`, `shortlist_events/`, `dictionary.json`, `config_resolved.json` và `manifest.json` của bản trước, có thể xuất các bảng GT mới mà không nạp model/checkpoint/audio:

```python
from copyne_runner.posthoc import refresh_gt_audit

refresh_gt_audit(
    "/kaggle/input/<old-results>/<run_id>",
    "/kaggle/working/gt_ne_audit",
)
```

Hoặc `python tools/refresh_gt_audit.py --run <old_run> --output <new_output>`. Tool tái dựng đúng text GT từ reference + span đã lưu, giữ nguyên file run cũ; `audit_provenance.json` ghi nguồn và `inference_rerun=False`. Nó chỉ bổ sung membership audit, không thể tạo kết quả delay OFF nếu condition đó chưa từng chạy. Chỉ có summary CSV thì không đủ thông tin để tái dựng shortlist audit.

Cập nhật Dataset code, Restart kernel và để `resume_from=None` cho lần inference mới vì runtime manifest hash đã đổi. **Wheelhouse đang dùng vẫn tương thích**, requirements không đổi. Bộ fix shortlist rỗng 2.0.1 vẫn được giữ.

## Bản sửa 2.0.1: shortlist rỗng

Threshold có thể loại hết NE khi `min_keep=0`. Decoder SimpleAttention gốc gọi `all_att[:, :-1].max(-1)` trong nhánh copy và không hỗ trợ trực tiếp tập NE rỗng, gây `IndexError: max(): Expected reduction dim 1 to have non-zero size`.

Adapter 2.0.1 chuyển `copy_forward=False` **chỉ khi context token tensor có 0 NE**, giữ nguyên null embedding, decoder cache, committed-prefix replay và native beam search. Nhánh vocabulary gốc không thực hiện phép max lỗi. Không backfill NE dưới threshold và không đổi threshold, K hay delay. Với shortlist có NE, nhánh copy gốc được giữ nguyên.

Cập nhật Dataset code bằng ZIP 2.0.1, chọn version mới trong Add Input và Restart kernel trước khi chạy lại. Notebook sẽ in phiên bản runner. **Không cần tạo lại wheelhouse** vì dependencies không thay đổi. Không đặt `resume_from` trỏ vào run của code cũ: runtime hash trong manifest đã thay đổi; để `None` để tạo run mới.

Đã tái hiện và kiểm tra bằng native `ContextualTransformerDecoder.forward_one_step` + `SimpleAttention` lấy từ source tác giả, với cả concat bật/tắt. Các test decoder giả lập trước đây chưa bắt được lỗi này; native decoder regression nay được thêm riêng.

## Chạy trên Kaggle

1. Upload folder này thành Kaggle Dataset, import `copyne-kaggle.ipynb`.
2. Attach source CopyNE gốc, checkpoint, AISHELL, [Qwen model bạn chọn](https://www.kaggle.com/models/khngxuninh/qwen3-embedding-0-6/transformers/default/1).
3. Sửa `PROJECT_DIR`, `WHEEL_DIR` trong notebook. Giữ các đường dẫn checkpoint/source/audio cũ hoặc chỉnh nếu mount khác. `embedding.model_path` phải trỏ tới folder chứa `config.json`, tokenizer và weights. Có hỗ trợ tìm lại khi mount prefix Kaggle thay đổi; nhiều kết quả trùng thì báo lỗi để chọn rõ.
4. Lần đầu bật Internet, đặt `ENV_MODE='prepare'`. Upload `/kaggle/working/copyne_semantic_wheelhouse` thành Dataset. Prepare mặc định chưa chạy evaluation.
5. Khởi động kernel mới, chọn `ENV_MODE='offline'`, trỏ `WHEEL_DIR` vào wheelhouse vừa tạo. Không dùng wheelhouse v2: bản mới cần Transformers/Qwen và kiểm tra hash requirements.
6. Chạy `PRESET='delay_ablation_smoke'` (16 audio × 4 conditions) trước. Khi ổn đổi `PRESET='delay_ablation'` để chạy toàn split. Các preset `smoke`/`evaluation` cũ vẫn có để so riêng DELAY_FULL và DELAY_SEMANTIC.

`configs/delay_only.json` chạy chỉ delay + full dictionary, không cần model Qwen. Mọi config đều có thể sửa bằng dictionary trong notebook; khóa lạ, `pruning`, `verifier` bị từ chối.

Chạy từ CLI sau khi đã cài môi trường:

```bash
python -m copyne_runner --config configs/delay_ablation_smoke.json
```

## Pipeline và tính nhân quả

```text
Audio prefix → CopyNE encoder
Committed text của chunk trước → jieba → Qwen query → cosine với toàn bộ NE
                                               ↓
                       budget giảm theo words đã commit → top-K global IDs
                                               ↓
            slice context token IDs + CopyNE context embeddings + null cuối
                                               ↓
                native CopyNE beam/copy → delay guards → committed text mới
```

- Chunk đầu luôn dùng toàn dictionary. Chưa đủ ngữ cảnh thì tiếp tục dùng full.
- Không lấy tentative hypothesis, CTC text hay reference làm semantic query. Không gọi Qwen giữa beam steps.
- Shortlist cố định trong một lần decode chunk. Thay shortlist ở chunk sau, decoder replay từ SOS với committed token prefix bị ép giữ, như v2.
- Mỗi refresh xếp hạng lại trên **toàn bộ dictionary**, vì bạn chọn cho phép NE đã bị loại quay lại. Số lượng giảm, membership có thể thay đổi.
- Context tensor được **slice thật**. NE ngoài shortlist không tham gia attention/copy, kể cả khi replay committed tokens. Copy ID cục bộ được đổi về ID dictionary gốc trước khi lưu/chấm.
- Null luôn được giữ ở hàng cuối của embedding, không tính vào K và không thêm vào context token IDs.
- Word count dùng `jieba.cut(..., HMM=False)` cho AISHELL tiếng Trung; không đếm spaces/punctuation thành words. Giữ high-water count để budget không tăng khi segmentation ở ranh giới prefix bị gộp lại.
- Dictionary/embedding và trạng thái shortlist được tách: mỗi audio và mỗi condition có trạng thái mới. Không lấy NE của audio trước làm shortlist cho audio sau.

## Giữ nguyên delay từ v2

Giữ nguyên `commit_cut`, `feature_endpoints`, `protect_open_entity_prefix`, acoustic token-count guard và kiểm tra lại không cắt giữa copy span sau mọi guard. Chunk cuối flush toàn bộ. Các tham số mặc định:

```python
'delay': {
    'enabled': True,
    'hold_tokens': 3,
    'stable_updates': 2,
    'acoustic_guard': True,
    'acoustic_guard_tokens': 1,
    'protect_open_prefix': True,
}
```

Delay prefix guard vẫn dùng pinyin và **full dictionary** để bảo vệ suffix có thể là đầu một NE; đây là guard được giữ từ delay, không dùng pinyin để chọn shortlist. Acoustic guard vẫn dùng CTC greedy token count; không có CTC verifier hay CTC retrieval.

Encoder vẫn tính lại toàn audio prefix nhận được. Đây là mô phỏng nhận audio theo chunk với irreversible commit, chưa phải encoder causal có KV/cache streaming. Tắt delay nghĩa là commit ngay mỗi chunk; không tương đương offline. `mode='offline'` yêu cầu tắt cả delay và semantic.

## Các tham số semantic

| Tham số | Mặc định | Ý nghĩa |
|---|---:|---|
| `min_committed_words` | 4 | Trước ngưỡng này dùng full list |
| `decay_every_words` | 4 | Mỗi số words tăng thêm này giảm tiếp budget |
| `keep_ratio` | 0.5 | Tỷ lệ nhân budget qua mỗi stage |
| `min_k` | 100 | Sàn budget, không tính null |
| `max_k` | None | Trần budget sau warmup; None là không đặt thêm trần |
| `refresh_every_words` | 2 | Số words mới tối thiểu giữa hai refresh khi budget chưa đổi |
| `query_window_words` | 64 | Chỉ lấy suffix committed gần nhất cho query |

Với N entity, w là high-water word count, m=`min_committed_words`, d=`decay_every_words`, r=`keep_ratio`:

```text
w < m: K = N
w ≥ m: stage = 1 + floor((w-m)/d)
       K = min(N, max(min_k, ceil(N × r^stage)))
       nếu max_k khác None: K = min(K, max_k)
```

Ví dụ N=1000: w=0..3 giữ 1000, w=4..7 giữ 500, w=8..11 giữ 250, w=12..15 giữ 125, từ w=16 giữ 100. Budget đổi luôn refresh kể cả query window lặp lại. Trong chế độ `top_k`, nếu dictionary nhỏ hơn `min_k`, nó luôn full. Các chế độ threshold bên dưới vẫn có thể lọc dictionary nhỏ.

Đây là **lịch giảm budget theo độ dài ngữ cảnh, thứ hạng dựa trên semantic**. Chưa có confidence gate được hiệu chỉnh. Cosine không được xem là xác suất NE đúng. Những default này chưa được tune trên dev; nên thử các `min_k` 100/200/400 và `keep_ratio` 0.5/0.75 trên dev trước khi cố định để đánh giá test.

## Lọc thêm theo threshold cosine

Có ba chế độ trong `e['semantic']`:

| `selection_mode` | Quy tắc sau giai đoạn warmup |
|---|---|
| `top_k` (mặc định cũ) | Giữ đúng K theo lịch; bỏ qua `score_threshold` |
| `threshold` | Giữ tất cả NE có cosine ≥ T; không dùng lịch K hoặc `min_k` |
| `hybrid` | Lọc cosine ≥ T, rồi lấy tối đa K theo lịch nếu còn quá nhiều |

Ví dụ ngưỡng cứng T=0.6 kết hợp budget hiện có:

```python
e["semantic"].update(
    selection_mode="hybrid",
    score_threshold=0.6,
    min_keep=0,
)
```

Để dùng **T=0.8 và budget cố định K=300 sau warmup**:

```python
e["semantic"].update(
    selection_mode="hybrid", score_threshold=0.8, min_k=300, max_k=300, min_keep=0
)
```

Giữ tối đa 300 NE đạt ngưỡng, không backfill dưới 0.8. Nếu chỉ có 12 NE đạt thì giữ 12. Dictionary ít hơn 300 NE thì cap bằng kích thước dictionary. Trước `min_committed_words` vẫn full. Đặt `min_k=100,max_k=300` nếu muốn budget tiếp tục giảm từ tối đa 300 về 100; `max_k` phải ≥ `min_k`. Chế độ threshold thuần bỏ qua cả hai tham số.

Chọn `selection_mode='threshold'` nếu chỉ muốn threshold. Ví dụ có 1.000 NE và 37 NE đạt T: threshold giữ 37; hybrid với K=100 cũng giữ 37. Nếu có 250 NE đạt T thì threshold giữ 250, hybrid với K=100 giữ top 100 trong số đó. NE có score đúng bằng T được giữ. Chunk đầu và giai đoạn chưa đủ `min_committed_words` vẫn full, không áp ngưỡng khi chưa có ngữ cảnh.

`score_threshold` là cosine tuyệt đối trong [-1,1]. **0.6 không có nghĩa xác suất đúng 60%, cũng không có nghĩa loại 60% NE.** Số NE bị loại phụ thuộc phân bố score của mỗi committed prefix. T chưa được hiệu chỉnh trên dữ liệu; nên chọn bằng dev và kiểm tra NE-CER cùng tỷ lệ GT bị loại.

`min_keep=0` là ngưỡng cứng, mặc định: không có NE nào đạt T thì active NE list rỗng, context embedding chỉ còn null, CopyNE tiếp tục phát token vocabulary. Khi đó không có hành động copy NE. Controller delay và guard full-dictionary vẫn hoạt động như trước.

Có thể đặt `min_keep=1` hoặc lớn hơn để backfill các NE có score cao nhất khi không đủ ứng viên đạt ngưỡng. Đây là **ngoại lệ có chủ đích**, có thể giữ NE dưới T. Với hybrid, minimum vẫn bị chặn bởi K. `min_k` chỉ là sàn budget top-K; không ép số NE sau threshold phải đạt `min_k`.

Mỗi refresh chấm lại toàn dictionary nên NE có thể quay lại. Trong threshold/hybrid, **số NE thực giữ có thể tăng hoặc giảm** khi score thay đổi; riêng trần K của hybrid vẫn giảm theo lịch. Không loại vĩnh viễn NE từ chunk trước.

Events ghi `selection_mode`, `score_threshold`, `threshold_pass_count`, `minimum_backfill_count`, `max_cosine`, `min_selected_cosine`. Các score statistics là của query ở lần refresh gần nhất; chunk không refresh dùng lại shortlist đó. `requested_k=null` trong threshold sau warmup vì chế độ này không áp trần K.

Preset `configs/threshold_t060.json` chạy 16 audio với ba condition: `DELAY_FULL`, threshold T=0.6 và hybrid T=0.6. Có thể chọn `PRESET='threshold_t060'` trong notebook, rồi đổi `max_samples=None` khi đã kiểm tra smoke. Các preset cũ vẫn dùng `top_k` để giữ hành vi trước khi thêm threshold.

## Qwen: pooling, mô tả NE và giới hạn

Dùng `AutoModel`, left padding, lấy hidden state của last non-padding token và L2 normalize FP32; cosine qua phép nhân ma trận GPU. Query có instruction tiếng Anh, entity documents không thêm instruction, theo [model card chính thức](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B). Mặc định Qwen BF16 + SDPA, `use_cache=False`, local files only, không gọi dịch vụ bên ngoài.

Mặc định document là tên NE nguyên bản. Tên riêng ngắn/hiếm thường có ít ngữ nghĩa; prefix committed sai có thể làm retrieval loại entity đúng. Ngữ cảnh hiện tại cũng không luôn dự báo được chủ đề/NE sắp được nói. Vì vậy chưa thể kết luận cải thiện CER/NE-CER hay tốc độ nếu chưa chạy trọng số thật trên dữ liệu.

Có thể cung cấp `embedding.descriptions_path` trỏ tới JSON:

```json
{
  "北京": "北京，中国首都，城市与交通相关地点",
  "上海": "上海，中国城市，金融与商业相关地点"
}
```

Document sẽ thành `entity: description`. Mô tả phải là tri thức độc lập, chuẩn bị trước evaluation; không sinh từ reference/transcript GT, không thêm GT entity vào dictionary. Khi descriptions không có entry, dùng tên NE gốc. File descriptions/model weights đều được fingerprint vào manifest để không resume nhầm kết quả.

Tool xem ranking bằng những committed prefix tự nhập, chưa chạy ASR:

```bash
python tools/semantic_probe.py --config configs/evaluation.json \
  --prefix '今天我们讨论北京的城市交通' \
  --prefix '今天我们讨论北京的城市交通以及地铁建设规划'
```

Có thể đặt `--dictionary /path/entities.json`, `--device cuda:0`, `--show 20`. Nếu prefix chưa đủ words, tool giữ full và không gọi query encoder. Trong chế độ top_k, N ≤ min_k cũng giữ full; threshold/hybrid vẫn lọc khi đã đủ words. Output là kiểm tra hành vi retrieval, không phải độ chính xác ASR.

## Dùng 4 L4 và hiệu năng

- `gpu_ids='auto', max_workers=4`: dùng tối đa 4 GPU CUDA thực sự hiện diện. Mỗi GPU một subprocess, `CUDA_VISIBLE_DEVICES` được đặt **trước import torch**. Có ít GPU thì giảm worker; không GPU thì báo lỗi trừ khi bật `allow_cpu` để debug.
- Một CopyNE FP32 và một Qwen BF16 trên mỗi worker. Chia audio độc lập, cân bằng theo bình phương kích thước WAV; mọi condition cùng audio ở cùng worker. Không dùng DataParallel cho một beam search.
- Encode toàn bộ NE bằng Qwen **một lần trong process riêng**, chia batch; ghi `entity_embeddings.npy` dùng chung cho worker. Process precompute kết thúc trước khi nạp CopyNE. Worker giữ Qwen để encode query ngắn và cosine trên GPU; không encode lại NE mỗi chunk.
- CopyNE context embeddings encode một lần/worker, cache tensor shortlist khi membership không đổi. Fbank tính một lần/audio, pinned host memory dùng lại giữa các condition. Giảm cấp phát Python set theo mỗi token; shortlist statistics tính một lần/chunk.
- `embedding.batch_size=64`, `max_length=256`, `dtype='bfloat16'`, `attention='sdpa'` là điểm bắt đầu. Nếu precompute OOM giảm batch xuống 32/16; nếu decode OOM giảm beam. Không tự giảm beam hay fallback toàn list khi lỗi vì sẽ đổi experiment.
- `tf32=True` cho phép thử tăng tốc các phép FP32 của CopyNE trên GPU hỗ trợ. Mặc định False để gần phép tính v2; dùng cùng giá trị cho hai condition và xem lại CER. Nếu đổi sang GPU không hỗ trợ BF16, chỉnh `embedding.dtype='float16'` hoặc `'float32'`.
- Beam decoder có điều khiển Python, encoder replay tăng theo prefix, và Qwen có overhead. Chưa tối ưu theo microbatch nhiều audio đồng thời. Không cam kết GPU 100%, throughput tăng đúng 4 lần hay semantic luôn nhanh hơn full list.

## Output, timing, resume

- `summary_metrics.csv/.txt`: CER, jieba WER, NE-CER, S/D/I, exact recall, revisions, commit lag, RTF và shortlist size.
- `shortlist_events/<signature>/<audiohash>.jsonl.gz`: từng chunk với committed prefix **trước decode**, query khi refresh, requested K, active global IDs, NE quay lại, retrieval time và GT excluded sau dự đoán.
- `shortlist_event_index.csv`, `dictionary.json`: tra entity ID và file events.
- `per_audio_metrics.csv`, `per_entity_metrics.csv`, `predictions_<condition>.jsonl`, `paired_bootstrap.csv`, các breakdown S/D/I/error HTML từ v2.
- `raw_predictions/` được ghi cho mọi condition trước khi chấm reference; forced alignment chỉ thực hiện sau dự đoán.
- `hardware.json`, `workers/*/worker.log`, status, config resolved và manifest cho theo dõi/debug.

`semantic_retrieval_s` là phần nằm trong `elapsed_s`, gồm segment/query embedding/cosine/ranking. `elapsed_s` gồm encoder, retrieval, slicing, beam decode, delay và thu thập trace trong RAM; **không gồm** tải model, precompute entity, fbank, post-hoc GT scoring hay ghi báo cáo. `compute_RTF = sum(elapsed_s)/sum(audio duration)`. Vì các worker chạy song song, không cộng elapsed các audio để gọi là wall time. `execution.json.wall_seconds` tính thời gian launch gồm precompute dictionary và startup/worker/scoring, không gồm chuẩn bị manifest và export report cuối.

`GT_excluded_per_chunk_%` và `GT_excluded_reduced_chunks_%` là tỷ lệ GT entity ID toàn câu nằm ngoài shortlist; metric sau chỉ xét chunk đã giảm list. Chúng còn đếm entity chưa được nói/đã nói, **không phải onset recall**. `candidate_union_recall_%_optimistic` dễ đạt cao vì chunk đầu full, không dùng nó để khẳng định shortlist an toàn. Không còn audit mọi beam/onset của selector cũ vì semantic list chỉ thay ở chunk boundary.

Resume tự động trong cùng `output_root` khi manifest khớp. Có thể đặt `resume_from` tới output cũ để copy/resume. Manifest khác checkpoint, code, config, Qwen artifacts hoặc descriptions thì không trộn record. Không tái sử dụng prediction v2. `requested_subset_complete` khác `full_test_complete`; smoke 16 audio không được gọi là kết quả full test.

## Kiểm thử và phạm vi đã xác nhận

Chạy unit/integration tests CPU (cần pytest, torch, Transformers và dependencies):

```bash
python -m pytest -q tests
# Tùy chọn: thêm integration với beam/copy search thật của tác giả, không cần weights:
COPYNE_AUTHOR_SOURCE=/path/CopyNE/wenet/transformer/asr_model.py \
COPYNE_AUTHOR_DECODER_SOURCE=/path/CopyNE/wenet/transformer/decoder.py \
COPYNE_AUTHOR_CONTEXT_SOURCE=/path/CopyNE/model/contextual_encoder.py \
python -m pytest -q tests
```

Đã kiểm tra lịch budget, reset, re-entry, query window, tensor slicing/null, local/global copy IDs, committed prefix và hook cleanup; AST của ba hàm delay so với v2; report/resume/GT scoring sau dự đoán; scheduler giả lập 4 GPU với device isolation; Qwen3 model nhỏ khởi tạo ngẫu nhiên với Transformers để kiểm tra pooling có padding; và beam/copy code của tác giả với decoder giả lập.

Chưa có weights Qwen/CopyNE hoặc GPU Kaggle gắn trong workspace hiện tại. Chưa chạy inference với checkpoint thật, chưa đo CER/NE-CER/VRAM/throughput thực tế trên 4 L4. Notebook smoke và `tools/preflight.py` dành cho bước xác minh này. Việc tích hợp là phần mở rộng suy luận trên [CopyNE paper](https://arxiv.org/abs/2305.12839), chưa phải kết quả thực nghiệm của paper.
