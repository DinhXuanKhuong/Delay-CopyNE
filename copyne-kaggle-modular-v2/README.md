# CopyNE modular v2: CER/NE-CER S/D/I và xem trực tiếp trên Kaggle

## 1. Những gì có trong gói

```text
copyne-kaggle-modular-v2/
├── copyne-kaggle.ipynb        # Notebook ngắn: mount code → wheel → config → run
├── configs/                  # JSON: quick/full ablation, trial31, exact K100/K200
├── copyne_runner/
│   ├── config.py             # Schema, defaults, kiểm tra tham số, chuẩn hóa knob không tác dụng
│   ├── environment.py        # Cài offline từ wheelhouse, không gọi Internet
│   ├── runner.py             # Manifest/resume, cân bằng audio, chọn 1..4 GPU
│   ├── worker.py             # Một subprocess/model cho mỗi GPU
│   ├── session.py            # Chạy các experiment; chỉ chấm oracle sau dự đoán
│   ├── audit.py              # Thống kê GT bị loại tại từng pruning event
│   ├── report.py             # Metric cũ + oracle audit + bootstrap
│   └── runtime/              # Model loader, encoder/decoder hooks, selector, verifier, delay
├── tools/prepare_wheels.py    # Chạy Kaggle online một lần để tạo wheelhouse đúng ABI
├── tools/show_pruning_events.py
├── wheelhouse/README.md       # Hướng dẫn; gói code chưa chứa wheel binary
└── requirements.txt
```

Không sửa hoặc train lại checkpoint. Source CopyNE gốc vẫn là dataset riêng của bạn; `copyne_runner` là phần mở rộng.

## 2. Upload code và dùng notebook ngắn

1. Giải nén gói, upload folder `copyne-kaggle-modular-v2` thành Kaggle Dataset. Giữ nguyên các file `.py` và `configs/`.
2. Import `copyne-kaggle.ipynb`, attach dataset code mới, checkpoint, source CopyNE gốc và AISHELL.
3. Đặt `PROJECT_DIR` trỏ đến folder chứa `copyne_runner/`, ví dụ `/kaggle/input/<slug>/copyne-kaggle-modular`. Nếu Kaggle bỏ lớp folder ngoài, dùng `/kaggle/input/<slug>`.
4. Cập nhật đường dẫn checkpoint/source/audio trong cell config.
5. Chọn GPU phù hợp, chuẩn bị môi trường theo phần 3 rồi Run All.

Notebook chỉ là entry point. Sửa experiment bằng dictionary trong notebook hoặc JSON, không cần sửa engine. JSON có khóa sai sẽ bị từ chối để tránh bật/tắt nhầm mà không biết.

## 3. Tạo wheelhouse và chạy offline

### Lần đầu: Kaggle có Internet

Trong notebook:

```python
ENV_MODE = 'prepare'
```

Chế độ này chạy `tools/prepare_wheels.py` bằng đúng Python Kaggle, tạo:

```text
/kaggle/working/copyne_wheelhouse/
    *.whl
    requirements.lock
    base-constraints.txt
    environment.json
```

Nó tải dependency wheels và build `jieba` thành wheel. Numeric libraries có sẵn được giữ phiên bản bằng constraints. `environment.json` chứa Python ABI, platform, torch/torchaudio versions, hash các wheel và cờ `complete`.

Notebook giữ nguyên folder wheelhouse, không tự ZIP. Upload folder đó làm Kaggle Dataset riêng; có thể dùng giao diện Kaggle để tải các file nếu cần chuyển phiên. Prepare mặc định **không chạy inference**; có thể bật `RUN_EVALUATION=True` để chạy sau khi đã cài môi trường.

### Các phiên sau: không có Internet

```python
ENV_MODE = 'offline'
WHEEL_DIR = Path('/kaggle/input/<wheel-dataset>/copyne_wheelhouse')
```

Notebook cài từ `--no-index --find-links`, kiểm tra hash và môi trường. Add-on được cài vào `/kaggle/working/copyne_addons`, không ghi vào dataset chỉ đọc. PYTHONPATH được truyền tới các subprocess.

**Mặc định wheelhouse giữ torch/torchaudio/CUDA của Kaggle.** Gói này không phải bản sao toàn bộ Kaggle Docker image; chưa có wheel binary trong ZIP code vì chưa có fingerprint môi trường Kaggle thật của bạn. Bạn đã chọn phương án tạo wheel trực tiếp trên phiên Kaggle online để tránh tải nhầm ABI.

Nếu cần lưu cả torch/torchaudio và dependency wheels lớn:

```bash
python tools/prepare_wheels.py --output /kaggle/working/full_wheelhouse --include-torch
```

Có thể cần thêm `--torch-index-url <index đúng CUDA build đang dùng>`. Nếu build cụ thể không có wheel tương ứng, công cụ báo lỗi, không đánh dấu wheelhouse hoàn tất. Tùy chọn này cần nhiều dung lượng. Dùng môi trường sạch/restart kernel nếu thay torch đã được import. Với workflow thông thường trên Kaggle, nên giữ core CUDA có sẵn.

Đổi Python ABI hoặc torch/torchaudio version thì tạo wheelhouse mới. T4 và L4 có thể dùng chung wheelhouse khi **Kaggle image và Python/core library versions tương thích**; tên GPU không phải tiêu chí duy nhất.

Cơ chế wheel/offline theo tài liệu chính thức: [pip wheel](https://pip.pypa.io/en/stable/cli/pip_wheel/), [pip download](https://pip.pypa.io/en/stable/cli/pip_download/).

## 4. Hỗ trợ 4 L4, 2 T4 và số GPU khác

```python
cfg['gpu_ids'] = 'auto'
cfg['max_workers'] = 4
```

- Có 4 GPU CUDA hiển thị: dùng tối đa 4 worker.
- Có 2 GPU: dùng 2 worker.
- Có 1 GPU: dùng 1 worker.
- Không có GPU: báo lỗi, trừ khi chủ động bật `allow_cpu=True` để debug.
- Có thể chọn `gpu_ids=[0,1]` để giới hạn.

Mỗi worker là Python process mới, CUDA_VISIBLE_DEVICES được đặt trước khi import torch. Không fork CUDA model từ notebook. Một model và context embedding tồn tại suốt shard. Audio được cân bằng theo ước lượng độ dài bình phương, mọi condition của cùng audio chạy trên cùng worker. CPU threads mặc định 1/worker để hạn chế tranh CPU.

Inference chạy FP32 + inference mode. Model/context/key projection được tái sử dụng; host→GPU có pinned transfer. Không dùng DataParallel cho một audio; hai/bốn GPU tăng throughput qua các audio độc lập. CPU beam/selector, dense attention, audit và disk IO vẫn có chi phí; không cam kết tăng tốc đúng 2/4 lần hoặc GPU luôn đạt 100%. Số GPU được hỗ trợ là số GPU thực sự hiển thị trong phiên Kaggle; gói code không xác nhận loại accelerator nào đang được Kaggle cung cấp.

## 5. Top-K: hai ý nghĩa khác nhau

### `budget_mode='phonetic'`: cơ chế cũ

```python
e['pruning'].update(enabled=True, top_k=32, budget_mode='phonetic',
                    fallback='full', rescue_k=0)
```

Lọc các NE có điểm phonetic trong margin, lấy tối đa K, hợp với rescue nếu có. Không có bằng chứng phonetic thì full fallback. Vì thế active NE có thể ít hơn K hoặc vượt K khi fallback/rescue. Đây là cấu hình có cùng ý nghĩa selection như trial31 cũ.

### `budget_mode='exact'`: giữ đúng số lượng yêu cầu

```python
e['pruning'].update(enabled=True, top_k=100, budget_mode='exact',
                    fallback='attention', rescue_k=0)
```

Tại mỗi **quyết định chọn NE mới**:

1. Dành một phần budget cho attention rescue nếu bật.
2. Bổ sung ứng viên phonetic theo thứ tự điểm.
3. Nếu chưa đủ K, bổ sung từ raw attention trên toàn dictionary.
4. Tổng số entity giữ lại là `min(K, kích_thước_dictionary)`.

Null luôn được giữ thêm, không nằm trong K. Chế độ exact không cho phép `fallback='full'` vì sẽ phá budget. Khi thiếu phonetic, fill bằng attention; không bao giờ dùng GT để fill. Đặt `top_k=200` để giữ đúng 200 theo cùng quy tắc.

**Đây là thay đổi về lựa chọn ứng viên so với trial31**, không chỉ đổi K: fill thêm có thể đưa distractor trở lại. Đừng mặc định CER/WER sẽ tốt hơn.

Token replay đã commit và các bước tiếp tục copy cũ không phải decision chọn NE mới. Các bước này có thể dùng attention full như runtime gốc. Dense score/embedding vẫn gồm toàn dictionary trong bộ nhớ; exact K nói về số NE được phép tham gia attention ở decision, không phải đã slice toàn bộ tensor thành K hàng hoặc giảm tương ứng FLOPs.

## 6. Bật/tắt các thành phần

Một experiment đầy đủ:

```python
{
  'name': 'MY_EXPERIMENT',
  'mode': 'stream',                 # 'stream' hoặc 'offline'
  'copy_threshold': 0.9,
  'pruning': {
    'enabled': True,
    'top_k': 100,
    'budget_mode': 'exact',
    'fallback': 'attention',
    'phone_margin': 0.5,
    'rescue_k': 0,
    'max_prefix': 3,
    'alignment_slack': 1,
    'min_phone_match': 1
  },
  'verifier': {'enabled': False, 'weight': 3.0, 'margin': -4.0},
  'delay': {
    'enabled': True,
    'hold_tokens': 3,
    'stable_updates': 2,
    'acoustic_guard': True,
    'acoustic_guard_tokens': 1,
    'protect_open_prefix': True
  }
}
```

Các khóa không ghi sẽ lấy mặc định. Tham số không có tác dụng khi component tắt được loại khỏi identity hiệu lực của record, tránh nhầm các cấu hình tương đương.

| Muốn kiểm tra | Thiết lập |
|---|---|
| Chỉ delay, full dictionary | pruning.enabled=False; verifier.enabled=False; delay.enabled=True |
| Không delay, full dictionary | pruning=False; verifier=False; delay=False; mode=stream |
| Chỉ pruning trên stream | pruning=True; verifier=False; delay=False |
| Pruning + delay | pruning=True; verifier=False; delay=True |
| Verifier không pruning | pruning=False; verifier=True; delay tùy chọn |
| Tất cả | pruning=True; verifier=True; delay=True |
| Checkpoint gốc toàn audio | mode=offline; pruning=False; verifier=False; delay=False |

Tắt riêng từng guard: `hold_tokens=0`; `stable_updates=1`; `acoustic_guard=False`; `protect_open_prefix=False`. Replay/beam/copy vẫn giữ API native, không có semantic retriever mới hoặc module train thêm.

## 7. Delay OFF nghĩa chính xác là gì?

**`delay.enabled=False`: commit ngay toàn bộ hypothesis hiện tại ở mỗi audio chunk.** Các token đã phát bị ép giữ ở lần decode sau, không được sửa. Toàn bộ holdback/stability/acoustic/open-prefix guards tắt trong nhánh này. EOS của prefix không đóng session; audio mới vẫn được xử lý.

**`delay.enabled=True`:** giữ tentative và commit prefix ổn định theo holdback/guard. Chunk cuối flush toàn bộ output. Các chunk trước được giải mã lại từ SOS với prefix đã commit bị ép giữ.

Đây là định nghĩa đối chứng để đo tác dụng của việc trì hoãn commit. Nó **không** phải “không delay nhưng được sửa thoải mái transcript cũ”, và không phải offline decoding. Vì commit ngay có thể giữ nhầm hallucination sớm, cần xem chất lượng cùng commit lag và số revision.

Encoder hiện vẫn replay trên audio prefix; chưa là encoder streaming có cache. Công tắc delay điều khiển chính sách commit, không thay encoder thành mô hình causal mới.

Bản modular sửa một chi tiết của controller trước: **kiểm tra lại không cắt giữa copy span sau mọi guard**, kể cả bảo vệ prefix mở. Bởi vậy protocol này có thể khác nhẹ kết quả notebook cũ dù dùng cùng tham số. So sánh các condition trong cùng bản modular để có đối chứng cùng controller.

## 8. Preset có sẵn

- `quick_ablation.json` (mặc định notebook): STREAM_IMMEDIATE, DELAY_ONLY, PRUNE_DELAY_K100, PRUNE_DELAY_VERIFY_K100. Cùng threshold 0.9 để hạn chế biến gây nhiễu khi so component.
- `full_ablation.json`: thêm OFFLINE_ORIGINAL, PRUNE_ONLY_K100, VERIFY_DELAY_FULL và K200. Nhiều condition hơn nên tốn thời gian hơn.
- `trial31.json`: STREAM_FULL với controller delay và TRIAL31 (top32 phonetic, fallback full, threshold0.98, verifier3/-4).
- `exact_k100.json`, `exact_k200.json`: full-delay baseline và cấu hình exact K tương ứng.

Không có Optuna hoặc tự fallback sang baseline ở mức chọn model trong phiên bản này. Tất cả experiment yêu cầu được đánh giá và báo riêng.

## 9. Đo NE ground truth bị prune tại từng event

### Thu thập trước, chấm sau — không leak reference

Selector chỉ nhận audio/CTC, prefix decoder, attention và dictionary. Mỗi lần thực sự chọn NE cho một beam đang mở rộng, runtime ghi lại:

- chunk, thời điểm audio đã nhận, decoder step, beam row, prefix;
- tập ID active (giữ trong RAM để chấm), số active, fallback, policy;
- `on_best_path`: event thuộc đường thắng của **chunk hiện tại**, chưa chắc là đường cuối cùng của cả câu.

Bỏ qua replay token đã commit, tiếp tục copy cũ và beam đã kết thúc. Tất cả dự đoán mới của audio được ghi vào `raw_predictions/` **trước** khi reference được dùng để chấm audit/forced alignment.

### A. Tỷ lệ loại GT của cả câu — đúng yêu cầu thống kê cơ bản

Đặt `G` là tập **entity ID GT khác nhau có trong dictionary gốc**, `S_t` là tập active tại event t:

```text
pruned_fraction_t = |G \ S_t| / |G|
```

Nếu câu không có eligible GT, rate là null. NE không có trong dictionary được báo OOD/coverage, không gán là bị pruning.

Corpus micro rate:

```text
gt_pruned_all_steps_% = 100 × Σ_t |G \ S_t| / Σ_t |G|
```

Một entity xuất hiện lặp trong cùng câu được đếm một lần ở chỉ số theo ID này. Các chỉ số onset bên dưới đếm **mention**.

**Diễn giải:** whole-utterance GT rate còn đếm cả entity chưa đến lượt hoặc đã được nhận dạng. Giá trị cao chưa đủ để kết luận pruning sai tại vị trí hiện tại.

### B. Tỷ lệ trên các event thực sự giảm dictionary

`gt_pruned_masked_steps_%` dùng công thức trên nhưng chỉ các event có số active < N. Fallback full không kéo thấp rate này. Rate all-steps vẫn bao gồm fallback để thấy toàn bộ hành vi của selector.

### C. Tỷ lệ loại GT ở vị trí bắt đầu entity

Sau dự đoán, căn prefix của event với reference bằng edit-distance prefix alignment, tìm boundary reference ước lượng. Đếm GT mention có vị trí bắt đầu gần boundary đó, mặc định tolerance ±1 ký tự.

```text
gt_pruned_at_onset_% = 100 × số onset-GT-check bị loại / tổng onset-GT-check
```

Đây là chẩn đoán gần câu hỏi “đúng lúc cần copy NE ấy, nó còn trong list không?”. Do decoder có thể nhận sai và căn boundary có thể mơ hồ, đây vẫn là **ước lượng**, không phải căn chỉnh chuẩn tuyệt đối. Một event có thể có hơn một onset phù hợp trong tolerance; số check và ambiguous-event count được báo.

### D. Tỷ lệ khi entity đã có đủ bằng chứng audio theo oracle alignment

Chạy forced CTC alignment trên reference và **toàn audio sau dự đoán**, ước lượng thời điểm kết thúc GT entity. Trong các onset check ở C, chỉ giữ entity đã kết thúc trước thời điểm nhận audio của event.

`gt_pruned_at_heard_onset_%` đo trên tập này. Nó giảm việc quy lỗi vì entity chưa được nghe đủ, nhưng phụ thuộc forced CTC alignment; nếu align không được, không đưa vào denominator. Đây là oracle dùng **chỉ trong chấm điểm**, không đưa kết quả về selector/verifier.

### E. All beams và chunk best path

Mặc định `audit.scope='all_beams'`: ghi mọi hàng beam hợp lệ, kể cả giả thuyết sau bị thua. Các rate `...best_path...` chỉ đếm event thuộc đường thắng của từng chunk. Không dùng tỷ lệ trên mọi beam sai để diễn giải trực tiếp tỷ lệ hỏng của kết quả cuối.

Có thể đặt `scope='best_path'` để giảm output. Khi đó cả nhóm all-steps cũng chỉ có các event đã giữ theo scope; file summary luôn ghi scope. Trace này không phải final-utterance-path-only vì phần tentative giữa các chunk có thể được sửa.

Không pruning → không có pruning event; rate audit là N/A, không tạo số 0 từ denominator giả.

### F. Những gì audit này không đo

Đây là **bị loại khỏi shortlist**, không phải verifier phạt copy mass. Verifier không xóa ID khỏi shortlist; các counter verifier được báo riêng. GT còn trong shortlist cũng không có nghĩa decoder sẽ copy đúng.

## 10. Output và xem từng event

- `summary_metrics.csv/.txt`: metric cũ cùng các rate GT pruning.
- `pruning_audit_summary.csv`: tử số/mẫu số đầy đủ, all/best/onset/heard-onset rates, alignment coverage.
- `pruning_event_index.csv`: condition + audio key → file JSONL gzip.
- `pruning_events/<signature>/<audiohash>.jsonl.gz`: **mỗi dòng là một event**, có `gt_pruned_count`, `gt_pruned_fraction`, `gt_pruned_ids`, onset mention bị loại, active_count và thời điểm.
- `dictionary.json`: entity → ID, dùng giải nghĩa các ID.
- `predictions_<condition>.jsonl`, `per_audio_metrics.csv`, `per_entity_metrics.csv`, `paired_bootstrap.csv`.
- `hardware.json`, manifest/config resolved, completion status và worker logs.

Mặc định không ghi toàn bộ active IDs xuống disk để giảm dung lượng (`audit.save_active_ids=False`); vẫn ghi các GT ID bị prune và số active. Bật True nếu cần tái dựng toàn shortlist. Thu thập all-beam events có thể tạo nhiều dữ liệu; xem dung lượng hoặc dùng best_path scope.

Xem nhanh ví dụ GT bị loại đúng vùng onset:

```bash
python tools/show_pruning_events.py --run <run_dir> --condition PRUNE_DELAY_K100 --onset-only --limit 10
```

CER/WER và NE metrics giữ cách tính cũ (jieba HMM=False, NE projection alignment, MIN_NE_LENGTH=2). Mean active NE cũ đếm decision trên đường thắng qua các chunk, không phải mọi row của audit; null không được tính. Candidate union recall vẫn là optimistic và được ghi tên rõ.

Bootstrap paired so mọi condition với experiment đầu tiên trên tập audio hoàn thành chung; chọn thứ tự experiment cho đúng baseline muốn so. CI theo utterance chưa mô hình hóa tương quan speaker. Dữ liệu chạy dở được ghi rõ N_requested, N_audio, paired N và full_test_complete=False.

## 11. Timing và resume

Encoder/CTC evidence không được cache giữa các experiment để không làm đẹp RTF. Dictionary embedding/key projection vẫn được cache vì không phụ thuộc audio. `elapsed_s` gồm encoder, CTC retrieval, decoder, selector/verifier và thu thập audit trong inference; không gồm forced GT alignment, scoring và ghi báo cáo sau dự đoán. Tổng wall time bao gồm các phần này, nên không bằng tổng thời gian decoder/GPU.

Nếu muốn đo tốc độ thuần, tắt audit cho mọi condition và giữ các setting khác giống nhau. Cần báo việc này khi so với lần bật audit.

Resume: tải run directory, attach vào phiên mới và đặt `resume_from`. Manifest kiểm tra code/model/data/settings để không trộn số liệu. Có thể đổi số GPU 2↔4 để chạy tiếp cùng experiment; số GPU không nằm trong identity accuracy, nhưng có `hardware.json` của lần chạy hiện tại, `hardware_history.jsonl` và device_name trong từng record. Khác GPU có thể gây khác biệt số học nhỏ hoặc timing; nếu cần một benchmark đồng nhất thiết bị, dùng run mới thay vì trộn resume. Record hoàn tất được dùng lại; record dở được tính lại. Không tự xóa dữ liệu người dùng.

## 12. Phạm vi bàn giao

Gói được tách thành source Python và notebook ngắn; không kèm checkpoint/AISHELL, không kèm kết quả inference mới. Chưa chạy phiên bản modular trên Kaggle 4 L4 hoặc 2 T4 trong môi trường này. Không khẳng định các preset mới cải thiện CER/WER, hoặc metric oracle là ground truth timing chính xác.

Các wheel binary được tạo ở bước prepare online trên chính Kaggle của bạn. Chỉ chuyển sang offline khi công cụ báo WHEELHOUSE READY và environment.json có complete=true.
