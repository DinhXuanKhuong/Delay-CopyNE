import yaml
import torch
import torchaudio as ta
import jieba
from tqdm.auto import tqdm

if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
os.chdir(CODE_ROOT)  # repo có import tương đối
from utils.process import read_symbol_table, build_context_tensor
from wenet.transformer.asr_model import init_asr_model

torch.set_num_threads(CPU_THREADS_PER_WORKER)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.cuda.set_device(DEVICE)
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if DEVICE.type == "cuda":
    torch.cuda.manual_seed_all(RANDOM_SEED)
    torch.backends.cuda.matmul.allow_tf32 = TF32
    torch.backends.cudnn.allow_tf32 = TF32
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

# torch 2.6+ có mặc định weights_only=True; checkpoint riêng đã được người dùng tin cậy.
# KHÔNG dùng weights_only=False cho checkpoint tải từ nguồn không tin cậy.
try:
    raw_ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
except TypeError:
    raw_ckpt = torch.load(CHECKPOINT, map_location="cpu")
state = (
    raw_ckpt.get("model_state_dict", raw_ckpt)
    if isinstance(raw_ckpt, dict)
    else raw_ckpt
)
assert isinstance(state, dict), "Không đọc được model state_dict"
if state and all(str(k).startswith("module.") for k in state):
    state = {str(k)[7:]: v for k, v in state.items()}
print("State tensor count:", len(state))
for k, v in state.items():
    if k.endswith("ctc.ctc_lo.weight") or k.endswith("output_layer.weight"):
        print("Model key:", k, tuple(v.shape))

# Auto-match char vocab theo kích thước output của checkpoint, KHÔNG chọn tuỳ tiện.
vocab_candidates = [
    CODE_ROOT / "data_to_upload" / "multi_char.vocab",
    CODE_ROOT / "data_to_upload" / "aishell_vocab" / "char.vocab",
]
vocab_candidates = [p for p in vocab_candidates if p.exists()]
output_dims = set()
for k, t in state.items():
    if k.endswith("ctc.ctc_lo.weight") or k.endswith("decoder.output_layer.weight"):
        output_dims.add(int(t.shape[0]))
print("Detected checkpoint output dimensions:", output_dims)
matched = [
    (p, read_symbol_table(p))
    for p in vocab_candidates
    if not output_dims or len(read_symbol_table(p)) in output_dims
]
if len(matched) != 1:
    raise RuntimeError(
        f"Vocab ambiguity/mismatch: dims={output_dims}; "
        f"candidates={[(str(p), len(read_symbol_table(p))) for p in vocab_candidates]}. "
        "Cần kiểm tra chính xác char vocab dùng khi train checkpoint."
    )
VOCAB_FILE, symbols = matched[0]
print("Selected vocab:", VOCAB_FILE, "| size:", len(symbols))
assert set(symbols.values()) == set(range(len(symbols)))
id_to_char = {v: k for k, v in symbols.items()}

with CONFIG_FILE.open(encoding="utf-8") as f:
    config = yaml.safe_load(f)
model_cfg = dict(config)
model_cfg.update(
    {
        "input_dim": int(config["dataset_conf"]["fbank_conf"]["num_mel_bins"]),
        "output_dim": len(symbols),
        "cmvn_file": str(CMVN_FILE),
        "is_json_cmvn": True,
        "symbol_table": symbols,
        "att_type": "simpleatt",
        "add_copy_loss": True,
        "no_concat": False,
    }
)
model = init_asr_model(model_cfg)
# Strict load: fail sớm nếu checkpoint thuộc cấu hình/architecture khác.
model.load_state_dict(state, strict=True)
model.to(DEVICE).eval()
del raw_ckpt, state
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
print("Loaded CopyNE successfully on", DEVICE)
import inspect

assert hasattr(model, "ctc") and hasattr(model, "batch_build_hyps")
assert type(model.decoder.conatt).__name__ == "SimpleAttention", (
    "Bản này yêu cầu SimpleAttention như notebook gốc. Không tự chuyển architecture."
)
assert getattr(model.concoder, "add_null_context", False), "Cần pseudo entity null"
assert "copy_threshold" in inspect.signature(model.copy_recognize).parameters
assert "copy_threshold" in inspect.signature(model.decoder.forward_one_step).parameters
assert "copy_forward" in inspect.signature(model.decoder.forward_one_step).parameters, (
    "Native decoder must support copy_forward=False for empty semantic shortlists."
)
assert hasattr(model.decoder.conatt, "decoder_w") and hasattr(
    model.decoder.conatt, "cocoder_w"
)
print("Native API compatibility: PASS")
