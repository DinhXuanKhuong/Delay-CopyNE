def stable_seed(base_seed, utterance_key):
    key = f'{base_seed}|{utterance_key}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')


# Tính Kaldi fbank giống CLASDataset của CopyNE, *một lần per audio*,
# rồi dùng lại giữa FULL, 50,100,200 để tránh nhiễu acoustic không công bằng.
# Repo gốc: waveform*(1<<15), torchaudio.compliance.kaldi.fbank(dither=0.1).
NUM_MEL_BINS = int(config['dataset_conf']['fbank_conf']['num_mel_bins'])
FRAME_LENGTH = float(config['dataset_conf']['fbank_conf']['frame_length'])
FRAME_SHIFT = float(config['dataset_conf']['fbank_conf']['frame_shift'])
SPECIAL_BRACKETS = set('()<>[]$')

def get_audio_features(path):
    try:
        waveform, sample_rate = ta.load(str(path))
    except (ImportError, RuntimeError) as ex:
        # Một số Kaggle image dùng torchaudio mới yêu cầu torchcodec.
        import soundfile as sf
        arr, sample_rate = sf.read(str(path), dtype='float32', always_2d=True)
        waveform = torch.from_numpy(arr.T.copy())
    if waveform.shape[0] != 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    # Original AISHELL 1 = 16000 Hz; torchaudio compliance hoạt động theo sample_frequency thực.
    if sample_rate != 16000:
        raise ValueError(f'Audio sample_rate={sample_rate}, expected 16000: {path}')
    waveform = waveform * (1 << 15)
    # Dither trong fbank của repo = 0.1 và phụ thuộc RNG; seed theo file đảm bảo
    # cùng features khi resume / chạy seed khác mà không ảnh hưởng RNG GPU.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(stable_seed(2026, Path(path).name) % (2**32))
        feat = ta.compliance.kaldi.fbank(waveform, num_mel_bins=NUM_MEL_BINS,
              frame_length=FRAME_LENGTH, frame_shift=FRAME_SHIFT,
              dither=FBANK_DITHER, energy_floor=0.0, sample_frequency=sample_rate)
    return feat.contiguous()

@torch.inference_mode()
def encode_context(entity_list):
    assert entity_list
    # Giống read_context_table -> build_context_tensor của tác giả.
    context_vocab = {entity: idx for idx, entity in enumerate(entity_list)}
    ctx_ids = build_context_tensor(context_vocab, symbols, pad_value=-1).to(DEVICE)
    parts=[]
    for begin in range(0,len(entity_list),128):
        block=model.concoder(ctx_ids[begin:begin+128])
        parts.append(block[:-1])
    # Null is last and independent of padding length for the author's LSTM context encoder.
    null_emb=block[-1:]
    ctx_emb=torch.cat(parts+[null_emb],dim=0)
    return ctx_ids, ctx_emb

@torch.inference_mode()
def predict_one(feat, ctx_ids, ctx_emb, copy_threshold=0.9):
    speech = feat.unsqueeze(0).to(DEVICE)
    lengths = torch.tensor([feat.shape[0]], dtype=torch.int32, device=DEVICE)
    hyps, _ = model.copy_recognize(speech, lengths, beam_size=BEAM_SIZE,
                    context=ctx_emb, context_tensor=ctx_ids,
                    copy_threshold=copy_threshold)
    chars = []
    for idx in hyps[0].tolist():
        if idx == model.eos: break
        token = id_to_char.get(idx, '<unk>')
        if token in SPECIAL_BRACKETS: continue
        if token == '<unk>': token = '淦'  # giống tác giả khi evaluate
        if token in ('▁', '_'): token = ' '
        chars.append(token)
    return ''.join(chars)

# FULL context được encode đúng một lần cho cả experiment.
full_ctx_ids, full_ctx_emb = encode_context(full_pool)
print('FULL context ids:', tuple(full_ctx_ids.shape),
      ' | context embedding:', tuple(full_ctx_emb.shape))
assert full_ctx_emb.shape[0]==len(full_pool)+1
render_symbols={i:('淦' if tok=='<unk>' else ' ' if tok in ('▁','_') else '' if tok in SPECIAL_BRACKETS else tok)
                for i,tok in id_to_char.items()}