# Map đường dẫn WAV từ JSON của tác giả sang bộ data_aishell Kaggle.
def resolve_wav(record):
    raw = Path(record["wav"])
    split_dir = "dev" if TEST_SPLIT.startswith("dev") else "test"
    candidates = [
        raw,
        AISHELL_ROOT / "wav" / split_dir / raw.parent.name / raw.name,
        AISHELL_ROOT / "wav" / split_dir / raw.name,
        AISHELL_ROOT / "wav" / "test" / raw.name,
        AISHELL_ROOT / "wav" / raw.parent.name / raw.name,
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    # hỗ trợ cấu trúc dataset có thêm lớp data_aishell/
    matches = list(AISHELL_ROOT.glob("**/" + raw.name))
    if len(matches) == 1:
        return matches[0].resolve()
    raise FileNotFoundError(
        f"Không tìm được WAV cho {record['key']}: {record['wav']}, matches={matches[:3]}"
    )


# GT spans [type, start, end] đều inclusive, tính theo text gốc của repo.
def entities_for(row):
    txt = row["txt"]
    out = []
    for category, start, end in row.get("ne_lst", []):
        start, end = int(start), int(end)
        assert 0 <= start <= end < len(txt), (row["key"], category, start, end, txt)
        ent = txt[start : end + 1]
        if len(ent) >= MIN_NE_LENGTH:
            out.append({"type": category, "start": start, "end": end, "text": ent})
    return out


for row in rows:
    row["_ne"] = entities_for(row)
# Kiểm tra WAV toàn bộ file theo path chuẩn để phát hiện sớm lỗi dataset.
for j, r in enumerate(rows):
    r["_wav"] = str(resolve_wav(r))
    if j % 1500 == 1499:
        print("Resolved WAV:", j + 1)

with DICT_FILE.open(encoding="utf-8") as f:
    ne_json = json.load(f)
assert isinstance(ne_json, dict), "test_ne.vocab phải là JSON mapping {entity: id}"
assert len(set(ne_json.values())) == len(ne_json)
assert set(ne_json.values()) == set(range(len(ne_json))), "Dict IDs không liên tục từ 0"
base_pool = [w for w, idx in sorted(ne_json.items(), key=lambda kv: kv[1])]
all_gt = sorted({e["text"] for r in rows for e in r["_ne"]})
missing = sorted(set(all_gt) - set(base_pool))
print("Dictionary gốc:", len(base_pool), "| Entity GT unique:", len(all_gt))
print("GT missing khỏi dictionary gốc:", len(missing))
if missing:
    print("Missing examples:", missing[:15])
# OOD entities remain missing; score them honestly, never augment from references.
# Giữ nguyên dictionary chính thức, không thêm entity từ nhãn.
full_pool = list(base_pool)
assert len(full_pool) == len(set(full_pool))
assert full_pool and all(isinstance(w, str) and w for w in full_pool)
pool_index = {word: i for i, word in enumerate(full_pool)}

n_entities = sum(len(r["_ne"]) for r in rows)
print("FINAL FULL size:", len(full_pool), "| GT entity mentions:", n_entities)
print("N utterances with >=1 eligible NE:", sum(bool(r["_ne"]) for r in rows))
print("First WAV:", rows[0]["_wav"])
