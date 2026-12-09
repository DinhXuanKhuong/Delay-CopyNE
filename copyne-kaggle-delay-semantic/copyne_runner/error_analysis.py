"""S/D/I diagnostics derived from saved predictions. No model or CUDA is loaded."""

import copy
import csv
from functools import lru_cache
import json
from pathlib import Path
import unicodedata
import pandas as pd


@lru_cache(maxsize=1)
def metric_helpers():
    ns = {"unicodedata": unicodedata}
    path = Path(__file__).parent / "runtime/metrics.py"
    exec(compile(path.read_text(), str(path), "exec"), ns)
    return ns


def enrich_record(record, row=None):
    r = copy.deepcopy(record)
    details = r.get("entity_details", [])
    if not details and r.get("ne_ref_mentions", 0):
        raise ValueError(
            "Missing entity_details for "
            + str(r.get("key"))
            + ". Include predictions JSONL, records, or per_entity_metrics.csv; aggregate summaries alone are insufficient."
        )
    for j, e in enumerate(details):
        e.setdefault("mention_index", j)
        e["ne_pattern"] = entity_pattern(e)
    for op in ["S", "D", "I"]:
        r["ne_" + op] = sum(int(e["ne_" + op]) for e in details)
    if sum(r["ne_" + op] for op in ["S", "D", "I"]) != int(r["ne_err"]):
        raise ValueError(
            "NE S+D+I does not match saved ne_err for " + str(r.get("key"))
        )
    if sum(int(r["char_" + op]) for op in ["S", "D", "I"]) != int(r["char_err"]):
        raise ValueError(
            "Character S+D+I does not match char_err for " + str(r.get("key"))
        )
    if row is not None and "prediction" in r:
        helpers = metric_helpers()
        reference = helpers["norm_text"](row["txt"])
        costs, aligned = helpers["levenshtein_alignment"](
            reference, helpers["norm_text"](r["prediction"])
        )
        if costs != tuple(int(r["char_" + op]) for op in ["S", "D", "I"]) or len(
            reference
        ) != int(r["char_ref"]):
            raise ValueError(
                "Reference/alignment differs from saved character scoring: "
                + str(r.get("key"))
            )
        r.update(helpers["global_alignment_regions"](row, aligned))
        r["reference"] = row["txt"]
    return r


def entity_pattern(e):
    if int(e["ne_errors"]) == 0:
        return "EXACT"
    if not e.get("projected_entity", ""):
        return "EMPTY_PREDICTION"
    ops = [op for op in ["S", "D", "I"] if int(e["ne_" + op]) > 0]
    return (
        {"S": "SUBSTITUTION_ONLY", "D": "DELETION_ONLY", "I": "INSERTION_ONLY"}[ops[0]]
        if len(ops) == 1
        else "MIXED"
    )


# Prefix, reference denominator. NE_PROJECTED preserves the previous NE-CER definition.
SCOPES = {
    "ALL": ("char", "char_ref"),
    "NE_PROJECTED": ("ne", "ne_ref_chars"),
    "NE_GLOBAL": ("global_ne", "global_ne_ref_chars"),
    "NON_NE_GLOBAL": ("global_non_ne", "global_non_ne_ref_chars"),
    "WORDS": ("word", "word_ref"),
}


def component_rows(name, records):
    result = []
    for scope, (prefix, den) in SCOPES.items():
        usable = [
            r
            for r in records
            if den in r and all(prefix + "_" + op in r for op in ["S", "D", "I"])
        ]
        if not usable:
            continue
        counts = {
            op: sum(int(r[prefix + "_" + op]) for r in usable) for op in ["S", "D", "I"]
        }
        n = sum(int(r[den]) for r in usable)
        errors = sum(counts.values())
        result.append(
            {
                "condition": name,
                "scope": scope,
                "N_audio_scored": len(usable),
                "ref_units": n,
                **counts,
                "errors": errors,
                **{
                    op + "_rate_%": 100 * v / n if n else None
                    for op, v in counts.items()
                },
                "error_rate_%": 100 * errors / n if n else None,
                **{
                    op + "_share_of_errors_%": 100 * v / errors if errors else None
                    for op, v in counts.items()
                },
            }
        )
    return result


def export_components(records_by_name, directory, baseline=None, max_examples=50):
    directory = Path(directory)
    available = [n for n, rs in records_by_name.items() if rs]
    if not available:
        return
    baseline = baseline or ("DELAY_ONLY" if "DELAY_ONLY" in available else available[0])
    if baseline not in available:
        raise ValueError("Error-analysis baseline missing: " + baseline)
    components = [
        row for n in available for row in component_rows(n, records_by_name[n])
    ]
    frame = pd.DataFrame(components)
    frame.to_csv(directory / "error_components.csv", index=False, encoding="utf-8-sig")
    patterns = []
    examples = []
    for name in available:
        for r in records_by_name[name]:
            for e in r["entity_details"]:
                examples.append({"condition": name, **e})
        subset = [x for x in examples if x["condition"] == name]
        for p in [
            "EXACT",
            "EMPTY_PREDICTION",
            "SUBSTITUTION_ONLY",
            "DELETION_ONLY",
            "INSERTION_ONLY",
            "MIXED",
        ]:
            group = [x for x in subset if x["ne_pattern"] == p]
            patterns.append(
                {
                    "condition": name,
                    "pattern": p,
                    "NE_mentions": len(group),
                    "share_of_NE_mentions_%": 100 * len(group) / len(subset)
                    if subset
                    else None,
                    "ne_S": sum(int(x["ne_S"]) for x in group),
                    "ne_D": sum(int(x["ne_D"]) for x in group),
                    "ne_I": sum(int(x["ne_I"]) for x in group),
                }
            )
    pattern_df = pd.DataFrame(patterns)
    pattern_df.to_csv(
        directory / "ne_error_patterns.csv", index=False, encoding="utf-8-sig"
    )
    base = {r["key"]: r for r in records_by_name[baseline]}
    paired = []
    audio_changes = []
    entity_changes = []
    for name in available:
        if name == baseline:
            continue
        candidate = {r["key"]: r for r in records_by_name[name]}
        keys = sorted(base.keys() & candidate.keys())
        if not keys:
            continue
        for scope, (prefix, den) in SCOPES.items():
            use = [
                k
                for k in keys
                if den in base[k]
                and den in candidate[k]
                and all(
                    prefix + "_" + op in base[k] and prefix + "_" + op in candidate[k]
                    for op in ["S", "D", "I"]
                )
            ]
            if not use:
                continue
            n = sum(int(base[k][den]) for k in use)
            if any(int(base[k][den]) != int(candidate[k][den]) for k in use):
                raise ValueError("Paired reference denominators differ")
            for op in ["S", "D", "I"]:
                b = sum(int(base[k][prefix + "_" + op]) for k in use)
                c = sum(int(candidate[k][prefix + "_" + op]) for k in use)
                paired.append(
                    {
                        "condition": name,
                        "baseline": baseline,
                        "scope": scope,
                        "component": op,
                        "N_paired_audio": len(use),
                        "ref_units": n,
                        "baseline_count": b,
                        "candidate_count": c,
                        "delta_count": c - b,
                        "baseline_rate_%": 100 * b / n if n else None,
                        "candidate_rate_%": 100 * c / n if n else None,
                        "delta_rate_pp": 100 * (c - b) / n if n else None,
                    }
                )
        for key in keys:
            b, c = base[key], candidate[key]
            delta_char = int(c["char_err"]) - int(b["char_err"])
            delta_ne = int(c["ne_err"]) - int(b["ne_err"])
            item = {
                "key": key,
                "condition": name,
                "baseline": baseline,
                "reference": b.get("reference", ""),
                "baseline_prediction": b.get("prediction", ""),
                "candidate_prediction": c.get("prediction", ""),
                "delta_char_errors": delta_char,
                "delta_ne_errors": delta_ne,
                "CER_better_NE_worse": delta_char < 0 and delta_ne > 0,
            }
            for prefix in ["char", "ne"]:
                for op in ["S", "D", "I"]:
                    item[f"baseline_{prefix}_{op}"] = int(b[prefix + "_" + op])
                    item[f"candidate_{prefix}_{op}"] = int(c[prefix + "_" + op])
                    item[f"delta_{prefix}_{op}"] = int(c[prefix + "_" + op]) - int(
                        b[prefix + "_" + op]
                    )
            audio_changes.append(item)
            old = {int(e["mention_index"]): e for e in b["entity_details"]}
            new = {int(e["mention_index"]): e for e in c["entity_details"]}
            if old.keys() != new.keys():
                raise ValueError("Paired NE mention indices differ for " + key)
            for index in old:
                be, ce = old[index], new[index]
                if (be["gold_entity"], be["type"]) != (ce["gold_entity"], ce["type"]):
                    raise ValueError("Paired NE references differ for " + key)
                if be.get("projected_entity", "") == ce.get(
                    "projected_entity", ""
                ) and all(
                    int(be["ne_" + op]) == int(ce["ne_" + op]) for op in ["S", "D", "I"]
                ):
                    continue
                change = {
                    "condition": name,
                    "baseline": baseline,
                    "key": key,
                    "mention_index": index,
                    "type": be["type"],
                    "gold_entity": be["gold_entity"],
                    "baseline_entity": be.get("projected_entity", ""),
                    "candidate_entity": ce.get("projected_entity", ""),
                    "baseline_pattern": be["ne_pattern"],
                    "candidate_pattern": ce["ne_pattern"],
                    "delta_ne_errors": int(ce["ne_errors"]) - int(be["ne_errors"]),
                    "delta_char_errors_in_audio": delta_char,
                }
                for op in ["S", "D", "I"]:
                    change[f"baseline_ne_{op}"] = int(be["ne_" + op])
                    change[f"candidate_ne_{op}"] = int(ce["ne_" + op])
                    change[f"delta_ne_{op}"] = int(ce["ne_" + op]) - int(be["ne_" + op])
                entity_changes.append(change)
    paired_df = pd.DataFrame(paired)
    paired_df.to_csv(
        directory / "error_components_vs_baseline.csv",
        index=False,
        encoding="utf-8-sig",
    )
    audio_df = pd.DataFrame(audio_changes)
    audio_df.to_csv(
        directory / "paired_error_changes.csv", index=False, encoding="utf-8-sig"
    )
    cases = [r for r in audio_changes if r["CER_better_NE_worse"]]
    pd.DataFrame(cases, columns=audio_df.columns).to_csv(
        directory / "cer_better_ne_worse_cases.csv", index=False, encoding="utf-8-sig"
    )
    entity_df = pd.DataFrame(entity_changes)
    entity_df.to_csv(
        directory / "paired_ne_changes.csv", index=False, encoding="utf-8-sig"
    )
    harmed = sorted(
        [r for r in entity_changes if r["delta_ne_errors"] > 0],
        key=lambda r: (-r["delta_ne_errors"], r["condition"], r["key"]),
    )
    pd.DataFrame(harmed, columns=entity_df.columns).to_csv(
        directory / "ne_harmed_cases.csv", index=False, encoding="utf-8-sig"
    )
    # A readable overview with aggregate evidence, not a guessed reason for the last run.
    sections = [
        "# Phân tích lỗi CER và NE-CER",
        f"Baseline của bảng so sánh component: `{baseline}`.",
        "S = Substitution (thay sai), D = Deletion (bỏ mất), I = Insertion (chèn thừa). Rate đóng góp = 100 × số lỗi / số đơn vị reference của cùng scope; tổng ba rate bằng CER hoặc NE-CER tương ứng. Share-of-errors dùng tổng lỗi làm mẫu số, không cộng vào CER.",
        "NE_PROJECTED giữ nguyên định nghĩa NE-CER cũ. NE_GLOBAL/NON_NE_GLOBAL chia lỗi của alignment toàn câu theo hợp các GT NE span, không đếm lặp span chồng lấn. Insertion nằm đúng ranh giới NE được xếp NON_NE_GLOBAL; chỉ insertion nằm nghiêm ngặt bên trong span được xếp NE_GLOBAL. Hai nhóm global cộng lại đúng số lỗi ký tự toàn câu. Không lấy char_err − ne_err để gọi là lỗi ngoài NE vì NE-CER có alignment/mẫu số riêng và có thể có span chồng lấn.",
        "Nếu thiếu reference/span khi đọc kết quả cũ, các nhóm GLOBAL không xuất hiện; CER và NE-CER S/D/I vẫn có thể lấy từ record/entity_details. Ô thiếu là N/A, không được hiểu là 0.",
    ]
    for name in available:
        rows = frame[
            (frame.condition == name) & frame.scope.isin(["ALL", "NE_PROJECTED"])
        ]
        sections.extend(
            ["## " + name, "```text\n" + rows.to_string(index=False) + "\n```"]
        )
        comp = (
            paired_df[
                (paired_df.condition == name)
                & paired_df.scope.isin(["ALL", "NE_PROJECTED"])
            ]
            if len(paired_df)
            else paired_df
        )
        if len(comp):
            sections.append(
                "Thay đổi so với baseline trên cùng tập audio (delta âm tốt hơn):\n\n```text\n"
                + comp[
                    [
                        "scope",
                        "component",
                        "baseline_count",
                        "candidate_count",
                        "delta_count",
                        "delta_rate_pp",
                    ]
                ].to_string(index=False)
                + "\n```"
            )
            for scope in ["ALL", "NE_PROJECTED"]:
                group = comp[comp.scope == scope]
                lower = group[group.delta_count < 0].sort_values("delta_count")
                higher = group[group.delta_count > 0].sort_values(
                    "delta_count", ascending=False
                )
                if len(lower):
                    first = lower.iloc[0]
                    sections.append(
                        f"{scope}: component giảm nhiều nhất là **{first.component}**, giảm **{abs(int(first.delta_count))} lỗi** trên tập paired."
                    )
                if len(higher):
                    first = higher.iloc[0]
                    sections.append(
                        f"{scope}: component tăng nhiều nhất là **{first.component}**, tăng **{int(first.delta_count)} lỗi** trên tập paired."
                    )
        local = [r for r in cases if r["condition"] == name]
        bad = [r for r in harmed if r["condition"] == name]
        sections.append(
            f"Số audio có char error giảm nhưng NE error tăng: **{len(local)}**. Số NE mention có lỗi tăng: **{len(bad)}** (đếm theo mention, không phải audio)."
        )
    sections.extend(
        [
            "## Đọc pattern",
            "- ALL-I giảm: ít ký tự chèn thừa hơn. Chưa tự chứng minh là bớt copy NE sai; xem thêm spurious/copy counters và ví dụ.\n- NE_PROJECTED-D tăng hoặc EMPTY_PREDICTION tăng: mất bớt ký tự/không còn chuỗi projected cho GT NE; cần xem câu cụ thể để kiểm tra semantic shortlist có loại mất entity cần thiết không.\n- NE_PROJECTED-S tăng: chữ trong tên riêng bị thay sai nhiều hơn.\n- CER giảm và NE-CER tăng có thể đến từ những audio khác nhau; file cer_better_ne_worse_cases chỉ giữ trường hợp hai hiện tượng xảy ra cùng audio.\n- Các delta chỉ là mô tả, chưa phải bằng chứng ý nghĩa thống kê.",
            "## Xem trực tiếp trên Kaggle",
            "Mở report.html/error_analysis.md hoặc CSV trong Output. Cell cuối notebook hiển thị bảng trực tiếp; không có bước ZIP kết quả tự động. Các ví dụ bị giới hạn số dòng khi hiển thị, file CSV giữ đầy đủ.",
        ]
    )
    (directory / "error_analysis.md").write_text(
        "\n\n".join(sections) + "\n", encoding="utf-8"
    )
    write_html(
        directory,
        frame,
        paired_df,
        pattern_df,
        pd.DataFrame(cases),
        pd.DataFrame(harmed),
        baseline,
        max_examples,
    )


def write_html(directory, components, paired, patterns, cases, harmed, baseline, limit):
    import html

    tables = [
        (
            "CER / NE-CER: số lỗi và rate",
            components[components.scope.isin(["ALL", "NE_PROJECTED"])],
        ),
        ("Component delta so baseline", paired),
        ("Pattern NE", patterns),
        ("CER tốt hơn nhưng NE lỗi nhiều hơn — ví dụ", cases.head(limit)),
        ("NE bị hại so baseline — ví dụ", harmed.head(limit)),
    ]
    parts = [
        '<!doctype html><html lang="vi"><meta charset="utf-8"><title>CopyNE error analysis</title>',
        "<style>body{font:15px system-ui;margin:28px;color:#172034;background:#fafbfc}h1,h2{color:#163a66}.scroll{overflow:auto;margin:12px 0 30px}table{border-collapse:collapse;background:white;white-space:nowrap}th,td{padding:8px 12px;border:1px solid #d8e0eb;text-align:left}th{background:#edf2fa;position:sticky;top:0}p{max-width:1100px;line-height:1.6}a{color:#1555a2}</style>",
        "<h1>CopyNE — phân tích Substitution / Deletion / Insertion</h1>",
        "<p>Baseline component: <b>"
        + html.escape(baseline)
        + "</b>. Rate = 100 × count / reference units. NE_PROJECTED là NE-CER cũ; GLOBAL là phân vùng alignment toàn câu. Delta âm tốt hơn. Xem error_analysis.md để đọc định nghĩa và giới hạn.</p>",
        '<p><a href="summary_metrics.csv">Summary</a> · <a href="error_components.csv">Components</a> · <a href="error_components_vs_baseline.csv">Deltas</a> · <a href="cer_better_ne_worse_cases.csv">Audio trade-off</a> · <a href="ne_harmed_cases.csv">NE harmed</a> · <a href="error_analysis.md">Giải thích</a></p>',
    ]
    for title, df in tables:
        parts.append(
            "<h2>"
            + html.escape(title)
            + '</h2><div class="scroll">'
            + (
                df.to_html(
                    index=False,
                    escape=True,
                    na_rep="N/A",
                    float_format=lambda x: f"{x:.5f}",
                )
                if len(df)
                else "<p>Không có dòng phù hợp hoặc không đủ dữ liệu.</p>"
            )
            + "</div>"
        )
    parts.append("</html>")
    (Path(directory) / "report.html").write_text("\n".join(parts), encoding="utf-8")
