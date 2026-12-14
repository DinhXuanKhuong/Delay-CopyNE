"""Small tables rendered directly in Kaggle, without any archive/download step."""
from pathlib import Path
import pandas as pd


def display_report(directory, max_examples=20):
    from IPython.display import FileLink, Markdown, display

    directory = Path(directory)
    display(
        Markdown(
            '## CopyNE Streaming + Delay — kết quả và phân tích lỗi\n\n'
            f'Folder output: `{directory}`. CSV/HTML được giữ nguyên để xem trong Kaggle Output, không ZIP tự động.\n\n'
            '**S**: thay sai; **D**: bỏ mất; **I**: chèn thừa. Rate đóng góp dùng reference làm mẫu số. '
            'Tổng S/D/I rate của ALL = CER; của NE_PROJECTED = NE-CER.'
        )
    )
    files = [
        ('summary_metrics.csv', 'Chất lượng, độ trễ (commit lag) và compute', None),
        ('paired_delay_vs_immediate.csv', 'So sánh cặp Delay vs Immediate theo từng chunk_ms', None),
        ('paired_bootstrap.csv', 'So sánh cặp với baseline chính', None),
        ('error_components.csv', 'Số lỗi và tỷ lệ từng thành phần', None),
        ('error_components_vs_baseline.csv', 'Thay đổi component so baseline', None),
        ('ne_error_patterns.csv', 'Pattern lỗi NE', None),
        ('cer_better_ne_worse_cases.csv', 'Câu có CER tốt hơn nhưng NE tệ hơn', max_examples),
        ('ne_harmed_cases.csv', 'Ví dụ NE bị tăng lỗi', max_examples),
    ]
    for filename, title, limit in files:
        path = directory / filename
        if not path.exists():
            continue
        display(Markdown('### ' + title))
        try:
            frame = pd.read_csv(path, keep_default_na=False)
        except pd.errors.EmptyDataError:
            display(Markdown('Không có dòng phù hợp.'))
            continue
        if len(frame) == 0:
            display(Markdown('Không có dòng phù hợp.'))
            continue
        if filename == 'error_components.csv':
            frame = frame[frame.scope.isin(['ALL', 'NE_PROJECTED', 'NE_GLOBAL', 'NON_NE_GLOBAL'])]
        if filename == 'summary_metrics.csv':
            cols = [
                c
                for c in [
                    'condition',
                    'mode',
                    'chunk_ms',
                    'delay_enabled',
                    'N_audio',
                    'CER_%',
                    'char_S',
                    'char_D',
                    'char_I',
                    'WER_jieba_%',
                    'NE_CER_%',
                    'ne_S',
                    'ne_D',
                    'ne_I',
                    'NE_exact_recall_%',
                    'SER_%',
                    'compute_RTF',
                    'mean_decode_s',
                    'commit_lag_mean_s',
                    'commit_lag_p50_s',
                    'commit_lag_p95_s',
                    'mean_revised_tokens',
                    'mean_audio_chunks',
                    'mean_decode_calls',
                ]
                if c in frame
            ]
            frame = frame[cols]
        for col in ['baseline_entity', 'candidate_entity', 'projected_entity']:
            if col in frame:
                frame[col] = frame[col].replace('', '∅')
        with pd.option_context('display.max_columns', None, 'display.max_colwidth', 90, 'display.precision', 5):
            display(frame.head(limit) if limit is not None else frame)
        if limit is not None and len(frame) > limit:
            display(Markdown(f'Hiển thị {limit}/{len(frame)} dòng; CSV giữ đầy đủ.'))
        display(FileLink(str(path)))
    for filename in ['report.html', 'error_analysis.md', 'paired_error_changes.csv', 'paired_ne_changes.csv']:
        if (directory / filename).exists():
            display(FileLink(str(directory / filename)))
