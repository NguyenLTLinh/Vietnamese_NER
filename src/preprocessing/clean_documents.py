"""Clean Vietnamese news CSV files. Uses only the Python standard library."""

import argparse
import csv
import re
from pathlib import Path

try:
    from .tokenize_sentences import normalize_line, normalize_nfc
except ImportError:
    from tokenize_sentences import normalize_line, normalize_nfc


PHOTO = re.compile(r'(?:Ảnh(?:\s+minh\s+họa|\s+cắt\s+từ\s+clip)?|Nguồn(?:\s+ảnh)?|Video)\s*:', re.I)
MEDIA_LINE = re.compile(r'^(?:Ảnh\s+cắt\s+từ\s+(?:clip|video)|Video\s*:.*)$', re.I)
UI = re.compile(r'(?:Đọc tiếp|Xem thêm|Bình luận|Chia sẻ|Quảng cáo)', re.I)


def normalize(value):
    return normalize_line(value)


def clean_content(value):
    kept, removed = [], []
    for number, line in enumerate(re.split(r'\r\n|\r|\n', normalize_nfc(value)), 1):
        line = normalize(line)
        if not line:
            continue
        if PHOTO.search(line) or MEDIA_LINE.fullmatch(line) or UI.fullmatch(line):
            removed.append((number, line))
        else:
            kept.append(line)
    return '\n'.join(kept), removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Path to raw CSV')
    parser.add_argument('--output-dir', type=Path, default=Path('.'), help='Output directory (default: current directory)')
    args = parser.parse_args()
    output = args.output_dir / 'cleaned_documents.csv'
    report = args.output_dir / 'cleaning_report.md'
    if args.input.resolve() in (output.resolve(), report.resolve()):
        parser.error('Output would overwrite the input file.')
    with args.input.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if not fields or 'content' not in fields:
            parser.error('CSV must contain a content column.')
        rows = list(reader)
    removed, empty, mismatches = [], [], []
    original_ids = [row.get('id', '') for row in rows]
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            parser.error('CSV contains a row with an unexpected number of fields.')
        doc_id = row.get('id', '')
        content, deleted = clean_content(row['content'])
        removed.extend((doc_id, number, line) for number, line in deleted)
        for field in fields:
            row[field] = content if field == 'content' else normalize(row[field])
        if not content:
            empty.append(doc_id)
        try:
            declared = int(row.get('word_count', ''))
        except ValueError:
            continue
        actual = len(content.split())
        if abs(actual - declared) > max(10, declared * .15):
            mismatches.append((doc_id, declared, actual))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Báo cáo làm sạch dữ liệu', '', f'- Nguồn: `{args.input}`',
             f'- Số tài liệu: {len(rows)}', f'- Cột: {", ".join(fields)}',
             f'- ID giữ nguyên thứ tự: {original_ids == [r.get("id", "") for r in rows]}',
             f'- Dòng nhiễu đã bỏ: {len(removed)}', f'- ID có content rỗng: {empty}',
             f'- Số sai lệch word_count đáng chú ý: {len(mismatches)}', '',
             '## Quy tắc', '- Chuẩn hóa Unicode NFC, chuẩn hóa khoảng trắng và bỏ dòng rỗng dư.',
             '- Bỏ dòng chú thích ảnh/video/clip hoặc dòng giao diện độc lập.',
             '- Giữ word_count nguồn; đối chiếu với số từ phân cách bằng khoảng trắng.',
             '', '## Dòng đã loại']
    for doc_id, number, line in removed:
        lines.append(f'- ID {doc_id}, dòng {number}: {line}')
    lines += ['', '## Sai lệch word_count']
    for doc_id, declared, actual in mismatches:
        lines.append(f'- ID {doc_id}: nguồn {declared}, sau xử lý {actual}')
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'CSV: {output}\nReport: {report}')


if __name__ == '__main__':
    main()
