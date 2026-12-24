"""Tách câu tiếng Việt từ CSV bằng Underthesea."""
import argparse
import csv
from pathlib import Path
import sys
import tempfile
import os


if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV có cột id và content")
    parser.add_argument("-o", "--output", type=Path, default=Path("sentences.csv"))
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Không tìm thấy tệp đầu vào: {args.input}")
    if args.input.resolve() == args.output.resolve():
        parser.error("Tệp đầu ra phải khác tệp đầu vào.")
    from underthesea import sent_tokenize

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    documents = sentences = 0
    seen_ids = set()
    try:
        with args.input.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames or not {"id", "content"}.issubset(reader.fieldnames):
                raise ValueError("CSV phải có các cột id và content.")
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="",
                                             dir=args.output.parent, delete=False) as target:
                temp_path = Path(target.name)
                writer = csv.writer(target)
                writer.writerow(["document_id", "sentence_id", "sentence"])
                for row in reader:
                    doc_id = (row["id"] or "").strip()
                    if not doc_id or doc_id in seen_ids:
                        raise ValueError(f"ID trống hoặc trùng: {doc_id!r}")
                    seen_ids.add(doc_id)
                    documents += 1
                    content = (row["content"] or "").strip()
                    if not content:
                        continue
                    sentence_id = 0
                    for sentence in sent_tokenize(content):
                        sentence = sentence.strip()
                        if not sentence:
                            continue
                        sentence_id += 1
                        writer.writerow([doc_id, sentence_id, sentence])
                        sentences += 1
        os.replace(temp_path, args.output)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f"Đã xử lý {documents} tài liệu, {sentences} câu. Tệp: {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        sys.exit(1)


